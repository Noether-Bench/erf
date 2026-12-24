
#include <limits>

#include "AMReX_MultiFab.H"
#include "AMReX_iMultiFab.H"
#include "AMReX_ArrayLim.H"
#include "AMReX_BCRec.H"
#include "AMReX_GpuContainers.H"
#include "AMReX_GpuPrint.H"

#include "ATMSIM_Integrator_slow_headers.H"
#include "ATMSIM_SlowRhsPreUtils.H"
#include "ATMSIM_CoarseFineZInterfaces.H"
#include "ATMSIM_ShocDriver.H"
#include "ATMSIM_STATE_LAW.H"
#include "ATMSIM_Utils.H"
#include "AtmSim_Diffusion.H"
#include "AtmSim_EmbBoundAdvection.H"
#include "ATMSIM_EMBBOUND.H"
#include "AtmSim_SurfaceFluxLayer.H"
#include "Diffusion/ATMSIM_EnclosureWallFlux.H"
#include "Diffusion/ATMSIM_EnclosureWallStress.H"
#include "CaseSetup/ATMSIM_ScalarBudgetLedger.H"

using namespace amrex;

namespace {

void
zero_boundary_face_tendency (const Box& face_box, const int bc_type, const bool lower_face,
                             const Array4<Real>& mom_tendency,
                             const Array4<const Real>& face_vel)
{
    if (bc_type == AtmSimBCType::ext_dir) {
        ParallelFor(face_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            mom_tendency(i,j,k) = zero;
        });
    } else if (bc_type == AtmSimBCType::ext_dir_flow_aware) {
        ParallelFor(face_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            const bool inflow = lower_face ? (face_vel(i,j,k) >= zero) : (face_vel(i,j,k) <= zero);
            if (inflow) {
                mom_tendency(i,j,k) = zero;
            }
        });
    }
}

}


void atmsim_slow_rhs_pre (int level, int finest_level,
                       int nrk,
                       double dt,
                       Vector<MultiFab>& S_rhs,
                       Vector<MultiFab>& S_old,
                       Vector<MultiFab>& S_data,
                       const MultiFab& primitive_state,
                       const MultiFab& qt,
                       MultiFab& mean_xmom,
                       MultiFab& mean_ymom,
                       MultiFab& mean_zmom,
                       const Array<const MultiFab*,AMREX_SPACEDIM>& upwind_dir_mfs,
                       MultiFab* exner_adv_rt,
                       const MultiFab& xvel,
                       const MultiFab& yvel,
                       const MultiFab& zvel,
                       std::unique_ptr<MultiFab>& terrain_vel_mf,
                       const MultiFab& center_source,
                       const MultiFab& xmom_forcing,
                       const MultiFab& ymom_forcing,
                       const MultiFab& zmom_forcing,
                       const MultiFab& buoy_force,
                       const MultiFab* zmom_crse_mf,
                       Vector<std::unique_ptr<MultiFab>>& Stress_lev,
                       Vector<std::unique_ptr<MultiFab>>& implicit_tau_corr_lev,
                       Vector<Vector<std::unique_ptr<MultiFab>>>& embedded_stress,
                       MultiFab* StrainRateSq,
                       MultiFab* turbDiffusivity,
                       MultiFab* HeatFluxX, MultiFab* HeatFluxY, MultiFab* HeatFluxZ,
                       MultiFab* sfs_vapor_xflux, MultiFab* sfs_vapor_yflux,
                       MultiFab* sfs_vapor_zflux, MultiFab* sfs_cloud_zflux,
                       MultiFab*  ,
                       MultiFab* mf_face_flux_out,
                       MultiFab* Heatflux3_EB,
                       const Geometry geom,
                       const SolverSettings& solveConfig,
                       const amrex::Vector<std::unique_ptr<SurfaceBoundary>>& FaceLayers,
                       const Gpu::DeviceVector<BCRec>& domain_bc_records_d,
                       const Vector<BCRec>& domain_bc_list_h,
                       const MultiFab& z_phys_nd,
                       const MultiFab& z_phys_center,
                       const MultiFab& ax, const MultiFab& ay, const MultiFab& az,
                       const MultiFab& detJ,
                       Gpu::DeviceVector<Real>& stretch_dz_dev,
                       Vector<MultiFab>& pressure_grad,
                       Vector<std::unique_ptr<MultiFab>>& mapfac,
                       const eb_& ebfact,
                       const Vector<iMultiFab>& phys_boundary_mask,
                       ClosureDriver* shoc_driver_lev,
                       YAFluxRegister* fr_as_crse,
                       YAFluxRegister* fr_as_fine,
                       const MultiFab* vessel_ref_state,
                       const atmsim_cloud_chamber::Config* chamber_setup,
                       ScalarBudgetLedger* stage_budget_tracker,
                       const MultiFab* immersed_wall_xzface,
                       const MultiFab* immersed_wall_yzface,
                       const MultiFab* immersed_wall_zface,
                       const MultiFab* immersed_wall_heat_flux,
                       const MultiFab* wall_dist_mf)
{
    BL_PROFILE_REGION("atmsim_slow_rhs_pre()");

    const BCRec* dev_bnd_ptr = domain_bc_records_d.data();
    const BCRec* bc_host_ptr = domain_bc_list_h.data();

    DiffusionSettings dc = solveConfig.diffusionSettings;
    TurbulenceConfig tc = solveConfig.turbSettings[level];

    const Box& domain = geom.Domain();
    const bool use_physical_vessel_wall_flux =
        chamber_setup != nullptr && vessel_ref_state != nullptr &&
        chamber_setup->phys_init_enabled;
    const atmsim_wall_thermodynamics::Boundary vessel_wall_boundary =
        use_physical_vessel_wall_flux ? chamber_setup->wall_boundary_set() :
                                         atmsim_wall_thermodynamics::Boundary{};
    const auto vessel_sidewall_views = use_physical_vessel_wall_flux ? chamber_setup->sidewall_band_views() :
                                        atmsim_wall_thermodynamics::SidewallSpanSet{};

    const AdvectionMethod l_horiz_scheme = solveConfig.advectionSettings.dynamics_horizontal_scheme;

    const bool wraps_z = solveConfig.dycore_z_periodic_at(geom.isPeriodic(2), level);
    const AdvectionMethod l_vert_scheme  = solveConfig.advectionSettings.dynamics_vertical_scheme;
    const Real    l_horiz_upwind_weight = solveConfig.advectionSettings.dynamics_horizontal_upwind_fraction;
    const Real    l_vert_upwind_weight  = solveConfig.advectionSettings.dynamics_vertical_upwind_fraction;
    const bool    l_use_stretched_grid             = (solveConfig.grid_kind == MeshType::GradedSpacing);
    const bool    uses_fitted_terrain    = (solveConfig.grid_kind == MeshType::VaryingSpacing);
    const bool    terrain_motion_on               = (solveConfig.terrain_mode == TerrainKind::DeformingMesh);
    if (terrain_motion_on) AMREX_ALWAYS_ASSERT (l_use_stretched_grid || uses_fitted_terrain);

    const bool l_diffusion_on       = ( (dc.transport_coeff_mode != TransportCoeffMode::None) ||
                                    (tc.large_eddy_model        !=       SubgridType::None) ||
                                    (tc.rans_model       !=      ClosureType::None) ||
                                    (tc.pbl_scheme        !=       LayerScheme::None) );
    const bool l_use_turbulence       = tc.use_eddy_diffusivity;

    const Real l_vert_implicit_weight = (solveConfig.run_implicit_thermal_mixing(level)) ?
                                     solveConfig.vert_implicit_factor[level][nrk] : zero;

    const bool l_vapor_active  = (solveConfig.moist_physics_kind != MoistureScheme::None);

    auto any_sfc_flux_model = [&SfcFluxModels_ = FaceLayers]() -> bool {
        for (auto it = SfcFluxModels_.begin(); it != SfcFluxModels_.end(); it++)
        {
            if (*it != nullptr) { return true; }
        }
        return false;
    };

    const bool l_use_monin_obukhov = any_sfc_flux_model();
    bool l_apply_sfc_fluxes_in_diffusion = l_use_monin_obukhov;
    const bool l_sfc_rotated        = (solveConfig.rotate_surface_flux);

    const bool l_reduced_compr = (solveConfig.compressibility_mode[level] != CompressionMode::DensityEvolving);
    const bool l_const_density = (solveConfig.density_pinned[level] == 1);

    const bool l_rk2_timestep = (solveConfig.stepping_scheme[level] == IntegratorKind::RK2);

    const bool l_flux_corr = IsFluxRegisterStage(nrk, level, finest_level, solveConfig);
    const Real l_flux_corr_dt = FluxRegisterStageWeight(nrk, level, finest_level, solveConfig) * static_cast<Real>(dt);

    const bool l_use_cutcell = (solveConfig.terrain_mode == TerrainKind::EB);

    const GpuArray<Real, AMREX_SPACEDIM> dxInv = geom.InvCellSizeArray();
    const Real* dx = geom.CellSize();

    if (l_use_cutcell) {
        S_data[InteriorVarIds::xmom].FillBoundary(geom.periodicity());
        S_data[InteriorVarIds::ymom].FillBoundary(geom.periodicity());
        S_data[InteriorVarIds::zmom].FillBoundary(geom.periodicity());
    }

    int nvars                     = S_data[InteriorVarIds::cons].nComp();
    const BoxArray& ba            = S_data[InteriorVarIds::cons].boxArray();
    const DistributionMapping& dm = S_data[InteriorVarIds::cons].DistributionMap();

    int nGhost = (l_use_cutcell) ? 2 : 1;
    MultiFab Omega(convert(ba,IntVect(0,0,1)), dm, 1, nGhost);

    std::unique_ptr<MultiFab> expr;
    std::unique_ptr<MultiFab> diff_mf_x;
    std::unique_ptr<MultiFab> diff_mf_y;
    std::unique_ptr<MultiFab> diff_mf_z;

    if (l_diffusion_on) {
        if (tc.uses_native_closure()) {
            AMREX_ALWAYS_ASSERT(shoc_driver_lev != nullptr);
            l_apply_sfc_fluxes_in_diffusion = false;
            shoc_driver_lev->compute_diffusivities();
        } else if (tc.pbl_handles_vertical_mix()) {
            l_apply_sfc_fluxes_in_diffusion = false;
        }

        atmsim_make_tau_terms(level,nrk,domain_bc_list_h,z_phys_nd,
                           S_data,xvel,yvel,zvel,
                           Stress_lev,implicit_tau_corr_lev,
                           StrainRateSq,turbDiffusivity,geom,solveConfig,FaceLayers,
                           stretch_dz_dev, detJ,mapfac, ax, ay, az, ebfact,
                           immersed_wall_xzface, immersed_wall_yzface, wall_dist_mf);

        IntVect ng(0,0,1);
        diff_mf_x = std::make_unique<MultiFab>(convert(ba,IntVect(1,0,0)), dm, nvars, ng);
        diff_mf_y = std::make_unique<MultiFab>(convert(ba,IntVect(0,1,0)), dm, nvars, ng);
        diff_mf_z = std::make_unique<MultiFab>(convert(ba,IntVect(0,0,1)), dm, nvars, 0);
        if (use_physical_vessel_wall_flux) {
            diff_mf_x->setVal(0.0);
            diff_mf_y->setVal(0.0);
            diff_mf_z->setVal(0.0);
        }

        bool sfc_flux_handled = false;
        if (tc.uses_native_closure()) {
            AMREX_ALWAYS_ASSERT(shoc_driver_lev != nullptr);
            sfc_flux_handled = true;
        } else if (tc.pbl_handles_vertical_mix()) {
            sfc_flux_handled = true;
        }
        if (!sfc_flux_handled && l_use_monin_obukhov) {
            Vector<const MultiFab*> mfs = {&S_data[InteriorVarIds::cons], &xvel, &yvel, &zvel};
            if (!l_use_cutcell) {
                for (OrientationIter oit; oit; ++oit) {
                    Orientation ori = oit();
                    if (FaceLayers[ori]) {
                        FaceLayers[ori]->impose_SurfaceBoundary_bcs(level, mfs, Stress_lev,
                                                                            HeatFluxX, HeatFluxY, HeatFluxZ,
                                                                            sfs_vapor_xflux, sfs_vapor_yflux, sfs_vapor_zflux,
                                                                            &z_phys_nd,
                                                                            mf_face_flux_out);
                    }
                }

            } else {
                FaceLayers[Orientation(Direction::z,Orientation::low)]->impose_SurfaceBoundary_bcs_EB(level, mfs, embedded_stress,
                                                                                                  HeatFluxX, HeatFluxY, Heatflux3_EB,
                                                                                                  sfs_vapor_xflux, sfs_vapor_yflux, sfs_vapor_zflux);
            }
        }
        if (tc.uses_native_closure() && shoc_driver_lev) {
            shoc_driver_lev->apply_diffusive_stresses();
        } else if (tc.pbl_handles_vertical_mix()) {
            for (MFIter mfi(S_data[InteriorVarIds::cons], false); mfi.isValid(); ++mfi) {
                const Box& cc_valid_box = mfi.validbox();
                const Box valid_box_xz = convert(cc_valid_box, IntVect(1,0,1));
                const Box valid_box_yz = convert(cc_valid_box, IntVect(0,1,1));
                const Array4<Real> hfx   = HeatFluxZ  ? HeatFluxZ->array(mfi)  : Array4<Real>{};
                const Array4<Real> qfx   = sfs_vapor_zflux ? sfs_vapor_zflux->array(mfi) : Array4<Real>{};
                const Array4<Real> stress13_mf = Stress_lev[StressIndex::stress13_mf]->array(mfi);
                const Array4<Real> stress23_mf = Stress_lev[StressIndex::stress23_mf]->array(mfi);
                ParallelFor(cc_valid_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    if (hfx) { hfx(i,j,k) = 0.0; }
                    if (qfx) { qfx(i,j,k) = 0.0; }
                });
                ParallelFor(valid_box_xz, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    stress13_mf(i,j,k) = 0.0;
                });
                ParallelFor(valid_box_yz, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    stress23_mf(i,j,k) = 0.0;
                });
            }
        }
    }

    S_rhs[InteriorVarIds::zmom].setVal(0);

    bool already_on_centroids = false;

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    {
    BL_PROFILE("slow_rhs_making_omega");
    for ( MFIter mfi(S_data[InteriorVarIds::cons],TileXYOnly()); mfi.isValid(); ++mfi)
    {
        IntVect nGrowVect = (l_use_cutcell)
                            ? IntVect(AMREX_D_DECL(2, 2, 2)) : IntVect(AMREX_D_DECL(1, 1, 1));

        Box node_centered_region = mfi.grownnodaltilebox(2,nGrowVect);

        const Array4<const Real>& x_momentum_arr = S_data[InteriorVarIds::xmom].array(mfi);
        const Array4<const Real>& y_momentum_arr = S_data[InteriorVarIds::ymom].array(mfi);
        const Array4<const Real>& rho_zface_store = S_data[InteriorVarIds::zmom].array(mfi);
        const Array4<      Real>& contra_w_arr = Omega.array(mfi);

        if (!uses_fitted_terrain) {
            ParallelFor(node_centered_region, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                contra_w_arr(i,j,k) = rho_zface_store(i,j,k);
            });

        } else {

            Box bottom_slab_box = node_centered_region; bottom_slab_box.setBig(2,domain.smallEnd(2));
            int z_face_lo = domain.smallEnd(2);
            if (bottom_slab_box.smallEnd(2) <= z_face_lo) {
                ParallelFor(bottom_slab_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    contra_w_arr(i,j,k) = zero;
                });
            }
            Box top_slab_box = node_centered_region; top_slab_box.setSmall(2,node_centered_region.bigEnd(2));
            int z_face_hi = domain.bigEnd(2)+1;
                if (top_slab_box.bigEnd(2) >= z_face_hi) {
                ParallelFor(top_slab_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    contra_w_arr(i,j,k) = rho_zface_store(i,j,k);
                });
            }

            const Array4<const Real>& z_node_heights = z_phys_nd.const_array(mfi);
            const Array4<const Real>& mapfac_ux     = mapfac[MapFactorField::u_x]->const_array(mfi);
            const Array4<const Real>& mapfac_vy     = mapfac[MapFactorField::v_y]->const_array(mfi);

            if (terrain_vel_mf) {
                Box mid_slab_box = node_centered_region;
                if (mid_slab_box.smallEnd(2) <= domain.smallEnd(2)) { mid_slab_box.setSmall(2,1); }
                if (mid_slab_box.bigEnd(2)   >= domain.bigEnd(2)+1) { mid_slab_box.setBig(2,node_centered_region.bigEnd(2)-1); }
                      Array4<const Real> z_t        = terrain_vel_mf->array(mfi);
                const Array4<const Real>& cell_values = S_data[InteriorVarIds::cons].array(mfi);
                ParallelFor(mid_slab_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    Real rho_face_avg = half_value * (cell_values(i,j,k,ConsDensity_comp) + cell_values(i,j,k-1,ConsDensity_comp));
                    contra_w_arr(i,j,k) = ContravariantVelFromW(i,j,k,rho_zface_store(i,j,k),
                                                  x_momentum_arr,y_momentum_arr,mapfac_ux,mapfac_vy,z_node_heights,dxInv) -
                        rho_face_avg * z_t(i,j,k);
                });
            } else {
                Box mid_slab_box = node_centered_region;
                if (mid_slab_box.smallEnd(2) <= domain.smallEnd(2)) {
                    mid_slab_box.setSmall(2,1);
                }
                if (mid_slab_box.bigEnd(2) >= domain.bigEnd(2)+1) {
                    mid_slab_box.setBig(2,node_centered_region.bigEnd(2)-1);
                }
                ParallelFor(mid_slab_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    contra_w_arr(i,j,k) = ContravariantVelFromW(i,j,k,rho_zface_store(i,j,k),
                                                  x_momentum_arr,y_momentum_arr,mapfac_ux,mapfac_vy,z_node_heights,dxInv);
                });
            }
        }
    }
    }

    Omega.FillBoundary(geom.periodicity());

    if (l_reduced_compr) {
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for ( MFIter mfi(S_data[InteriorVarIds::cons],TileXYOnly()); mfi.isValid(); ++mfi)
        {
            mean_xmom[mfi].template setVal<RunOn::Device>(0,mfi.nodaltilebox(0));
            mean_ymom[mfi].template setVal<RunOn::Device>(0,mfi.nodaltilebox(1));
            Box accum_zmom_box = wraps_z ? mfi.nodaltilebox(2)
                                             : ShrinkZMomentumRegionAtDomainEnds(mfi.nodaltilebox(2), domain);
            mean_zmom[mfi].template setVal<RunOn::Device>(0,accum_zmom_box);
        }
    }

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    {
    for ( MFIter mfi(S_data[InteriorVarIds::cons],TileXYOnly()); mfi.isValid(); ++mfi)
    {
        Box bx  = mfi.tilebox();
        Box tbx = mfi.nodaltilebox(0);
        Box tby = mfi.nodaltilebox(1);
        Box tbz = mfi.nodaltilebox(2);

        Vector<Box> x_nodal_tile_grown(AMREX_SPACEDIM);
        Vector<Box> y_nodal_tile_grown(AMREX_SPACEDIM);
        Vector<Box> z_nodal_tile_grown(AMREX_SPACEDIM);
        if (l_use_cutcell) {
            for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
                x_nodal_tile_grown[dir] = tbx;
                y_nodal_tile_grown[dir] = tby;
                z_nodal_tile_grown[dir] = tbz;
                IntVect iv(1, 1, 1);
                iv[dir] = 0;
                x_nodal_tile_grown[dir] = (x_nodal_tile_grown[dir].growHi(dir,1)).grow(iv);
                y_nodal_tile_grown[dir] = (y_nodal_tile_grown[dir].growHi(dir,1)).grow(iv);
                z_nodal_tile_grown[dir] = (z_nodal_tile_grown[dir].growHi(dir,1)).grow(iv);
            }
        }

        if (!wraps_z) {
            tbz = ShrinkZMomentumRegionAtDomainEnds(tbz, domain);
        }

        const Array4<const Real> & cell_values  = S_data[InteriorVarIds::cons].array(mfi);
        const Array4<const Real> & cell_primitives  = primitive_state.array(mfi);
        const Array4<Real>       & cell_tendency   = S_rhs[InteriorVarIds::cons].array(mfi);

        const Array4<const Real> & cell_state_old   = S_old[InteriorVarIds::cons].array(mfi);

        const Array4<Real const>& xmom_forcing_arr   = xmom_forcing.const_array(mfi);
        const Array4<Real const>& ymom_forcing_arr   = ymom_forcing.const_array(mfi);
        const Array4<Real const>& zmom_forcing_arr   = zmom_forcing.const_array(mfi);
        const Array4<Real const>& buoyant_force_arr   = buoy_force.const_array(mfi);

        const Array4<Real const>& pressure_grad_x_arr   = pressure_grad[PressureGradIds::gpx].const_array(mfi);
        const Array4<Real const>& pressure_grad_y_arr   = pressure_grad[PressureGradIds::gpy].const_array(mfi);
        const Array4<Real const>& press_grad_z_arr   = pressure_grad[PressureGradIds::gpz].const_array(mfi);

        const Array4<Real const>&  total_water_arr   = qt.const_array(mfi);

        const Array4<Real>& start_xmom_arr = S_old[InteriorVarIds::xmom].array(mfi);
        const Array4<Real>& start_ymom_arr = S_old[InteriorVarIds::ymom].array(mfi);
        const Array4<Real>& rho_w_before = S_old[InteriorVarIds::zmom].array(mfi);

        Array4<Real> accum_xmom_arr = mean_xmom.array(mfi);
        Array4<Real> accum_ymom_arr = mean_ymom.array(mfi);
        Array4<Real> accum_zmom_arr = mean_zmom.array(mfi);
        const Array4<const Real> upwind_x_arr = upwind_dir_mfs[0] ? upwind_dir_mfs[0]->const_array(mfi) : mean_xmom.const_array(mfi);
        const Array4<const Real> upwind_y_arr = upwind_dir_mfs[1] ? upwind_dir_mfs[1]->const_array(mfi) : mean_ymom.const_array(mfi);
        const Array4<const Real> upwind_z_arr = upwind_dir_mfs[2] ? upwind_dir_mfs[2]->const_array(mfi) : mean_zmom.const_array(mfi);

        const Array4<const Real> & u = xvel.array(mfi);
        const Array4<const Real> & v = yvel.array(mfi);
        const Array4<const Real> & w = zvel.array(mfi);

        const Array4<const Real>& x_momentum_arr = S_data[InteriorVarIds::xmom].array(mfi);
        const Array4<const Real>& y_momentum_arr = S_data[InteriorVarIds::ymom].array(mfi);
        const Array4<const Real>& rho_zface_store = S_data[InteriorVarIds::zmom].array(mfi);

        const Array4<const Real>& mf_scale_x  = mapfac[MapFactorField::m_x]->const_array(mfi);
        const Array4<const Real>& mapfac_ux  = mapfac[MapFactorField::u_x]->const_array(mfi);
        const Array4<const Real>& mf_v_xface  = mapfac[MapFactorField::v_x]->const_array(mfi);
        const Array4<const Real>& mf_scale_y  = mapfac[MapFactorField::m_y]->const_array(mfi);
        const Array4<const Real>& mf_u_yface  = mapfac[MapFactorField::u_y]->const_array(mfi);
        const Array4<const Real>& mapfac_vy  = mapfac[MapFactorField::v_y]->const_array(mfi);

        const Array4<      Real>& contra_w_arr = Omega.array(mfi);

        const Array4<Real>& x_momentum_tendency = S_rhs[InteriorVarIds::xmom].array(mfi);
        const Array4<Real>& y_momentum_tendency = S_rhs[InteriorVarIds::ymom].array(mfi);
        const Array4<Real>& z_momentum_tendency = S_rhs[InteriorVarIds::zmom].array(mfi);

        const Array4<Real const>& visc_turb = l_use_turbulence ? turbDiffusivity->const_array(mfi) : Array4<const Real>{};

        const Array4<const Real>& z_node_heights = z_phys_nd.const_array(mfi);
        const Array4<const Real>& z_cc_field = z_phys_center.const_array(mfi);

        std::array<FArrayBox,AMREX_SPACEDIM> flux;
        std::array<FArrayBox,AMREX_SPACEDIM> u_face_fabs;
        std::array<FArrayBox,AMREX_SPACEDIM> v_face_fabs;
        std::array<FArrayBox,AMREX_SPACEDIM> w_face_fabs;

        for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
            if (!l_use_cutcell) {
                flux[dir].resize(surroundingNodes(bx,dir),2,The_Async_Arena());
            } else {
                flux[dir].resize(surroundingNodes(bx,dir).grow(1),2,The_Async_Arena());
            }
            flux[dir].setVal<RunOn::Device>(0);
        }
        const GpuArray<const Array4<Real>, AMREX_SPACEDIM>
            face_flux_arr{{AMREX_D_DECL(flux[0].array(), flux[1].array(), flux[2].array())}};

        const ScalarDiffusionRefluxArrays* l_flux_correction_diff =
            (l_flux_corr && !l_use_cutcell) ? &face_flux_arr : nullptr;

        GpuArray<Array4<Real>, AMREX_SPACEDIM> u_face_flux_arr{};
        GpuArray<Array4<Real>, AMREX_SPACEDIM> v_face_flux_arr{};
        GpuArray<Array4<Real>, AMREX_SPACEDIM> w_face_flux_arr{};

        if (l_use_cutcell) {
            for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
                u_face_fabs[dir].resize(x_nodal_tile_grown[dir],1,The_Async_Arena());
                v_face_fabs[dir].resize(y_nodal_tile_grown[dir],1,The_Async_Arena());
                w_face_fabs[dir].resize(z_nodal_tile_grown[dir],1,The_Async_Arena());
                u_face_fabs[dir].setVal<RunOn::Device>(0);
                v_face_fabs[dir].setVal<RunOn::Device>(0);
                w_face_fabs[dir].setVal<RunOn::Device>(0);
                u_face_flux_arr[dir] = u_face_fabs[dir].array();
                v_face_flux_arr[dir] = v_face_fabs[dir].array();
                w_face_flux_arr[dir] = w_face_fabs[dir].array();
            }
        }

        Array4<Real> stress_xx,stress_yy,stress_zz;
        Array4<Real> shear_stress_12,stress13_mf,stress23_mf;
        if (Stress_lev[StressIndex::stress_xx]) {
            stress_xx = Stress_lev[StressIndex::stress_xx]->array(mfi); stress_yy = Stress_lev[StressIndex::stress_yy]->array(mfi);
            stress_zz = Stress_lev[StressIndex::stress_zz]->array(mfi); shear_stress_12 = Stress_lev[StressIndex::shear_stress_12]->array(mfi);
            stress13_mf = Stress_lev[StressIndex::stress13_mf]->array(mfi); stress23_mf = Stress_lev[StressIndex::stress23_mf]->array(mfi);
        } else {
            stress_xx = Array4<Real>{}; stress_yy = Array4<Real>{}; stress_zz = Array4<Real>{};
            shear_stress_12 = Array4<Real>{}; stress13_mf = Array4<Real>{}; stress23_mf = Array4<Real>{};
        }
        Array4<Real> stress_yx,stress_zx,stress_zy;
       stress_yx = (Stress_lev[StressIndex::stress_yx]) ? Stress_lev[StressIndex::stress_yx]->array(mfi) : Array4<Real>{};
       stress_zx = (Stress_lev[StressIndex::stress_zx]) ? Stress_lev[StressIndex::stress_zx]->array(mfi) : Array4<Real>{};
       stress_zy = (Stress_lev[StressIndex::stress_zy]) ? Stress_lev[StressIndex::stress_zy]->array(mfi) : Array4<Real>{};

        Array4<Real> eb_u_stress_xz, eb_u_stress_yz;
        Array4<Real> eb_v_stress_xz, eb_v_stress_yz;
        Array4<Real> eb_w_stress_xz, eb_w_stress_yz;
        if (l_use_cutcell) {
            EBSettings ebSettings = solveConfig.ebSettings;
            if (ebSettings.eb_wall_condition == EBWallCondition::SurfaceBoundary) {
                eb_u_stress_xz = embedded_stress[EBStressComponent::tau_cutcell13][EBFaceDirection::xface]->array(mfi);
                eb_u_stress_yz = embedded_stress[EBStressComponent::tau_cutcell23][EBFaceDirection::xface]->array(mfi);
                eb_v_stress_xz = embedded_stress[EBStressComponent::tau_cutcell13][EBFaceDirection::yface]->array(mfi);
                eb_v_stress_yz = embedded_stress[EBStressComponent::tau_cutcell23][EBFaceDirection::yface]->array(mfi);
                eb_w_stress_xz = embedded_stress[EBStressComponent::tau_cutcell13][EBFaceDirection::z_face_mf]->array(mfi);
                eb_w_stress_yz = embedded_stress[EBStressComponent::tau_cutcell23][EBFaceDirection::z_face_mf]->array(mfi);
            }
        }

        bool l_embedded_terrain_cc = false;
        Array4<const int> mask_arr{};
        Array4<const EBCellFlag> cell_flags_arr{};
        Array4<const Real> x_metric_arr{};
        Array4<const Real> y_metric_arr{};
        Array4<const Real> z_metric_arr{};
        Array4<const Real> face_cent_x_arr{};
        Array4<const Real> face_cent_y_arr{};
        Array4<const Real> face_cent_z_arr{};
        Array4<const Real> jac_arr{};
        Array4<const Real> eb_boundary_area_arr{};
        Array4<const Real> bcent_arr{};

        if (l_use_cutcell) {
            const auto& cc_embed_factory_ref = ebfact.get_readonly_eb_factory();

            EBCellFlagFab const& cfg = cc_embed_factory_ref->getMultiEBCellFlagFab()[mfi];
            cell_flags_arr  = cfg.const_array();
            if (cfg.getType(bx) == FabType::singlevalued) {
                l_embedded_terrain_cc = true;
                x_metric_arr   = cc_embed_factory_ref->getAreaFrac()[0]->const_array(mfi);
                y_metric_arr   = cc_embed_factory_ref->getAreaFrac()[1]->const_array(mfi);
                z_metric_arr   = cc_embed_factory_ref->getAreaFrac()[2]->const_array(mfi);
                face_cent_x_arr  = cc_embed_factory_ref->getFaceCent()[0]->const_array(mfi);
                face_cent_y_arr  = cc_embed_factory_ref->getFaceCent()[1]->const_array(mfi);
                face_cent_z_arr  = cc_embed_factory_ref->getFaceCent()[2]->const_array(mfi);
                jac_arr = cc_embed_factory_ref->getVolFrac().const_array(mfi);
                mask_arr = phys_boundary_mask[InteriorVarIds::cons].const_array(mfi);
                eb_boundary_area_arr = cc_embed_factory_ref->getBndryArea().const_array(mfi);
                bcent_arr = cc_embed_factory_ref->getBndryCent().const_array(mfi);
            } else {
                x_metric_arr   = ax.const_array(mfi);
                y_metric_arr   = ay.const_array(mfi);
                z_metric_arr   = az.const_array(mfi);
                jac_arr = detJ.const_array(mfi);
            }
        } else {
            x_metric_arr   = ax.const_array(mfi);
            y_metric_arr   = ay.const_array(mfi);
            z_metric_arr   = az.const_array(mfi);
            jac_arr = detJ.const_array(mfi);
        }

        int icomp = RhoPotTemp_comp; int ncomp = 1;
        if (!l_embedded_terrain_cc){
            TransportTendencyForRho( bx, cell_tendency,
                                x_momentum_arr, y_momentum_arr, contra_w_arr,
                                accum_xmom_arr, accum_ymom_arr, accum_zmom_arr,
                                x_metric_arr, y_metric_arr, z_metric_arr, jac_arr,
                                dxInv, mf_scale_x, mf_scale_y, mf_u_yface, mf_v_xface,
                                face_flux_arr,
                                l_const_density ? DensityTransport::Held : DensityTransport::Advected);
            TransportTendencyForScalars(bx, icomp, ncomp,
                                accum_xmom_arr, accum_ymom_arr, accum_zmom_arr,
                                upwind_x_arr, upwind_y_arr, upwind_z_arr,
                                cell_primitives, cell_tendency,
                                jac_arr, dxInv, mf_scale_x, mf_scale_y,
                                l_horiz_scheme, l_vert_scheme,
                                l_horiz_upwind_weight, l_vert_upwind_weight,
                                face_flux_arr, domain, bc_host_ptr);
            if (exner_adv_rt) {
                const Array4<Real> exner_advect_arr = exner_adv_rt->array(mfi);
                const bool l_half_blend = l_reduced_compr && l_rk2_timestep && (nrk == 1);
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    exner_advect_arr(i,j,k) = l_half_blend ? half_value * (exner_advect_arr(i,j,k) + cell_tendency(i,j,k,RhoPotTemp_comp))
                                           : cell_tendency(i,j,k,RhoPotTemp_comp);
                });
            }
        } else {
            BoundaryAdvectionSrcForRho(bx, cell_tendency,
                                x_momentum_arr, y_momentum_arr, contra_w_arr,
                                accum_xmom_arr, accum_ymom_arr, accum_zmom_arr,
                                mask_arr, cell_flags_arr,
                                x_metric_arr, y_metric_arr, z_metric_arr,
                                face_cent_x_arr, face_cent_y_arr, face_cent_z_arr, jac_arr,
                                dxInv, mf_scale_x, mf_scale_y, mf_u_yface, mf_v_xface,
                                face_flux_arr, l_const_density,
                                already_on_centroids);
            BoundaryAdvectionSrcForScalars(bx, icomp, ncomp,
                                accum_xmom_arr, accum_ymom_arr, accum_zmom_arr,
                                cell_primitives, cell_tendency,
                                mask_arr, cell_flags_arr, x_metric_arr, y_metric_arr, z_metric_arr,
                                face_cent_x_arr, face_cent_y_arr, face_cent_z_arr,
                                jac_arr, dxInv, mf_scale_x, mf_scale_y,
                                l_horiz_scheme, l_vert_scheme,
                                l_horiz_upwind_weight, l_vert_upwind_weight,
                                face_flux_arr, domain, bc_host_ptr,
                                already_on_centroids);
        }

        if (l_diffusion_on) {
            Array4<Real> diff_view_x = diff_mf_x->array(mfi);
            Array4<Real> diff_view_y = diff_mf_y->array(mfi);
            Array4<Real> diff_view_z = diff_mf_z->array(mfi);

            Array4<Real> heat_flux_x_arr = HeatFluxX->array(mfi);
            Array4<Real> heat_flux_y_arr = HeatFluxY->array(mfi);
            Array4<Real> heat_flux_z_arr = HeatFluxZ->array(mfi);
            Array4<Real> eb_heat_flux{};
            if (l_use_cutcell) {
                eb_heat_flux = Heatflux3_EB->array(mfi);
            }

            Array4<Real> tracer1_flux_x = (sfs_vapor_xflux) ? sfs_vapor_xflux->array(mfi) : Array4<Real>{};
            Array4<Real> tracer1_flux_y = (sfs_vapor_yflux) ? sfs_vapor_yflux->array(mfi) : Array4<Real>{};
            Array4<Real> tracer1_flux_z = (sfs_vapor_zflux) ? sfs_vapor_zflux->array(mfi) : Array4<Real>{};

            Array4<Real> tracer2_flux_z = (sfs_cloud_zflux) ? sfs_cloud_zflux->array(mfi) : Array4<Real>{};

            int n_start = RhoPotTemp_comp;
            int n_comp  = 1;

            if (l_use_stretched_grid) {
                ApplyScalarDiffusion_S(bx, domain, n_start, n_comp, u, v,
                                       cell_values, cell_primitives, cell_tendency,
                                       diff_view_x, diff_view_y, diff_view_z,
                                       stretch_dz_dev, dxInv,
                                       mf_scale_x, mapfac_ux, mf_v_xface,
                                       mf_scale_y, mf_u_yface, mapfac_vy,
                                       heat_flux_x_arr, heat_flux_y_arr, heat_flux_z_arr, tracer1_flux_x, tracer1_flux_y, tracer1_flux_z, tracer2_flux_z,
                                       visc_turb, solveConfig, level,
                                       dev_bnd_ptr, l_apply_sfc_fluxes_in_diffusion, FaceLayers, l_vert_implicit_weight,
                                       l_flux_correction_diff);
            } else if (uses_fitted_terrain) {
                ApplyScalarDiffusion_T(bx, domain, n_start, n_comp, l_sfc_rotated, u, v,
                                       cell_values, cell_primitives, cell_tendency,
                                       diff_view_x, diff_view_y, diff_view_z,
                                       z_node_heights, z_cc_field, x_metric_arr, y_metric_arr, z_metric_arr, jac_arr,
                                       dxInv,
                                       mf_scale_x, mapfac_ux, mf_v_xface,
                                       mf_scale_y, mf_u_yface, mapfac_vy,
                                       heat_flux_x_arr, heat_flux_y_arr, heat_flux_z_arr, tracer1_flux_x, tracer1_flux_y, tracer1_flux_z, tracer2_flux_z,
                                       visc_turb, solveConfig, level,
                                       dev_bnd_ptr, bc_host_ptr, l_apply_sfc_fluxes_in_diffusion, FaceLayers, l_vert_implicit_weight,
                                       l_flux_correction_diff);
            } else if (l_use_cutcell) {
                ApplyScalarDiffusion_EB(bx, domain, n_start, n_comp, u, v,
                                       cell_values, cell_primitives, cell_tendency,
                                       diff_view_x, diff_view_y, diff_view_z,
                                       cell_flags_arr, x_metric_arr, y_metric_arr, z_metric_arr, jac_arr,
                                       eb_boundary_area_arr, bcent_arr,
                                       dx, dxInv,
                                       heat_flux_z_arr, tracer1_flux_z, tracer2_flux_z, eb_heat_flux,
                                       visc_turb, solveConfig, level,
                                       dev_bnd_ptr, l_apply_sfc_fluxes_in_diffusion, FaceLayers);
            } else {
                ApplyScalarDiffusion_N(bx, domain, n_start, n_comp, u, v,
                                       cell_values, cell_primitives, cell_tendency,
                                       diff_view_x, diff_view_y, diff_view_z,
                                       dxInv,
                                       mf_scale_x, mapfac_ux, mf_v_xface,
                                       mf_scale_y, mf_u_yface, mapfac_vy,
                                       heat_flux_x_arr, heat_flux_y_arr, heat_flux_z_arr, tracer1_flux_x, tracer1_flux_y, tracer1_flux_z, tracer2_flux_z,
                                       visc_turb, solveConfig, level,
                                       dev_bnd_ptr, l_apply_sfc_fluxes_in_diffusion, FaceLayers, l_vert_implicit_weight,
                                       l_flux_correction_diff,
                                       (immersed_wall_zface) ? immersed_wall_zface->const_array(mfi) : Array4<const Real>{},
                                       (immersed_wall_heat_flux)    ? immersed_wall_heat_flux->const_array(mfi)    : Array4<const Real>{});
            }
            if (use_physical_vessel_wall_flux) {
                atmsim_enclosure_wall_flux::apply(
                    bx, domain, RhoPotTemp_comp, 0, cell_values, cell_primitives,
                    vessel_ref_state->const_array(mfi), u, v, w, cell_tendency,
                    diff_view_x, diff_view_y, diff_view_z, dxInv,
                    vessel_wall_boundary, dc.thermal_diffusivity, dc.scalar_diffusivity,
                    solveConfig.rdOverCp, chamber_setup->vapor_on, vessel_sidewall_views);
            }
        }

        const Array4<Real const>& surface_src_view   = center_source.const_array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            cell_tendency(i,j,k,ConsDensity_comp)      += surface_src_view(i,j,k,ConsDensity_comp);
            cell_tendency(i,j,k,RhoPotTemp_comp) += surface_src_view(i,j,k,RhoPotTemp_comp);
        });

        Real half_step = static_cast<Real>(half_value/dt);

        if ( l_reduced_compr && l_rk2_timestep && (nrk == 1) )
        {
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                cell_tendency(i,j,k,     ConsDensity_comp) *= half_value;
                cell_tendency(i,j,k,RhoPotTemp_comp) *= half_value;

                cell_tendency(i,j,k,     ConsDensity_comp) += half_step * (cell_values(i,j,k,     ConsDensity_comp) - cell_state_old(i,j,k,     ConsDensity_comp));
                cell_tendency(i,j,k,RhoPotTemp_comp) += half_step * (cell_values(i,j,k,RhoPotTemp_comp) - cell_state_old(i,j,k,RhoPotTemp_comp));
            });
        }

        int z_face_lo = wraps_z ? (std::numeric_limits<int>::lowest() / 2) : domain.smallEnd(2);
        int z_face_hi = wraps_z ? (std::numeric_limits<int>::max() / 2)    : (domain.bigEnd(2) + 1);

        TransportTendencyForMom(mfi, tbx, tby, tbz, x_nodal_tile_grown, y_nodal_tile_grown, z_nodal_tile_grown,
                           x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                           cell_values, u, v, w,
                           x_momentum_arr, y_momentum_arr, contra_w_arr,
                           z_node_heights, x_metric_arr, y_metric_arr, z_metric_arr,
                           jac_arr, stretch_dz_dev,
                           dxInv, mf_scale_x, mapfac_ux, mf_v_xface, mf_scale_y, mf_u_yface, mapfac_vy,
                           l_horiz_scheme, l_vert_scheme,
                           l_horiz_upwind_weight, l_vert_upwind_weight,
                           solveConfig.grid_kind, solveConfig.terrain_mode,
                           ebfact, u_face_flux_arr, v_face_flux_arr, w_face_flux_arr,
                           phys_boundary_mask, already_on_centroids,
                           z_face_lo, z_face_hi, domain, bc_host_ptr);

        if (l_diffusion_on) {
            if (!l_use_cutcell && use_physical_vessel_wall_flux &&
                atmsim_enclosure_wall_stress::has_momentum_face(vessel_wall_boundary)) {
                atmsim_enclosure_wall_stress::apply(
                    bx, domain, cell_values,
                    vessel_ref_state->const_array(mfi), u, v, w,
                    shear_stress_12, stress13_mf, stress23_mf, dxInv, vessel_wall_boundary,
                    solveConfig.rdOverCp, chamber_setup->vapor_on);
            }

            if (!l_use_cutcell) {
                ApplyMomentumDiffusion(tbx, tby, tbz,
                    x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                    stress_xx, stress_yy, stress_zz,
                    shear_stress_12, stress_yx, stress13_mf, stress_zx, stress23_mf, stress_zy,
                    jac_arr, stretch_dz_dev, dxInv,
                    mf_scale_x, mapfac_ux, mf_v_xface,
                    mf_scale_y, mf_u_yface, mapfac_vy,
                    l_use_stretched_grid,
                    uses_fitted_terrain);
                if (tc.uses_momentum_nonlocal_flux()) {
                    const Array4<const Real> wall_stress13 = (immersed_wall_xzface)
                        ? immersed_wall_xzface->const_array(mfi) : Array4<const Real>{};
                    const Array4<const Real> wall_stress23 = (immersed_wall_yzface)
                        ? immersed_wall_yzface->const_array(mfi) : Array4<const Real>{};
                    AddMomentumCountergradientTerm(tbx, tby, domain, level,
                        x_momentum_tendency, y_momentum_tendency, cell_values, visc_turb,
                        jac_arr, stretch_dz_dev, dxInv,
                        solveConfig, l_use_stretched_grid, uses_fitted_terrain,
                        wall_stress13, wall_stress23);
                }
            } else {
                ApplyMomentumDiffusion_EB(mfi, domain, tbx, tby, tbz,
                    x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                    u, v, w,
                    stress_xx, stress_yy, stress_zz,
                    shear_stress_12, stress13_mf, stress23_mf,
                    eb_u_stress_xz, eb_u_stress_yz, eb_v_stress_xz, eb_v_stress_yz, eb_w_stress_xz, eb_w_stress_yz,
                    dx, dxInv,
                    mf_scale_x, mapfac_ux, mf_v_xface,
                    mf_scale_y, mf_u_yface, mapfac_vy,
                    solveConfig, ebfact, dev_bnd_ptr);
            }
        }

        auto boundary_layer_pressure_grad    = solveConfig.boundary_layer_pressure_grad;

        ParallelFor(tbx, tby,
        [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {


            Real q = (l_vapor_active) ? half_value * (total_water_arr(i,j,k) + total_water_arr(i-1,j,k)) : zero;

            x_momentum_tendency(i, j, k) += (-pressure_grad_x_arr(i,j,k) - boundary_layer_pressure_grad[0]) / (one + q) + xmom_forcing_arr(i,j,k);

            if (terrain_motion_on) {
                Real h_zeta = Evaluate_Metric_zeta_AtIface(i, j, k, dxInv, z_node_heights);
                x_momentum_tendency(i, j, k) *= h_zeta;
            }

            if ( l_reduced_compr && l_rk2_timestep && (nrk == 1) ) {
                x_momentum_tendency(i,j,k) *= half_value;
                x_momentum_tendency(i,j,k) += half_step * (x_momentum_arr(i,j,k) - start_xmom_arr(i,j,k));
            }
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {


            Real q = (l_vapor_active) ? half_value * (total_water_arr(i,j,k) + total_water_arr(i,j-1,k)) : zero;

            y_momentum_tendency(i, j, k) += (-pressure_grad_y_arr(i,j,k) - boundary_layer_pressure_grad[1]) / (one + q) + ymom_forcing_arr(i,j,k);

            if (terrain_motion_on) {
                Real h_zeta = Evaluate_Metric_zeta_AtJface(i, j, k, dxInv, z_node_heights);
                y_momentum_tendency(i, j, k) *= h_zeta;
            }

            if ( l_reduced_compr && l_rk2_timestep && (nrk == 1) ) {
                y_momentum_tendency(i,j,k) *= half_value;
                y_momentum_tendency(i,j,k) += half_step * (y_momentum_arr(i,j,k) - start_ymom_arr(i,j,k));
            }
        });

        if (bx.smallEnd(0) == domain.smallEnd(0)) {
            Box x_lower_boundary_box(bx); x_lower_boundary_box.setBig(0,bx.smallEnd(0));
            zero_boundary_face_tendency(x_lower_boundary_box, bc_host_ptr[BoundaryFieldIds::x_vel_bc].lo(0),
                                        true, x_momentum_tendency, u);
        }
        if (bx.bigEnd(0) == domain.bigEnd(0)) {
            Box x_upper_boundary_box(bx); x_upper_boundary_box.setSmall(0,bx.bigEnd(0)+1); x_upper_boundary_box.setBig(0,bx.bigEnd(0)+1);
            zero_boundary_face_tendency(x_upper_boundary_box, bc_host_ptr[BoundaryFieldIds::x_vel_bc].hi(0),
                                        false, x_momentum_tendency, u);
        }
        if (bx.smallEnd(1) == domain.smallEnd(1)) {
            Box y_lower_boundary_box(bx); y_lower_boundary_box.setBig(1,bx.smallEnd(1));
            zero_boundary_face_tendency(y_lower_boundary_box, bc_host_ptr[BoundaryFieldIds::y_vel_bc].lo(1),
                                        true, y_momentum_tendency, v);
        }
        if (bx.bigEnd(1) == domain.bigEnd(1)) {
            Box y_upper_boundary_box(bx); y_upper_boundary_box.setSmall(1,bx.bigEnd(1)+1); y_upper_boundary_box.setBig(1,bx.bigEnd(1)+1);
            zero_boundary_face_tendency(y_upper_boundary_box, bc_host_ptr[BoundaryFieldIds::y_vel_bc].hi(1),
                                        false, y_momentum_tendency, v);
        }

        ParallelFor(tbz, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {

            Real gpz = press_grad_z_arr(i,j,k);

            z_momentum_tendency(i, j, k) += zmom_pressure_buoyancy_term(
                total_water_arr, i, j, k, l_vapor_active, gpz, boundary_layer_pressure_grad[2],
                buoyant_force_arr(i,j,k)) + zmom_forcing_arr(i,j,k);

            if (terrain_motion_on) {
                 z_momentum_tendency(i, j, k) *= half_value * (jac_arr(i,j,k) + jac_arr(i,j,k-1));
            }

            if ( l_reduced_compr && l_rk2_timestep && (nrk == 1) ) {
                z_momentum_tendency(i,j,k) *= half_value;
                z_momentum_tendency(i,j,k) += half_step * (rho_zface_store(i,j,k) - rho_w_before(i,j,k));
            }
        });

        if (level > 0) {
            const Array4<const Real>& coarse_zmom_rhs_arr = zmom_crse_mf->const_array(mfi);
            for (const Box& f : CoarseFineZInterfaceBoxes(S_data[InteriorVarIds::cons].boxArray(), bx, domain)) {
                ParallelFor(f, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    z_momentum_tendency(i,j,k) = coarse_zmom_rhs_arr(i,j,k);
                });
            }
        }

        {
        BL_PROFILE("slow_rhs_pre_fluxreg");
        if (l_flux_corr) {
            auto reflux_lo_comp = [&] (int fine_lev) {
                return (l_const_density || (!l_reduced_compr && !solveConfig.fine_momentum_coupled(fine_lev)))
                       ? RhoPotTemp_comp : ConsDensity_comp;
            };
            if (level < finest_level) {
                const int strt = reflux_lo_comp(level+1);
                fr_as_crse->CrseAdd(mfi, {{AMREX_D_DECL(&(flux[0]), &(flux[1]), &(flux[2]))}},
                                    dx, l_flux_corr_dt, strt, strt, RhoPotTemp_comp + 1 - strt, RunOn::Device);
            }
            if (level > 0) {
                const int strt = reflux_lo_comp(level);
                fr_as_fine->FineAdd(mfi, {{AMREX_D_DECL(&(flux[0]), &(flux[1]), &(flux[2]))}},
                                    dx, l_flux_corr_dt, strt, strt, RhoPotTemp_comp + 1 - strt, RunOn::Device);
            }

        }
        }
    }
    }
    if (stage_budget_tracker && l_diffusion_on) {
        bool use_trap_rule = (!l_reduced_compr || l_rk2_timestep);
        stage_budget_tracker->record_stage_flux(ScalarBudgetLedger::MassTheta, nrk,
                                    static_cast<Real>(dt), *diff_mf_x, *diff_mf_y,
                                    *diff_mf_z, geom, 0, use_trap_rule);
    }
}
