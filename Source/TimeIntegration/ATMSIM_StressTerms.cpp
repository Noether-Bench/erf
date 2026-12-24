
#include "AMReX_ArrayLim.H"
#include "AMReX_BCRec.H"
#include "AMReX_GpuContainers.H"

#include "ATMSIM_Integrator_slow_headers.H"
#include "ATMSIM_STATE_LAW.H"
#include "ATMSIM_Utils.H"
#include "ATMSIM_LogShear.H"

using namespace amrex;

void atmsim_make_tau_terms (int level, int nrk,
                         const Vector<BCRec>& domain_bc_list_h,
                         const MultiFab& z_phys_nd,
                         Vector<MultiFab>& S_data,
                         const MultiFab& xvel,
                         const MultiFab& yvel,
                         const MultiFab& zvel,
                         Vector<std::unique_ptr<MultiFab>>& Stress_lev,
                         Vector<std::unique_ptr<MultiFab>>& implicit_tau_corr_lev,
                         MultiFab* StrainRateSq,
                         MultiFab* turbDiffusivity,
                         const Geometry geom,
                         const SolverSettings& solveConfig,
                         const amrex::Vector<std::unique_ptr<SurfaceBoundary>>& FaceLayers,
                         Gpu::DeviceVector<Real>& stretch_dz_dev,
                         const MultiFab& detJ,
                         Vector<std::unique_ptr<MultiFab>>& mapfac,
                         const MultiFab& ax, const MultiFab& ay, const MultiFab& az,
                         const eb_& ebfact,
                         const MultiFab* immersed_wall_xzface,
                         const MultiFab* immersed_wall_yzface,
                         const MultiFab* wall_dist_mf)
{
    BL_PROFILE_REGION("atmsim_make_tau_terms()");

    const BCRec* bc_host_ptr = domain_bc_list_h.data();

    DiffusionSettings dc = solveConfig.diffusionSettings;
    TurbulenceConfig tc = solveConfig.turbSettings[level];

    const bool    uses_fitted_terrain = (solveConfig.grid_kind != MeshType::UniformSpacing);
    const bool    terrain_motion_on = (solveConfig.terrain_mode == TerrainKind::DeformingMesh);
    const bool    wraps_z = solveConfig.dycore_z_periodic_at(geom.isPeriodic(2), level);
    if (terrain_motion_on) AMREX_ALWAYS_ASSERT (uses_fitted_terrain);


    const bool l_diffusion_on       = ( (dc.transport_coeff_mode != TransportCoeffMode::None) || tc.use_eddy_diffusivity );
    const bool l_const_kinematic_visc = ( dc.transport_coeff_mode == TransportCoeffMode::ThermalDiffusivity );
    const bool l_use_turbulence       = ( tc.large_eddy_model  == SubgridType::StrainEddy ||
                                    tc.large_eddy_model  == SubgridType::SubgridTke   ||
                                    tc.rans_model == ClosureType::tkeTransport       ||
                                    tc.pbl_scheme  == LayerScheme::MYJ         ||
                                    tc.pbl_scheme  == LayerScheme::TWOHALF      ||
                                    tc.pbl_scheme  == LayerScheme::TWOHALF_EDMF    ||
                                    tc.pbl_scheme  == LayerScheme::YSU         ||
                                    tc.pbl_scheme  == LayerScheme::MRF);

    const bool need_strain_sq      = (tc.large_eddy_model  == SubgridType::SubgridTke ||
                                   tc.rans_model == ClosureType::tkeTransport);

    const bool l_log_law_stencil = (tc.rans_model == ClosureType::tkeTransport &&
                              tc.rans_shear_scheme == ReynoldsShearStencil::log_profile);
    const MultiFab* roughness_len = nullptr;
    if (l_log_law_stencil) {
        const auto& surface_zlo = FaceLayers[Orientation(Direction::z, Orientation::low)];
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(surface_zlo != nullptr && wall_dist_mf != nullptr,
            "sim.rans_shear_scheme = log_profile needs zlo.type = sfc_layer and the RANS wall distance");
        roughness_len = surface_zlo->get_rough(level);
    }

    const bool vert_implicit_active = (solveConfig.vert_implicit_factor[level][nrk] > 0) &&
                             solveConfig.run_implicit_momentum_mixing(level);
    const bool l_metric_terms_implicit = vert_implicit_active && solveConfig.implicit_terrain_coupling;

    const Box& domain = geom.Domain();
    const int domlo_z = domain.smallEnd(2);
    const int domhi_z = domain.bigEnd(2);

    const GpuArray<Real, AMREX_SPACEDIM> dxInv = geom.InvCellSizeArray();

    const BoxArray& ba            = S_data[InteriorVarIds::cons].boxArray();
    const DistributionMapping& dm = S_data[InteriorVarIds::cons].DistributionMap();

    std::unique_ptr<MultiFab> expr;

    if (l_diffusion_on) {
        expr    = std::make_unique<MultiFab>(ba, dm, 1, IntVect(1,1,1));

        Real visc_eff = (l_const_kinematic_visc) ? two * dc.shear_viscosity / dc.transport_ref_density
                                         : two * dc.shear_viscosity;

        auto z_spacing_ptr = stretch_dz_dev.data();

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for ( MFIter mfi(S_data[InteriorVarIds::cons],TileXYOnly()); mfi.isValid(); ++mfi)
        {
            const Box& owned_box = mfi.validbox();

            const Array4<const Real> & u = xvel.array(mfi);
            const Array4<const Real> & v = yvel.array(mfi);
            const Array4<const Real> & w = zvel.array(mfi);

            const Array4<const Real>& mf_scale_x  = mapfac[MapFactorField::m_x]->const_array(mfi);
            const Array4<const Real>& mapfac_ux  = mapfac[MapFactorField::u_x]->const_array(mfi);
            const Array4<const Real>& mf_v_xface  = mapfac[MapFactorField::v_x]->const_array(mfi);
            const Array4<const Real>& mf_scale_y  = mapfac[MapFactorField::m_y]->const_array(mfi);
            const Array4<const Real>& mf_u_yface  = mapfac[MapFactorField::u_y]->const_array(mfi);
            const Array4<const Real>& mapfac_vy  = mapfac[MapFactorField::v_y]->const_array(mfi);

            const Array4<Real const>& visc_turb   = l_use_turbulence       ? turbDiffusivity->const_array(mfi) :
                                                                     Array4<const Real>{};
            const Array4<Real const>& cell_values = l_const_kinematic_visc ? S_data[InteriorVarIds::cons].const_array(mfi) :
                                                                     Array4<const Real>{};

            const Array4<const Real>& z_node_heights     = z_phys_nd.const_array(mfi);
            const Array4<const Real>& jac_arr = detJ.const_array(mfi);

            Array4<const EBCellFlag> cflag{};
            Array4<const Real> vfrac{};
            Array4<const Real> apx{};
            Array4<const Real> apy{};
            Array4<const Real> apz{};
            if (solveConfig.terrain_mode == TerrainKind::EB) {
                auto const& eb_factory = ebfact.get_readonly_eb_factory();
                EBCellFlagFab const& cell_flag_fab = eb_factory->getMultiEBCellFlagFab()[mfi];
                cflag  = cell_flag_fab.const_array();
                vfrac = eb_factory->getVolFrac().const_array(mfi);
                if (cell_flag_fab.getType(owned_box) == FabType::singlevalued) {
                    apx = eb_factory->getAreaFrac()[0]->const_array(mfi);
                    apy = eb_factory->getAreaFrac()[1]->const_array(mfi);
                    apz = eb_factory->getAreaFrac()[2]->const_array(mfi);
                } else {
                    apx = ax.const_array(mfi);
                    apy = ay.const_array(mfi);
                    apz = az.const_array(mfi);
                }
            }



            Box bx    = mfi.tilebox();
            Box bx_zone  = mfi.tilebox();
            Box xy_stress_box = mfi.tilebox(IntVect(1,1,0));
            Box xz_stress_box = mfi.tilebox(IntVect(1,0,1));
            Box yz_stress_box = mfi.tilebox(IntVect(0,1,1));

             bx_zone.grow(IntVect(1,1,0));
            xy_stress_box.grow(IntVect(1,1,0));
            xz_stress_box.grow(IntVect(1,1,0));
            yz_stress_box.grow(IntVect(1,1,0));

            if (wraps_z || bx_zone.smallEnd(2) != domain.smallEnd(2)) {
                 bx_zone.growLo(2,1);
                xy_stress_box.growLo(2,1);
                xz_stress_box.growLo(2,1);
                yz_stress_box.growLo(2,1);
            }

            if (wraps_z || bx_zone.bigEnd(2) != domain.bigEnd(2)) {
                 bx_zone.growHi(2,1);
                xy_stress_box.growHi(2,1);
                xz_stress_box.growHi(2,1);
                yz_stress_box.growHi(2,1);
            }

            Array4<Real> dilatation_arr = expr->array(mfi);

            FArrayBox S11,S22,S33;
            FArrayBox S12,S13,S23;

            S11.resize( bx_zone,1,The_Async_Arena()); S22.resize( bx_zone,1,The_Async_Arena()); S33.resize( bx_zone,1,The_Async_Arena());
            S12.resize(xy_stress_box,1,The_Async_Arena()); S13.resize(xz_stress_box,1,The_Async_Arena()); S23.resize(yz_stress_box,1,The_Async_Arena());
            Array4<Real> s11 = S11.array();  Array4<Real> s22 = S22.array();  Array4<Real> s33 = S33.array();
            Array4<Real> s12 = S12.array();  Array4<Real> s13 = S13.array();  Array4<Real> s23 = S23.array();
            Array4<Real> stress_xx = Stress_lev[StressIndex::stress_xx]->array(mfi); Array4<Real> stress_yy = Stress_lev[StressIndex::stress_yy]->array(mfi);
            Array4<Real> stress_zz = Stress_lev[StressIndex::stress_zz]->array(mfi); Array4<Real> shear_stress_12 = Stress_lev[StressIndex::shear_stress_12]->array(mfi);
            Array4<Real> stress13_mf = Stress_lev[StressIndex::stress13_mf]->array(mfi); Array4<Real> stress23_mf = Stress_lev[StressIndex::stress23_mf]->array(mfi);

            FArrayBox shear13_impl_fab, shear23_impl_fab;
            shear13_impl_fab.resize(xz_stress_box,1,The_Async_Arena());
            shear23_impl_fab.resize(yz_stress_box,1,The_Async_Arena());
            Array4<Real> shear13_impl_a = (vert_implicit_active) ? shear13_impl_fab.array() : Array4<Real>{};
            Array4<Real> shear23_impl_a = (vert_implicit_active) ? shear23_impl_fab.array() : Array4<Real>{};
            Array4<Real> stress13_correction = (vert_implicit_active) ? implicit_tau_corr_lev[0]->array(mfi) : Array4<Real>{};
            Array4<Real> stress23_correction = (vert_implicit_active) ? implicit_tau_corr_lev[1]->array(mfi) : Array4<Real>{};

            Array4<Real> shear_sq_a = ((nrk==0) && need_strain_sq) ? StrainRateSq->array(mfi) : Array4<Real>{};


            if (solveConfig.grid_kind == MeshType::GradedSpacing) {
                FArrayBox S21,S31,S32;
                S21.resize(xy_stress_box,1,The_Async_Arena()); S31.resize(xz_stress_box,1,The_Async_Arena()); S32.resize(yz_stress_box,1,The_Async_Arena());
                Array4<Real> s21   = S21.array();       Array4<Real> s31   = S31.array();       Array4<Real> s32   = S32.array();
                Array4<Real> stress_yx = Stress_lev[StressIndex::stress_yx]->array(mfi);
                Array4<Real> stress_zx = Stress_lev[StressIndex::stress_zx]->array(mfi);
                Array4<Real> stress_zy = Stress_lev[StressIndex::stress_zy]->array(mfi);

                {
                BL_PROFILE("slow_rhs_making_er_S");
                const int stretched_dz_count = domhi_z - domlo_z + 1;
                ParallelFor(bx_zone, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    const int kw = wraps_z
                        ? (domlo_z + ((k - domlo_z) % stretched_dz_count + stretched_dz_count) % stretched_dz_count)
                        : amrex::max(domlo_z, amrex::min(domhi_z, k));
                    Real map_area_factor = mf_scale_x(i,j,0)*mf_scale_y(i,j,0);
                    dilatation_arr(i,j,k) = (u(i+1, j  , k  )/mf_u_yface(i+1,j,0) - u(i, j, k)/mf_u_yface(i,j,0))*dxInv[0] * map_area_factor +
                                    (v(i  , j+1, k  )/mf_v_xface(i,j+1,0) - v(i, j, k)/mf_v_xface(i,j,0))*dxInv[1] * map_area_factor +
                                    (w(i  , j  , k+1)                - w(i, j, k)             )/z_spacing_ptr[kw];
                });
                }

                {
                BL_PROFILE("slow_rhs_making_strain_S");
                ComputeDeformationRate_S(bx_zone, xy_stress_box, xz_stress_box, yz_stress_box, domain,
                                u, v, w,
                                s11, s22, s33,
                                s12, s21,
                                s13, s31,
                                s23, s32,
                                stretch_dz_dev, dxInv,
                                mf_scale_x, mapfac_ux, mf_v_xface,
                                mf_scale_y, mf_u_yface, mapfac_vy, bc_host_ptr,
                                shear13_impl_a, shear23_impl_a);
                }

                if (shear_sq_a) {
                    ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                    {
                        shear_sq_a(i,j,k) = ComputeStrainRateSq(i,j,k,
                                                        s11,s22,s33,
                                                        s12,s13,s23);
                    });
                    if (l_log_law_stencil) {
                        log_law_fix::fix_strain_in_box(bx, domain, shear_sq_a,
                                               {u, v, s13, s23, wall_dist_mf->const_array(mfi), z_node_heights},
                                               roughness_len->const_array(mfi));
                    }
                }

                {
                BL_PROFILE("slow_rhs_making_stress_T");

                xy_stress_box.grow(IntVect(-1,-1,0));
                xz_stress_box.grow(IntVect(-1,-1,0));
                yz_stress_box.grow(IntVect(-1,-1,0));
                if (wraps_z || xy_stress_box.smallEnd(2) > domlo_z) {
                    xy_stress_box.growLo(2,-1);
                    xz_stress_box.growLo(2,-1);
                    yz_stress_box.growLo(2,-1);
                }
                if (wraps_z || xy_stress_box.bigEnd(2) < domhi_z) {
                    xy_stress_box.growHi(2,-1);
                    xz_stress_box.growHi(2,-1);
                    yz_stress_box.growHi(2,-1);
                }

                if (!l_use_turbulence) {
                    ComputeStressConstViscosity_S(bx_zone, xy_stress_box, xz_stress_box, yz_stress_box, visc_eff,
                                            cell_values,
                                            dilatation_arr,
                                            mf_scale_x, mf_v_xface,
                                            mf_scale_y, mf_u_yface,
                                            s11, s22, s33,
                                            s12, s21,
                                            s13, s31,
                                            s23, s32,
                                            shear13_impl_a, shear23_impl_a);
                } else {
                    ComputeStressVariableViscosity_S(bx_zone, xy_stress_box, xz_stress_box, yz_stress_box, visc_eff, visc_turb,
                                           cell_values,
                                           dilatation_arr,
                                           mf_scale_x, mf_v_xface,
                                           mf_scale_y, mf_u_yface,
                                           s11, s22, s33,
                                           s12, s21,
                                           s13, s31,
                                           s23, s32,
                                           shear13_impl_a, shear23_impl_a);
                }

                bx_zone.grow(IntVect(-1,-1,0));
                if (bx_zone.smallEnd(0) == owned_box.smallEnd(0)) bx_zone.growLo(0, 1);
                if (bx_zone.bigEnd(0)   == owned_box.bigEnd(0))   bx_zone.growHi(0, 1);
                if (bx_zone.smallEnd(1) == owned_box.smallEnd(1)) bx_zone.growLo(1, 1);
                if (bx_zone.bigEnd(1)   == owned_box.bigEnd(1))   bx_zone.growHi(1, 1);

                ParallelFor(bx_zone,
                [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    stress_xx(i,j,k) = s11(i,j,k);
                    stress_yy(i,j,k) = s22(i,j,k);
                    stress_zz(i,j,k) = s33(i,j,k);
                });

                ParallelFor(xy_stress_box, xz_stress_box, yz_stress_box,
                [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    shear_stress_12(i,j,k) = s12(i,j,k);
                    stress_yx(i,j,k) = s21(i,j,k);
                },
                [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    stress13_mf(i,j,k) = s13(i,j,k);
                    stress_zx(i,j,k) = s31(i,j,k);
                    if (stress13_correction) stress13_correction(i,j,k) = shear13_impl_a(i,j,k);
                },
                [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    stress23_mf(i,j,k) = s23(i,j,k);
                    stress_zy(i,j,k) = s32(i,j,k);
                    if (stress23_correction) stress23_correction(i,j,k) = shear23_impl_a(i,j,k);
                });
                }

            } else if (uses_fitted_terrain) {

                FArrayBox S21,S31,S32;
                S21.resize(xy_stress_box,1,The_Async_Arena()); S31.resize(xz_stress_box,1,The_Async_Arena()); S32.resize(yz_stress_box,1,The_Async_Arena());
                Array4<Real> s21   = S21.array();       Array4<Real> s31   = S31.array();       Array4<Real> s32   = S32.array();
                Array4<Real> stress_yx = Stress_lev[StressIndex::stress_yx]->array(mfi);
                Array4<Real> stress_zx = Stress_lev[StressIndex::stress_zx]->array(mfi);
                Array4<Real> stress_zy = Stress_lev[StressIndex::stress_zy]->array(mfi);


                {
                BL_PROFILE("slow_rhs_making_er_T");
                Box node_centered_region = surroundingNodes(bx_zone,2);

                FArrayBox Omega;
                Omega.resize(node_centered_region,1,The_Async_Arena());

                Array4<Real> contra_w_arr = Omega.array();
                const bool surface_moves = (solveConfig.terrain_mode == TerrainKind::DeformingMesh);
                ParallelFor(node_centered_region, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    contra_w_arr(i,j,k) = (k == 0 && !surface_moves) ? zero : ContravariantVelFromW(i,j,k,w(i,j,k),u,v,
                                                                  mapfac_ux,mapfac_vy,z_node_heights,dxInv);
                });

                ParallelFor(bx_zone, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {

                    Real metric_u_hi = Evaluate_Metric_zeta_AtIface(i+1, j  , k, dxInv, z_node_heights);
                    Real metric_u_lo = Evaluate_Metric_zeta_AtIface(i  , j  , k, dxInv, z_node_heights);

                    Real metric_v_hi = Evaluate_Metric_zeta_AtJface(i  , j+1, k, dxInv, z_node_heights);
                    Real metric_v_lo = Evaluate_Metric_zeta_AtJface(i  , j  , k, dxInv, z_node_heights);

                    Real contra_w_hi = contra_w_arr(i,j,k+1);
                    Real contra_w_lo = contra_w_arr(i,j,k  );

                    Real map_area_factor = mf_scale_x(i,j,0)*mf_scale_y(i,j,0);

                    Real velocity_divergence = (u(i+1,j  ,k)/mf_u_yface(i+1,j,0)*metric_u_hi - u(i,j,k)/mf_u_yface(i,j,0)*metric_u_lo)*dxInv[0]*map_area_factor +
                                         (v(i  ,j+1,k)/mf_v_xface(i,j+1,0)*metric_v_hi - v(i,j,k)/mf_v_xface(i,j,0)*metric_v_lo)*dxInv[1]*map_area_factor +
                                         (contra_w_hi - contra_w_lo)*dxInv[2];

                    dilatation_arr(i,j,k) = velocity_divergence / jac_arr(i,j,k);

                });
                }

                {
                BL_PROFILE("slow_rhs_making_strain_T");
                ComputeDeformationRate_T(bx_zone, xy_stress_box, xz_stress_box, yz_stress_box, domain,
                                u, v, w,
                                s11, s22, s33,
                                s12, s21,
                                s13, s31,
                                s23, s32,
                                z_node_heights, jac_arr, dxInv,
                                mf_scale_x, mapfac_ux, mf_v_xface,
                                mf_scale_y, mf_u_yface, mapfac_vy, bc_host_ptr,
                                shear13_impl_a, shear23_impl_a);
                }

                if (shear_sq_a) {
                    ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                    {
                        shear_sq_a(i,j,k) = ComputeStrainRateSq(i,j,k,
                                                        s11,s22,s33,
                                                        s12,s13,s23);
                    });
                    if (l_log_law_stencil) {
                        log_law_fix::fix_strain_in_box(bx, domain, shear_sq_a,
                                               {u, v, s13, s23, wall_dist_mf->const_array(mfi), z_node_heights},
                                               roughness_len->const_array(mfi));
                    }
                }

                {
                BL_PROFILE("slow_rhs_making_stress_T");

                xy_stress_box.grow(IntVect(-1,-1,0));
                xz_stress_box.grow(IntVect(-1,-1,0));
                yz_stress_box.grow(IntVect(-1,-1,0));

                if (!l_use_turbulence) {
                    ComputeStressConstViscosity_T(bx_zone, xy_stress_box, xz_stress_box, yz_stress_box, visc_eff,
                                            cell_values,
                                            dilatation_arr, z_node_heights, jac_arr, dxInv,
                                            mf_scale_x, mapfac_ux, mf_v_xface,
                                            mf_scale_y, mf_u_yface, mapfac_vy,
                                            s11, s22, s33,
                                            s12, s21,
                                            s13, s31,
                                            s23, s32,
                                            shear13_impl_a, shear23_impl_a,
                                            l_metric_terms_implicit);
                } else {
                    ComputeStressVariableViscosity_T(bx_zone, xy_stress_box, xz_stress_box, yz_stress_box, visc_eff, visc_turb,
                                           cell_values,
                                           dilatation_arr, z_node_heights, jac_arr, dxInv,
                                           mf_scale_x, mapfac_ux, mf_v_xface,
                                           mf_scale_y, mf_u_yface, mapfac_vy,
                                           s11, s22, s33,
                                           s12, s21,
                                           s13, s31,
                                           s23, s32,
                                           shear13_impl_a, shear23_impl_a,
                                           l_metric_terms_implicit);
                }

                bx_zone.grow(IntVect(-1,-1,0));
                if (bx_zone.smallEnd(0) == owned_box.smallEnd(0)) bx_zone.growLo(0, 1);
                if (bx_zone.bigEnd(0)   == owned_box.bigEnd(0))   bx_zone.growHi(0, 1);
                if (bx_zone.smallEnd(1) == owned_box.smallEnd(1)) bx_zone.growLo(1, 1);
                if (bx_zone.bigEnd(1)   == owned_box.bigEnd(1))   bx_zone.growHi(1, 1);

                ParallelFor(bx_zone,
                [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    stress_xx(i,j,k) = s11(i,j,k);
                    stress_yy(i,j,k) = s22(i,j,k);
                    stress_zz(i,j,k) = s33(i,j,k);
                });

                ParallelFor(xy_stress_box, xz_stress_box, yz_stress_box,
                [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    shear_stress_12(i,j,k) = s12(i,j,k);
                    stress_yx(i,j,k) = s21(i,j,k);
                },
                [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    stress13_mf(i,j,k) = s13(i,j,k);
                    stress_zx(i,j,k) = s31(i,j,k);
                    if(stress13_correction) stress13_correction(i,j,k) = shear13_impl_a(i,j,k);
                },
                [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    stress23_mf(i,j,k) = s23(i,j,k);
                    stress_zy(i,j,k) = s32(i,j,k);
                    if(stress23_correction) stress23_correction(i,j,k) = shear23_impl_a(i,j,k);
                });
                }

            } else {

                {
                BL_PROFILE("slow_rhs_making_er_N");
                if (solveConfig.terrain_mode != TerrainKind::EB) {
                    ParallelFor(bx_zone, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                        Real map_area_factor = mf_scale_x(i,j,0)*mf_scale_y(i,j,0);
                        dilatation_arr(i,j,k) = (u(i+1, j  , k  )/mf_u_yface(i+1,j,0) - u(i, j, k)/mf_u_yface(i,j,0))*dxInv[0]*map_area_factor +
                                        (v(i  , j+1, k  )/mf_v_xface(i,j+1,0) - v(i, j, k)/mf_v_xface(i,j,0))*dxInv[1]*map_area_factor +
                                        (w(i  , j  , k+1) - w(i, j, k))*dxInv[2];
                    });
                } else {
                    ParallelFor(bx_zone, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                        if (cflag(i,j,k).isSingleValued()) {
                            dilatation_arr(i,j,k) = (one/vfrac(i,j,k)) * (
                            dxInv[0] * ( apx(i+1,j,k)*u(i+1,j,k) - apx(i,j,k)*u(i,j,k) )
                            + dxInv[1] * ( apy(i,j+1,k)*v(i,j+1,k) - apy(i,j,k)*v(i,j,k) )
                            + dxInv[2] * ( apz(i,j,k+1)*w(i,j,k+1) - apz(i,j,k)*w(i,j,k) ) );
                        } else if (cflag(i,j,k).isRegular()) {
                            dilatation_arr(i,j,k) = (u(i+1, j  , k  ) - u(i, j, k))*dxInv[0] +
                                            (v(i  , j+1, k  ) - v(i, j, k))*dxInv[1] +
                                            (w(i  , j  , k+1) - w(i, j, k))*dxInv[2];
                        } else {
                            dilatation_arr(i,j,k) = zero;
                        }
                    });
                }
                }

                {
                BL_PROFILE("slow_rhs_making_strain_N");
                if (solveConfig.terrain_mode != TerrainKind::EB) {
                    ComputeDeformationRate_N(bx_zone, xy_stress_box, xz_stress_box, yz_stress_box, domain,
                                    u, v, w,
                                    s11, s22, s33,
                                    s12, s13, s23,
                                    dxInv,
                                    mf_scale_x, mapfac_ux, mf_v_xface,
                                    mf_scale_y, mf_u_yface, mapfac_vy, bc_host_ptr,
                                    shear13_impl_a, shear23_impl_a);
                } else {
                    ComputeDeformationRate_EB(mfi, bx_zone, xy_stress_box, xz_stress_box, yz_stress_box, domain,
                                    u, v, w,
                                    s11, s22, s33,
                                    s12, s13, s23,
                                    dxInv,
                                    bc_host_ptr,
                                    ebfact,
                                    shear13_impl_a, shear23_impl_a);
                }
                }

                if (immersed_wall_xzface && immersed_wall_yzface) {
                    auto const m13 = immersed_wall_xzface->const_array(mfi);
                    auto const m23 = immersed_wall_yzface->const_array(mfi);
                    Box xz = xz_stress_box & immersed_wall_xzface->fabbox(mfi.index()); xz.growHi(2, -1);
                    Box yz = yz_stress_box & immersed_wall_yzface->fabbox(mfi.index()); yz.growHi(2, -1);
                    const Box xz_full_box = xz_stress_box & immersed_wall_xzface->fabbox(mfi.index());
                    const Box yz_full_box = yz_stress_box & immersed_wall_yzface->fabbox(mfi.index());
                    ParallelFor(xz, yz,
                    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                        if (m13(i,j,k) == zero) {
                            s13(i,j,k) = s13(i,j,k+1);
                            if (shear13_impl_a) shear13_impl_a(i,j,k) = shear13_impl_a(i,j,k+1);
                        }
                    },
                    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                        if (m23(i,j,k) == zero) {
                            s23(i,j,k) = s23(i,j,k+1);
                            if (shear23_impl_a) shear23_impl_a(i,j,k) = shear23_impl_a(i,j,k+1);
                        }
                    });
                    ParallelFor(xz_full_box, yz_full_box,
                    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                        if (m13(i,j,k) != zero) {
                            s13(i,j,k) *= m13(i,j,k);
                            if (shear13_impl_a) shear13_impl_a(i,j,k) *= m13(i,j,k);
                        }
                    },
                    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                        if (m23(i,j,k) != zero) {
                            s23(i,j,k) *= m23(i,j,k);
                            if (shear23_impl_a) shear23_impl_a(i,j,k) *= m23(i,j,k);
                        }
                    });
                }

                if (shear_sq_a) {
                    ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                    {
                        shear_sq_a(i,j,k) = ComputeStrainRateSq(i,j,k,
                                                        s11,s22,s33,
                                                        s12,s13,s23);
                    });
                    if (l_log_law_stencil) {
                        log_law_fix::fix_strain_in_box(bx, domain, shear_sq_a,
                                               {u, v, s13, s23, wall_dist_mf->const_array(mfi), z_node_heights},
                                               roughness_len->const_array(mfi));
                    }
                }

                {
                BL_PROFILE("slow_rhs_making_stress_N");

                xy_stress_box.grow(IntVect(-1,-1,0));
                xz_stress_box.grow(IntVect(-1,-1,0));
                yz_stress_box.grow(IntVect(-1,-1,0));
                if (wraps_z || xy_stress_box.smallEnd(2) > domlo_z) {
                    xy_stress_box.growLo(2,-1);
                    xz_stress_box.growLo(2,-1);
                    yz_stress_box.growLo(2,-1);
                }
                if (wraps_z || xy_stress_box.bigEnd(2) < domhi_z) {
                    xy_stress_box.growHi(2,-1);
                    xz_stress_box.growHi(2,-1);
                    yz_stress_box.growHi(2,-1);
                }

                if (!l_use_turbulence) {
                    if (solveConfig.terrain_mode != TerrainKind::EB) {
                        ComputeStressConstViscosity_N(bx_zone, xy_stress_box, xz_stress_box, yz_stress_box, visc_eff,
                                                cell_values,
                                                dilatation_arr,
                                                s11, s22, s33,
                                                s12, s13, s23,
                                                shear13_impl_a, shear23_impl_a);
                    } else {
                        ComputeStressConstViscosity_EB(bx_zone, xy_stress_box, xz_stress_box, yz_stress_box, visc_eff,
                                                cell_values,
                                                dilatation_arr,
                                                vfrac,
                                                s11, s22, s33,
                                                s12, s13, s23,
                                                shear13_impl_a, shear23_impl_a);
                    }
                } else {
                    if (solveConfig.terrain_mode != TerrainKind::EB) {
                        ComputeStressVariableViscosity_N(bx_zone, xy_stress_box, xz_stress_box, yz_stress_box, visc_eff, visc_turb,
                                            cell_values,
                                            dilatation_arr,
                                            s11, s22, s33,
                                            s12, s13, s23,
                                            shear13_impl_a, shear23_impl_a);
                    } else {
                        ComputeStressVariableViscosity_EB(bx_zone, xy_stress_box, xz_stress_box, yz_stress_box, visc_eff, visc_turb,
                                            cell_values,
                                            dilatation_arr,
                                            vfrac,
                                            s11, s22, s33,
                                            s12, s13, s23,
                                            shear13_impl_a, shear23_impl_a);
                    }
                }

                bx_zone.grow(IntVect(-1,-1,0));
                if (bx_zone.smallEnd(0) == owned_box.smallEnd(0)) bx_zone.growLo(0, 1);
                if (bx_zone.bigEnd(0)   == owned_box.bigEnd(0))   bx_zone.growHi(0, 1);
                if (bx_zone.smallEnd(1) == owned_box.smallEnd(1)) bx_zone.growLo(1, 1);
                if (bx_zone.bigEnd(1)   == owned_box.bigEnd(1))   bx_zone.growHi(1, 1);

                ParallelFor(bx_zone,
                [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    stress_xx(i,j,k) = s11(i,j,k);
                    stress_yy(i,j,k) = s22(i,j,k);
                    stress_zz(i,j,k) = s33(i,j,k);
                });
                ParallelFor(xy_stress_box, xz_stress_box, yz_stress_box,
                [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    shear_stress_12(i,j,k) = s12(i,j,k);
                },
                [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    stress13_mf(i,j,k) = s13(i,j,k);
                    if (stress13_correction) stress13_correction(i,j,k) = shear13_impl_a(i,j,k);
                },
                [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    stress23_mf(i,j,k) = s23(i,j,k);
                    if (stress23_correction) stress23_correction(i,j,k) = shear23_impl_a(i,j,k);
                });

                if (immersed_wall_xzface && immersed_wall_yzface) {
                    auto const m13 = immersed_wall_xzface->const_array(mfi);
                    auto const m23 = immersed_wall_yzface->const_array(mfi);
                    const Box xz = xz_stress_box & immersed_wall_xzface->fabbox(mfi.index());
                    const Box yz = yz_stress_box & immersed_wall_yzface->fabbox(mfi.index());
                    ParallelFor(xz, yz,
                    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                        if (m13(i,j,k) == zero) {
                            stress13_mf(i,j,k) = zero;
                            if (stress13_correction) stress13_correction(i,j,k) = zero;
                        }
                    },
                    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                        if (m23(i,j,k) == zero) {
                            stress23_mf(i,j,k) = zero;
                            if (stress23_correction) stress23_correction(i,j,k) = zero;
                        }
                    });
                }
                }
            }
        }
    }
}


void transfer_surface_tau_corr (
    Vector<std::unique_ptr<MultiFab>>& Stress_lev,
    Vector<std::unique_ptr<MultiFab>>& implicit_tau_corr_lev)
{

    for ( MFIter mfi(*Stress_lev[StressIndex::stress_xx],TileXYOnly()); mfi.isValid(); ++mfi)
    {
        Array4<Real> stress13_mf = Stress_lev[StressIndex::stress13_mf]->array(mfi);
        Array4<Real> stress23_mf = Stress_lev[StressIndex::stress23_mf]->array(mfi);

        Array4<Real> stress13_correction = implicit_tau_corr_lev[0]->array(mfi);
        Array4<Real> stress23_correction = implicit_tau_corr_lev[1]->array(mfi);

        const int klo{0};
        Box bx = mfi.tilebox();
        bx.makeSlab(2,klo);
        Box bxx = surroundingNodes(bx,0);
        Box bxy = surroundingNodes(bx,1);

        ParallelFor(bxx, bxy,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            stress13_correction(i,j,k) = stress13_mf(i,j,k);
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            stress23_correction(i,j,k) = stress23_mf(i,j,k);
        });
    }
}
