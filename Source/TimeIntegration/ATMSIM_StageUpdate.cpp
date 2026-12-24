#include <AMReX.H>
#include <ATMSIM_SourceTermHeaders.H>
#include <ATMSIM_Integrator_slow_headers.H>
#include <ATMSIM_ShocDriver.H>
#include <AtmSim_EmbBoundAdvection.H>
#include <AtmSim_EmbBoundRedistribute.H>
#include "Diffusion/ATMSIM_EnclosureWallFlux.H"
#include "Diffusion/ATMSIM_TurbKinEnergySources.H"
#include "CaseSetup/ATMSIM_ScalarBudgetLedger.H"
#include "ATMSIM_BinMicroOwnership.H"
#include "ATMSIM_SBMStageOwnership.H"
#include "ATMSIM_SBMStateManager.H"
#include "ATMSIM_SBMSpectralDriver.H"
#include "AncillaryState/ATMSIM_AncillaryInertTracer.H"

using namespace amrex;

namespace {

atmsim_ancillary::HostTimeScheme
choose_host_stepper (const SolverSettings& solveConfig, const int level)
{
    if (solveConfig.compressibility_mode[level] == CompressionMode::DensityEvolving) {
        return atmsim_ancillary::HostTimeScheme::CompressibleThreeStage;
    }
    if (solveConfig.stepping_scheme[level] == IntegratorKind::RK2) {
        return atmsim_ancillary::HostTimeScheme::AnelasticTwoStage;
    }
    if (solveConfig.stepping_scheme[level] == IntegratorKind::MidPoint) {
        return atmsim_ancillary::HostTimeScheme::AnelasticHalfStep;
    }
    amrex::Abort("Auxiliary transport has no stage recipe for the basedensityweighted integrator at level " +
                 std::to_string(level));
    return atmsim_ancillary::HostTimeScheme::AnelasticTwoStage;
}

}


void atmsim_slow_rhs_post (int level, int finest_level,
                        int nrk,
                        double step_t_before,
                        double stage_in_time,
                        double stage_out_time,
                        double implicit_timestep,
                        int n_micro_vars,
                        Vector<MultiFab>& S_rhs,
                        Vector<MultiFab>& S_old,
                        Vector<MultiFab>& S_new,
                        Vector<MultiFab>& S_data,
                        const MultiFab& primitive_state,
                              MultiFab& mean_xmom,
                              MultiFab& mean_ymom,
                              MultiFab& mean_zmom,
                        const Array<const MultiFab*,AMREX_SPACEDIM>& upwind_dir_mfs,
                        const MultiFab& xvel,
                        const MultiFab& yvel,
                        const MultiFab& zvel,
                        const MultiFab& source,
                              MultiFab* terrain_mask_mf,
                              MultiFab* mf_blank_xface,
                              MultiFab* mf_blank_yface,
                              MultiFab* mf_blank_zface,
                        const MultiFab* StrainRateSq,
                        const MultiFab* turbDiffusivity,
                        MultiFab* HeatFluxX, MultiFab* HeatFluxY, MultiFab* HeatFluxZ,
                        MultiFab* sfs_vapor_xflux, MultiFab* sfs_vapor_yflux,
                        MultiFab* sfs_vapor_zflux, MultiFab* sfs_cloud_zflux,
                        MultiFab* TkeSinkMF,
                        MultiFab* StressXZ, MultiFab* StressYZ,
                        const Geometry geom,
                        const SolverSettings& solveConfig,
                        const Vector<std::unique_ptr<SurfaceBoundary>>& FaceLayers,
                        const Gpu::DeviceVector<BCRec>& domain_bc_records_d,
                        const Vector<BCRec>& domain_bc_list_h,
                        std::unique_ptr<MultiFab>& z_phys_nd,
                        std::unique_ptr<MultiFab>& z_phys_center,
                        std::unique_ptr<MultiFab>& ax,
                        std::unique_ptr<MultiFab>& ay,
                        std::unique_ptr<MultiFab>& az,
                        std::unique_ptr<MultiFab>& detJ,
                        MultiFab* jac_det_new,
                        Gpu::DeviceVector<Real>& stretch_dz_dev,
                        Vector<std::unique_ptr<MultiFab>>& mapfac,
                        const eb_& ebfact,
                        const iMultiFab& phys_boundary_mask,
                        ClosureDriver* shoc_driver_lev,
                        YAFluxRegister* fr_as_crse,
                        YAFluxRegister* fr_as_fine,
                        std::unique_ptr<BoundaryPlaneReader>& m_plane_reader,
                        const MultiFab* vessel_ref_state,
                        const atmsim_cloud_chamber::Config* chamber_setup,
                        ScalarBudgetLedger* stage_budget_tracker,
                        atmsim_ancillary::AncillaryInertTracer* passive_tracer_model,
                        atmsim_sbm::SBMLevelStore* sbm_state_mgr,
                        atmsim_sbm::SBMSpectralDriver* sbm_transport_obj,
                        const MultiFab* immersed_wall_zface,
                        const MultiFab* immersed_wall_tke_target,
                        const MultiFab* immersed_wall_moisture_flux,
                        const atmsim_sbm::SBMAMRCoarseSnapshot* bin_micro_parent_stage)
{
    BL_PROFILE_REGION("atmsim_slow_rhs_post()");

    Real dt = static_cast<Real>(implicit_timestep);

    const bool sbm_engaged = solveConfig.moist_physics_kind == MoistureScheme::SBM;

    const BCRec* dev_bnd_ptr = domain_bc_records_d.data();
    const BCRec* bc_host_ptr = domain_bc_list_h.data();

    AdvectionOptions  ac = solveConfig.advectionSettings;
    DiffusionSettings dc = solveConfig.diffusionSettings;
    TurbulenceConfig tc = solveConfig.turbSettings[level];

    const MultiFab*  mean_temp_mf = nullptr;
    if (FaceLayers[Orientation(Direction::z, Orientation::low)]) { mean_temp_mf = FaceLayers[Orientation(Direction::z, Orientation::low)]->get_surface_mean(level,3); }

    const bool l_fitted_terrain      = (solveConfig.grid_kind != MeshType::UniformSpacing);
    const bool terrain_motion_on   = (solveConfig.terrain_mode == TerrainKind::DeformingMesh);
    if (terrain_motion_on) AMREX_ALWAYS_ASSERT(l_fitted_terrain);

    const bool l_reduced_compr     = solveConfig.compressibility_mode[level] != CompressionMode::DensityEvolving;
    const bool l_rk2_timestep = (solveConfig.stepping_scheme[level] == IntegratorKind::RK2);

    const bool l_flux_corr    = IsFluxRegisterStage(nrk, level, finest_level, solveConfig);
    const Real l_flux_corr_dt = FluxRegisterStageWeight(nrk, level, finest_level, solveConfig) * dt;

    const bool tke_enabled         = ( tc.has_tke_field );
    const bool l_need_strain_sq    = ( tc.large_eddy_model  == SubgridType::SubgridTke ||
                                    tc.rans_model == ClosureType::tkeTransport );
    const bool l_fixed_energy_surf    = ( tc.rans_model == ClosureType::tkeTransport && tc.k_fixed_value_bc &&
                                    (FaceLayers[Orientation(Direction::z, Orientation::low)] != nullptr) );
    const bool l_implicit_dissipation  = ( tc.use_k_equation && tc.implicit_tke_sink );
    const bool l_advect_tke      = ( tc.has_tke_field && tc.tke_transport_active );
    const bool l_diffusion_on       = ((dc.transport_coeff_mode != TransportCoeffMode::None) ||
                                   (tc.large_eddy_model        !=       SubgridType::None) ||
                                   (tc.rans_model       !=      ClosureType::None) ||
                                   (tc.pbl_scheme        !=       LayerScheme::None) );
    const bool l_use_turbulence       = tc.use_eddy_diffusivity;
    const bool l_sfc_rotated         = (solveConfig.rotate_surface_flux);
    const bool l_do_passive      = (solveConfig.transport_passive);
    const bool l_use_cutcell         = (solveConfig.terrain_mode == TerrainKind::EB);

    auto any_sfc_flux_model = [&SfcFluxModels_ = FaceLayers]() -> bool {
        for (auto it = SfcFluxModels_.begin(); it != SfcFluxModels_.end(); it++)
        {
            if (*it != nullptr) { return true; }
        }
        return false;
    };

    amrex::ignore_unused(m_plane_reader);

    const Box& domain = geom.Domain();

    bool l_apply_sfc_fluxes_in_diffusion = any_sfc_flux_model();
    if (tc.uses_native_closure()) {
        AMREX_ALWAYS_ASSERT(shoc_driver_lev != nullptr);
        l_apply_sfc_fluxes_in_diffusion = false;
    } else if (tc.pbl_handles_vertical_mix()) {
        l_apply_sfc_fluxes_in_diffusion = false;
    }

    const GpuArray<Real, AMREX_SPACEDIM> dxInv = geom.InvCellSizeArray();
    const Real* dx = geom.CellSize();

    const    Array<Real,AMREX_SPACEDIM> gravitational_accel{zero, zero, -solveConfig.gravity};
    const GpuArray<Real,AMREX_SPACEDIM> gravity_device{gravitational_accel[0], gravitational_accel[1], gravitational_accel[2]};

    int nvars                     = S_data[InteriorVarIds::cons].nComp();

    const int moist_state_total      = nvars - RhoMoist1_comp;

    const BoxArray& ba            = S_data[InteriorVarIds::cons].boxArray();
    const DistributionMapping& dm = S_data[InteriorVarIds::cons].DistributionMap();
    const bool use_physical_vessel_wall_flux =
        chamber_setup != nullptr && vessel_ref_state != nullptr &&
        chamber_setup->phys_init_enabled;
    const atmsim_wall_thermodynamics::Boundary vessel_wall_boundary =
        use_physical_vessel_wall_flux ? chamber_setup->wall_boundary_set() :
                                         atmsim_wall_thermodynamics::Boundary{};
    const auto vessel_sidewall_views = use_physical_vessel_wall_flux ? chamber_setup->sidewall_band_views() :
                                        atmsim_wall_thermodynamics::SidewallSpanSet{};

    const bool l_track_budget = (stage_budget_tracker && l_diffusion_on && n_micro_vars > 0);
    const bool l_tile_post     = TilingIfNotGPU() && !l_use_cutcell &&
                                 !use_physical_vessel_wall_flux && !l_track_budget;

    const int flux_comp_count = use_physical_vessel_wall_flux ?
        std::max(1, moist_state_total) : 1;

    std::unique_ptr<MultiFab> diff_mf_x;
    std::unique_ptr<MultiFab> diff_mf_y;
    std::unique_ptr<MultiFab> diff_mf_z;

    if (l_diffusion_on && !l_tile_post) {
        IntVect ng(0,0,1);
        diff_mf_x = std::make_unique<MultiFab>(convert(ba,IntVect(1,0,0)), dm, flux_comp_count, ng);
        diff_mf_y = std::make_unique<MultiFab>(convert(ba,IntVect(0,1,0)), dm, flux_comp_count, ng);
        diff_mf_z = std::make_unique<MultiFab>(convert(ba,IntVect(0,0,1)), dm, flux_comp_count, 0);
        if (use_physical_vessel_wall_flux) {
            diff_mf_x->setVal(0.0);
            diff_mf_y->setVal(0.0);
            diff_mf_z->setVal(0.0);
        }
    } else {
        diff_mf_x = nullptr;
        diff_mf_y = nullptr;
        diff_mf_z = nullptr;
    }

    Vector<int> slow_var_mask; slow_var_mask.resize(RhoMoist1_comp+1,0);
    if (tke_enabled)    { slow_var_mask[    RhoTurbEnergy_comp] = 1; }
    if (l_do_passive) { slow_var_mask[RhoTracer_comp] = 1; }
    if (solveConfig.moist_physics_kind != MoistureScheme::None) {
         slow_var_mask[RhoMoist1_comp] = 1;
    }



    if (passive_tracer_model != nullptr) {
        const auto method = choose_host_stepper(solveConfig, level);
        passive_tracer_model->run_stage_update(
            level, method, nrk, step_t_before, stage_in_time, stage_out_time, implicit_timestep,
            S_old[InteriorVarIds::cons], S_new[InteriorVarIds::cons], S_data[InteriorVarIds::cons],
            mean_xmom, mean_ymom, mean_zmom, solveConfig.advectionSettings, geom);
    }

    if (sbm_engaged) {
        AMREX_ALWAYS_ASSERT(sbm_state_mgr != nullptr && sbm_transport_obj != nullptr);
        if (solveConfig.sbm_probe_donor_cfl) {
            mean_xmom.setVal(Real(1.0e8));
        }
        const auto method = choose_host_stepper(solveConfig, level);
        const MultiFab& start_time_cons = S_old[InteriorVarIds::cons];
        const MultiFab& end_time_cons = S_new[InteriorVarIds::cons];
        MultiFab& working_cons_mf = S_data[InteriorVarIds::cons];
        atmsim_sbm::SBMMixingOperands bin_micro_mixing_inputs;
        const atmsim_sbm::SBMMixingOperands* sbm_mix_active = nullptr;
        if (sbm_transport_obj->has_particle_mixing()) {
            bin_micro_mixing_inputs = atmsim_sbm::build_mixing_operands(
                *sbm_transport_obj, turbDiffusivity, mapfac, ax.get(), ay.get(),
                stretch_dz_dev.data(), z_phys_nd.get(), z_phys_center.get());
            sbm_mix_active = &bin_micro_mixing_inputs;
        }
        sbm_transport_obj->integrate_host_stage(
            level, method, nrk, step_t_before, stage_in_time, stage_out_time, implicit_timestep,
            *sbm_state_mgr, start_time_cons, end_time_cons,
            working_cons_mf, mean_xmom, mean_ymom, mean_zmom, geom,
            solveConfig.humid_indices.qc, solveConfig.humid_indices.qr,
            bin_micro_parent_stage, sbm_mix_active);
    }

    const IntVect post_tile_size = l_tile_post ? TileXYOnly() : IntVect::TheZeroVector();

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    {
      std::array<FArrayBox,AMREX_SPACEDIM> flux;
      std::array<FArrayBox,AMREX_SPACEDIM> diff_fab_set;

      int start_comp;
      int   num_comp;

      bool already_on_centroids = false;

      for (MFIter mfi(S_data[InteriorVarIds::cons],post_tile_size); mfi.isValid(); ++mfi)
      {
        Box tbx  = mfi.tilebox();

        for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
            if (!l_use_cutcell) {
                flux[dir].resize(surroundingNodes(tbx,dir),nvars,The_Async_Arena());
            } else {
                flux[dir].resize(surroundingNodes(tbx,dir).grow(1),nvars,The_Async_Arena());
            }
            flux[dir].setVal<RunOn::Device>(0);
        }
        const GpuArray<const Array4<Real>, AMREX_SPACEDIM>
            face_flux_arr{{AMREX_D_DECL(flux[0].array(), flux[1].array(), flux[2].array())}};

        const ScalarDiffusionRefluxArrays* l_flux_correction_diff = (l_flux_corr && !l_use_cutcell) ? &face_flux_arr : nullptr;

        const Array4<const Real> & prior_cons_arr   = S_old[InteriorVarIds::cons].array(mfi);
        const Array4<      Real> & cell_tendency   = S_rhs[InteriorVarIds::cons].array(mfi);

        const Array4<const Real> & end_time_arr  = S_new[InteriorVarIds::cons].const_array(mfi);

        const Array4<      Real> & working_cons  = S_data[InteriorVarIds::cons].array(mfi);
        const Array4<const Real> & working_prim  = primitive_state.array(mfi);

        Array4<Real> accum_xmom_arr = mean_xmom.array(mfi);
        Array4<Real> accum_ymom_arr = mean_ymom.array(mfi);
        Array4<Real> accum_zmom_arr = mean_zmom.array(mfi);
        const Array4<const Real> upwind_x_arr = upwind_dir_mfs[0] ? upwind_dir_mfs[0]->const_array(mfi) : mean_xmom.const_array(mfi);
        const Array4<const Real> upwind_y_arr = upwind_dir_mfs[1] ? upwind_dir_mfs[1]->const_array(mfi) : mean_ymom.const_array(mfi);
        const Array4<const Real> upwind_z_arr = upwind_dir_mfs[2] ? upwind_dir_mfs[2]->const_array(mfi) : mean_zmom.const_array(mfi);

        const Array4<const Real> & u = xvel.array(mfi);
        const Array4<const Real> & v = yvel.array(mfi);
        const Array4<const Real> & w = zvel.array(mfi);

        const Array4<const Real>& z_node_heights         = z_phys_nd->const_array(mfi);
        const Array4<const Real>& z_cc_field         = z_phys_center->const_array(mfi);
        const Array4<const Real>& jac_det_new_arr = terrain_motion_on ? jac_det_new->const_array(mfi)    : Array4<const Real>{};

        const Array4<const Real>& mf_scale_x = mapfac[MapFactorField::m_x]->const_array(mfi);
        const Array4<const Real>& mapfac_ux = mapfac[MapFactorField::u_x]->const_array(mfi);
        const Array4<const Real>& mf_v_xface = mapfac[MapFactorField::v_x]->const_array(mfi);
        const Array4<const Real>& mf_scale_y = mapfac[MapFactorField::m_y]->const_array(mfi);
        const Array4<const Real>& mf_u_yface = mapfac[MapFactorField::u_y]->const_array(mfi);
        const Array4<const Real>& mapfac_vy = mapfac[MapFactorField::v_y]->const_array(mfi);

        const Array4<const Real>& shear_sq_a = l_need_strain_sq ? StrainRateSq->const_array(mfi) : Array4<const Real>{};

        int nsv = S_old[InteriorVarIds::cons].nComp() - 2;
        const GpuArray<int, InteriorVarIds::NumTypes> slow_first_idx = {  2,0,0,0};
        const GpuArray<int, InteriorVarIds::NumTypes> slow_comp_cnt = {nsv,0,0,0};
        const bool copy_bin_micro_active = sbm_engaged;
        const int copy_bin_micro_qc = solveConfig.humid_indices.qc;
        const int copy_bin_micro_qr = solveConfig.humid_indices.qr;

        ParallelFor(tbx, slow_comp_cnt[InteriorVarIds::cons],
        [=] AMREX_GPU_DEVICE (int i, int j, int k, int nn) {
            const int n = slow_first_idx[InteriorVarIds::cons] + nn;
            atmsim_sbm::carry_host_slow_value(
                working_cons, end_time_arr, i, j, k, n, copy_bin_micro_active,
                copy_bin_micro_qc, copy_bin_micro_qr);
        });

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
            EBFArrayBoxFactory const& cc_embed_factory = *(ebfact.get_readonly_eb_factory());
            EBCellFlagFab const& cfg = cc_embed_factory.getMultiEBCellFlagFab()[mfi];
            cell_flags_arr  = cfg.const_array();
            if (cfg.getType(tbx) == FabType::singlevalued) {
                l_embedded_terrain_cc = true;
                x_metric_arr   = cc_embed_factory.getAreaFrac()[0]->const_array(mfi);
                y_metric_arr   = cc_embed_factory.getAreaFrac()[1]->const_array(mfi);
                z_metric_arr   = cc_embed_factory.getAreaFrac()[2]->const_array(mfi);
                face_cent_x_arr  = cc_embed_factory.getFaceCent()[0]->const_array(mfi);
                face_cent_y_arr  = cc_embed_factory.getFaceCent()[1]->const_array(mfi);
                face_cent_z_arr  = cc_embed_factory.getFaceCent()[2]->const_array(mfi);
                jac_arr = cc_embed_factory.getVolFrac().const_array(mfi);
                mask_arr = phys_boundary_mask.const_array(mfi);
                eb_boundary_area_arr = cc_embed_factory.getBndryArea().const_array(mfi);
                bcent_arr = cc_embed_factory.getBndryCent().const_array(mfi);
            } else {
                x_metric_arr   = ax->const_array(mfi);
                y_metric_arr   = ay->const_array(mfi);
                z_metric_arr   = az->const_array(mfi);
                jac_arr = detJ->const_array(mfi);
            }
        } else {
            x_metric_arr   = ax->const_array(mfi);
            y_metric_arr   = ay->const_array(mfi);
            z_metric_arr   = az->const_array(mfi);
            jac_arr = detJ->const_array(mfi);
        }

        AdvectionMethod horiz_transport_kind, vert_transport_kind;
        Real    horiz_upwind_frac, vert_upwind_frac;

        Array4<Real> diff_view_x, diff_view_y, diff_view_z;
        Array4<Real> heat_flux_x_arr, heat_flux_y_arr, heat_flux_z_arr, tke_sink;
        Array4<Real> tracer1_flux_x, tracer1_flux_y, tracer1_flux_z, tracer2_flux_z;
        Array4<Real> eb_heat_flux{};

        Array4<const Real> stress13_mf, stress23_mf;

        if (l_diffusion_on) {
            if (StressXZ) { stress13_mf = StressXZ->const_array(mfi); }
            if (StressYZ) { stress23_mf = StressYZ->const_array(mfi); }
            if (l_tile_post) {
                for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
                    Box fbx = surroundingNodes(tbx,dir);
                    if (dir != 2) { fbx.grow(2,1); }
                    diff_fab_set[dir].resize(fbx, flux_comp_count, The_Async_Arena());
                }
                diff_view_x = diff_fab_set[0].array();
                diff_view_y = diff_fab_set[1].array();
                diff_view_z = diff_fab_set[2].array();
            } else {
                diff_view_x = diff_mf_x->array(mfi);
                diff_view_y = diff_mf_y->array(mfi);
                diff_view_z = diff_mf_z->array(mfi);
            }

            heat_flux_x_arr = HeatFluxX->array(mfi);
            heat_flux_y_arr = HeatFluxY->array(mfi);
            heat_flux_z_arr = HeatFluxZ->array(mfi);
            tke_sink  = TkeSinkMF->array(mfi);

            if (sfs_vapor_xflux) tracer1_flux_x = sfs_vapor_xflux->array(mfi);
            if (sfs_vapor_yflux) tracer1_flux_y = sfs_vapor_yflux->array(mfi);
            if (sfs_vapor_zflux) tracer1_flux_z = sfs_vapor_zflux->array(mfi);
            if (sfs_cloud_zflux) tracer2_flux_z = sfs_cloud_zflux->array(mfi);
        }

        if (l_diffusion_on && l_use_turbulence) {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                turbDiffusivity != nullptr,
                "atmsim_slow_rhs_post: active turbulence requires non-null turbDiffusivity");
        }
        const Array4<const Real>& visc_turb =
            l_use_turbulence ? turbDiffusivity->const_array(mfi) : Array4<const Real>{};

        for (int ivar(RhoTurbEnergy_comp); ivar<= RhoMoist1_comp; ++ivar)
        {

            if (slow_var_mask[ivar])
            {
                start_comp = ivar;
                num_comp = 1;

                if (ivar == RhoMoist1_comp) {
                    horiz_transport_kind = ac.moist_scalar_horizontal_scheme;
                     vert_transport_kind = ac.moist_scalar_vertical_scheme;
                    horiz_upwind_frac = ac.moist_scalar_horizontal_upwind_fraction;
                     vert_upwind_frac = ac.moist_scalar_vertical_upwind_fraction;

                    if (ac.use_efficient_transport){
                         horiz_transport_kind = EfficientTransportScheme(nrk,ac.moist_scalar_horizontal_scheme);
                          vert_transport_kind = EfficientTransportScheme(nrk,ac.moist_scalar_vertical_scheme);
                    }

                    num_comp = moist_state_total;
                    if (sbm_engaged) {
                        num_comp = solveConfig.sbm_probe_native_cloud_write ? 2 : 1;
                    }

                } else {
                    horiz_transport_kind = ac.dry_scalar_horizontal_scheme;
                     vert_transport_kind = ac.dry_scalar_vertical_scheme;
                    horiz_upwind_frac = ac.dry_scalar_horizontal_upwind_fraction;
                     vert_upwind_frac = ac.dry_scalar_vertical_upwind_fraction;

                    if (ac.use_efficient_transport){
                         horiz_transport_kind = EfficientTransportScheme(nrk,ac.dry_scalar_horizontal_scheme);
                          vert_transport_kind = EfficientTransportScheme(nrk,ac.dry_scalar_vertical_scheme);
                    }

                    if (ivar == RhoTracer_comp) {
                        num_comp = NTRACERS;
                    }
                }

                const int comp_group_end = start_comp + num_comp;
                for (int run_start = start_comp; run_start < comp_group_end; ) {
                    if (!dc.is_host_transported(run_start)) {
                        const int nonhost_zero_comp = run_start;
                        ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                            cell_tendency(i,j,k,nonhost_zero_comp) = zero;
                        });
                        ++run_start;
                        continue;
                    }
                    start_comp = run_start;
                    num_comp = 1;
                    while (start_comp + num_comp < comp_group_end &&
                           dc.is_host_transported(start_comp + num_comp)) {
                        ++num_comp;
                    }
                    run_start += num_comp;

                    if (( ivar != RhoTurbEnergy_comp                 ) ||
                        ((ivar == RhoTurbEnergy_comp) && l_advect_tke))
                    {
                        if (!l_embedded_terrain_cc){
                            if (sbm_engaged && ivar == RhoMoist1_comp) {
                                atmsim_sbm::require_state_write_range_allowed(
                                    true, start_comp, num_comp, atmsim_sbm::StateWriteOrigin::Advection);
                            }
                            TransportTendencyForScalars(tbx, start_comp, num_comp,
                                                   accum_xmom_arr, accum_ymom_arr, accum_zmom_arr,
                                                   upwind_x_arr, upwind_y_arr, upwind_z_arr,
                                                   working_prim, cell_tendency,
                                                   jac_arr, dxInv, mf_scale_x, mf_scale_y,
                                                   horiz_transport_kind, vert_transport_kind,
                                                   horiz_upwind_frac, vert_upwind_frac,
                                                   face_flux_arr, domain, bc_host_ptr);
                        } else {
                            if (sbm_engaged && ivar == RhoMoist1_comp) {
                                atmsim_sbm::require_state_write_range_allowed(
                                    true, start_comp, num_comp, atmsim_sbm::StateWriteOrigin::Advection);
                            }
                            BoundaryAdvectionSrcForScalars(tbx, start_comp, num_comp,
                                                     accum_xmom_arr, accum_ymom_arr, accum_zmom_arr,
                                                     working_prim, cell_tendency,
                                                     mask_arr, cell_flags_arr, x_metric_arr, y_metric_arr, z_metric_arr,
                                                     face_cent_x_arr, face_cent_y_arr, face_cent_z_arr,
                                                     jac_arr, dxInv, mf_scale_x, mf_scale_y,
                                                     horiz_transport_kind, vert_transport_kind,
                                                     horiz_upwind_frac, vert_upwind_frac,
                                                     face_flux_arr, domain, bc_host_ptr,
                                                     already_on_centroids);
                        }
                    }

                    if (l_diffusion_on)
                    {
                        Real l_vert_implicit_weight = zero;
                        if ( (ivar == RhoTurbEnergy_comp && solveConfig.run_implicit_ke_mixing(level)      ) ||
                             (ivar == RhoMoist1_comp && solveConfig.run_implicit_moisture_mixing(level)) ) {
                            l_vert_implicit_weight = solveConfig.vert_implicit_factor[level][nrk];
                        }

                        const bool split_moisture_diffusion =
                            use_physical_vessel_wall_flux && ivar == RhoMoist1_comp;
                        const int diff_call_count = split_moisture_diffusion ? moist_state_total : 1;
                        for (int moist_state_slot = 0; moist_state_slot < diff_call_count; ++moist_state_slot) {
                            const int state_comp = split_moisture_diffusion ?
                                RhoMoist1_comp + moist_state_slot : start_comp;
                            const int diff_first_comp = state_comp;
                            const int diff_comp_count = split_moisture_diffusion ? 1 : num_comp;
                            atmsim_sbm::require_state_write_range_allowed(
                                sbm_engaged, diff_first_comp, diff_comp_count,
                                atmsim_sbm::StateWriteOrigin::Diffusion);
                            const int flux_evaluator = split_moisture_diffusion ? moist_state_slot : 0;
                            AMREX_ALWAYS_ASSERT(state_comp >= 0 && state_comp < nvars);
                            AMREX_ALWAYS_ASSERT(flux_evaluator < flux_comp_count);
                            const Array4<Real> diff_slice_x = l_tile_post ? diff_fab_set[0].array(flux_evaluator)
                                                                         : diff_mf_x->array(mfi, flux_evaluator);
                            const Array4<Real> diff_slice_y = l_tile_post ? diff_fab_set[1].array(flux_evaluator)
                                                                         : diff_mf_y->array(mfi, flux_evaluator);
                            const Array4<Real> diff_slice_z = l_tile_post ? diff_fab_set[2].array(flux_evaluator)
                                                                         : diff_mf_z->array(mfi, flux_evaluator);

                        if (solveConfig.grid_kind == MeshType::GradedSpacing) {
                            ApplyScalarDiffusion_S(tbx, domain, diff_first_comp, diff_comp_count, u, v,
                                                   end_time_arr, working_prim, cell_tendency,
                                                   diff_slice_x, diff_slice_y, diff_slice_z,
                                                   stretch_dz_dev, dxInv,
                                                   mf_scale_x, mapfac_ux, mf_v_xface,
                                                   mf_scale_y, mf_u_yface, mapfac_vy,
                                                   heat_flux_x_arr, heat_flux_y_arr, heat_flux_z_arr, tracer1_flux_x, tracer1_flux_y, tracer1_flux_z,tracer2_flux_z,
                                                   visc_turb, solveConfig, level,
                                                   dev_bnd_ptr,
                                                   l_apply_sfc_fluxes_in_diffusion, FaceLayers, l_vert_implicit_weight,
                                                   l_flux_correction_diff);
                        } else if (l_fitted_terrain) {
                            ApplyScalarDiffusion_T(tbx, domain, diff_first_comp, diff_comp_count, l_sfc_rotated, u, v,
                                                   end_time_arr, working_prim, cell_tendency,
                                                   diff_slice_x, diff_slice_y, diff_slice_z,
                                                   z_node_heights, z_cc_field, x_metric_arr, y_metric_arr, z_metric_arr,
                                                   jac_arr, dxInv,
                                                   mf_scale_x, mapfac_ux, mf_v_xface,
                                                   mf_scale_y, mf_u_yface, mapfac_vy,
                                                   heat_flux_x_arr, heat_flux_y_arr, heat_flux_z_arr, tracer1_flux_x, tracer1_flux_y, tracer1_flux_z,tracer2_flux_z,
                                                   visc_turb, solveConfig, level,
                                                   dev_bnd_ptr, bc_host_ptr,
                                                   l_apply_sfc_fluxes_in_diffusion, FaceLayers, l_vert_implicit_weight,
                                                   l_flux_correction_diff);
                        } else if (l_use_cutcell) {
                            ApplyScalarDiffusion_EB(tbx, domain, diff_first_comp, diff_comp_count, u, v,
                                                    end_time_arr, working_prim, cell_tendency,
                                                    diff_slice_x, diff_slice_y, diff_slice_z,
                                                    cell_flags_arr, x_metric_arr, y_metric_arr, z_metric_arr, jac_arr,
                                                    eb_boundary_area_arr, bcent_arr,
                                                    dx, dxInv,
                                                    heat_flux_z_arr, tracer1_flux_z, tracer2_flux_z, eb_heat_flux,
                                                    visc_turb, solveConfig, level,
                                                    dev_bnd_ptr, l_apply_sfc_fluxes_in_diffusion, FaceLayers);
                        } else {
                            ApplyScalarDiffusion_N(tbx, domain, diff_first_comp, diff_comp_count, u, v,
                                                   end_time_arr, working_prim, cell_tendency,
                                                   diff_slice_x, diff_slice_y, diff_slice_z, dxInv,
                                                   mf_scale_x, mapfac_ux, mf_v_xface,
                                                   mf_scale_y, mf_u_yface, mapfac_vy,
                                                   heat_flux_x_arr, heat_flux_y_arr, heat_flux_z_arr, tracer1_flux_x, tracer1_flux_y, tracer1_flux_z, tracer2_flux_z,
                                                   visc_turb, solveConfig, level,
                                                   dev_bnd_ptr,
                                                   l_apply_sfc_fluxes_in_diffusion, FaceLayers, l_vert_implicit_weight,
                                                   l_flux_correction_diff,
                                                   (immersed_wall_zface) ? immersed_wall_zface->const_array(mfi) : Array4<const Real>{},
                                                   Array4<const Real>{},
                                                   (immersed_wall_moisture_flux) ? immersed_wall_moisture_flux->const_array(mfi) : Array4<const Real>{});
                        }
                        if (use_physical_vessel_wall_flux) {
                            atmsim_enclosure_wall_flux::apply(
                                tbx, domain, state_comp, flux_evaluator, end_time_arr, working_prim,
                                vessel_ref_state->const_array(mfi), u, v, w, cell_tendency,
                                diff_view_x, diff_view_y, diff_view_z, dxInv,
                                vessel_wall_boundary, dc.thermal_diffusivity, dc.scalar_diffusivity,
                                solveConfig.rdOverCp, chamber_setup->vapor_on, vessel_sidewall_views);
                        }
                        }
                    }
                }
            }
        }

        if (l_diffusion_on && slow_var_mask[RhoTurbEnergy_comp])
        {
            const Array4<const Real> temp_mean_arr = mean_temp_mf ? mean_temp_mf->const_array(mfi) : Array4<const Real>{};

            if (solveConfig.grid_kind == MeshType::GradedSpacing) {
                const PBLRecipSpacing_S cell_dz_inv{stretch_dz_dev.data(),
                                                      domain.smallEnd(2), domain.bigEnd(2)};
                AddTurbKinEnergySources(tbx, domain, u, v, end_time_arr, working_prim, cell_tendency,
                                 shear_sq_a, heat_flux_z_arr, tracer1_flux_z, tke_sink, stress13_mf, stress23_mf, visc_turb,
                                 solveConfig, level, temp_mean_arr, gravity_device, dev_bnd_ptr,
                                 l_apply_sfc_fluxes_in_diffusion, FaceLayers, cell_dz_inv);
            } else if (l_fitted_terrain) {
                const PBLRecipSpacing_T cell_dz_inv{z_cc_field};
                AddTurbKinEnergySources(tbx, domain, u, v, end_time_arr, working_prim, cell_tendency,
                                 shear_sq_a, heat_flux_z_arr, tracer1_flux_z, tke_sink, stress13_mf, stress23_mf, visc_turb,
                                 solveConfig, level, temp_mean_arr, gravity_device, dev_bnd_ptr,
                                 l_apply_sfc_fluxes_in_diffusion, FaceLayers, cell_dz_inv);
            } else if (!l_use_cutcell) {
                const PBLRecipSpacing_N cell_dz_inv{dxInv[2]};
                AddTurbKinEnergySources(tbx, domain, u, v, end_time_arr, working_prim, cell_tendency,
                                 shear_sq_a, heat_flux_z_arr, tracer1_flux_z, tke_sink, stress13_mf, stress23_mf, visc_turb,
                                 solveConfig, level, temp_mean_arr, gravity_device, dev_bnd_ptr,
                                 l_apply_sfc_fluxes_in_diffusion, FaceLayers, cell_dz_inv);
            }
        }

        {
        BL_PROFILE("rhs_post_8");

        const Real eps = std::numeric_limits<Real>::epsilon();

        auto const& src_cell_view = source.const_array(mfi);

        for (int ivar(RhoTurbEnergy_comp); ivar<= RhoMoist1_comp; ++ivar)
        {
            if (slow_var_mask[ivar])
            {
                start_comp = ivar;
                num_comp = 1;
                if (ivar == RhoMoist1_comp) {
                    num_comp = moist_state_total;
                    if (sbm_engaged) {
                        num_comp = 1;
                    }
                } else if (ivar == RhoTracer_comp) {
                    num_comp = NTRACERS;
                }

               if (terrain_motion_on)
               {
                    atmsim_sbm::require_state_write_range_allowed(
                        sbm_engaged, start_comp, num_comp, atmsim_sbm::StateWriteOrigin::NonNegClamp);
                    ParallelFor(tbx, num_comp,
                    [=] AMREX_GPU_DEVICE (int i, int j, int k, int nn) noexcept {
                        const int n = start_comp + nn;
                        if (!dc.is_host_transported(n)) { return; }
                        cell_tendency(i,j,k,n) += src_cell_view(i,j,k,n);
                        Real update_val = jac_arr(i,j,k) * prior_cons_arr(i,j,k,n) + dt * jac_arr(i,j,k) * cell_tendency(i,j,k,n);
                        working_cons(i,j,k,n) = update_val / jac_det_new_arr(i,j,k);
                        if (ivar == RhoTurbEnergy_comp && l_implicit_dissipation) {
                            working_cons(i,j,k,n) /= (one + dt * tke_sink(i,j,k) / amrex::max(prior_cons_arr(i,j,k,n), eps));
                        }
                    });

                } else if (l_reduced_compr && l_rk2_timestep && (nrk == 1)) {

                    atmsim_sbm::require_state_write_range_allowed(
                        sbm_engaged, start_comp, num_comp, atmsim_sbm::StateWriteOrigin::NonNegClamp);
                    ParallelFor(tbx, num_comp,
                    [=] AMREX_GPU_DEVICE (int i, int j, int k, int nn) noexcept {
                        const int n = start_comp + nn;
                        if (!dc.is_host_transported(n)) { return; }
                        cell_tendency(i,j,k,n) += src_cell_view(i,j,k,n);

                        Real cons_stage_delta = working_cons(i,j,k,n) - prior_cons_arr(i,j,k,n);

                        working_cons(i,j,k,n) = prior_cons_arr(i,j,k,n) + half_value * (cons_stage_delta + dt * cell_tendency(i,j,k,n));

                        if (ivar == RhoTurbEnergy_comp && l_implicit_dissipation) {
                            working_cons(i,j,k,n) /= (one + half_value * dt * tke_sink(i,j,k) / amrex::max(prior_cons_arr(i,j,k,n), eps));
                        }
                    });

                } else {

                    atmsim_sbm::require_state_write_range_allowed(
                        sbm_engaged, start_comp, num_comp, atmsim_sbm::StateWriteOrigin::NonNegClamp);
                    ParallelFor(tbx, num_comp,
                    [=] AMREX_GPU_DEVICE (int i, int j, int k, int nn) noexcept {
                        const int n = start_comp + nn;
                        if (!dc.is_host_transported(n)) { return; }
                        cell_tendency(i,j,k,n) += src_cell_view(i,j,k,n);
                        working_cons(i,j,k,n) = prior_cons_arr(i,j,k,n) + dt * cell_tendency(i,j,k,n);
                        if (ivar == RhoTurbEnergy_comp && l_implicit_dissipation) {
                            working_cons(i,j,k,n) /= (one + dt * tke_sink(i,j,k) / amrex::max(prior_cons_arr(i,j,k,n), eps));
                        }
                    });

                }

            }
        }

        if (immersed_wall_tke_target && solveConfig.immersed_wall_tke_time_factor <= one && slow_var_mask[RhoTurbEnergy_comp]) {
            const Array4<const Real>& kt = immersed_wall_tke_target->const_array(mfi);
            ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                if (kt(i,j,k) >= zero) {
                    working_cons(i,j,k,RhoTurbEnergy_comp) = working_cons(i,j,k,ConsDensity_comp) * kt(i,j,k);
                }
            });
        }

        if (l_fixed_energy_surf && slow_var_mask[RhoTurbEnergy_comp]) {
            const int klo = domain.smallEnd(2);
            if (tbx.smallEnd(2) <= klo && tbx.bigEnd(2) >= klo) {
                ParallelFor(makeSlab(tbx,2,klo), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    working_cons(i,j,k,RhoTurbEnergy_comp) = working_cons(i,j,k,ConsDensity_comp) *
                        ( prior_cons_arr(i,j,k,RhoTurbEnergy_comp) / prior_cons_arr(i,j,k,ConsDensity_comp) );
                });
            }
        }
        }

        {
        BL_PROFILE("rhs_post_10");
        if (l_flux_corr) {
            int reflux_lo_comp = RhoPotTemp_comp + 1;
            int  reflux_comp_count = nvars - reflux_lo_comp;
            if (level < finest_level) {
                fr_as_crse->CrseAdd(mfi,
                    {{AMREX_D_DECL(&(flux[0]), &(flux[1]), &(flux[2]))}},
                    dx, l_flux_corr_dt, reflux_lo_comp, reflux_lo_comp, reflux_comp_count, RunOn::Device);
            }
            if (level > 0) {
                fr_as_fine->FineAdd(mfi,
                    {{AMREX_D_DECL(&(flux[0]), &(flux[1]), &(flux[2]))}},
                    dx, l_flux_corr_dt, reflux_lo_comp, reflux_lo_comp, reflux_comp_count, RunOn::Device);
            }

            Gpu::streamSynchronize();

        }
        }
      }
    }

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(S_data[InteriorVarIds::cons],TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box tbx = mfi.tilebox();

        const Array4<const Real> & prior_cons_arr  = S_old[InteriorVarIds::cons].const_array(mfi);

        const Array4<      Real> & end_time_arr  = S_new[InteriorVarIds::cons].array(mfi);
        const Array4<      Real> & end_xmom_arr  = S_new[InteriorVarIds::xmom].array(mfi);
        const Array4<      Real> & end_ymom_arr  = S_new[InteriorVarIds::ymom].array(mfi);
        const Array4<      Real> & end_zmom_arr  = S_new[InteriorVarIds::zmom].array(mfi);

        const Array4<const Real> & working_cons  = S_data[InteriorVarIds::cons].const_array(mfi);
        const Array4<const Real> & working_xmom  = S_data[InteriorVarIds::xmom].const_array(mfi);
        const Array4<const Real> & working_ymom  = S_data[InteriorVarIds::ymom].const_array(mfi);
        const Array4<const Real> & working_zmom  = S_data[InteriorVarIds::zmom].const_array(mfi);

        const Array4<const Real>& blank_cell_arr = (terrain_mask_mf) ? terrain_mask_mf->const_array(mfi) :
                                                                Array4<const Real>{};
        const Array4<const Real>& blank_xface_arr = (mf_blank_xface) ? mf_blank_xface->const_array(mfi) :
                                                                              Array4<const Real>{};
        const Array4<const Real>& blank_yface_arr = (mf_blank_yface) ? mf_blank_yface->const_array(mfi) :
                                                                              Array4<const Real>{};
        const Array4<const Real>& blank_zface_arr = (mf_blank_zface) ? mf_blank_zface->const_array(mfi) :
                                                                              Array4<const Real>{};


        {
        BL_PROFILE("rhs_post_9");
        int   cons_ncomp_total = S_data[InteriorVarIds::cons].nComp();
        ParallelFor(tbx, cons_ncomp_total,
        [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept {
            end_time_arr(i,j,k,n)  = working_cons(i,j,k,n);
        });
        }

        Box x_nodal_tile = mfi.nodaltilebox(0);
        Box y_nodal_tile = mfi.nodaltilebox(1);
        Box z_nodal_tile = mfi.nodaltilebox(2);

        {
        BL_PROFILE("rhs_post_10()");
        if (l_reduced_compr && terrain_mask_mf) {
            const bool l_zero_blanked_mom = !solveConfig.immersed_drag_in_projection(level);
            ParallelFor(x_nodal_tile, y_nodal_tile, z_nodal_tile,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                Real blank_value = (blank_xface_arr) ? blank_xface_arr(i, j, k) :
                               half_value * (blank_cell_arr(i, j, k) + blank_cell_arr(i-1, j, k));
                if (l_zero_blanked_mom && blank_value == one) {
                    end_xmom_arr(i,j,k) = zero;
                } else {
                    end_xmom_arr(i,j,k) = working_xmom(i,j,k);
                }
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                Real blank_value = (blank_yface_arr) ? blank_yface_arr(i, j, k) :
                               half_value * (blank_cell_arr(i, j, k) + blank_cell_arr(i, j-1, k));
                if (l_zero_blanked_mom && blank_value == one) {
                    end_ymom_arr(i,j,k) = zero;
                } else {
                    end_ymom_arr(i,j,k) = working_ymom(i,j,k);
                }
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                Real blank_value = (blank_zface_arr) ? blank_zface_arr(i, j, k) :
                               half_value * (blank_cell_arr(i, j, k) + blank_cell_arr(i, j, k-1));
                if (l_zero_blanked_mom && blank_value == one) {
                    end_zmom_arr(i,j,k) = zero;
                } else {
                    end_zmom_arr(i,j,k) = working_zmom(i,j,k);
                }
            });
            const int l_comp_count = S_data[InteriorVarIds::cons].nComp();
            const int l_moist_lo  = solveConfig.immersed_fraction_stress ? RhoMoist1_comp : l_comp_count;
            const DiffusionSettings l_diffusion_settings = solveConfig.diffusionSettings;
            ParallelFor(tbx,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                Real blank_value       = blank_cell_arr(i, j, k  );
                if (blank_value == one) {
                    end_time_arr(i, j, k, ConsDensity_comp)      = prior_cons_arr(i, j, k, ConsDensity_comp);
                    end_time_arr(i, j, k, RhoPotTemp_comp) = prior_cons_arr(i, j, k, RhoPotTemp_comp);
                    for (int n = l_moist_lo; n < l_comp_count; ++n) {
                        if (l_diffusion_settings.is_host_transported(n)) {
                            end_time_arr(i, j, k, n) = prior_cons_arr(i, j, k, n);
                        }
                    }
                }
            });
        } else {
            ParallelFor(x_nodal_tile, y_nodal_tile, z_nodal_tile,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                end_xmom_arr(i,j,k) = working_xmom(i,j,k);
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                end_ymom_arr(i,j,k) = working_ymom(i,j,k);
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                end_zmom_arr(i,j,k) = working_zmom(i,j,k);
            });
        }
        }
    }
    if (stage_budget_tracker && l_diffusion_on && n_micro_vars > 0) {
        bool use_trap_rule = (!l_reduced_compr || l_rk2_timestep);
        for (int moist_state_slot = 0; moist_state_slot < n_micro_vars; ++moist_state_slot) {
            MultiFab moist_flux_x(*diff_mf_x, make_alias, moist_state_slot, 1);
            MultiFab moist_flux_y(*diff_mf_y, make_alias, moist_state_slot, 1);
            MultiFab moist_flux_z(*diff_mf_z, make_alias, moist_state_slot, 1);
            stage_budget_tracker->record_stage_flux(
                moist_state_slot == 0 ? ScalarBudgetLedger::VaporDensity : ScalarBudgetLedger::CloudDensity,
                nrk, static_cast<Real>(implicit_timestep), moist_flux_x, moist_flux_y, moist_flux_z, geom,
                0, use_trap_rule);
        }
    }
}
