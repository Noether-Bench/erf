#include <AMReX_BC_TYPES.H>
#include <AMReX_TimeIntegrator.H>

#include <ATMSIM.H>
#include <ATMSIM_MultirateStepper.H>
#include <AtmSim_EddyViscosity.H>
#include <ATMSIM_STATE_LAW.H>
#include <ATMSIM_TerrainGeometry.H>
#include <AtmSim_Diffusion.H>
#include <AtmSim_NativeScalarDiffusion.H>
#include <ATMSIM_HorizontalTiles.H>
#include <cstdio>
#include <string>
#include <ATMSIM_Utils.H>
#include <AtmSim_EmbBoundRedistribute.H>
#include <AtmSim_PlaneAverage.H>
#include <AtmSim_CanopyBiophysics.H>
#include <ATMSIM_BinMicroOwnership.H>
#include "Microphysics/SBM/ATMSIM_SBMSpectralDriver.H"

using namespace amrex;


void ATMSIM::advance_dynamics (int level,
                          Vector<MultiFab>& dycore_state_old,
                          Vector<MultiFab>& dycore_state_new,
                          MultiFab& xvel_prev, MultiFab& yvel_prev, MultiFab& zvel_prev,
                          MultiFab& xvel_next, MultiFab& yvel_next, MultiFab& zvel_next,
                          MultiFab&   center_source, MultiFab& xmom_forcing,
                          MultiFab& ymom_forcing, MultiFab& zmom_forcing,
                          MultiFab& buoy_force,
                          const Geometry fine_geom,
                          const double advance_timestep, const double old_time)
{
    BL_PROFILE_VAR("atmsim_advance_dynamics()",atmsim_advance_dynamics);

    const Box& domain = fine_geom.Domain();

    const bool wraps_z = solveConfig.dycore_z_periodic_at(fine_geom.isPeriodic(2), level);

    if (chamber_budget_tracker) {
        chamber_budget_tracker->set_baseline_state(dycore_state_old[InteriorVarIds::cons], fine_geom, 0, old_time);
    }

    DiffusionSettings dc    = solveConfig.diffusionSettings;
    TurbulenceConfig tc    = solveConfig.turbSettings[level];

    MultiFab hydrostatic_density (background_state[level], make_alias, ReferenceProfile::base_density_comp , 1);
    MultiFab hydrostatic_pressure (background_state[level], make_alias, ReferenceProfile::pbase_comp , 1);

    MultiFab* r0  = &hydrostatic_density;
    MultiFab* p0  = &hydrostatic_pressure;

    auto matches_level_grids = [&] (const std::unique_ptr<MultiFab>& src, bool spatial) {
        const MultiFab& cons = dycore_state_old[InteriorVarIds::cons];
        if (!src || src->size() != cons.size() || !(src->DistributionMap() == cons.DistributionMap())) {
            return false;
        }
        if (spatial) { return src->boxArray() == cons.boxArray(); }
        for (int i = 0; i < cons.size(); ++i) {
            const Box& bs = src->boxArray()[i];
            const Box& bc = cons.boxArray()[i];
            if (bs.smallEnd(2) != bc.smallEnd(2) || bs.bigEnd(2) != bc.bigEnd(2)) { return false; }
        }
        return true;
    };
    if (solveConfig.user_rhotheta_forcing) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(matches_level_grids(rhotheta_forcing[level], solveConfig.spatial_rhotheta_source),
                                         "user_spec masstheta forcing is not built on this level's grids");
    }
    if (solveConfig.user_moisture_forcing) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(matches_level_grids(rhoqt_forcing[level], solveConfig.spatial_moisture_source),
                                         "user_spec humidity_in forcing is not built on this level's grids");
    }
    if (solveConfig.user_w_subsidence) {
        const Long domlen = domain.length(2) + 1;
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(host_subsidence_w[level].size() == domlen &&
                                         d_subsidence_w[level].size() == static_cast<std::size_t>(domlen),
                                         "user_spec w subsidence profile is not built on this level");
    }

    MultiFab* rho_theta_src_ptr = solveConfig.user_rhotheta_forcing ? rhotheta_forcing[level].get() : nullptr;
    MultiFab* moisture_src_ptr    = solveConfig.user_moisture_forcing ? rhoqt_forcing[level].get()   : nullptr;
    Real* dptr_zvel_base_sub        = solveConfig.user_w_subsidence     ? d_subsidence_w[level].data()     : nullptr;


    Vector<Real*> d_damp_target_ptrs_at_lev;
    d_damp_target_ptrs_at_lev.resize(RelaxComp::nvars);
    d_damp_target_ptrs_at_lev[RelaxComp::xvel_base]     = solveConfig.dampingSettings.damp_x_velocity   ? d_rayleigh_profiles[level][RelaxComp::xvel_base].data() : nullptr;
    d_damp_target_ptrs_at_lev[RelaxComp::yvel_base]     = solveConfig.dampingSettings.damp_y_velocity   ? d_rayleigh_profiles[level][RelaxComp::yvel_base].data() : nullptr;
    d_damp_target_ptrs_at_lev[RelaxComp::w_bar_prof]     = solveConfig.dampingSettings.damp_z_velocity   ? d_rayleigh_profiles[level][RelaxComp::w_bar_prof].data() : nullptr;
    d_damp_target_ptrs_at_lev[RelaxComp::theta_bar_rayl] = solveConfig.dampingSettings.damp_temperature   ? d_rayleigh_profiles[level][RelaxComp::theta_bar_rayl].data() : nullptr;

    bool use_sponge_layer =
       (solveConfig.dampingSettings.damp_x_velocity ||solveConfig.dampingSettings.damp_y_velocity ||
        solveConfig.dampingSettings.damp_z_velocity ||solveConfig.dampingSettings.damp_temperature);
    Real* d_damp_weight_at_lev      = (use_sponge_layer)  ? d_sinesq_profiles[level].data() : nullptr;
    Real* d_damp_weight_stag_at_lev = (use_sponge_layer)  ? d_sinesq_staggered_profiles[level].data() : nullptr;

    Vector<Real*> device_sponge_pointers_at_lev;
    if (SpongeSettings::sponge_mode == AbsorberKind::Sponge_File)
    {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(d_sponge_profiles[level].size() == Absorb_zone::sponge_field_count,
                                         "sponge_file profiles were not set up at this level");
        device_sponge_pointers_at_lev.resize(Absorb_zone::sponge_field_count);
        device_sponge_pointers_at_lev[Absorb_zone::mean_u_sponge]  =  d_sponge_profiles[level][Absorb_zone::mean_u_sponge].data();
        device_sponge_pointers_at_lev[Absorb_zone::mean_v_sponge]  =  d_sponge_profiles[level][Absorb_zone::mean_v_sponge].data();
    }

    bool uses_fitted_terrain = (solveConfig.grid_kind != MeshType::UniformSpacing);
    bool l_use_eddy_visc   = tc.use_eddy_diffusivity;
    bool l_diffusion_on    = ( (dc.transport_coeff_mode != TransportCoeffMode::None) ||
                           l_use_eddy_visc );

    const bool use_SurfaceModel = (m_SurfaceLayer[Orientation(Direction::z, Orientation::low)] != nullptr);
    const MultiFab* z_0      = (use_SurfaceModel) ? m_SurfaceLayer[Orientation(Direction::z, Orientation::low)]->get_rough(level) : nullptr;

    const bool use_sounding_nudge = solveConfig.relax_from_input_sounding;
    const bool vapor_on = (solveConfig.moist_physics_kind != MoistureScheme::None);
    const bool use_lsforce = solveConfig.synoptic_forcing;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        solveConfig.moist_physics_kind != MoistureScheme::SBM || (!use_lsforce && !use_sounding_nudge),
        "SBM M3 does not support large-scale subsidence or snd_profile nudging");

    const BoxArray& ba            = dycore_state_old[InteriorVarIds::cons].boxArray();
    const BoxArray& z_face_boxes          = zvel_prev.boxArray();
    const DistributionMapping& dm = dycore_state_old[InteriorVarIds::cons].DistributionMap();

    int n_primitive = dycore_state_old[InteriorVarIds::cons].nComp() - 1;

    MultiFab    primitive_state  (ba  , dm, n_primitive,          dycore_state_old[InteriorVarIds::cons].nGrowVect());
    MultiFab  pi_rk  (ba  , dm,        1,          1);
    MultiFab fast_terms(z_face_boxes, dm,        6,          0);

    const bool l_use_p_stage_buffer = (solveConfig.terrain_mode == TerrainKind::DeformingMesh &&
                                 solveConfig.stepping_scheme[level] == IntegratorKind::Split_Implicit);
    MultiFab   stage_pressure;
    if (l_use_p_stage_buffer) {
        stage_pressure.define(ba, dm, 1, 1);
    }

    MultiFab* turbDiffusivity = turbDiffusivity_lev[level].get();
    MultiFab* StrainRateSq    = strain_sq_lev[level].get();

    bool use_embedded_body_forcing = (solveConfig.terrain_mode == TerrainKind::BodyForcing ||
                                  solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing);

    Table1D<Real> dptr_density_plane, dptr_theta_plane, dptr_vapor_mix_plane;
    TableData<Real, 1> density_plane_tab, theta_plane_tab,  vapor_mix_plane_tab;

    Table1D<Real> device_u_plane, dptr_yvel_plane;
    TableData<Real, 1> xvel_plane_tab, yvel_plane_tab;
    if (use_sounding_nudge || use_embedded_body_forcing)
    {
        IntVect ng_c(dycore_state_old[InteriorVarIds::cons].nGrowVect()); ng_c[2] = 1;
        int ncomp = (solveConfig.moist_physics_kind == MoistureScheme::None) ? 2 : RhoMoist2_comp;
        MultiFab cons(dycore_state_old[InteriorVarIds::cons], make_alias, 0, ncomp);

        if (use_embedded_body_forcing) {
            AMREX_ALWAYS_ASSERT(solveConfig.average_plane_axis == 2);
        }

        PlaneMeanReducer cons_plane_mean(&cons, fine_geom, solveConfig.average_plane_axis, ng_c);
        cons_plane_mean.do_plane_averages(AxisZ(), cons_plane_mean.field());

        int ncell = cons_plane_mean.profile_cell_count();

        Gpu::HostVector<    Real> density_plane_h(ncell);
        Gpu::DeviceVector<  Real> density_plane_d(ncell);
        Gpu::HostVector<    Real> theta_plane_h(ncell);
        Gpu::DeviceVector<  Real> theta_plane_d(ncell);

        cons_plane_mean.mean_profile(ConsDensity_comp, density_plane_h);
        cons_plane_mean.mean_profile(RhoPotTemp_comp, theta_plane_h);

        Gpu::copy(Gpu::hostToDevice, density_plane_h.begin(), density_plane_h.end(), density_plane_d.begin());
        Gpu::copy(Gpu::hostToDevice, theta_plane_h.begin(), theta_plane_h.end(), theta_plane_d.begin());

        Real* dptr_density = density_plane_d.data();
        Real* dptr_theta = theta_plane_d.data();

        Box padded_domain  = domain; padded_domain.grow(2,ng_c[2]);
        int offset = ng_c[2];

        if (use_embedded_body_forcing && !use_sounding_nudge) {
            dptr_density_plane = density_plane_avg[level].table();
            dptr_theta_plane = temp_horiz_mean[level].table();
        } else {
            density_plane_tab.resize({padded_domain.smallEnd(2)}, {padded_domain.bigEnd(2)});
            theta_plane_tab.resize({padded_domain.smallEnd(2)}, {padded_domain.bigEnd(2)});
            dptr_density_plane = density_plane_tab.table();
            dptr_theta_plane = theta_plane_tab.table();
        }

        ParallelFor(ncell, [=] AMREX_GPU_DEVICE (int k) noexcept
        {
            dptr_density_plane(k-offset) = dptr_density[k];
            dptr_theta_plane(k-offset) = dptr_theta[k];
        });

        if (use_sounding_nudge) {
            if (solveConfig.moist_physics_kind != MoistureScheme::None)
            {
                Gpu::HostVector<  Real> vapor_mix_plane_h(ncell), cloud_mix_plane_h(ncell);
                Gpu::DeviceVector<Real> vapor_mix_plane_d(ncell), cloud_mix_plane_d(ncell);

                cons_plane_mean.mean_profile(RhoMoist1_comp, vapor_mix_plane_h);
                Gpu::copy(Gpu::hostToDevice, vapor_mix_plane_h.begin(), vapor_mix_plane_h.end(), vapor_mix_plane_d.begin());

                Real* dptr_vapor_mix = vapor_mix_plane_d.data();
                vapor_mix_plane_tab.resize({padded_domain.smallEnd(2)}, {padded_domain.bigEnd(2)});
                dptr_vapor_mix_plane = vapor_mix_plane_tab.table();
                ParallelFor(ncell, [=] AMREX_GPU_DEVICE (int k) noexcept
                {
                    dptr_vapor_mix_plane(k-offset) = dptr_vapor_mix[k];
                });
            }
            if (solveConfig.relax_u || use_lsforce) {
                IntVect xmom_grow_vect = xvel_prev.nGrowVect(); xmom_grow_vect[2] = 1;
                IntVect ymom_grow_vect = yvel_prev.nGrowVect(); ymom_grow_vect[2] = 1;

                PlaneMeanReducer uvel_mean(&(xvel_prev), fine_geom, solveConfig.average_plane_axis, xmom_grow_vect);
                PlaneMeanReducer vvel_mean(&(yvel_prev), fine_geom, solveConfig.average_plane_axis, ymom_grow_vect);

                uvel_mean.do_plane_averages(AxisZ(), uvel_mean.field());
                vvel_mean.do_plane_averages(AxisZ(), vvel_mean.field());

                int xvel_ncell = uvel_mean.profile_cell_count();
                int yvel_ncell = vvel_mean.profile_cell_count();
                Gpu::HostVector<    Real> xvel_plane_h(xvel_ncell), yvel_plane_h(yvel_ncell);
                Gpu::DeviceVector<  Real> xvel_plane_d(xvel_ncell), yvel_plane_d(yvel_ncell);

                uvel_mean.mean_profile(0, xvel_plane_h);
                vvel_mean.mean_profile(0, yvel_plane_h);

                Gpu::copy(Gpu::hostToDevice, xvel_plane_h.begin(), xvel_plane_h.end(), xvel_plane_d.begin());
                Gpu::copy(Gpu::hostToDevice, yvel_plane_h.begin(), yvel_plane_h.end(), yvel_plane_d.begin());

                Real* dptr_xvel = xvel_plane_d.data();
                Real* dptr_yvel = yvel_plane_d.data();

                Box xvel_domain = domain; xvel_domain.grow(2,xmom_grow_vect[2]);
                Box yvel_domain = domain; yvel_domain.grow(2,ymom_grow_vect[2]);
                xvel_plane_tab.resize({xvel_domain.smallEnd(2)}, {xvel_domain.bigEnd(2)});
                yvel_plane_tab.resize({yvel_domain.smallEnd(2)}, {yvel_domain.bigEnd(2)});

                int xvel_offset = xmom_grow_vect[2];
                device_u_plane = xvel_plane_tab.table();
                ParallelFor(xvel_ncell, [=] AMREX_GPU_DEVICE (int k) noexcept
                {
                    device_u_plane(k-xvel_offset) = dptr_xvel[k];
                });

                int plane_index_shift = ymom_grow_vect[2];
                dptr_yvel_plane = yvel_plane_tab.table();
                ParallelFor(yvel_ncell, [=] AMREX_GPU_DEVICE (int k) noexcept
                {
                    dptr_yvel_plane(k-plane_index_shift) = dptr_yvel[k];
                });
            }
        }

        if (use_embedded_body_forcing && use_sounding_nudge) {
            Table1D<Real> rho_plane_avg_view = density_plane_avg[level].table();
            Table1D<Real> theta_plane_avg_view = temp_horiz_mean[level].table();

            ParallelFor(ncell, [=] AMREX_GPU_DEVICE (int k) noexcept
            {
                rho_plane_avg_view(k-offset) = dptr_density_plane(k-offset);
                theta_plane_avg_view(k-offset) = dptr_theta_plane(k-offset);
            });
        }
    }

    if (use_lsforce) {
        lsforce_data[level]->setVal(0.0);

        const LsForceData& lsforce_lev = lsforce_at_level(level);

        int time_idx_curr = 0;
        int time_idx_next = 0;
        amrex::Real weight_curr = 1.0;
        amrex::Real weight_next = 0.0;

        lsforce_lev.locate_time_weights(old_time, time_idx_curr, time_idx_next, weight_curr, weight_next);


        const Real* theta_lsforce_n   = lsforce_lev.t_int_lsforce_d[time_idx_curr].dataPtr();
        const Real* theta_lsforce_np1 = lsforce_lev.t_int_lsforce_d[time_idx_next].dataPtr();
        const Real* vapor_lsforce_n   = lsforce_lev.q_int_lsforce_d[time_idx_curr].dataPtr();
        const Real* vapor_lsforce_np1 = lsforce_lev.q_int_lsforce_d[time_idx_next].dataPtr();
        const Real* w_lsforce_n   = lsforce_lev.w_int_lsforce_d[time_idx_curr].dataPtr();
        const Real* w_lsforce_np1 = lsforce_lev.w_int_lsforce_d[time_idx_next].dataPtr();

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        {
        for ( MFIter mfi(dycore_state_old[InteriorVarIds::cons],TileXYOnly()); mfi.isValid(); ++mfi)
        {
            Box bx  = mfi.tilebox();
            const Array4<Real>& cell_values = dycore_state_old[InteriorVarIds::cons].array(mfi);
            const Array4<Real>& lsforce_arr = lsforce_data[level]->array(mfi);
            Real invSpacingZ = fine_geom.InvCellSize(2);
            const int kmin = domain.smallEnd(2) + 1;
            const int kmax = domain.bigEnd(2) - 1;
            const Array4<const Real>& center_height_arr = (uses_fitted_terrain) ? z_phys_center[level]->const_array(mfi) : Array4<Real>{};

            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                amrex::Real theta_forcing = weight_curr*theta_lsforce_n[k] + weight_next*theta_lsforce_np1[k];
                amrex::Real vapor_forcing = weight_curr*vapor_lsforce_n[k] + weight_next*vapor_lsforce_np1[k];
                amrex::Real subs_rate_w  = weight_curr*w_lsforce_n[k] + weight_next*w_lsforce_np1[k];

                lsforce_arr(i, j, k, 0) = theta_forcing;
                lsforce_arr(i, j, k, 1) = vapor_forcing;
                lsforce_arr(i, j, k, 2) = subs_rate_w;

                lsforce_arr(i, j, k, 3) = theta_forcing;
                lsforce_arr(i, j, k, 4) = vapor_forcing;

                if (k >= kmin && k <= kmax) {
                    int k1, k2;
                    amrex::Real rdz;
                    if (subs_rate_w >= 0.0)
                    {
                        k1 = k;
                        k2 = k-1;
                    } else {
                        k1 = k+1;
                        k2 = k;
                    }
                    rdz = (center_height_arr) ? 1.0 / (center_height_arr(i,j,k1) - center_height_arr(i,j,k2)) : invSpacingZ;
                    rdz *= subs_rate_w;

                    amrex::Real theta_vtend = -rdz * ( (cell_values(i, j, k1, RhoPotTemp_comp) / cell_values(i, j, k1, ConsDensity_comp)) - (cell_values(i, j, k2, RhoPotTemp_comp) / cell_values(i, j, k2, ConsDensity_comp)));
                    amrex::Real vapor_vtend = zero, cloud_vtend = zero;
                    if (vapor_on) {
                        vapor_vtend = -rdz * ( (cell_values(i, j, k1, RhoMoist1_comp) / cell_values(i, j, k1, ConsDensity_comp)) - (cell_values(i, j, k2, RhoMoist1_comp) / cell_values(i, j, k2, ConsDensity_comp)));
                        cloud_vtend = -rdz * ( (cell_values(i, j, k1, RhoMoist2_comp) / cell_values(i, j, k1, ConsDensity_comp)) - (cell_values(i, j, k2, RhoMoist2_comp) / cell_values(i, j, k2, ConsDensity_comp)));
                    }

                    lsforce_arr(i, j, k, 0) += theta_vtend;
                    lsforce_arr(i, j, k, 1) += vapor_vtend;

                    lsforce_arr(i, j, k, 5) = theta_vtend;
                    lsforce_arr(i, j, k, 6) = vapor_vtend;
                    lsforce_arr(i, j, k, 7) = cloud_vtend;
                }
            });

            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                cell_values(i, j, k, RhoPotTemp_comp) += cell_values(i, j, k, ConsDensity_comp) * lsforce_arr(i, j, k, 0) * advance_timestep;
                if (vapor_on) {
                    cell_values(i, j, k, RhoMoist1_comp) = max(Real(0), cell_values(i, j, k, RhoMoist1_comp) + cell_values(i, j, k, ConsDensity_comp) * lsforce_arr(i, j, k, 1) * Real(advance_timestep));
                    cell_values(i, j, k, RhoMoist2_comp) += cell_values(i, j, k, ConsDensity_comp) * lsforce_arr(i, j, k, 7) * advance_timestep;
                }
            });
        }
        }
    }

    if (use_sounding_nudge) {
        nudging_ref_fields[level]->setVal(0.0);

        const InputProfileData& snd = snd_profile_lev(level);

        int time_idx_n    = 0;
        int time_idx_np1  = 0;
        Real interp_weight_n   = Real(1.0);
        Real interp_weight_np1 = Real(0.0);
        Real relax_rate = Real(1.0) / snd.nudging_timescale;

        int n_profile_times = snd.input_profile_time.size();

        for (int nt = 1; nt < n_profile_times; nt++) {
            if (old_time > snd.input_profile_time[nt]) time_idx_n = nt;
        }
        if (time_idx_n == n_profile_times-1) {
            time_idx_np1 = time_idx_n;
        } else {
            time_idx_np1 = time_idx_n+1;
            interp_weight_np1 = (old_time                                           - snd.input_profile_time[time_idx_n]) /
                        (snd.input_profile_time[time_idx_np1] - snd.input_profile_time[time_idx_n]);
            interp_weight_n   = Real(1.0) - interp_weight_np1;
        }

        const Real* theta_sounding_n   = snd.theta_inp_profile_d[time_idx_n].dataPtr() + 1;
        const Real* theta_sounding_np1 = snd.theta_inp_profile_d[time_idx_np1].dataPtr() + 1;
        const Real* vapor_sounding_n   = snd.qv_inp_profile_d[time_idx_n].dataPtr() + 1;
        const Real* vapor_sounding_np1 = snd.qv_inp_profile_d[time_idx_np1].dataPtr() + 1;

        const int n  = RhoPotTemp_comp;
        const int nq  = RhoMoist1_comp;

        const Real theta_nudge_zlo = solveConfig.relax_t_z1;
        const Real theta_nudge_zhi = solveConfig.relax_t_z2;

        const bool use_theta_nudge   = solveConfig.relax_t;

        const Real vapor_nudge_zlo = solveConfig.relax_q_z1;
        const Real vapor_nudge_zhi = solveConfig.relax_q_z2;

        const bool use_vapor_nudge = solveConfig.relax_q;

        const Real nudge_zlo = solveConfig.relax_u_z1;
        const Real nudge_zhi = solveConfig.relax_u_z2;

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        {
        for ( MFIter mfi(dycore_state_old[InteriorVarIds::cons],TileXYOnly()); mfi.isValid(); ++mfi)
        {
            Box bx = mfi.tilebox();
            const Array4<Real>& cell_values  = dycore_state_old[InteriorVarIds::cons].array(mfi);
            const Array4<const Real>& center_height_arr = (uses_fitted_terrain) ? z_phys_center[level]->const_array(mfi) : Array4<Real>{};
            const Array4<Real>& nudge_rate_arr = nudging_ref_fields[level]->array(mfi);
            Real zlo = fine_geom.ProbLo(2);
            Real dz = fine_geom.CellSize(2);

            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                Real z = (center_height_arr) ? center_height_arr(i,j,k) : zlo + (k+0.5)*dz;


                if (use_theta_nudge && z >= theta_nudge_zlo && z <= theta_nudge_zhi) {
                    Real relax_on = (interp_weight_n*theta_sounding_n[k] + interp_weight_np1*theta_sounding_np1[k]) - (dptr_theta_plane(k)/dptr_density_plane(k));
                    nudge_rate_arr(i, j, k, 0) = relax_on * relax_rate;
                    cell_values(i, j, k, n) += relax_on * dptr_density_plane(k) * relax_rate * advance_timestep;
                }

                if (vapor_on && use_vapor_nudge && z >= vapor_nudge_zlo && z <= vapor_nudge_zhi) {
                    Real relax_on = (interp_weight_n*vapor_sounding_n[k] + interp_weight_np1*vapor_sounding_np1[k]) - (dptr_vapor_mix_plane(k)/dptr_density_plane(k));
                    nudge_rate_arr(i, j, k, 1) = relax_on * relax_rate;
                    cell_values(i, j, k, nq) += relax_on * dptr_density_plane(k) * relax_rate * advance_timestep;
                }
            });

            if (solveConfig.relax_u || use_lsforce) {
                Real wind_coeff_n = interp_weight_n;
                Real wind_coeff_np1 = interp_weight_np1;
                Real tau = relax_rate;
                const Real *xvel_nudge_n, *xvel_nudge_np1, *yvel_nudge_n, *yvel_nudge_np1;
                if (!use_lsforce)
                {
                    xvel_nudge_n = snd.U_inp_profile_d[time_idx_n].dataPtr() + 1;
                    xvel_nudge_np1 = snd.U_inp_profile_d[time_idx_np1].dataPtr() + 1;
                    yvel_nudge_n  = snd.V_inp_profile_d[time_idx_n].dataPtr() + 1;
                    yvel_nudge_np1 = snd.V_inp_profile_d[time_idx_np1].dataPtr() + 1;
                } else {
                    int time_idx_curr = 0;
                    int time_idx_next = 0;
                    wind_coeff_n = 1.0;
                    wind_coeff_np1 = 0.0;
                    const LsForceData& lsforce_uv = lsforce_at_level(level);
                    tau = 1.0 / lsforce_uv.tau_lsforce;

                    lsforce_uv.locate_time_weights(old_time, time_idx_curr, time_idx_next, wind_coeff_n, wind_coeff_np1);
                    xvel_nudge_n   = lsforce_uv.u_int_lsforce_d[time_idx_curr].dataPtr();
                    xvel_nudge_np1 = lsforce_uv.u_int_lsforce_d[time_idx_next].dataPtr();
                    yvel_nudge_n   = lsforce_uv.v_int_lsforce_d[time_idx_curr].dataPtr();
                    yvel_nudge_np1 = lsforce_uv.v_int_lsforce_d[time_idx_next].dataPtr();
                }

                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    Real z = (center_height_arr) ? center_height_arr(i,j,k) : zlo + (k+0.5)*dz;
                    if (use_lsforce || (z >= nudge_zlo && z <= nudge_zhi)) {
                        Real xvel_nudge_term = -(device_u_plane(k) - (wind_coeff_n*xvel_nudge_n[k] + wind_coeff_np1*xvel_nudge_np1[k]));
                        xvel_nudge_term *= tau;

                        Real yvel_nudge_term = -(dptr_yvel_plane(k) - (wind_coeff_n*yvel_nudge_n[k] + wind_coeff_np1*yvel_nudge_np1[k]));
                        yvel_nudge_term *= tau;

                        nudge_rate_arr(i, j, k, 2) = xvel_nudge_term;
                        nudge_rate_arr(i, j, k, 3) = yvel_nudge_term;
                    }
                });
            }
        }
        }
    }

    {
    BL_PROFILE("atmsim_advance_strain");
    if (l_diffusion_on) {

        const BCRec* bc_host_ptr = domain_bc_records.data();
        const GpuArray<Real, AMREX_SPACEDIM> dxInv = fine_geom.InvCellSizeArray();

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for ( MFIter mfi(dycore_state_new[InteriorVarIds::cons],TileXYOnly()); mfi.isValid(); ++mfi)
        {
            Box bx_zone  = mfi.growntilebox(IntVect(1,1,0));
            Box xy_stress_box = mfi.tilebox(IntVect(1,1,0),IntVect(1,1,0));
            Box xz_stress_box = mfi.tilebox(IntVect(1,0,1),IntVect(1,1,0));
            Box yz_stress_box = mfi.tilebox(IntVect(0,1,1),IntVect(1,1,0));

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

            const Array4<const Real> & u = xvel_prev.array(mfi);
            const Array4<const Real> & v = yvel_prev.array(mfi);
            const Array4<const Real> & w = zvel_prev.array(mfi);

            Array4<Real> stress_xx = Tau[level][StressIndex::stress_xx].get()->array(mfi);
            Array4<Real> stress_yy = Tau[level][StressIndex::stress_yy].get()->array(mfi);
            Array4<Real> stress_zz = Tau[level][StressIndex::stress_zz].get()->array(mfi);
            Array4<Real> shear_stress_12 = Tau[level][StressIndex::shear_stress_12].get()->array(mfi);
            Array4<Real> stress13_mf = Tau[level][StressIndex::stress13_mf].get()->array(mfi);
            Array4<Real> stress23_mf = Tau[level][StressIndex::stress23_mf].get()->array(mfi);

            Array4<Real> stress_yx  = (Tau[level][StressIndex::stress_yx]) ? Tau[level][StressIndex::stress_yx].get()->array(mfi) : Array4<Real>{};
            Array4<Real> stress_zx  = (Tau[level][StressIndex::stress_zx]) ? Tau[level][StressIndex::stress_zx].get()->array(mfi) : Array4<Real>{};
            Array4<Real> stress_zy  = (Tau[level][StressIndex::stress_zy]) ? Tau[level][StressIndex::stress_zy].get()->array(mfi) : Array4<Real>{};

            const Array4<const Real>& z_node_heights = z_phys_nd[level]->const_array(mfi);

            const Array4<const Real> mf_scale_x = mapfac[level][MapFactorField::m_x]->const_array(mfi);
            const Array4<const Real> mapfac_ux = mapfac[level][MapFactorField::u_x]->const_array(mfi);
            const Array4<const Real> mf_v_xface = mapfac[level][MapFactorField::v_x]->const_array(mfi);
            const Array4<const Real> mf_scale_y = mapfac[level][MapFactorField::m_y]->const_array(mfi);
            const Array4<const Real> mf_u_yface = mapfac[level][MapFactorField::u_y]->const_array(mfi);
            const Array4<const Real> mapfac_vy = mapfac[level][MapFactorField::v_y]->const_array(mfi);

            Array4<Real> empty_tau_corr_update{};

            if (solveConfig.grid_kind == MeshType::GradedSpacing) {
                ComputeDeformationRate_S(bx_zone, xy_stress_box, xz_stress_box, yz_stress_box, domain,
                                u, v, w,
                                stress_xx, stress_yy, stress_zz,
                                shear_stress_12, stress_yx,
                                stress13_mf, stress_zx,
                                stress23_mf, stress_zy,
                                stretch_dz_dev[level], dxInv,
                                mf_scale_x, mapfac_ux, mf_v_xface, mf_scale_y, mf_u_yface, mapfac_vy, bc_host_ptr,
                                empty_tau_corr_update, empty_tau_corr_update);
            } else if (uses_fitted_terrain) {
                ComputeDeformationRate_T(bx_zone, xy_stress_box, xz_stress_box, yz_stress_box, domain,
                                u, v, w,
                                stress_xx, stress_yy, stress_zz,
                                shear_stress_12, stress_yx,
                                stress13_mf, stress_zx,
                                stress23_mf, stress_zy,
                                z_node_heights, jacobian_cc[level]->const_array(mfi), dxInv,
                                mf_scale_x, mapfac_ux, mf_v_xface, mf_scale_y, mf_u_yface, mapfac_vy, bc_host_ptr,
                                empty_tau_corr_update, empty_tau_corr_update);
            } else {
                if (solveConfig.terrain_mode == TerrainKind::EB) {
                    ComputeDeformationRate_EB(mfi, bx_zone, xy_stress_box, xz_stress_box, yz_stress_box, domain,
                                    u, v, w,
                                    stress_xx, stress_yy, stress_zz,
                                    shear_stress_12, stress13_mf, stress23_mf,
                                    dxInv,
                                    bc_host_ptr,
                                    get_level_embedded_boundary(level),
                                    empty_tau_corr_update, empty_tau_corr_update);
                } else {
                    ComputeDeformationRate_N(bx_zone, xy_stress_box, xz_stress_box, yz_stress_box, domain,
                                    u, v, w,
                                    stress_xx, stress_yy, stress_zz,
                                    shear_stress_12, stress13_mf, stress23_mf,
                                    dxInv,
                                    mf_scale_x, mapfac_ux, mf_v_xface, mf_scale_y, mf_u_yface, mapfac_vy, bc_host_ptr,
                                    empty_tau_corr_update, empty_tau_corr_update);
                }
            }
        }
    }
    }

#include "ATMSIM_StageHelpers.H"

    MultiFab* HeatFluxX  = subfilter_hfx1_lev[level].get();
    MultiFab* HeatFluxY  = subfilter_hfx2_lev[level].get();
    MultiFab* HeatFluxZ  = subfilter_hfx3_lev[level].get();
    MultiFab* sfs_vapor_xflux = subfilter_q1fx1_lev[level].get();
    MultiFab* sfs_vapor_yflux = subfilter_q1fx2_lev[level].get();
    MultiFab* sfs_vapor_zflux = subfilter_q1fx3_lev[level].get();
    MultiFab* sfs_cloud_zflux = subfilter_q2fx3_lev[level].get();
    MultiFab* TkeSinkMF  = subfilter_diss_lev[level].get();
    MultiFab* mf_face_flux_out = &mfs_surface_fluxes[level];

    MultiFab* Heatflux3_EB = nullptr;
    if (solveConfig.terrain_mode == TerrainKind::EB) {
        Heatflux3_EB = heat_flux_zface_eb[level].get();
    }

    if (l_use_eddy_visc)
    {
        bool l_vapor_active = ( solveConfig.moist_physics_kind != MoistureScheme::None );
        const BCRec* bc_host_ptr = domain_bc_records.data();

        const MultiFab* fire_heat_for_pbl = nullptr;

        ComputeMixingCoeff(advance_timestep, xvel_prev, yvel_prev,Tau[level],
                                  dycore_state_old[InteriorVarIds::cons],
                                  *wall_dist_mf[level].get(),
                                  *turbDiffusivity, *HeatFluxX, *HeatFluxY, *HeatFluxZ, *TkeSinkMF,
                                  fine_geom, mapfac[level],
                                  z_phys_nd[level], z_surface_node[level], z_phys_center[level], solveConfig,
                                  m_SurfaceLayer[Orientation(Direction::z, Orientation::low)], z_0, uses_fitted_terrain,
                                  l_vapor_active, level,
                                  bc_host_ptr,
                                  get_level_embedded_boundary(level),
                                  false,
                                  heat_rate_mf[level].get(),
                                  (solveConfig.terrain_mode == TerrainKind::BodyForcing ||
                                   solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing) ?
                                      blank_mf_list[level].get() : nullptr,
                                  (solveConfig.forest_drag_enabled) ?
                                      m_canopy_drag[level]->fetch_drag_field() : nullptr,
                                  fire_heat_for_pbl,
                                  edmf_level_states[level].get());

        MultiFab* terrain_mask_mf = (solveConfig.terrain_mode == TerrainKind::BodyForcing ||
                                   solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing) ?
            blank_mf_list[level].get() : nullptr;

        if (terrain_mask_mf) {
            for (MFIter mfi(*turbDiffusivity); mfi.isValid(); ++mfi) {
                const Box& bx = mfi.growntilebox(turbDiffusivity->nGrowVect());
                auto const& blank_cell_arr = terrain_mask_mf->const_array(mfi);
                auto const& eddy_diffusivity_arr = turbDiffusivity->array(mfi);

                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    if (blank_cell_arr(i,j,k) == one) {
                        for (int n = 0; n < EddyCoeffIds::NumEddyCoeffs; ++n) {
                            eddy_diffusivity_arr(i,j,k,n) = zero;
                        }
                    }
                });
            }
        }
    }

    if (solveConfig.user_rhotheta_forcing) {
        prob->refresh_thermal_sources(old_time,
                                      rho_theta_src_ptr,
                                      fine_geom, z_phys_center[level], level_heights_stag[level]);
    }

    if (solveConfig.user_moisture_forcing) {
        prob->refresh_moisture_sources(old_time,
                                   moisture_src_ptr,
                                   fine_geom, z_phys_center[level], level_heights_stag[level]);
    }

    if (solveConfig.user_geo_profile) {
        prob->refresh_geostrophic_wind(old_time,
                                   host_geostrophic_u[level], dev_geo_wind_u[level],
                                   host_geostrophic_v[level], dev_geo_wind_v[level],
                                   fine_geom, z_phys_center[level], level_heights_stag[level]);
    }

    if (solveConfig.user_w_subsidence) {
        prob->refresh_subsidence_velocity(old_time,
                                  host_subsidence_w[level], d_subsidence_w[level],background_state[level],
                                  fine_geom, z_phys_nd[level], level_heights_stag[level]);
    }

    MultiFab density(dycore_state_old[InteriorVarIds::cons], make_alias, ConsDensity_comp, 1);

    const bool full_momentum_ghosts = solveConfig.use_numeric_mixing ||
                                (solveConfig.terrain_mode == TerrainKind::EB);
    IntVect ngu = (!full_momentum_ghosts) ? IntVect(1,1,1) : xvel_prev.nGrowVect();
    IntVect ngv = (!full_momentum_ghosts) ? IntVect(1,1,1) : yvel_prev.nGrowVect();
    IntVect ngw = (!full_momentum_ghosts) ? IntVect(1,1,wraps_z ? 1 : 0) : zvel_prev.nGrowVect();

    const MultiFab* cell_vol_frac = nullptr;
    if (solveConfig.terrain_mode == TerrainKind::EB) {
        cell_vol_frac = &((get_level_embedded_boundary(level).get_readonly_eb_factory())->getVolFrac());
    }

    ComposeMomentumComps(xvel_prev, ngu, yvel_prev, ngv, zvel_prev, ngw, density,
                       dycore_state_old[InteriorVarIds::xmom],
                       dycore_state_old[InteriorVarIds::ymom],
                       dycore_state_old[InteriorVarIds::zmom],
                       domain, domain_bc_records, cell_vol_frac, iface_side_arrays(level, density));

    MultiFab::Copy(xvel_next,xvel_prev,0,0,1,xvel_prev.nGrowVect());
    MultiFab::Copy(yvel_next,yvel_prev,0,0,1,yvel_prev.nGrowVect());
    MultiFab::Copy(zvel_next,zvel_prev,0,0,1,zvel_prev.nGrowVect());

    bool fast_bcs_only = false;
    bool vel_mom_in_sync = true;

    apply_boundaries(dycore_state_old, old_time,
              dycore_state_old[InteriorVarIds::cons].nGrow(), dycore_state_old[InteriorVarIds::xmom].nGrow(),
              fast_bcs_only, vel_mom_in_sync);

    conserved_to_primitive(dycore_state_old[InteriorVarIds::cons], primitive_state, dycore_state_old[InteriorVarIds::cons].nGrow());

    make_exner_stage(dycore_state_old[InteriorVarIds::cons]);


    const bool l_cut_cell_terrain = (solveConfig.terrain_mode == TerrainKind::EB);
    MultiFab qt(grids[level], dmap[level], 1, (l_cut_cell_terrain) ? 2 : 1);
    qt.setVal(0);

    Vector<iMultiFab> phys_boundary_mask(InteriorVarIds::NumTypes);
    if (l_cut_cell_terrain) {
        for (int i = 0; i < InteriorVarIds::NumTypes; ++i) {
            phys_boundary_mask[i].define(dycore_state_old[i].boxArray(), dycore_state_old[i].DistributionMap(), 1, 1);
            phys_boundary_mask[i].BuildMask(fine_geom.Domain(), fine_geom.periodicity(), 1, 1, 0, 1);
        }
    }

    double coarse_fine_stage_time = old_time;

#include "ATMSIM_StageFastFns.H"
#include "ATMSIM_StageSlowFns.H"

    MultirateSplitIntegrator<Vector<MultiFab> >& split_stepper = *multirate_integrators[level];

    split_stepper.set_slow_rhs_prep(slow_rhs_prepare);
    split_stepper.set_slow_rhs_post(slow_rhs_fun_post);

    split_stepper.set_acoustic_inner_step(run_acoustic_substeps);
    split_stepper.set_slow_fast_step_ratio(pinned_mri_dt_ratio > 0 ? pinned_mri_dt_ratio : mri_substep_ratio[level]);
    split_stepper.set_skip_inner_step_fun(advance_nosubstep);

    split_stepper.advance(dycore_state_old, dycore_state_new, old_time, advance_timestep);

    if (verbose) Print() << "Done with advance_dynamics at level " << level << std::endl;
}
