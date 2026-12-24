#include <AMReX_MultiFab.H>
#include <AMReX_ArrayLim.H>
#include <AMReX_BCRec.H>
#include <AMReX_TableData.H>
#include <AMReX_GpuContainers.H>

#include <limits>

#include "AtmSim_ImmersedForcing.H"
#include "AtmSim_NumericalDiffusion.H"
#include "AtmSim_PlaneAverage.H"
#include "ATMSIM_Integrator_slow_headers.H"
#include "ATMSIM_SourceTermHeaders.H"
#include "ATMSIM_Utils.H"

using namespace amrex;

namespace {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real sponge_damping_force (Real face_density, Real face_momentum,
                           Real damp_strength, Real damp_weight, Real target_vel)
{
    Real face_vel = face_momentum / face_density;
    return damp_strength*damp_weight * (face_vel - target_vel) * face_density;
}

}


void make_momentum_sources (int level,
                       double t_fill_now,
                       double dt,
                       const Vector<MultiFab>& S_data,
                       const MultiFab* z_phys_nd,
                       const MultiFab* z_phys_center,
                             Vector<Real>& stretch_dz_host,
                       const MultiFab& xvel,
                       const MultiFab& yvel,
                       const MultiFab& w_comp_mf,
                             MultiFab& xmom_forcing,
                             MultiFab& ymom_forcing,
                             MultiFab& zmom_forcing,
                       const MultiFab& background_state,
                             MultiFab* canopy_drag_mf,
                             MultiFab* terrain_mask_mf,
                             MultiFab* mf_blank_xface,
                             MultiFab* mf_blank_yface,
                             MultiFab* mf_blank_zface,
                             MultiFab* cosLatitude_mf,
                             MultiFab* sinLatitude_mf,
                       const Geometry geom,
                       const SolverSettings& solveConfig,
                             Vector<std::unique_ptr<MultiFab>>&  ,
                       const Real* dptr_xvel_geos,
                       const Real* dptr_yvel_geos,
                       const Real* dptr_zvel_base_sub,
                       const Vector<Real*> d_damp_target_ptrs_at_lev,
                       const amrex::Real* d_damp_weight_at_lev,
                       const amrex::Real* d_damp_weight_stag_at_lev,
                       const Vector<Real*> device_sponge_pointers_at_lev,
                       const Vector<MultiFab>* predicted_state_at_lev,
                       const InputProfileData& sounding_profile_data,
                       const LsForceData& lsforce_data,
                       std::unique_ptr<amrex::MultiFab>& lsforce_tendencies,
                       const eb_& ebfact,
                       bool is_slow_stage,
                       double level_birth_time)
{
    BL_PROFILE_REGION("atmsim_make_mom_sources()");

    Real time = static_cast<Real>(t_fill_now);

    Box domain(geom.Domain());
    const bool wraps_z = solveConfig.dycore_z_periodic_at(geom.isPeriodic(2), level);
    const GpuArray<Real, AMREX_SPACEDIM> dxInv = geom.InvCellSizeArray();

    xmom_forcing.setVal(0.0);
    ymom_forcing.setVal(0.0);
    zmom_forcing.setVal(0.0);

    MultiFab hydrostatic_density (background_state, make_alias, ReferenceProfile::base_density_comp , 1);

    bool use_damp_fast_uv = solveConfig.relax_fast_uvT(level);
    bool use_damp_fast_w  = solveConfig.relax_fast_w(level);
    bool use_damp_implicit_w  = solveConfig.relax_implicit_w(level) ||
                                solveConfig.relax_slow_implicit_w(level);
    bool use_vegetation_fast = solveConfig.canopy_fast_active(level);
    bool use_obstacle_fast = solveConfig.immersed_forcing_fast_active(level);


    if (solveConfig.terrain_mode == TerrainKind::BodyForcing) {
        if (solveConfig.forest_drag_enabled) {
            amrex::Error(" Currently forest canopy_params cannot be used with immersed_somewhere forcing");
        }
    }


    auto apply_coriolis         = solveConfig.apply_coriolis;
    auto coriolis_freq      = solveConfig.coriolis_freq;
    auto coriolis_cosine               = solveConfig.coriolis_cosine;
    auto sin_lat_fcor               = solveConfig.sin_lat_fcor;
    auto coriolis_var_flag         = solveConfig.coriolis_var_on;

    auto boundary_layer_geo_force  = solveConfig.boundary_layer_geo_force;
    auto has_geostrophic_profile = solveConfig.have_balanced_wind_profile;

    auto damp_x_velocity  = solveConfig.dampingSettings.damp_x_velocity;
    auto damp_y_velocity  = solveConfig.dampingSettings.damp_y_velocity;
    auto damp_z_velocity  = solveConfig.dampingSettings.damp_z_velocity;

    Real*     xvel_base = d_damp_target_ptrs_at_lev[RelaxComp::xvel_base];
    Real*     yvel_base = d_damp_target_ptrs_at_lev[RelaxComp::yvel_base];
    Real*     w_bar_prof = d_damp_target_ptrs_at_lev[RelaxComp::w_bar_prof];

    bool enforce_flux_x = (solveConfig.fixed_massflux_u != 0);
    bool enforce_flux_y = (solveConfig.fixed_massflux_v != 0);
    Real Xvel_target = solveConfig.fixed_massflux_u;
    Real Yvel_target = solveConfig.fixed_massflux_v;
    int fixed_massflux_k_bottom = solveConfig.fixed_massflux_k_bottom;
    int fixed_massflux_k_top = solveConfig.fixed_massflux_k_top;

    Real fluxSumX_target{0};
    Real fluxSumY_target{0};
    Real fluxSumX{0};
    Real fluxSumY{0};

    Real flux_area_x{0};
    Real flux_area_y{0};

    Table1D<Real>     dptr_density_plane, device_u_plane, dptr_yvel_plane;
    TableData<Real, 1> density_plane_tab,  xvel_plane_tab,  yvel_plane_tab;

    if (is_slow_stage && (dptr_zvel_base_sub ||
                         (solveConfig.relax_from_input_sounding &&
                          (solveConfig.synoptic_forcing || solveConfig.relax_u)) ||
                         enforce_flux_x || enforce_flux_y))
    {
        const bool plane_averages_ok =
            solveConfig.grid_kind != MeshType::VaryingSpacing ||
            solveConfig.terrain_is_flat;
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            plane_averages_ok,
            "Fixed-index planar averages require a non-variable-dz mesh or "
            "a validated flat fitted mesh (sim.terrain_is_flat = true).");

        const int offset = 1;
        const int xvel_offset = 1;
        const int plane_index_shift = 1;

        MultiFab cons(S_data[InteriorVarIds::cons], make_alias, 0, 1);

        IntVect ng_c = S_data[InteriorVarIds::cons].nGrowVect(); ng_c[2] = offset;
        PlaneMeanReducer rho_mean(&cons, geom, solveConfig.average_plane_axis, ng_c);
        rho_mean.do_plane_averages(AxisZ(), rho_mean.field());

        int ncell = rho_mean.profile_cell_count();
        Gpu::HostVector<    Real> density_plane_h(ncell);
        Gpu::DeviceVector<  Real> density_plane_d(ncell);

        rho_mean.mean_profile(ConsDensity_comp, density_plane_h);

        Gpu::copyAsync(Gpu::hostToDevice, density_plane_h.begin(), density_plane_h.end(), density_plane_d.begin());

        Real* dptr_density = density_plane_d.data();

        Box padded_domain  = domain; padded_domain.grow(2,ng_c[2]);
        density_plane_tab.resize({padded_domain.smallEnd(2)}, {padded_domain.bigEnd(2)});

        dptr_density_plane = density_plane_tab.table();
        ParallelFor(ncell, [=] AMREX_GPU_DEVICE (int k) noexcept
        {
            dptr_density_plane(k-offset) = dptr_density[k];
        });

        IntVect xmom_grow_vect = S_data[InteriorVarIds::xmom].nGrowVect(); xmom_grow_vect[2] = xvel_offset;
        PlaneMeanReducer uvel_mean(&(S_data[InteriorVarIds::xmom]), geom, solveConfig.average_plane_axis, xmom_grow_vect);

        IntVect ymom_grow_vect = S_data[InteriorVarIds::ymom].nGrowVect(); ymom_grow_vect[2] = plane_index_shift;
        PlaneMeanReducer vvel_mean(&(S_data[InteriorVarIds::ymom]), geom, solveConfig.average_plane_axis, ymom_grow_vect);

        uvel_mean.do_plane_averages(AxisZ(), uvel_mean.field());
        vvel_mean.do_plane_averages(AxisZ(), vvel_mean.field());

        int xvel_ncell = uvel_mean.profile_cell_count();
        int yvel_ncell = vvel_mean.profile_cell_count();
        Gpu::HostVector<    Real> xvel_plane_h(xvel_ncell), yvel_plane_h(yvel_ncell);
        Gpu::DeviceVector<  Real> xvel_plane_d(xvel_ncell), yvel_plane_d(yvel_ncell);

        uvel_mean.mean_profile(0, xvel_plane_h);
        vvel_mean.mean_profile(0, yvel_plane_h);

        Gpu::copyAsync(Gpu::hostToDevice, xvel_plane_h.begin(), xvel_plane_h.end(), xvel_plane_d.begin());
        Gpu::copyAsync(Gpu::hostToDevice, yvel_plane_h.begin(), yvel_plane_h.end(), yvel_plane_d.begin());

        Real* dptr_xvel = xvel_plane_d.data();
        Real* dptr_yvel = yvel_plane_d.data();

        Box xvel_domain = domain; xvel_domain.grow(2,xmom_grow_vect[2]);
        Box yvel_domain = domain; yvel_domain.grow(2,ymom_grow_vect[2]);
        xvel_plane_tab.resize({xvel_domain.smallEnd(2)}, {xvel_domain.bigEnd(2)});
        yvel_plane_tab.resize({yvel_domain.smallEnd(2)}, {yvel_domain.bigEnd(2)});

        device_u_plane = xvel_plane_tab.table();
        ParallelFor(xvel_ncell, [=] AMREX_GPU_DEVICE (int k) noexcept
        {
            device_u_plane(k-xvel_offset) = dptr_xvel[k];
        });

        dptr_yvel_plane = yvel_plane_tab.table();
        ParallelFor(yvel_ncell, [=] AMREX_GPU_DEVICE (int k) noexcept
        {
            dptr_yvel_plane(k-plane_index_shift) = dptr_yvel[k];
        });

        if (enforce_flux_x || enforce_flux_y) {
            Real Lx = geom.ProbHi(0) - geom.ProbLo(0);
            Real Ly = geom.ProbHi(1) - geom.ProbLo(1);

            if (solveConfig.grid_kind == MeshType::UniformSpacing) {
                fluxSumX        = std::accumulate(xvel_plane_h.begin() + xvel_offset + fixed_massflux_k_bottom,
                                               xvel_plane_h.begin() + xvel_offset + fixed_massflux_k_top+1, zero);
                fluxSumY        = std::accumulate(yvel_plane_h.begin() + plane_index_shift + fixed_massflux_k_bottom,
                                               yvel_plane_h.begin() + plane_index_shift + fixed_massflux_k_top+1, zero);
                fluxSumX_target = std::accumulate(density_plane_h.begin() +   offset + fixed_massflux_k_bottom,
                                               density_plane_h.begin() +   offset + fixed_massflux_k_top+1, zero);
                fluxSumY_target = fluxSumX_target;

                fluxSumX        *= geom.CellSize(2) * Ly;
                fluxSumY        *= geom.CellSize(2) * Lx;
                fluxSumX_target *= geom.CellSize(2) * Ly;
                fluxSumY_target *= geom.CellSize(2) * Lx;

                const Real H = geom.CellSize(2) * static_cast<Real>(fixed_massflux_k_top - fixed_massflux_k_bottom + 1);
                flux_area_x = H * Ly;
                flux_area_y = H * Lx;

            } else if (solveConfig.grid_kind == MeshType::GradedSpacing) {
                Real H{0};
                for (int k=fixed_massflux_k_bottom; k < fixed_massflux_k_top; ++k) {
                    fluxSumX        += xvel_plane_h[k + xvel_offset] * stretch_dz_host[k];
                    fluxSumY        += yvel_plane_h[k + plane_index_shift] * stretch_dz_host[k];
                    fluxSumX_target += density_plane_h[k +   offset] * stretch_dz_host[k];
                    H            += stretch_dz_host[k];
                }
                fluxSumY_target = fluxSumX_target;

                fluxSumX        *= Ly;
                fluxSumY        *= Lx;
                fluxSumX_target *= Ly;
                fluxSumY_target *= Lx;

                flux_area_x = H * Ly;
                flux_area_y = H * Lx;
            }

            fluxSumX_target *= Xvel_target;
            fluxSumY_target *= Yvel_target;

            Print() << "Integrated mass flux : " << fluxSumX << " " << fluxSumY
                << " (target: " << fluxSumX_target << " " << fluxSumY_target << ")"
                << std::endl;
        }
    }

    const bool l_wind_nudge = solveConfig.relax_from_input_sounding && is_slow_stage &&
                            (solveConfig.synoptic_forcing || solveConfig.relax_u);
    const bool l_lsforce = solveConfig.synoptic_forcing;
    const Real nudge_zlo = solveConfig.relax_u_z1;
    const Real nudge_zhi = solveConfig.relax_u_z2;
    Real wind_coeff_n = 1.0;
    Real wind_coeff_np1 = 0.0;
    Real tau = Real(0.0);
    const Real *xvel_nudge_n = nullptr, *xvel_nudge_np1 = nullptr,
               *yvel_nudge_n = nullptr, *yvel_nudge_np1 = nullptr;
    if (l_wind_nudge && !l_lsforce)
    {
        tau = Real(1.0) / sounding_profile_data.nudging_timescale;
        int time_idx_n    = 0;
        int time_idx_np1  = 0;
        int n_profile_times = sounding_profile_data.input_profile_time.size();

        for (int nt = 1; nt < n_profile_times; nt++) {
            if (time > sounding_profile_data.input_profile_time[nt]) time_idx_n = nt;
        }
        if (time_idx_n == n_profile_times-1) {
            time_idx_np1 = time_idx_n;
        } else {
            time_idx_np1 = time_idx_n+1;
            wind_coeff_np1 = (time                                           - sounding_profile_data.input_profile_time[time_idx_n]) /
                        (sounding_profile_data.input_profile_time[time_idx_np1] - sounding_profile_data.input_profile_time[time_idx_n]);
            wind_coeff_n   = Real(1.0) - wind_coeff_np1;
        }
        xvel_nudge_n = sounding_profile_data.U_inp_profile_d[time_idx_n].dataPtr() + 1;
        xvel_nudge_np1 = sounding_profile_data.U_inp_profile_d[time_idx_np1].dataPtr() + 1;
        yvel_nudge_n  = sounding_profile_data.V_inp_profile_d[time_idx_n].dataPtr() + 1;
        yvel_nudge_np1 = sounding_profile_data.V_inp_profile_d[time_idx_np1].dataPtr() + 1;
    } else if (l_wind_nudge) {
        int time_idx_curr = 0;
        int time_idx_next = 0;
        wind_coeff_n = 1.0;
        wind_coeff_np1 = 0.0;
        tau = 1.0 / lsforce_data.tau_lsforce;

        lsforce_data.locate_time_weights(time, time_idx_curr, time_idx_next, wind_coeff_n, wind_coeff_np1);
        xvel_nudge_n   = lsforce_data.u_int_lsforce_d[time_idx_curr].dataPtr();
        xvel_nudge_np1 = lsforce_data.u_int_lsforce_d[time_idx_next].dataPtr();
        yvel_nudge_n   = lsforce_data.v_int_lsforce_d[time_idx_curr].dataPtr();
        yvel_nudge_np1 = lsforce_data.v_int_lsforce_d[time_idx_next].dataPtr();
    }

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(S_data[InteriorVarIds::cons],TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        Box tbx = mfi.nodaltilebox(0);
        Box tby = mfi.nodaltilebox(1);
        Box tbz = mfi.nodaltilebox(2);
        if (!wraps_z && tbz.bigEnd(2) == domain.bigEnd(2)+1) tbz.growHi(2,-1);

        const Array4<const Real>& cell_values = S_data[InteriorVarIds::cons].array(mfi);
        const Array4<const Real>&     x_momentum_arr = S_data[InteriorVarIds::xmom].array(mfi);
        const Array4<const Real>&     y_momentum_arr = S_data[InteriorVarIds::ymom].array(mfi);
        const Array4<const Real>&     rho_zface_store = S_data[InteriorVarIds::zmom].array(mfi);

        const Array4<const Real>& u = xvel.array(mfi);
        const Array4<const Real>& v = yvel.array(mfi);
        const Array4<const Real>& w = w_comp_mf.array(mfi);

        const Array4<      Real>& xmom_forcing_arr = xmom_forcing.array(mfi);
        const Array4<      Real>& ymom_forcing_arr = ymom_forcing.array(mfi);
        const Array4<      Real>& zmom_forcing_arr = zmom_forcing.array(mfi);

        const Array4<const Real>& r0 = hydrostatic_density.const_array(mfi);

        const Array4<const Real>& canopy_drag_arr = (canopy_drag_mf) ? canopy_drag_mf->const_array(mfi) :
                                                               Array4<const Real>{};
        const Array4<const Real>& blank_cell_arr = (terrain_mask_mf) ? terrain_mask_mf->const_array(mfi) :
                                                               Array4<const Real>{};
        const Array4<const Real>& blank_xface_arr = (mf_blank_xface) ? mf_blank_xface->const_array(mfi) :
                                                               Array4<const Real>{};
        const Array4<const Real>& blank_yface_arr = (mf_blank_yface) ? mf_blank_yface->const_array(mfi) :
                                                               Array4<const Real>{};
        const Array4<const Real>& blank_zface_arr = (mf_blank_zface) ? mf_blank_zface->const_array(mfi) :
                                                               Array4<const Real>{};

        const Array4<const Real>& cos_latitude_arr = (cosLatitude_mf) ? cosLatitude_mf->const_array(mfi) :
                                                           Array4<const Real>{};
        const Array4<const Real>& sin_latitude_arr = (sinLatitude_mf) ? sinLatitude_mf->const_array(mfi) :
                                                           Array4<const Real>{};

        const Array4<const Real>& z_node_arr =  z_phys_nd->const_array(mfi);
        const Array4<const Real>& center_height_arr =  z_phys_center->const_array(mfi);


        if (apply_coriolis && is_slow_stage) {
            if (coriolis_var_flag && (sinLatitude_mf) && (cosLatitude_mf)) {
                ParallelFor(tbx, tby, tbz,
                [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    Real density_on_u_face = half_value * ( cell_values(i,j,k,ConsDensity_comp) + cell_values(i-1,j,k,ConsDensity_comp) );
                    Real yvel_loc = fourth * (v(i,j+1,k) + v(i,j,k) + v(i-1,j+1,k) + v(i-1,j,k));
                    Real zvel_loc = fourth * (w(i,j,k+1) + w(i,j,k) + w(i-1,j,k+1) + w(i-1,j,k));
                    Real sin_latitude_loc  = half_value  * (sin_latitude_arr(i,j,0) + sin_latitude_arr(i-1,j,0));
                    Real cos_latitude_loc  = half_value  * (cos_latitude_arr(i,j,0) + cos_latitude_arr(i-1,j,0));
                    xmom_forcing_arr(i, j, k) += coriolis_freq * density_on_u_face * (yvel_loc * sin_latitude_loc - zvel_loc * cos_latitude_loc);
                },
                [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    Real density_on_v_face = half_value * ( cell_values(i,j,k,ConsDensity_comp) + cell_values(i,j-1,k,ConsDensity_comp) );
                    Real xvel_loc = fourth * (u(i+1,j,k) + u(i,j,k) + u(i+1,j-1,k) + u(i,j-1,k));
                    Real sin_latitude_loc  = half_value  * (sin_latitude_arr(i,j,0) + sin_latitude_arr(i,j-1,0));
                    ymom_forcing_arr(i, j, k) += -coriolis_freq * density_on_v_face * xvel_loc * sin_latitude_loc;
                },
                [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    Real density_on_w_face = half_value * ( cell_values(i,j,k,ConsDensity_comp) + cell_values(i,j,k-1,ConsDensity_comp) );
                    Real xvel_loc = fourth * (u(i+1,j,k) + u(i,j,k) + u(i+1,j,k-1) + u(i,j,k-1));
                    zmom_forcing_arr(i, j, k) += coriolis_freq * density_on_w_face * xvel_loc * cos_latitude_arr(i,j,0);
                });
            } else {
                if (solveConfig.terrain_mode == TerrainKind::EB) {
                    Array4<const Real> u_vol_frac = (ebfact.get_xface_factory())->getVolFrac().const_array(mfi);
                    Array4<const Real> v_vol_frac = (ebfact.get_yface_factory())->getVolFrac().const_array(mfi);
                    Array4<const Real> w_face_volume_frac = (ebfact.fetch_w_face_factory())->getVolFrac().const_array(mfi);
                    ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                        Real yvel_loc = 0.0;
                        Real zvel_loc = 0.0;
                        Real yface_vol_sum = v_vol_frac(i,j+1,k) + v_vol_frac(i,j,k) + v_vol_frac(i-1,j+1,k) + v_vol_frac(i-1,j,k);
                        Real zface_vol_sum = w_face_volume_frac(i,j,k+1) + w_face_volume_frac(i,j,k) + w_face_volume_frac(i-1,j,k+1) + w_face_volume_frac(i-1,j,k);
                        Real density_on_u_face = half_value * ( cell_values(i,j,k,ConsDensity_comp) + cell_values(i-1,j,k,ConsDensity_comp) );
                        if (yface_vol_sum > 0.0) {
                            yvel_loc = ( v_vol_frac(i  ,j+1,k) * v(i  ,j+1,k) + v_vol_frac(i  ,j,k) * v(i  ,j,k)
                                    + v_vol_frac(i-1,j+1,k) * v(i-1,j+1,k) + v_vol_frac(i-1,j,k) * v(i-1,j,k)) / yface_vol_sum;
                        }
                        if (zface_vol_sum > 0.0) {
                            zvel_loc = ( w_face_volume_frac(i  ,j,k+1) * w(i  ,j,k+1) + w_face_volume_frac(i  ,j,k) * w(i  ,j,k)
                                    + w_face_volume_frac(i-1,j,k+1) * w(i-1,j,k+1) + w_face_volume_frac(i-1,j,k) * w(i-1,j,k)) / zface_vol_sum;
                        }
                        xmom_forcing_arr(i, j, k) += coriolis_freq * density_on_u_face * (yvel_loc * sin_lat_fcor - zvel_loc * coriolis_cosine);
                    });
                    ParallelFor(tby, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                        Real xvel_loc = 0.0;
                        Real xface_vol_sum = u_vol_frac(i+1,j,k) + u_vol_frac(i,j,k) + u_vol_frac(i+1,j-1,k) + u_vol_frac(i,j-1,k);
                        Real density_on_v_face = half_value * ( cell_values(i,j,k,ConsDensity_comp) + cell_values(i,j-1,k,ConsDensity_comp) );
                        if (xface_vol_sum > 0.0) {
                            xvel_loc = ( u_vol_frac(i+1,j  ,k) * u(i+1,j  ,k) + u_vol_frac(i,j  ,k) * u(i,j  ,k)
                                    + u_vol_frac(i+1,j-1,k) * u(i+1,j-1,k) + u_vol_frac(i,j-1,k) * u(i,j-1,k)) / xface_vol_sum;
                        }
                        ymom_forcing_arr(i, j, k) += -coriolis_freq * density_on_v_face * xvel_loc * sin_lat_fcor;
                    });
                    ParallelFor(tbz, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                        Real xvel_loc = 0.0;
                        Real xface_vol_sum = u_vol_frac(i+1,j,k) + u_vol_frac(i,j,k) + u_vol_frac(i+1,j,k-1) + u_vol_frac(i,j,k-1);
                        Real density_on_w_face = half_value * ( cell_values(i,j,k,ConsDensity_comp) + cell_values(i,j,k-1,ConsDensity_comp) );
                        if (xface_vol_sum > 0.0) {
                            xvel_loc = ( u_vol_frac(i+1,j,k  ) * u(i+1,j,k  ) + u_vol_frac(i,j,k)   * u(i,j,k  )
                                    + u_vol_frac(i+1,j,k-1) * u(i+1,j,k-1) + u_vol_frac(i,j,k-1) * u(i,j,k-1)) / xface_vol_sum;
                        }
                        zmom_forcing_arr(i, j, k) += coriolis_freq * density_on_w_face * xvel_loc * coriolis_cosine;
                    });
                } else {
                    ParallelFor(tbx, tby, tbz,
                    [=] AMREX_GPU_DEVICE (int i, int j, int k)
                    {
                        Real yvel_loc = fourth * (v(i,j+1,k) + v(i,j,k) + v(i-1,j+1,k) + v(i-1,j,k));
                        Real zvel_loc = fourth * (w(i,j,k+1) + w(i,j,k) + w(i-1,j,k+1) + w(i-1,j,k));
                        Real density_on_u_face = half_value * ( cell_values(i,j,k,ConsDensity_comp) + cell_values(i-1,j,k,ConsDensity_comp) );
                        xmom_forcing_arr(i, j, k) += density_on_u_face * ( coriolis_freq * (yvel_loc * sin_lat_fcor - zvel_loc * coriolis_cosine) );
                    },
                    [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                        Real density_on_v_face = half_value * ( cell_values(i,j,k,ConsDensity_comp) + cell_values(i,j-1,k,ConsDensity_comp) );
                        Real xvel_loc = fourth * (u(i+1,j,k) + u(i,j,k) + u(i+1,j-1,k) + u(i,j-1,k));
                        ymom_forcing_arr(i, j, k) += density_on_v_face * ( -coriolis_freq * xvel_loc * sin_lat_fcor );
                    },
                    [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                        Real xvel_loc = fourth * (u(i+1,j,k) + u(i,j,k) + u(i+1,j,k-1) + u(i,j,k-1));
                        Real density_on_w_face = half_value * ( cell_values(i,j,k,ConsDensity_comp) + cell_values(i,j,k-1,ConsDensity_comp) );
                        zmom_forcing_arr(i, j, k) += density_on_w_face * ( coriolis_freq * xvel_loc * coriolis_cosine );
                    });
                }
            }
        }

        Real damp_strength = solveConfig.dampingSettings.damp_rate;

        if ( (is_slow_stage && !use_damp_fast_uv) || (!is_slow_stage && use_damp_fast_uv)) {
            if (damp_x_velocity) {
                ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    Real density_on_u_face = half_value * ( cell_values(i,j,k,ConsDensity_comp) + cell_values(i-1,j,k,ConsDensity_comp) );
                    xmom_forcing_arr(i, j, k) -= sponge_damping_force(density_on_u_face, x_momentum_arr(i,j,k), damp_strength, d_damp_weight_at_lev[k], xvel_base[k]);
                });
            }

            if (damp_y_velocity) {
                ParallelFor(tby, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    Real density_on_v_face = half_value * ( cell_values(i,j,k,ConsDensity_comp) + cell_values(i,j-1,k,ConsDensity_comp) );
                    ymom_forcing_arr(i, j, k) -= sponge_damping_force(density_on_v_face, y_momentum_arr(i,j,k), damp_strength, d_damp_weight_at_lev[k], yvel_base[k]);
                });
            }
        }

        if ( (is_slow_stage && !use_damp_fast_w && !use_damp_implicit_w) ||
             (!is_slow_stage && use_damp_fast_w) ) {
            if (damp_z_velocity) {
                    ParallelFor(tbz, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    Real density_on_w_face = half_value * ( cell_values(i,j,k,ConsDensity_comp) + cell_values(i,j,k-1,ConsDensity_comp) );
                    zmom_forcing_arr(i, j, k) -= sponge_damping_force(density_on_w_face, rho_zface_store(i,j,k), damp_strength, d_damp_weight_stag_at_lev[k], w_bar_prof[k]);
                });
            }
        }

        if (is_slow_stage) {
            ParallelFor(tbx, tby, tbz,
            [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                Real density_on_u_face = half_value * ( cell_values(i,j,k,ConsDensity_comp) + cell_values(i-1,j,k,ConsDensity_comp) );
                xmom_forcing_arr(i, j, k) += density_on_u_face * boundary_layer_geo_force[0];
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                Real density_on_v_face = half_value * ( cell_values(i,j,k,ConsDensity_comp) + cell_values(i,j-1,k,ConsDensity_comp) );
                ymom_forcing_arr(i, j, k) += density_on_v_face * boundary_layer_geo_force[1];
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                Real density_on_w_face = half_value * ( cell_values(i,j,k,ConsDensity_comp) + cell_values(i,j,k-1,ConsDensity_comp) );
                zmom_forcing_arr(i, j, k) += density_on_w_face * boundary_layer_geo_force[2];
            });
        }

        if (has_geostrophic_profile && is_slow_stage) {
            const bool geo_var_sin_latitude = coriolis_var_flag && (sinLatitude_mf != nullptr);
            ParallelFor(tbx, tby,
            [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                Real sin_latitude_loc = (geo_var_sin_latitude) ? half_value * (sin_latitude_arr(i,j,0) + sin_latitude_arr(i-1,j,0)) : sin_lat_fcor;
                Real density_on_u_face = half_value * ( cell_values(i,j,k,ConsDensity_comp) + cell_values(i-1,j,k,ConsDensity_comp) );
                xmom_forcing_arr(i, j, k) -= coriolis_freq * density_on_u_face * dptr_yvel_geos[k] * sin_latitude_loc;
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                Real sin_latitude_loc = (geo_var_sin_latitude) ? half_value * (sin_latitude_arr(i,j,0) + sin_latitude_arr(i,j-1,0)) : sin_lat_fcor;
                Real density_on_v_face = half_value * ( cell_values(i,j,k,ConsDensity_comp) + cell_values(i,j-1,k,ConsDensity_comp) );
                ymom_forcing_arr(i, j, k) += coriolis_freq * density_on_v_face * dptr_xvel_geos[k] * sin_latitude_loc;
            });
        }

        if (solveConfig.user_w_subsidence && is_slow_stage && solveConfig.run_momentum_advection) {
            const int nr = ConsDensity_comp;
            ParallelFor(tbx, tby,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                Real invSpacingZ = half_value*dxInv[2];
                if (z_node_arr) {
                    Real xface_z_lo = fourth * ( z_node_arr(i,j,k  ) + z_node_arr(i,j+1,k  )
                                          + z_node_arr(i,j,k-1) + z_node_arr(i,j+1,k-1) );
                    Real xface_z_hi = fourth * ( z_node_arr(i,j,k+1) + z_node_arr(i,j+1,k+1)
                                          + z_node_arr(i,j,k+2) + z_node_arr(i,j+1,k+2) );
                    invSpacingZ = one / (xface_z_hi - xface_z_lo);
                }
                Real density_on_u_face = half_value * ( cell_values(i,j,k,nr) + cell_values(i-1,j,k,nr) );
                Real Xvel_hi = device_u_plane(k+1) / dptr_density_plane(k+1);
                Real Xvel_lo = device_u_plane(k-1) / dptr_density_plane(k-1);
                Real zvel_base_xf = half_value * (dptr_zvel_base_sub[k] + dptr_zvel_base_sub[k+1]);
                xmom_forcing_arr(i, j, k) -= density_on_u_face * zvel_base_xf * (Xvel_hi - Xvel_lo) * invSpacingZ;
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                Real invSpacingZ = half_value*dxInv[2];
                if (z_node_arr) {
                    Real yface_z_lo = fourth * ( z_node_arr(i,j,k  ) + z_node_arr(i+1,j,k  )
                                          + z_node_arr(i,j,k-1) + z_node_arr(i+1,j,k-1) );
                    Real yface_z_hi = fourth * ( z_node_arr(i,j,k+1) + z_node_arr(i+1,j,k+1)
                                          + z_node_arr(i,j,k+2) + z_node_arr(i+1,j,k+2) );
                    invSpacingZ = one / (yface_z_hi - yface_z_lo);
                }
                Real density_on_v_face = half_value * ( cell_values(i,j,k,nr) + cell_values(i,j-1,k,nr) );
                Real Yvel_hi = dptr_yvel_plane(k+1) / dptr_density_plane(k+1);
                Real Yvel_lo = dptr_yvel_plane(k-1) / dptr_density_plane(k-1);
                Real zvel_base_yf = half_value * (dptr_zvel_base_sub[k] + dptr_zvel_base_sub[k+1]);
                ymom_forcing_arr(i, j, k) -= density_on_v_face * zvel_base_yf * (Yvel_hi - Yvel_lo) * invSpacingZ;
            });
        }

        if (solveConfig.synoptic_forcing && is_slow_stage)
        {
            auto lsforce_arr = lsforce_tendencies->const_array(mfi);

            const int kmin = domain.smallEnd(2) + 1;
            const int kmax = domain.bigEnd(2) - 1;

            ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                if (k >= kmin && k <= kmax) {
                    int k1, k2;
                    if (lsforce_arr(i, j, k, 2) >= 0.0)
                    {
                        k1 = k;
                        k2 = k-1;
                    } else {
                        k1 = k+1;
                        k2 = k;
                    }

                    Real invSpacingZ = dxInv[2];
                    if (z_node_arr) {
                        Real xface_z_k1 = fourth * ( z_node_arr(i,j,k1  ) + z_node_arr(i,j+1,k1  )
                                               + z_node_arr(i,j,k1+1) + z_node_arr(i,j+1,k1+1) );
                        Real xface_z_k2 = fourth * ( z_node_arr(i,j,k2  ) + z_node_arr(i,j+1,k2  )
                                               + z_node_arr(i,j,k2+1) + z_node_arr(i,j+1,k2+1) );
                        invSpacingZ = one / (xface_z_k1 - xface_z_k2);
                    }
                    Real density_on_u_face = half_value * ( cell_values(i,j,k,ConsDensity_comp) + cell_values(i-1,j,k,ConsDensity_comp) );
                    amrex::Real xvel_tend = -(invSpacingZ * lsforce_arr(i, j, k, 2)) * ( u(i, j, k1) - u(i, j, k2) );
                    xmom_forcing_arr(i, j, k) += xvel_tend * density_on_u_face;
                }
            });

            ParallelFor(tby, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                if (k >= kmin && k <= kmax) {
                    int k1, k2;
                    if (lsforce_arr(i, j, k, 2) >= 0.0)
                    {
                        k1 = k;
                        k2 = k-1;
                    } else {
                        k1 = k+1;
                        k2 = k;
                    }

                    Real invSpacingZ = dxInv[2];
                    if (z_node_arr) {
                        Real yface_z_k1 = fourth * ( z_node_arr(i,j,k1  ) + z_node_arr(i+1,j,k1  )
                                               + z_node_arr(i,j,k1+1) + z_node_arr(i+1,j,k1+1) );
                        Real yface_z_k2 = fourth * ( z_node_arr(i,j,k2  ) + z_node_arr(i+1,j,k2  )
                                               + z_node_arr(i,j,k2+1) + z_node_arr(i+1,j,k2+1) );
                        invSpacingZ = one / (yface_z_k1 - yface_z_k2);
                    }
                    Real density_on_v_face = 0.5 * ( cell_values(i,j,k,ConsDensity_comp) + cell_values(i,j-1,k,ConsDensity_comp) );
                    amrex::Real yvel_tend = -(invSpacingZ * lsforce_arr(i, j, k, 2)) * ( v(i, j, k1) - v(i, j, k2) );
                    ymom_forcing_arr(i, j, k) += yvel_tend * density_on_v_face;
                }
            });
        }

        if (l_wind_nudge)
        {
            ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                Real z = center_height_arr(i,j,k);
                if (l_lsforce || (z >= nudge_zlo && z <= nudge_zhi)) {
                    Real xvel_nudge_term = -((device_u_plane(k)/dptr_density_plane(k)) - (wind_coeff_n*xvel_nudge_n[k] + wind_coeff_np1*xvel_nudge_np1[k]));
                    xmom_forcing_arr(i, j, k) += tau * xvel_nudge_term * dptr_density_plane(k);
                }
            });

            ParallelFor(tby, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                Real z = center_height_arr(i,j,k);
                if (l_lsforce || (z >= nudge_zlo && z <= nudge_zhi)) {
                    Real yvel_nudge_term = -((dptr_yvel_plane(k)/dptr_density_plane(k)) - (wind_coeff_n*yvel_nudge_n[k] + wind_coeff_np1*yvel_nudge_np1[k]));
                    ymom_forcing_arr(i, j, k) += tau * yvel_nudge_term * dptr_density_plane(k);
                }
            });
        }


        if (is_slow_stage) {
            if (solveConfig.absorbSettings.sponge_mode == AbsorberKind::Sponge_File)
            {
                ApplyAbsorberZoneBCsForMom_ReadFromFile(solveConfig.absorbSettings, geom, tbx, tby, cell_values,
                                                    center_height_arr, xmom_forcing_arr, ymom_forcing_arr,
                                                    x_momentum_arr, y_momentum_arr, device_sponge_pointers_at_lev);
            }
            else if (solveConfig.absorbSettings.sponge_mode == AbsorberKind::Standard)
            {
                ApplyAbsorberZoneBCsForMom(solveConfig.absorbSettings, geom, tbx, tby, tbz,
                                        xmom_forcing_arr, ymom_forcing_arr, zmom_forcing_arr, x_momentum_arr, y_momentum_arr, rho_zface_store,
                                        r0, z_node_arr, center_height_arr);
            }

            if (solveConfig.packed_input_lateral_forcing) {

                const Array4<const Real>& xmom_predicted_state  = (*predicted_state_at_lev)[InteriorVarIds::xmom].array(mfi);
                const Array4<const Real>& ymom_predicted_state  = (*predicted_state_at_lev)[InteriorVarIds::ymom].array(mfi);
                const Array4<const Real>& zmom_predicted_state  = (*predicted_state_at_lev)[InteriorVarIds::zmom].array(mfi);
                const Array4<const Real>& cons_predicted_state   = (*predicted_state_at_lev)[InteriorVarIds::cons].array(mfi);
                ApplyBoundaryForcing_FromForecast(solveConfig, geom, tbx, tby, tbz, z_node_arr,
                                           xmom_forcing_arr, ymom_forcing_arr, zmom_forcing_arr,
                                           x_momentum_arr, y_momentum_arr, rho_zface_store,
                                           xmom_predicted_state, ymom_predicted_state, zmom_predicted_state,
                                           cons_predicted_state);
            }
        }

        if (solveConfig.forest_drag_enabled &&
           ((is_slow_stage && !use_vegetation_fast) || (!is_slow_stage && use_vegetation_fast))) {
            ParallelFor(tbx, tby, tbz,
            [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                const Real ux = u(i, j, k);
                const Real uy = fourth * ( v(i, j  , k  ) + v(i-1, j  , k  )
                                       + v(i, j+1, k  ) + v(i-1, j+1, k  ) );
                const Real uz = fourth * ( w(i, j  , k  ) + w(i-1, j  , k  )
                                       + w(i, j  , k+1) + w(i-1, j  , k+1) );
                const Real vel_mag_drag = std::sqrt(ux * ux + uy * uy + uz * uz);
                const Real drag_factor = half_value * (canopy_drag_arr(i, j, k) + canopy_drag_arr(i-1, j, k));
                const Real density_on_u_face = half_value * (cell_values(i, j, k, ConsDensity_comp) + cell_values(i-1, j, k, ConsDensity_comp));
                xmom_forcing_arr(i, j, k) -= density_on_u_face * drag_factor * ux * vel_mag_drag;
            },
            [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                const Real ux = fourth * ( u(i  , j  , k  ) + u(i  , j-1, k  )
                                       + u(i+1, j  , k  ) + u(i+1, j-1, k  ) );
                const Real uy = v(i, j, k);
                const Real uz = fourth * ( w(i  , j  , k  ) + w(i  , j-1, k  )
                                       + w(i  , j  , k+1) + w(i  , j-1, k+1) );
                const amrex::Real vel_mag_drag = std::sqrt(ux * ux + uy * uy + uz * uz);
                const Real drag_factor = half_value * (canopy_drag_arr(i, j, k) + canopy_drag_arr(i, j-1, k));
                const Real density_on_v_face = half_value * (cell_values(i, j, k, ConsDensity_comp) + cell_values(i, j-1, k, ConsDensity_comp));
                ymom_forcing_arr(i, j, k) -= density_on_v_face * drag_factor * uy * vel_mag_drag;
            },
            [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                const amrex::Real ux = fourth * ( u(i  , j  , k  ) + u(i+1, j  , k  )
                                              + u(i  , j  , k-1) + u(i+1, j  , k-1) );
                const amrex::Real uy = fourth * ( v(i  , j  , k  ) + v(i  , j+1, k  )
                                              + v(i  , j  , k-1) + v(i  , j+1, k-1) );
                const amrex::Real uz = w(i, j, k);
                const amrex::Real vel_mag_drag = std::sqrt(ux * ux + uy * uy + uz * uz);
                const Real drag_factor = half_value * (canopy_drag_arr(i, j, k) + canopy_drag_arr(i, j, k-1));
                const Real density_on_w_face = half_value * (cell_values(i, j, k, ConsDensity_comp) + cell_values(i, j, k-1, ConsDensity_comp));
                zmom_forcing_arr(i, j, k) -= density_on_w_face * drag_factor * uz * vel_mag_drag;
            });
        }
        const bool projected_drag_on = solveConfig.immersed_drag_in_projection(level);
        if (solveConfig.terrain_mode == TerrainKind::BodyForcing &&
           ((is_slow_stage && !use_obstacle_fast) || (!is_slow_stage && use_obstacle_fast))) {

            if (solveConfig.immersed_fraction_stress) {
                GroundDrag_Xmom_FractionStress(tbx, u, v, w, cell_values, blank_cell_arr, blank_xface_arr,
                                                           xmom_forcing_arr, geom, solveConfig, dt, time, projected_drag_on);
                GroundDrag_Ymom_FractionStress(tby, u, v, w, cell_values, blank_cell_arr, blank_yface_arr,
                                                           ymom_forcing_arr, geom, solveConfig, dt, time, projected_drag_on);
            } else {
                GroundDrag_Xmom(tbx, u, v, w, cell_values, blank_cell_arr, blank_xface_arr,
                                            center_height_arr, xmom_forcing_arr, geom, solveConfig, dt, projected_drag_on);
                GroundDrag_Ymom(tby, u, v, w, cell_values, blank_cell_arr, blank_yface_arr,
                                            center_height_arr, ymom_forcing_arr, geom, solveConfig, dt, projected_drag_on);
            }
            GroundDrag_Zmom(tbz, u, v, w, cell_values, blank_cell_arr, blank_zface_arr,
                                        center_height_arr, zmom_forcing_arr, geom, solveConfig, dt, projected_drag_on);
        }

        if (solveConfig.bldg_forcing_enabled(level, geom) &&
           ((is_slow_stage && !use_obstacle_fast) || (!is_slow_stage && use_obstacle_fast))) {
            const Real age = amrex::max(Real(0), time - static_cast<Real>(level_birth_time));
            const Real delay = solveConfig.immersed_momentum_ramp_delay;
            const Real duration = solveConfig.immersed_momentum_ramp_duration;
            const Real factor = (age <= delay && (delay > zero || duration > zero)) ? zero
                              : (duration > zero ? amrex::min(one, (age - delay) / duration) : one);
            const Real effective_coef = factor * solveConfig.immersed_cd_momentum;
            if (effective_coef > zero) {
                BuildingDrag_Xmom(tbx, u, v, w, cell_values, blank_cell_arr, blank_xface_arr,
                                              center_height_arr, xmom_forcing_arr, geom, solveConfig, dt,
                                              is_slow_stage, projected_drag_on, effective_coef);
                BuildingDrag_Ymom(tby, u, v, w, cell_values, blank_cell_arr, blank_yface_arr,
                                              center_height_arr, ymom_forcing_arr, geom, solveConfig, dt,
                                              is_slow_stage, projected_drag_on, effective_coef);
                BuildingDrag_Zmom(tbz, u, v, w, cell_values, blank_cell_arr, blank_zface_arr,
                                              center_height_arr, zmom_forcing_arr, geom, solveConfig, dt,
                                              is_slow_stage, projected_drag_on, effective_coef);
            }
        }

        if (is_slow_stage && (enforce_flux_x || enforce_flux_y)) {
            Real relax_rate = one / solveConfig.fixed_massflux_relax_time;
            constexpr Real area_floor = std::numeric_limits<Real>::min();
            Real fluxCorrX = (flux_area_x > zero) ? (fluxSumX_target - fluxSumX) / amrex::max(flux_area_x, area_floor) : zero;
            Real fluxCorrY = (flux_area_y > zero) ? (fluxSumY_target - fluxSumY) / amrex::max(flux_area_y, area_floor) : zero;

            if (enforce_flux_x) {
                ParallelFor(tbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                    xmom_forcing_arr(i, j, k) += relax_rate * fluxCorrX;
                });
            }
            if (enforce_flux_y) {
                ParallelFor(tby, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                    ymom_forcing_arr(i, j, k) += relax_rate * fluxCorrY;
                });
            }
        }

    }
}
