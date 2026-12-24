

#include <algorithm>
#include <limits>
#include <filesystem>
#include <memory>
#include "AtmSim_Constants.H"

#include "ATMSIM_STATE_LAW.H"
#include "ATMSIM_SaturationUtils.H"
#include "ATMSIM.H"
#include "ATMSIM_RestartFieldLoader.H"
#include "AMReX_buildInfo.H"
#include "AMReX_FileSystem.H"
#include "AMReX_Random.H"
#include "AMReX_WriteEBSurface.H"

#include "AtmSim_EpochTime.H"
#include "AtmSim_IntervalMeansCheckpoint.H"
#include "AtmSim_OutputSelect.H"
#include "ATMSIM_Utils.H"
#include "AtmSim_PlanarBoundary.H"
#include "ATMSIM_EBALLandAverageDown.H"
#include "ATMSIM_EBALLandFill.H"
#include "ATMSIM_EBALSkinInit.H"
#include "ATMSIM_EBALSoilInit.H"
#include "ATMSIM_EBALSurfaceMaps.H"
#include "ATMSIM_EBALTypeMaps.H"
#include "ATMSIM_TerrainGeometry.H"
#include "ATMSIM_TerrainFileChecks.H"
#include "ATMSIM_SourceTermHeaders.H"

using namespace amrex;

double ATMSIM::cpuClockStart        = 0.0;
double ATMSIM::carryCpuSeconds = 0.0;

Vector<RefineRule> ATMSIM::refine_criteria_list;

SolverSettings ATMSIM::solveConfig;

double ATMSIM::start_time    = 0.0;
double ATMSIM::stop_time     = std::numeric_limits<double>::max();

Real ATMSIM::cfl            = Real(0.8);
Real ATMSIM::sub_cfl_frac        = Real(0.7);
Real ATMSIM::first_step_dt_scale    = one;
Real ATMSIM::change_max     = Real(1.1);
double ATMSIM::initial_max_timestep = static_cast<double>(sentinel_large_value);
double ATMSIM:: dt_max        = 1.0e9;

bool ATMSIM::viscous_dt_check = false;
bool ATMSIM::viscous_dt_limit = false;
Real ATMSIM::viscous_cfl      = half_value;

int  ATMSIM::pinned_mri_dt_ratio = 0;
bool ATMSIM::pinned_dt_cfl_limit = true;

int  ATMSIM::verbose       = 0;
int  ATMSIM::mg_verbose    = 0;
bool ATMSIM::fft_enabled       = false;

int ATMSIM::nan_scan_enabled = 0;

int  ATMSIM::tally_interval  = -1;
double ATMSIM::tally_period       = -1.0;

int  ATMSIM::disturb_interval = -1;

int ATMSIM::recent_plot3d_step_1 = -1;
int ATMSIM::recent_plot3d_step_2 = -1;
int ATMSIM::recent_plot2d_step_1 = -1;
int ATMSIM::recent_plot2d_step_2 = -1;
int ATMSIM::recent_chkpt_step    = -1;

double ATMSIM::recent_plot3d_time_1 = 0.0;
double ATMSIM::recent_plot3d_time_2 = 0.0;
double ATMSIM::recent_plot2d_time_1 = 0.0;
double ATMSIM::recent_plot2d_time_2 = 0.0;
double ATMSIM::recent_chkpt_time    = 0.0;

bool ATMSIM::snap_file_on_restart = true;

OutputFormat ATMSIM::volume_type_1  = OutputFormat::None;
OutputFormat ATMSIM::volume_type_2  = OutputFormat::None;
OutputFormat ATMSIM::slab_type_1  = OutputFormat::None;
OutputFormat ATMSIM::slab_type_2  = OutputFormat::None;

Vector<Vector<std::string>> ATMSIM::init_data_paths = {{""}};
Vector<Vector<int>>         ATMSIM::nc_init_file_read_flags = {{0}};
Vector<Vector<double>>      ATMSIM::init_data_start_times;
Vector<Vector<int>>         ATMSIM::nc_init_file_tagged_flags;

std::string ATMSIM::lateral_bdy_path;

std::string ATMSIM::lower_bdy_path;
Vector<std::string> ATMSIM::lower_bdy_paths_by_level;

int  ATMSIM::emit_boundary_planes            = 0;
int  ATMSIM::boundary_snap_interval   = -1;
double ATMSIM::boundary_snap_period        = -1.0;
double ATMSIM::boundary_snap_start =  0.0;

int  ATMSIM::boundary_plane_input_count             = 0;

void
ATMSIM::Evolve ()
{
    BL_PROFILE_VAR("ATMSIM::Evolve()", evolve);

    double cur_time = static_cast<double>(t_new[0]);

    for (int step = istep[0]; (step < max_step) && (start_time+cur_time < stop_time); ++step)
    {
        if (datetime_on) {
            Print() << "\n" << formatStamp(start_time+cur_time, timestamp_pattern)
                    << " (" << cur_time << " s elapsed)" << std::endl;
        }
        Print() << "\nCoarse STEP " << step+1 << " starts ..." << std::endl;

        ComputeDt(step, cur_time);

        if (boundary_plane_input_count)
        {
            m_plane_reader->ingest_input_files(cur_time+start_time,dt[0],m_bc_fixed_vals);
        }

        seedTracers((ParGDBBase*)GetParGDB(),z_phys_nd,cur_time);

        if (solveConfig.packed_input_lateral_forcing) {
            for(int lev=0;lev<finest_level+1;lev++){
                InterpForcingFields(lev,cur_time,z_phys_nd,false);
            }
        }

        if (solveConfig.packed_input_surface_forcing) {
            for(int lev=0;lev<finest_level+1;lev++){
                InterpolateSurfaceForcing(lev,cur_time,z_phys_nd,false);
                load_raw_surface_fields(lev, false);
            }
        }

        auto dStepWallStart = amrex::second();

        int iteration = 1;
        timeStep(0, cur_time, iteration);

        cur_time += static_cast<double>(dt[0]);
        t_new[0] = cur_time;

        Print() << "Coarse STEP " << step+1 << " ends." << " TIME = " << cur_time
                << " DT = " << dt[0]  << std::endl;

        if (nan_scan_enabled > 0) {
            amrex::Print() << "Testing new state and vels for NaNs at end of timestep" << std::endl;
            for (int lev = 0; lev <= finest_level; ++lev) {
                find_nans_in_state(vars_next[lev][InteriorVarIds::cons]);
                find_nans_in_velocities(vars_next[lev][Vars::xvel],vars_next[lev][Vars::yvel],vars_next[lev][Vars::zvel]);
            }
        }

        if (verbose > 0)
        {
            auto dStepWallTime = amrex::second() - dStepWallStart;
            ParallelDescriptor::ReduceRealMax(dStepWallTime,ParallelDescriptor::IOProcessorNumber());
            amrex::Print() << "Timestep time = " << dStepWallTime << " seconds." << '\n';
        }

        post_timestep(step, cur_time, dt[0]);

        SaveAtIntermediateTime(step, cur_time);

#ifdef AMREX_MEM_PROFILING
        {
            std::ostringstream ss;
            ss << "[STEP " << step+1 << "]";
            MemProfiler::report(ss.str());
        }
#endif

        if (start_time+cur_time >= stop_time - 1.e-6*dt[0]) break;
    }

    SaveAtFinalTime();

    write_station_buffers();

    BL_PROFILE_VAR_STOP(evolve);
}

void
ATMSIM::post_timestep (int nstep, double time, double dt_coarse)
{
    BL_PROFILE("ATMSIM::post_timestep()");

    ibebal_report(nstep + 1, time);

    const bool sbm_moist_on = solveConfig.moist_physics_kind == MoistureScheme::SBM;
    auto emit_chamber_budget = [&] () {
        chamber_budget_tracker->report(
            nstep + 1, time, vars_next[0][Vars::cons], geom[0],
            solveConfig.moist_physics_kind == MoistureScheme::SaturationAdjust);
    };
    if (chamber_budget_tracker && !sbm_moist_on) {
        emit_chamber_budget();
    }

    particleStore.Redistribute(z_phys_nd);
    if (solveConfig.diffusionSettings.nonmoist_species_count > 0) {
        for (int lev = 0; lev <= finest_level; ++lev) {
            micro->Sync_Diagnostic_Field_Lev(lev, vars_next[lev][Vars::cons], *z_phys_nd[lev]);
        }
    }

    if (solveConfig.moist_physics_kind != MoistureScheme::None) {
        micro->WriteStepOutputs(nstep + 1, static_cast<Real>(time), z_phys_nd, file_name_digits);
    }

    if (solveConfig.coupling_mode == FeedbackMode::Feedback)
    {
        if (finest_level > 0) { sync_with_finer(0); }

        if (sbm_state_mgr && sbm_moist_on) {
            sbm_sync_levels(nstep);
        }
    }

    if (chamber_budget_tracker && sbm_moist_on) {
        emit_chamber_budget();
    }
    if (sbm_state_mgr && sbm_moist_on) {
        verify_sbm_budget(nstep);
    }

    if (interval_action_due(nstep, time, dt_coarse, tally_interval, tally_period)) {
        tally_integrated_quantities(time);
        tally_derived_quantities(time);
        tally_energy_quantities(time);
        tally_acoustic_energy(time);
    }

    if (solveConfig.perturbation_active_anywhere()) {
        if (interval_action_due(nstep, time, dt_coarse, disturb_interval, -one)) {
            turb_pert_obj.debug(time);
        }
    }

    if (profile_int > 0 && (nstep+1) % profile_int == 0) {
        if (use_cell_center_profiles) {
            dump_1D_profiles(time);
        } else {
            dump_1D_profiles_stag(time);
        }
    }

    if (solveConfig.rad_uses_iface())
    {
        if ( rad_datalog_int > 0 &&
             (((nstep+1) % rad_datalog_int == 0) || (nstep==0)) ) {
            if (rad[0]->hasLogOpen()) {
                rad[0]->WriteHistory(time + start_time);
            }
        }
    }

    if (emit_boundary_planes)
    {
      if (interval_action_due(istep[0], time, dt_coarse, boundary_snap_interval, boundary_snap_period,
                                boundary_snap_start))
      {
         dump_bndry_planes(istep[0], time+start_time);
      }
    }

    if ( solveConfig.terrain_mode == TerrainKind::DeformingMesh )
    {
      for (int lev = finest_level; lev >= 0; lev--)
      {
        MultiFab::Copy(*z_phys_nd[lev], *z_node_new_mf[lev], 0, 0, 1, z_phys_nd[lev]->nGrowVect());
        MultiFab::Copy(  *jacobian_cc[lev],   *jacobian_cc_new[lev], 0, 0, 1,   jacobian_cc[lev]->nGrowVect());
        MultiFab::Copy(background_state[lev],reference_state_new[lev],0,0,ReferenceProfile::num_comps,background_state[lev].nGrowVect());

        build_cell_z(geom[lev],*z_phys_nd[lev],*z_phys_center[lev]);
      }
      for (int lev = 0; lev <= finest_level; ++lev) {
        refresh_zsfc_node(lev);
      }
    }

    if (line_probe && interval_action_due(nstep+1, time, dt_coarse, line_probe_interval, line_sample_period,
                                              line_sample_onset_time)) {
        drive_line_sampler(*line_probe);
    }
    if (sheet_sampler && interval_action_due(nstep+1, time, dt_coarse, sheet_sampling_interval, sheet_sampling_per,
                                               sheet_sampling_start_time)) {
        sheet_sampler->get_probe_data(geom, vars_next, z_phys_center, sampler_volfrac_mf());
        sheet_sampler->dump_probe_data(t_new, istep, ref_ratio, geom);
    }

    if (station_sampler_obj &&
        interval_action_due(nstep+1, time, dt_coarse, station_stride_steps, station_stride_period,
                              station_stride_start)) {
        sample_station_set(static_cast<Real>(time));
    }

    if (solveConfig.io_cyclone_eye_tracker and
         (nstep == 0 or (m_volume_plot_stride_1 > 0 and nstep%m_volume_plot_stride_1 == 0))) {

        int levc=finest_level;

        MultiFab& X_vel_new = vars_next[levc][Vars::xvel];
        MultiFab& Y_vel_new = vars_next[levc][Vars::yvel];
        MultiFab& Z_vel_new = vars_next[levc][Vars::zvel];

        MultiFab mf_cc_velocity(grids[levc], dmap[levc], AMREX_SPACEDIM, IntVect(0,0,0));
        average_face_to_cellcenter(mf_cc_velocity,0,{AMREX_D_DECL(&X_vel_new,&Y_vel_new,&Z_vel_new)},0);

        int cyclone_eye_i_glob, cyclone_eye_j_glob;
        Real cyclone_eye_latitude, cyclone_eye_longitude;

        CycloneEyeTracker(solveConfig, mf_cc_velocity,
                            cyclone_eye_i_glob, cyclone_eye_j_glob,
                            cyclone_eye_latitude, cyclone_eye_longitude);

        CycloneMaxVelTracker(geom[levc],
                               mf_cc_velocity,
                               t_new[0]);

        CycloneMinPressureTracker(solveConfig.moist_physics_kind,
                                    geom[levc],
                                    vars_next[levc][Vars::cons],
                                    t_new[0]);

        CycloneSurfaceFluxesTracker(cyclone_eye_i_glob,
                                      cyclone_eye_j_glob,
                                      cyclone_eye_latitude,
                                      cyclone_eye_longitude,
                                      t_new[0]);

        std::string outname_tracker = MakeVortexTrackFilename_Circle(nstep);
        std::string outname_xy      = MakeVortexTrackFilename_xy(nstep);
        std::string outname_latlon  = MakeVortexTrackFilename_latlon(nstep);
        std::string outname_maxvel  = MakeVortexTrackFilename_maxvel(nstep);
        std::string outname_minpres  = MakeVortexTrackFilename_minpressure(nstep);
        std::string outname_sfc_flux = MakeVortexTrackFilename_surface_fluxes(nstep);

        if (ParallelDescriptor::IOProcessor()) {
            SaveVTKPolyline(outname_tracker, cyclone_tracker_circle);
            SaveVTKPolyline(outname_xy, cyclone_eye_track_xy);
            SaveLinePlot(outname_latlon, cyclone_eye_track_latlon);
            SaveLinePlot(outname_maxvel, cyclone_maxvel_vs_time);
            SaveLinePlot(outname_minpres, cyclone_minpressure_vs_time);
            SaveLinePlot(outname_sfc_flux, cyclone_surface_fluxes_vs_time);
        }
    }
}

void
ATMSIM::sync_with_finer (int lev)
{
    BL_PROFILE("ATMSIM::sync_with_finer()");
    AMREX_ASSERT(lev < finest_level);
    int ncomp = vars_next[0][Vars::cons].nComp();
    int reflux_start_comp;
    if (solveConfig.compressibility_mode[lev] == CompressionMode::BasePressureWeighted ||
        iface_momentum_enabled(lev+1)) {
        reflux_start_comp = ConsDensity_comp;
    } else {
        reflux_start_comp = RhoPotTemp_comp;
    }
    const int n_reflux_comps = ncomp - reflux_start_comp;

    MultiFab reflux_delta(vars_next[lev][Vars::cons].boxArray(),
                         vars_next[lev][Vars::cons].DistributionMap(), n_reflux_comps, 0);
    reflux_delta.setVal(zero);
    getRefluxLedger(lev+1)->Reflux(reflux_delta, reflux_start_comp, 0, n_reflux_comps);

    for (MFIter mfi(vars_next[lev][Vars::cons], TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        const Array4<      Real> cell_state_arr = vars_next[lev][Vars::cons].array(mfi);
        const Array4<const Real> reflux_fixup_arr = reflux_delta.const_array(mfi);
        const Array4<const Real>  mapfac_x_arr = mapfac[lev][MapFactorField::m_x]->const_array(mfi);
        const Array4<const Real>  mapfac_y_arr = mapfac[lev][MapFactorField::m_y]->const_array(mfi);
        if (SolverSettings::grid_kind == MeshType::UniformSpacing) {
            ParallelFor(bx, n_reflux_comps, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
            {
                cell_state_arr(i,j,k,reflux_start_comp+n) += reflux_fixup_arr(i,j,k,n) * (mapfac_x_arr(i,j,0)*mapfac_y_arr(i,j,0));
            });
        } else {
            const Array4<const Real>   jac_arr = jacobian_cc[lev]->const_array(mfi);
            ParallelFor(bx, n_reflux_comps, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
            {
                cell_state_arr(i,j,k,reflux_start_comp+n) += reflux_fixup_arr(i,j,k,n) * (mapfac_x_arr(i,j,0)*mapfac_y_arr(i,j,0))
                                               / jac_arr(i,j,k);
            });
        }
    }

    int src_comp = (solveConfig.compressibility_mode[lev] == CompressionMode::BaseDensityWeighted) ? 1 : 0;
    int num_comp = ncomp - src_comp;
    AverageDownTo(lev,src_comp,num_comp);

    push_precip_totals_down(lev);

    if (land_relaxation_model.ebal_prognostic_active() &&
        ebal_runs_on(lev+1))
    {
        const IntVect ratio_2d(refRatio(lev)[0], refRatio(lev)[1], 1);
        const Vector<MultiFab*> coarse_vars = land_relaxation_model.ebal_prognostic_vars(lev);
        const Vector<MultiFab*> fine_vars = land_relaxation_model.ebal_prognostic_vars(lev+1);
        AMREX_ALWAYS_ASSERT(fine_vars.size() == coarse_vars.size());
        const iMultiFab* coarse_surf_mask = land_flag_lev[lev  ].empty() ? nullptr : land_flag_lev[lev  ][0].get();
        const iMultiFab* fine_surf_mask = land_flag_lev[lev+1].empty() ? nullptr : land_flag_lev[lev+1][0].get();
        const bool land_restricted = coarse_surf_mask && fine_surf_mask &&
                               (ebal_surface_mask_has_water(coarse_surf_mask) ||
                                ebal_surface_mask_has_water(fine_surf_mask));
        if (land_restricted) {
            const Vector<const MultiFab*> fine_readonly(fine_vars.begin(), fine_vars.end());
            ebal_average_down_land(fine_readonly, coarse_vars, *fine_surf_mask, *coarse_surf_mask, ratio_2d);
        } else {
            for (int n = 0; n < fine_vars.size(); ++n) {
                if (coarse_vars[n] && fine_vars[n]) {
                    average_down(*fine_vars[n], *coarse_vars[n], 0, fine_vars[n]->nComp(), ratio_2d);
                }
            }
        }
    }
}

void
ATMSIM::apply_custom_forcing (int lev, Real time)
{
    auto forcing_grid_ba = [&] (bool spatial) {
        BoxList src_box_list = vars_next[lev][Vars::cons].boxArray().boxList();
        if (!spatial) {
            for (auto& b : src_box_list) {
                b.setRange(0, 0, 1);
                b.setRange(1, 0, 1);
            }
        }
        return BoxArray(std::move(src_box_list));
    };

    if (solveConfig.user_rhotheta_forcing) {
        rhotheta_forcing[lev] = std::make_unique<MultiFab>(forcing_grid_ba(solveConfig.spatial_rhotheta_source),
                                                       vars_next[lev][Vars::cons].DistributionMap(), 1, 0);
        rhotheta_forcing[lev]->setVal(0.);
        prob->refresh_thermal_sources(time, rhotheta_forcing[lev].get(),
                                      geom[lev], z_phys_center[lev], level_heights_stag[lev]);
    }

    if (solveConfig.user_moisture_forcing) {
        rhoqt_forcing[lev] = std::make_unique<MultiFab>(forcing_grid_ba(solveConfig.spatial_moisture_source),
                                                    vars_next[lev][Vars::cons].DistributionMap(), 1, 0);
        rhoqt_forcing[lev]->setVal(0.);
        prob->refresh_moisture_sources(time, rhoqt_forcing[lev].get(),
                                   geom[lev], z_phys_center[lev], level_heights_stag[lev]);
    }

    if (solveConfig.user_w_subsidence) {
        const int domlen = geom[lev].Domain().length(2) + 1;
        host_subsidence_w[lev].assign(domlen, 0.0_rt);
        d_subsidence_w[lev].resize(domlen);
        Gpu::copy(Gpu::hostToDevice, host_subsidence_w[lev].begin(), host_subsidence_w[lev].end(),
                  d_subsidence_w[lev].begin());
        prob->refresh_subsidence_velocity(time, host_subsidence_w[lev], d_subsidence_w[lev], background_state[lev],
                                  geom[lev], z_phys_nd[lev], level_heights_stag[lev]);
    }
}

void
ATMSIM::MakeLevelMeans ()
{
    int lev = 0;

    if (solveConfig.coupling_mode == FeedbackMode::Feedback) {
        AverageDown();
    }

    MultiFab mf(grids[lev], dmap[lev], 5, 0);

    int vert_axis = 2;
    auto domain = geom[0].Domain();

    bool moisture_active = (solveConfig.moist_physics_kind != MoistureScheme::None);
    bool base_weighted = (solveConfig.compressibility_mode[lev] != CompressionMode::DensityEvolving);

    for (MFIter mfi(mf); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        auto  patch_arr = mf.array(mfi);
        auto const  hydrostatic_ref_arr = background_state[lev].const_array(mfi);
        auto const cell_state_arr = vars_next[lev][Vars::cons].const_array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            Real dens = cell_state_arr(i, j, k, ConsDensity_comp);
            patch_arr(i, j, k, 0) = dens;
            patch_arr(i, j, k, 1) = cell_state_arr(i, j, k, RhoPotTemp_comp) / dens;
            if (!moisture_active) {
                if (base_weighted) {
                    patch_arr(i,j,k,2) = hydrostatic_ref_arr(i,j,k,ReferenceProfile::pbase_comp);
                } else {
                    patch_arr(i,j,k,2) = getPressureFromRhoTheta(cell_state_arr(i,j,k,RhoPotTemp_comp));
                }
            }
        });
    }

    if (moisture_active)
    {
        for (MFIter mfi(mf); mfi.isValid(); ++mfi) {
            const Box& bx = mfi.validbox();
            auto  patch_arr = mf.array(mfi);
            auto const  hydrostatic_ref_arr = background_state[lev].const_array(mfi);
            auto const cell_state_arr = vars_next[lev][Vars::cons].const_array(mfi);
            int ncomp = vars_next[lev][Vars::cons].nComp();

            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                Real dens = cell_state_arr(i, j, k, ConsDensity_comp);
                if (base_weighted) {
                    patch_arr(i,j,k,2) = hydrostatic_ref_arr(i,j,k,ReferenceProfile::pbase_comp);
                } else {
                    Real qv = cell_state_arr(i, j, k, RhoMoist1_comp) / dens;
                    patch_arr(i, j, k, 2) = getPressureFromRhoTheta(cell_state_arr(i, j, k, RhoPotTemp_comp), qv);
                }
                patch_arr(i, j, k, 3) = (ncomp > RhoMoist1_comp ? cell_state_arr(i, j, k, RhoMoist1_comp) / dens : zero);
                patch_arr(i, j, k, 4) = (ncomp > RhoMoist2_comp ? cell_state_arr(i, j, k, RhoMoist2_comp) / dens : zero);
            });
        }

        Gpu::HostVector<Real> level_mean_vapor          = sumToLine(mf,3,1,domain,vert_axis);
        Gpu::HostVector<Real> level_mean_cloud          = sumToLine(mf,4,1,domain,vert_axis);
    }

    Gpu::HostVector<Real> h_mean_density     = sumToLine(mf,0,1,domain,vert_axis);
    Gpu::HostVector<Real> h_mean_temperature = sumToLine(mf,1,1,domain,vert_axis);
    Gpu::HostVector<Real> h_mean_pressure    = sumToLine(mf,2,1,domain,vert_axis);

    int n_z_cells = domain.length(vert_axis);
    Real slab_area = static_cast<Real>(domain.length(0)*domain.length(1));
    int profile_n = static_cast<int>(h_mean_density.size());

    for (int k = 0; k < profile_n; ++k) {
        plane_mean_density[k]     /= slab_area;
        plane_mean_temperature[k] /= slab_area;
        plane_mean_pressure[k]    /= slab_area;
        if (solveConfig.moist_physics_kind != MoistureScheme::None)
        {
            plane_mean_cloud[k]          /= slab_area;
            plane_mean_vapor[k]          /= slab_area;
        }
    }

    d_horiz_mean_density.resize(n_z_cells, 0.0_rt);
    d_horiz_mean_temperature.resize(n_z_cells, 0.0_rt);
    d_horiz_mean_pressure.resize(n_z_cells, 0.0_rt);

    Gpu::copy(Gpu::hostToDevice, plane_mean_density.begin(), plane_mean_density.end(), d_horiz_mean_density.begin());
    Gpu::copy(Gpu::hostToDevice, plane_mean_temperature.begin(), plane_mean_temperature.end(), d_horiz_mean_temperature.begin());
    Gpu::copy(Gpu::hostToDevice, plane_mean_pressure.begin(), plane_mean_pressure.end(), d_horiz_mean_pressure.begin());

    if (solveConfig.moist_physics_kind != MoistureScheme::None)
    {
        d_horiz_mean_qv.resize(n_z_cells, 0.0_rt);
        d_horiz_mean_qc.resize(n_z_cells, 0.0_rt);
        Gpu::copy(Gpu::hostToDevice, plane_mean_vapor.begin(), plane_mean_vapor.end(), d_horiz_mean_qv.begin());
        Gpu::copy(Gpu::hostToDevice, plane_mean_cloud.begin(), plane_mean_cloud.end(), d_horiz_mean_qc.begin());
    }
}

void
ATMSIM::MakeComponentAverage (Vector<Real>& horiz_profile, MultiFab& S, int n)
{
    int vert_dim = AMREX_SPACEDIM-1;
    auto domain = geom[0].Domain();
    int n_z_cells = domain.length(vert_dim);
    int z_first_idx = domain.smallEnd()[vert_dim];
    Real slab_area = static_cast<Real>(domain.length(0)*domain.length(1));

    horiz_profile.resize(n_z_cells, 0.0_rt);

    for (MFIter mfi(S); mfi.isValid(); ++mfi) {
        const Box& box = mfi.validbox();
        const IntVect& se = box.smallEnd();
        const IntVect& be = box.bigEnd();

        auto      patch_arr = S[mfi].array();

        FArrayBox reduce_patch(box, 1, The_Async_Arena());
        auto staged_value_arr   = reduce_patch.array();

        ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            staged_value_arr(i, j, k, 0) = patch_arr(i,j,k,n);
        });

        for (int k=se[vert_dim]; k <= be[vert_dim]; ++k) {
            Box kbox(box); kbox.setSmall(vert_dim,k); kbox.setBig(vert_dim,k);
            horiz_profile[k-z_first_idx] += reduce_patch.sum<RunOn::Device>(kbox,0);
        }
    }

    ParallelDescriptor::ReduceRealSum(horiz_profile.dataPtr(), static_cast<int>(horiz_profile.size()));

    for (int k = 0; k < n_z_cells; ++k) {
        horiz_profile[k]     /= slab_area;
    }
}

bool
ATMSIM::plotDueNow (double cur_time, const int nstep, const int plot_int, const double plot_per,
               const double dt_0, double& next_write_time)
{
    bool dump_now = false;

    if ( plot_int > 0) {

        dump_now = (nstep % plot_int == 0);

    } else if (plot_per > zero) {

        amrex::Print() << "CUR NEXT PER " << cur_time << " " << next_write_time << " " << plot_per << std::endl;

        dump_now = (cur_time > (next_write_time - 0.1*dt_0));
    }

    return dump_now;
}

void
ATMSIM::SaveAtIntermediateTime (int step, double cur_time)
{
    int n_plot3d_written = 0;
    bool interval_stats_flushed = false;
    if (plotDueNow(cur_time, step+1, m_volume_plot_stride_1, m_volume_plot_period_1, dt[0], recent_plot3d_time_1)) {
        recent_plot3d_step_1 = step+1;
        const bool plot_written = Save3DPlotFile(1,volume_type_1,snap3d_var_names_1);
        if (plot_written) {
            ++n_plot3d_written;
            interval_stats_flushed = interval_stats_flushed ||
                atmsim_plotfile::plot3d_selection_has_window_mean_diag(snap3d_var_names_1);
        }
        for (int lev = 0; lev <= finest_level; ++lev) {lsm.Plot(lev, step+1);}
        if (m_volume_plot_period_1 > zero) {recent_plot3d_time_1 += m_volume_plot_period_1;}
    }
    if (plotDueNow(cur_time, step+1, m_volume_plot_stride_2, m_volume_plot_period_2, dt[0], recent_plot3d_time_2)) {
        recent_plot3d_step_2 = step+1;
        const bool plot_written = Save3DPlotFile(2,volume_type_2,snap3d_var_names_2);
        if (plot_written) {
            ++n_plot3d_written;
            interval_stats_flushed = interval_stats_flushed ||
                atmsim_plotfile::plot3d_selection_has_window_mean_diag(snap3d_var_names_2);
        }
        for (int lev = 0; lev <= finest_level; ++lev) {lsm.Plot(lev, step+1);}
        if (m_volume_plot_period_2 > zero) {recent_plot3d_time_2 += m_volume_plot_period_2;}
    }
    ClearWindowAveragesAfter3DBatch(n_plot3d_written,
                                           interval_stats_flushed);

    if (plotDueNow(cur_time, step+1, m_planar_plot_stride_1, m_planar_plot_period_1, dt[0], recent_plot2d_time_1)) {
        recent_plot2d_step_1 = step+1;
        Save2DPlotFile(1,slab_type_1,snap2d_var_names_1);
        if (m_planar_plot_period_1 > zero) {recent_plot2d_time_1 += m_planar_plot_period_1;}
    }

    if (plotDueNow(cur_time, step+1, m_planar_plot_stride_2, m_planar_plot_period_2, dt[0], recent_plot2d_time_2)) {
        recent_plot2d_step_2 = step+1;
        Save2DPlotFile(2,slab_type_2,snap2d_var_names_2);
        if (m_planar_plot_period_2 > zero) {recent_plot2d_time_2 += m_planar_plot_period_2;}
    }

    for (int i = 0; i < m_subvol_int.size(); i++) {
        if (plotDueNow(cur_time, step+1, m_subvol_int[i], m_subvol_cadence[i], dt[0], recent_subvol_time[i])) {
            recent_subvol_step[i] = step+1;
            SaveSubvolume(i,subbox3d_var_list);
            if (m_subvol_cadence[i] > zero) {recent_subvol_time[i] += m_subvol_cadence[i];}
        }
    }

    if (plotDueNow(cur_time, step+1, m_check_int, m_checkpoint_period, dt[0], recent_chkpt_time)) {
        recent_chkpt_step = step+1;
        WriteCheckpointFile();
        if (m_checkpoint_period > zero) {recent_chkpt_time += m_checkpoint_period;}
    }
}

void
ATMSIM::SaveAtFinalTime ()
{
    int n_plot3d_written = 0;
    bool interval_stats_flushed = false;
    if ( (m_volume_plot_stride_1 > 0 || m_volume_plot_period_1 > zero) && istep[0] > recent_plot3d_step_1 ) {
        const bool plot_written = Save3DPlotFile(1,volume_type_1,snap3d_var_names_1);
        if (plot_written) {
            ++n_plot3d_written;
            interval_stats_flushed = interval_stats_flushed ||
                atmsim_plotfile::plot3d_selection_has_window_mean_diag(snap3d_var_names_1);
        }
        if (m_volume_plot_period_1 > zero) {recent_plot3d_time_1 += m_volume_plot_period_1;}
    }
    if ( (m_volume_plot_stride_2 > 0 || m_volume_plot_period_2 > zero) && istep[0] > recent_plot3d_step_2) {
        const bool plot_written = Save3DPlotFile(2,volume_type_2,snap3d_var_names_2);
        if (plot_written) {
            ++n_plot3d_written;
            interval_stats_flushed = interval_stats_flushed ||
                atmsim_plotfile::plot3d_selection_has_window_mean_diag(snap3d_var_names_2);
        }
        if (m_volume_plot_period_2 > zero) {recent_plot3d_time_2 += m_volume_plot_period_2;}
    }
    ClearWindowAveragesAfter3DBatch(n_plot3d_written,
                                           interval_stats_flushed);
    if ( (m_planar_plot_stride_1 > 0 || m_planar_plot_period_1 > zero) && istep[0] > recent_plot2d_step_1 ) {
        Save2DPlotFile(1,slab_type_1,snap2d_var_names_1);
        if (m_planar_plot_period_1 > zero) {recent_plot2d_time_1 += m_planar_plot_period_1;}
    }
    if ( (m_planar_plot_stride_2 > 0 || m_planar_plot_period_2 > zero) && istep[0] > recent_plot2d_step_2) {
        Save2DPlotFile(2,slab_type_2,snap2d_var_names_2);
        if (m_planar_plot_period_2 > zero) {recent_plot2d_time_2 += m_planar_plot_period_2;}
    }

    for (int i = 0; i < m_subvol_int.size(); i++) {
        if ( (m_subvol_int[i] > 0 || m_subvol_cadence[i] > zero) && istep[0] > recent_subvol_step[i]) {
            SaveSubvolume(i,subbox3d_var_list);
            if (m_subvol_cadence[i] > zero) {recent_subvol_time[i] += m_subvol_cadence[i];}
        }
    }

    if ( (m_check_int > 0 || m_checkpoint_period > zero) && istep[0] > recent_chkpt_step) {
        WriteCheckpointFile();
        if (m_checkpoint_period > zero) {recent_chkpt_time += m_checkpoint_period;}
    }
}

void
ATMSIM::ClearWindowAverages ()
{
    for (int lev = 0; lev <= finest_level; ++lev) {
        if (interval_averages[lev] != nullptr) {
            interval_averages[lev]->setVal(zero);
            t_mean_count[lev] = 0.0;
        }
    }
}

void
ATMSIM::ClearWindowAveragesAfter3DBatch (int plotfiles_done,
                                             bool interval_stats_flushed)
{
    if (!atmsim_plotfile::plot3d_batch_resets_window_means(
            plotfiles_done, interval_stats_flushed,
            solveConfig.accumulate_mean_vars,
            solveConfig.mean_vars_restart_mode)) {
        return;
    }

    ClearWindowAverages();
}

void
ATMSIM::dump_bndry_planes (int step, double time)
{
    if (!m_plane_writer) { return; }

    PopulateCoarseLevelPatch(0, t_new[0], {&vars_next[0][Vars::cons], &vars_next[0][Vars::xvel],
                       &vars_next[0][Vars::yvel], &vars_next[0][Vars::zvel]});

    for (int lev = 1; lev <= BoundaryPlaneWriter::get_plane_level(); ++lev) {
        bool fill_set_enabled = false;
        PopulateFineLevelPatch(lev, t_new[lev], {&vars_next[lev][Vars::cons], &vars_next[lev][Vars::xvel],
                           &vars_next[lev][Vars::yvel], &vars_next[lev][Vars::zvel]},
                           {&vars_next[lev][Vars::cons], &mom_x_new[lev], &mom_y_new[lev], &mom_z_new[lev]},
                           fill_set_enabled);
    }

    bool moist_enabled = (micro->Get_Field_Moist_Size() > 0);
    m_plane_writer->save_planes(step, time, vars_next, moist_enabled);
}
