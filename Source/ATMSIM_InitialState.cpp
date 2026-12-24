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

void
ATMSIM::InitData ()
{
    BL_PROFILE_VAR("ATMSIM::InitData()", InitData);
    PrepareInitialState_pre();
    InitData_post();
    if (!m_ebal_surface_layer_checked) { validate_ebal_surface_layer(); }
    BL_PROFILE_VAR_STOP(InitData);
}

void
ATMSIM::PrepareInitialState_pre ()
{
    if (m_driver_has_air_to_sea_coupling && verbose > 0) {
        amrex::Print() << "ATMSIM PrepareInitialState_pre: driver-managed atm2ocn coupling enabled"
                       << " is_feedback=" << (m_driver_bidirectional_link ? 1 : 0)
                       << " active_contract="
                       << (m_driver_air_to_sea_state_mode ? "state" : "flux")
                       << "\n";
    }

    cpuClockStart = ParallelDescriptor::second();

    if (boundary_plane_input_count && emit_boundary_planes) {
        ParmParse pp("sim");
        std::string read_folder, write_folder;
        pp.query("bndry_file", read_folder);
        pp.query("bndry_output_planes_file", write_folder);
        auto folder = [] (const std::string& name) {
            std::error_code ec;
            const auto abs = std::filesystem::absolute(std::filesystem::path(name), ec);
            auto p = std::filesystem::weakly_canonical(abs, ec);
            if (ec) { p = abs.lexically_normal(); }
            return p.has_filename() ? p : p.parent_path();
        };
        std::error_code err_same;
        const bool shared_folder = !read_folder.empty() && !write_folder.empty() &&
            (folder(read_folder) == folder(write_folder) || std::filesystem::equivalent(read_folder, write_folder, err_same));
        if (shared_folder) {
            Abort("sim.bndry_file and sim.bndry_output_planes_file name the same folder (" + read_folder +
                  "); the run would overwrite the boundary planes it reads");
        }
    }

    if (boundary_plane_input_count) {
        Print() << "Defining r2d for the first time " << std::endl;
        m_plane_reader = std::make_unique<BoundaryPlaneReader>(geom[0], solveConfig.rdOverCp);
    }

    if (restart_chkfile.empty()) {
        {
            InitFromScratch(zero);
        }
    } else {
        setup_domain_boundaries();
    }

    solveConfig.validate_solver_settings(max_level,geom,physical_bc_kind);
}

void
ATMSIM::FlagSlopeAtOpenFaces (int lev)
{
    if (solveConfig.terrain_mode != TerrainKind::StaticConforming &&
        solveConfig.terrain_mode != TerrainKind::DeformingMesh) { return; }
    if (solveConfig.use_file_driven_bcs) { return; }
    if (solveConfig.implicit_terrain_coupling || viscous_dt_limit) { return; }
    const TurbulenceConfig& tc = solveConfig.turbSettings[lev];
    if (tc.planar_smag_slope_limiter || tc.planar_smag_kh_cap > zero) { return; }

    Array<bool,4> open;
    Array<std::string,4> names;
    bool any_through_face = false;
    for (int f = 0; f < 4; ++f) {
        const Orientation ori(f/2, (f%2 == 0) ? Orientation::low : Orientation::high);
        const ATMSIM_BC bc = physical_bc_kind[ori];
        open[f] = !geom[0].isPeriodic(ori.coordDir()) &&
                  (bc == ATMSIM_BC::inflow  || bc == ATMSIM_BC::outflow || bc == ATMSIM_BC::throughflow ||
                   bc == ATMSIM_BC::high_order_outflow || bc == ATMSIM_BC::open);
        names[f] = side_bc_kind[ori];
        any_through_face = any_through_face || open[f];
    }
    if (!any_through_face) { return; }

    sloped_face_warned.resize(finest_level+1, Array<bool,4>{false, false, false, false});
    const int band = NeededGhostWidth(solveConfig);
    auto slopes = atmsim_terrain_file::EdgeBandSlopes(*z_phys_nd[lev], *mapfac[lev][MapFactorField::m_x],
                                                   *mapfac[lev][MapFactorField::m_y], geom[lev], band);
    for (int f = 0; f < 4; ++f) {
        if (sloped_face_warned[lev][f]) { slopes[f] = Real(-1.); }
        if (open[f] && slopes[f] > atmsim_terrain_file::open_face_slope_limit) { sloped_face_warned[lev][f] = true; }
    }
    Print() << atmsim_terrain_file::OpenEdgeSlopeWarning(lev, band, slopes, open, names);
}

void
ATMSIM::validate_boundary_file_faces ()
{
    if (SolverSettings::grid_kind != MeshType::VaryingSpacing || !z_phys_nd[0]) { return; }

    const Box& domain = geom[0].Domain();
    const Real tol    = Real(1.e-8) * geom[0].CellSize(2);
    Gpu::DeviceVector<Real> z_levels_dev(level_heights_stag[0].size());
    Gpu::copy(Gpu::hostToDevice, level_heights_stag[0].begin(), level_heights_stag[0].end(), z_levels_dev.begin());
    const Real* zlev_ptr = z_levels_dev.data();
    const int   klo  = domain.smallEnd(2);

    for (int dir = 0; dir < 2; ++dir) {
        for (const auto side : {Orientation::low, Orientation::high}) {
            const Orientation face(dir, side);
            if (!m_fixed_file_face[face]) { continue; }

            Box slab = surroundingNodes(domain);
            const int n = face.isLow() ? domain.smallEnd(dir) : domain.bigEnd(dir) + 1;
            slab.setSmall(dir, n);
            slab.setBig(dir, n);

            ReduceOps<ReduceOpMax> reduce_op;
            ReduceData<Real> reduce_data(reduce_op);
            using ReduceTuple = typename decltype(reduce_data)::Type;
            for (MFIter mfi(*z_phys_nd[0]); mfi.isValid(); ++mfi) {
                const Box b = mfi.validbox() & slab;
                if (!b.ok()) { continue; }
                const auto z = z_phys_nd[0]->const_array(mfi);
                reduce_op.eval(b, reduce_data, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept -> ReduceTuple
                {
                    return { std::abs(z(i,j,k) - zlev_ptr[k-klo]) };
                });
            }
            Real dev = amrex::get<0>(reduce_data.value());
            ParallelDescriptor::ReduceRealMax(dev);

            if (dev > tol) {
                const std::string& name = FaceLabelNames[face];
                Abort(name + ".dirichlet_data_path cannot be used where the terrain moves the face's levels off "
                      "the flat-grid heights: it holds one value per grid level at those heights, not at "
                      "the heights of the face's cells. Use " + name + ".profile_spec = file, which "
                      "takes the profile at each cell's height above the local ground.");
            }
        }
    }
}

void
ATMSIM::load_initial_edge_planes (Real time)
{
    m_plane_reader->load_time_table();

    double dt_unused = 0.0;
    m_plane_reader->ingest_input_files(static_cast<double>(time)+start_time,dt_unused,m_bc_fixed_vals);
}

void
ATMSIM::InitData_post ()
{
    validate_boundary_file_faces();

    if (solveConfig.advectionSettings.has_no_flux_faces)
    {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(finest_level == 0,
            "Thin immersed_somewhere body with refinement not currently supported.");
        if (SolverSettings::grid_kind != MeshType::UniformSpacing) {
            amrex::Print() << "NOTE: Thin immersed_somewhere body with non-constant dz has not been tested." << std::endl;
        }
    }

    if (!restart_chkfile.empty()) {
        restart();
    }
    for (int lev = 0; lev <= finest_level; ++lev) {
        land_relaxation_model.set_model_clock(lev, start_time + t_new[lev]);
    }

    if (solveConfig.terrain_mode == TerrainKind::EB) {
        for (int lev = 0; lev <= finest_level; ++lev) {
            const DiffusionSettings& dc = solveConfig.diffusionSettings;
            const TurbulenceConfig& tc = solveConfig.turbSettings[lev];
            const bool l_diffusion_on = (dc.transport_coeff_mode != TransportCoeffMode::None) || tc.use_eddy_diffusivity;
            if (l_diffusion_on && any_mapfac_not_unity(lev)) {
                Abort("EB terrain with diffusion does not support map factors other than one");
            }
        }
    }

    init_ibebal();

    setSlabVariables("plot2d_vars_1", snap2d_var_names_1);
    setSlabVariables("plot2d_vars_2", snap2d_var_names_2);

    if (SolverSettings::grid_kind != MeshType::UniformSpacing) {
        if (solveConfig.coupling_mode == FeedbackMode::Feedback) {
            for (int crse_lev = finest_level-1; crse_lev >= 0; crse_lev--) {
                push_detJ_to_coarse(crse_lev);
            }
        }
        for (int crse_lev = finest_level-1; crse_lev >= 0; crse_lev--) {
              jacobian_cc[crse_lev]->FillBoundary(geom[crse_lev].periodicity());
            z_phys_center[crse_lev]->FillBoundary(geom[crse_lev].periodicity());
        }
    }

    if (SolverSettings::terrain_mode == TerrainKind::EB) {
        for (int lev = 0; lev <= finest_level; lev++) {
            int state_ncomp = vars_next[lev][Vars::cons].nComp();
            MultiFab::Copy(vars_prev[lev][Vars::cons],vars_next[lev][Vars::cons],0,0,state_ncomp,vars_next[lev][Vars::cons].nGrowVect());
        }
    }

    if (restart_chkfile.empty()) {
        if (solveConfig.coupling_mode == FeedbackMode::Feedback) {
            AverageDown();
        }
    }

    if (Microphysics::moistureModelClass(solveConfig.moist_physics_kind) == MicroFrameType::Lagrangian) {
        auto* particle_ptr = dynamic_cast<ParticleMicrophysics&>(*micro).getParticleStore();
        AMREX_ALWAYS_ASSERT(particle_ptr != nullptr);
        particle_ptr->Define(static_cast<amrex::ParGDBBase*>(GetParGDB()));

        if (atmsim_interval_means::startup_accumulates_state(
                !restart_chkfile.empty())) {
            if (solveConfig.moisture_strict_coupling) {
                Warning("Tight coupling has not been tested with Lagrangian microphysics");
            }

            for (int lev = 0; lev <= finest_level; lev++) {
                dynamic_cast<ParticleMicrophysics&>(*micro).seedParticles(lev, z_phys_nd[lev]);
            }
        }
    }

    if (!restart_chkfile.empty()) {

        for (int lev(0); lev <= finest_level; ++lev) {
            make_boundary_functors(lev);
            (*bcfuncs_base[lev])(background_state[lev],0,background_state[lev].nComp(),background_state[lev].nGrowVect());
        }

        if (solveConfig.forest_drag_enabled) {
            for (int lev(0); lev <= finest_level; ++lev) {
                m_canopy_drag[lev]->define_canopy_field(grids[lev], dmap[lev], geom[lev],
                                                      z_phys_center[lev].get(), z_phys_nd[lev].get(),
                                                      solveConfig.canopy_biophysics &&
                                                      solveConfig.canopy_biophysics_heat, lev);
            }
        }

    }

    if (Microphysics::moistureModelClass(solveConfig.moist_physics_kind) == MicroFrameType::Lagrangian) {
        const auto& container_label( dynamic_cast<ParticleMicrophysics&>(*micro).getName() );
        const auto& particle_ptr( dynamic_cast<ParticleMicrophysics&>(*micro).getParticleStore() );
        AMREX_ALWAYS_ASSERT(particle_ptr != nullptr);
        particleStore.insertSpecies(container_label, particle_ptr);
        particleStore.pendingNames().remove(container_label);
    }

    if (boundary_plane_input_count && !m_plane_reader->files_loaded()) {
        load_initial_edge_planes(t_new[0]);
    }

    for (int lev = 0; lev <= finest_level; lev++) {
        apply_custom_forcing(lev, t_new[0]);
    }

    if (solveConfig.have_balanced_wind_profile)
    {
        host_geostrophic_u.resize(max_level+1, Vector<Real>(0));
        dev_geo_wind_u.resize(max_level+1, Gpu::DeviceVector<Real>(0));
        host_geostrophic_v.resize(max_level+1, Vector<Real>(0));
        dev_geo_wind_v.resize(max_level+1, Gpu::DeviceVector<Real>(0));
        for (int lev = 0; lev <= max_level; lev++) {
            const int domlen = geom[lev].Domain().length(2);
            host_geostrophic_u[lev].resize(domlen, 0.0_rt);
            dev_geo_wind_u[lev].resize(domlen, 0.0_rt);
            host_geostrophic_v[lev].resize(domlen, 0.0_rt);
            dev_geo_wind_v[lev].resize(domlen, 0.0_rt);
            if (solveConfig.user_geo_profile) {
                if (lev > finest_level) { continue; }
                prob->refresh_geostrophic_wind(t_new[0],
                                                 host_geostrophic_u[lev], dev_geo_wind_u[lev],
                                                 host_geostrophic_v[lev], dev_geo_wind_v[lev],
                                                 geom[lev], z_phys_center[lev], level_heights_stag[lev]);
            } else {
                if (SolverSettings::grid_kind == MeshType::VaryingSpacing) {
                    amrex::Print() << "Note: 1-D geostrophic wind profile input is not defined for real terrain" << std::endl;
                }
                fill_geostrophic_levels(solveConfig.boundary_layer_geo_wind_table,
                                      host_geostrophic_u[lev], dev_geo_wind_u[lev],
                                      host_geostrophic_v[lev], dev_geo_wind_v[lev],
                                      geom[lev],
                                      level_heights_stag[lev]);
            }
        }
    }

    if (solveConfig.synoptic_forcing)
    {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!solveConfig.relax_from_input_sounding || lsf.tau_lsforce > 0.0,
                                         "sim.forcing_timescale must be positive when nudging with large-scale forcing");
        if (verbose) {
            lsf.log_details = true;
        }
        lsf.load_forcing_file();
        lsf.resample_forcing(geom[0].data(), level_heights_stag[0], sounding_profile_data);
    }

    if (solveConfig.dampingSettings.damp_x_velocity ||solveConfig.dampingSettings.damp_y_velocity ||
        solveConfig.dampingSettings.damp_z_velocity ||solveConfig.dampingSettings.damp_temperature)
    {
        for (int lev = 0; lev <= finest_level; lev++) {
            setupRayleigh_at_level(lev);
        }
    }

    if(solveConfig.absorbSettings.sponge_mode == AbsorberKind::Sponge_File)
    {
        setupSpongeLayer();
        bool restarting = (!restart_chkfile.empty());
        setSpongeRefSounding(restarting);
    }

    if (solveConfig.perturbation_active_anywhere()) {
        if (interval_action_due(istep[0], t_new[0], dt[0], disturb_interval, -one)) {
            turb_pert_obj.debug(t_new[0]);
        }
    }

    if (emit_boundary_planes)
    {
        m_plane_writer = std::make_unique<BoundaryPlaneWriter>(grids,geom);

        const bool restarting = !restart_chkfile.empty();
        const bool has_begin_plane = m_plane_writer->begin_series(istep[0], t_new[0]+start_time, restarting);
        const bool write_this_step = !restarting ||
            interval_action_due(istep[0], t_new[0], dt[0], boundary_snap_interval, boundary_snap_period);

        if (!has_begin_plane && write_this_step && t_new[0] >= boundary_snap_start) {
            dump_bndry_planes(istep[0], t_new[0]+start_time);
        }
    }

    for (int lev = 0; lev <= finest_level; ++lev)
    {
        auto& state_vec_new = vars_next[lev];

        IntVect ghost_cons = vars_next[lev][Vars::cons].nGrowVect();
        IntVect ghost_vels = vars_next[lev][Vars::xvel].nGrowVect();

        int state_ncomp = state_vec_new[Vars::cons].nComp();
        bool do_fill_bnd     = true;

        (*bcfuncs_cons[lev])(state_vec_new[Vars::cons],state_vec_new[Vars::xvel],state_vec_new[Vars::yvel],0,state_ncomp,
                             ghost_cons,t_new[lev],BoundaryFieldIds::state_bc,do_fill_bnd);
        (   *bcfuncs_u[lev])(state_vec_new[Vars::xvel],state_vec_new[Vars::xvel],state_vec_new[Vars::yvel],
                             ghost_vels,t_new[lev],BoundaryFieldIds::x_vel_bc,do_fill_bnd);
        (   *bcfuncs_v[lev])(state_vec_new[Vars::yvel],state_vec_new[Vars::xvel],state_vec_new[Vars::yvel],
                             ghost_vels,t_new[lev],BoundaryFieldIds::y_vel_bc,do_fill_bnd);
        (   *bcfuncs_w[lev])(state_vec_new[Vars::zvel],state_vec_new[Vars::xvel],state_vec_new[Vars::yvel],
                             ghost_vels,t_new[lev],BoundaryFieldIds::z_vel_bc,do_fill_bnd);
    }

    if (restart_chkfile == "") {
        for (int lev = 0; lev <= finest_level; ++lev) {
            if (solveConfig.compressibility_mode[lev] == CompressionMode::BasePressureWeighted) {
                make_low_mach_initial_state(lev);
            }
        }
    }

    if (restart_chkfile == "")
    {
        for (int lev = 0; lev <= finest_level; ++lev)
        {
            if (solveConfig.enforce_initial_divergence_free[lev] == 1) {
                double dummy_dt = 1.0;
                if (verbose > 0) {
                    amrex::Print() << "Projecting initial velocity field at level " << lev << std::endl;
                }

                if (solveConfig.compressibility_mode[lev] == CompressionMode::BasePressureWeighted) {
                    auto& state_vec_new = vars_next[lev];
                    if (lev == 0) {
                        PopulateCoarseLevelPatch(lev, t_new[lev],
                                           {&state_vec_new[Vars::cons],&state_vec_new[Vars::xvel],&state_vec_new[Vars::yvel],&state_vec_new[Vars::zvel]},
                                           true);
                    } else {
                        PopulateFineLevelPatch(lev, t_new[lev],
                                           {&state_vec_new[Vars::cons],&state_vec_new[Vars::xvel],&state_vec_new[Vars::yvel],&state_vec_new[Vars::zvel]},
                                           {&state_vec_new[Vars::cons],&mom_x_new[lev],&mom_y_new[lev],&mom_z_new[lev]},
                                           false, true);
                    }
                }

                enforce_initial_divergence_free(lev, t_new[lev], dummy_dt);

                pp_incr[lev].setVal(0.);
                pressure_grad[lev][PressureGradIds::gpx].setVal(0.);
                pressure_grad[lev][PressureGradIds::gpy].setVal(0.);
                pressure_grad[lev][PressureGradIds::gpz].setVal(0.);
            }
        }
    }

    for (int lev = 0; lev <= finest_level; ++lev)
    {
        int nc = vars_next[lev][Vars::cons].nComp();

        MultiFab::Copy(vars_prev[lev][Vars::cons],vars_next[lev][Vars::cons],0,0,nc,vars_next[lev][Vars::cons].nGrowVect());
        MultiFab::Copy(vars_prev[lev][Vars::xvel],vars_next[lev][Vars::xvel],0,0, 1,vars_next[lev][Vars::xvel].nGrowVect());
        MultiFab::Copy(vars_prev[lev][Vars::yvel],vars_next[lev][Vars::yvel],0,0, 1,vars_next[lev][Vars::yvel].nGrowVect());
        MultiFab::Copy(vars_prev[lev][Vars::zvel],vars_next[lev][Vars::zvel],0,0, 1,vars_next[lev][Vars::zvel].nGrowVect());
    }

    min_vert_spacing.resize(max_level+1);
    for (int lev = 0; lev <= finest_level; ++lev)
    {
        min_vert_spacing[lev] = geom[lev].CellSize(2);
        if ( SolverSettings::grid_kind != MeshType::UniformSpacing ) {
            min_vert_spacing[lev] *= (*jacobian_cc[lev]).min(0);
        }
    }

    if (restart_chkfile.empty()) {
        ComputeDt();
    }

    DiffusionSettings dc = solveConfig.diffusionSettings;
    if (dc.transport_coeff_mode == TransportCoeffMode::Constant ||
        dc.transport_coeff_mode == TransportCoeffMode::ThermalDiffusivity) {
        Real delta = min_vert_spacing[finest_level];
        if (geom[0].Domain().length(0) > 1) { delta = std::min(delta, geom[finest_level].CellSize(0)); }
        if (geom[0].Domain().length(1) > 1) { delta = std::min(delta, geom[finest_level].CellSize(1)); }
        if (dc.shear_viscosity == 0) {
            Print() << "Note: Molecular diffusion specified but shear_viscosity has not been specified" << std::endl;
        } else {
            Real nu = dc.shear_viscosity / dc.transport_ref_density;
            Real visc_dt_limit = two * delta*delta / nu;
            Print() << "smallest grid spacing at level " << finest_level << " = " << delta << std::endl;
            Print() << "dt at level " << finest_level << " = " << dt[finest_level] << std::endl;
            Print() << "Viscous CFL is " << dt[finest_level] / visc_dt_limit << std::endl;
            if (pinned_dt[finest_level] >= visc_dt_limit) {
                Warning("Specified pinned_dt is above the viscous limit");
            } else if (dt[finest_level] >= visc_dt_limit) {
                Warning("Adaptive dt based on convective CFL only is above the viscous limit");
            }
        }
    }

    for (int lev = 0; lev <= finest_level; ++lev)
    {
        if (lev > 0 && iface_fill_width >= 0) {
            Construct_AtmSimFillPatchers(lev);
        }

        auto& state_vec_new = vars_next[lev];

        bool fill_set_enabled = false;
        if (lev == 0) {
            PopulateCoarseLevelPatch(lev, t_new[lev],
                      {&state_vec_new[Vars::cons],&state_vec_new[Vars::xvel],&state_vec_new[Vars::yvel],&state_vec_new[Vars::zvel]});
        } else {
            PopulateFineLevelPatch(lev, t_new[lev],
                      {&state_vec_new[Vars::cons],&state_vec_new[Vars::xvel],&state_vec_new[Vars::yvel],&state_vec_new[Vars::zvel]},
                      {&state_vec_new[Vars::cons],&mom_x_new[lev],&mom_y_new[lev],&mom_z_new[lev]},
                      fill_set_enabled);
        }

        if (lev < finest_level) {
            auto& state_vec_old = vars_prev[lev];
            MultiFab::Copy(state_vec_old[Vars::cons],state_vec_new[Vars::cons],0,0,state_vec_old[Vars::cons].nComp(),state_vec_old[Vars::cons].nGrowVect());
            MultiFab::Copy(state_vec_old[Vars::xvel],state_vec_new[Vars::xvel],0,0,state_vec_old[Vars::xvel].nComp(),state_vec_old[Vars::xvel].nGrowVect());
            MultiFab::Copy(state_vec_old[Vars::yvel],state_vec_new[Vars::yvel],0,0,state_vec_old[Vars::yvel].nComp(),state_vec_old[Vars::yvel].nGrowVect());
            MultiFab::Copy(state_vec_old[Vars::zvel],state_vec_new[Vars::zvel],0,0,state_vec_old[Vars::zvel].nComp(),state_vec_old[Vars::zvel].nGrowVect());
        }

        background_state[lev].FillBoundary(geom[lev].periodicity());

        if (solveConfig.terrain_mode == TerrainKind::DeformingMesh) {
            MultiFab::Copy(reference_state_new[lev],background_state[lev],0,0,ReferenceProfile::num_comps,background_state[lev].nGrowVect());
            reference_state_new[lev].FillBoundary(geom[lev].periodicity());
        }

    }

    for (int lev = 1; lev <= finest_level; ++lev)
    {
        ResampleSurfaceArrays(lev,ba2d[lev],dmap[lev]);
        meso_surface_fields.regrid_level(lev, ba2d[lev], dmap[lev], geom[lev].periodicity(),
                                  refRatio(lev-1), !has_dedicated_init_file(lev), verbose);
    }

    for (int lev = 0; lev <= finest_level; ++lev) { init_ebal_surface_maps(lev); }

    for (int lev = 0; lev <= finest_level; ++lev) { init_ebal_type_maps(lev); }

    for (int lev = 0; lev <= finest_level; lev++) {
        compute_wall_dist(lev);
    }

    if (solveConfig.land_model_type != LandModelScheme::None ||
        solveConfig.urban_model_type != BuiltUpType::None) {
        m_SfcBoundaryModel = std::make_unique<SurfaceCoupler>(finest_level+1, grids, geom, dmap, solveConfig, land_flag_lev);
        for (int lev = 0; lev <= finest_level; ++lev) {
            m_SfcBoundaryModel->setup_level(lev, grids[lev], geom[lev], dmap[lev], land_flag_lev[lev], domain_bc_records, refRatio());
        }
        if (solveConfig.land_model_type != LandModelScheme::None) {
            for (int lev = 0; lev <= finest_level; ++lev) {
                m_SfcBoundaryModel->set_source_data(lev, land_store[lev], landsurf_data_name, SurfaceSourceKind::NATURAL_SURFACE);
                m_SfcBoundaryModel->set_source_fluxes(lev, land_flux[lev], landsurf_flux_name, SurfaceSourceKind::NATURAL_SURFACE);
            }

            const int lsm_flux_first_slot = land_store[0].size();
            const std::string skin_temp_key = solveConfig.land_model_type == LandModelScheme::SLM ? "sfc_tsurf_slot" : "t_sfc_mf";
            m_SfcBoundaryModel->set_source_fields(SurfaceSourceKind::NATURAL_SURFACE, amrex::Vector<int>{lsm_flux_first_slot + lsm.Get_FluxSlot(0, "stress13_mf"),
                                                                                        lsm_flux_first_slot + lsm.Get_FluxSlot(0, "stress23_mf"),
                                                                                        lsm_flux_first_slot + lsm.Get_FluxSlot(0, "t_flux_slot"),
                                                                                        lsm_flux_first_slot + lsm.Get_FluxSlot(0, "vapor_sfc_flux"),
                                                                                        lsm.Get_FieldIndex(0, skin_temp_key)}, true);

        }

        if (solveConfig.urban_model_type != BuiltUpType::None) {
            for (int lev = 0; lev <= finest_level; ++lev) {
                if (solveConfig.urban_active_levels[lev] == 0) {
                    continue;
                }
                m_SfcBoundaryModel->set_source_data(lev, urban_store[lev], urban_name_list, SurfaceSourceKind::BUILT_UP);
            }
        }

        if (physical_bc_kind[Orientation::zlo()] == ATMSIM_BC::sfc_layer) {
            m_SfcBoundaryModel->want_sfc_layer_outputs();
        }

        if (solveConfig.land_model_type == LandModelScheme::SLM) {
            m_SfcBoundaryModel->declare_radiation_input("skin_tmp_fab", {lsm.Get_FieldIndex(0, "sfc_tsurf_slot"), -1});
            m_SfcBoundaryModel->declare_radiation_input("chosen_emissivity", {lsm.Get_FieldIndex(0, "surface_emissivity"), -1});
            m_SfcBoundaryModel->declare_radiation_input("albedo_vis", {lsm.Get_FieldIndex(0, "surface_albedo_vis"), -1});
            m_SfcBoundaryModel->declare_radiation_input("albedo_nir", {lsm.Get_FieldIndex(0, "surface_albedo_nir"), -1});
            m_SfcBoundaryModel->declare_radiation_input("albedo_vis_diff", {lsm.Get_FieldIndex(0, "surface_albedo_vis_diffuse"), -1});
            m_SfcBoundaryModel->declare_radiation_input("albedo_nir_diff", {lsm.Get_FieldIndex(0, "surface_albedo_nir_diffuse"), -1});
            if (solveConfig.rad_feeds_landmodel()) {
                const amrex::Vector<std::string> rad_out_keys = {
                    "zenith_cosine_dst", "sw_flux_down", "sw_flux_dn_dir_vis",
                    "sw_flux_dn_dir_nir", "sw_flux_dn_dif_vis", "sw_flux_dn_dif_nir",
                    "lw_flux_down"};
                const auto& sland_output_map = lsm.get_model_at_level<SLM>(0)->get_radiation_output_map();
                for (const auto& output_name : rad_out_keys) {
                    const auto found_it = sland_output_map.find(output_name);
                    if (found_it != sland_output_map.end() && !found_it->second.empty()) {
                        m_SfcBoundaryModel->declare_radiation_output(
                            output_name, {lsm.Get_FieldIndex(0, found_it->second), -1});
                    }
                }
            }
        } else if (solveConfig.land_model_type != LandModelScheme::None) {
            const amrex::Vector<std::pair<std::string, std::string>> rad_in_pairs = {
                {"skin_tmp_fab", "t_sfc_mf"}, {"chosen_emissivity", "sfc_emis"},
                {"albedo_vis", "sfc_alb_dir_vis"}, {"albedo_nir", "sfc_alb_dir_nir"},
                {"albedo_vis_diff", "sfc_alb_dif_vis"}, {"albedo_nir_diff", "sfc_alb_dif_nir"}};
            for (const auto& input : rad_in_pairs) {
                const int idx = lsm.Get_FieldIndex(0, input.second);
                if (idx >= 0) { m_SfcBoundaryModel->declare_radiation_input(input.first, {idx, -1}); }
            }
            if (solveConfig.rad_feeds_landmodel()) {
                const amrex::Vector<std::string> rad_out_keys =
                    (solveConfig.radiation_type == RadiationKind::BiStream)
                    ? amrex::Vector<std::string>{"zenith_cosine_dst", "sw_flux_down", "lw_flux_down"}
                    : amrex::Vector<std::string>{
                          "zenith_cosine_dst", "sw_flux_down", "sw_flux_dn_dir_vis",
                          "sw_flux_dn_dir_nir", "sw_flux_dn_dif_vis", "sw_flux_dn_dif_nir",
                          "lw_flux_down"};
                for (const auto& output_name : rad_out_keys) {
                    const int idx = lsm.Get_FieldIndex(0, output_name);
                    if (idx >= 0) { m_SfcBoundaryModel->declare_radiation_output(output_name, {idx, -1}); }
                }
            }
        }

        for (int lev = 0; lev <= finest_level; ++lev) {
            if (solveConfig.land_model_type == LandModelScheme::None &&
                (solveConfig.urban_model_type == BuiltUpType::None ||
                 solveConfig.urban_active_levels[lev] == 0)) {
                continue;
            }
            m_SfcBoundaryModel->compute_blend_weights(lev, urban_share_lev[lev][0].get());
        }

        if (solveConfig.land_model_type == LandModelScheme::SLM) {
            amrex::Vector<amrex::MultiFab*> mo_len_ptrs_sland(finest_level+1);
            amrex::Vector<amrex::MultiFab*> mo_len_ptrs_built(finest_level+1);
            for (int lev = 0; lev <= finest_level; ++lev) {
                mo_len_ptrs_sland[lev] = land_flux[lev][lsm.Get_FluxSlot(lev, "mo_len")];
                mo_len_ptrs_built[lev] = nullptr;
            }
            m_SfcBoundaryModel->declare_field_map("ustar", {lsm.Get_FieldIndex(0, "ustar"), -1}, true);
            m_SfcBoundaryModel->declare_field_map("temp_star", {lsm.Get_FieldIndex(0, "temp_star"), -1}, true);
            m_SfcBoundaryModel->declare_field_map("moist_star", {lsm.Get_FieldIndex(0, "moist_star"), -1}, true);
            m_SfcBoundaryModel->declare_field_map("mo_len", mo_len_ptrs_sland, mo_len_ptrs_built, true);
            if (!m_SfcBoundaryModel->exports_fluxes()) {
                m_SfcBoundaryModel->enable_all_field_maps();
            }
            for (int lev = 0; lev <= finest_level; ++lev) {
                if (!m_SfcBoundaryModel->exports_fluxes()) {
                    m_SfcBoundaryModel->lookup_field("mo_len", lev)->setVal(1.0E3);
                }
            }
        }

        if (restart_chkfile != "") {
            const std::string sfc_model_header = restart_chkfile + "/SurfaceModel_Header";
            if (atmsim_checkpoint::path_present_on_io(sfc_model_header)) {
                m_SfcBoundaryModel->RestoreSnapshot(restart_chkfile);
            } else {
                amrex::Warning("Checkpoint has no SurfaceCoupler state; rebuilding it from LSM fields");
            }
            for (int lev = 0; lev <= finest_level; ++lev) {
                m_SfcBoundaryModel->compute_blend_weights(lev, urban_share_lev[lev][0].get());
            }
        }
    }

    bool prim_refreshed = false;
    int n_sfc_faces = 0;
    amrex::GpuArray<int, AMREX_SPACEDIM*2> sfc_layer_faces{};
    for (OrientationIter oit; oit; ++oit) {
        Orientation ori = oit();
        const bool eb_sfc_layer = static_cast<int>(ori) == Orientation::zlo() && eb_sfc_layer_on();
        if ((physical_bc_kind[ori] == ATMSIM_BC::sfc_layer) || eb_sfc_layer) { n_sfc_faces += 1; }
        if (physical_bc_kind[ori] == ATMSIM_BC::sfc_layer) {
            sfc_layer_faces[static_cast<int>(ori)] = 1;
        }
    }

    bool legacy_zlo_prefix_on = false;
    if (n_sfc_faces > 1 &&
        ((physical_bc_kind[Orientation::zlo()] == ATMSIM_BC::sfc_layer) || eb_sfc_layer_on())) {
        const bool legacy_inputs_present = surface_layer_inputs_given(input_namespace);
        const bool zlo_inputs_present = surface_layer_inputs_given(
            input_namespace + "." + FaceLabelNames[Orientation::zlo()]);

        if (legacy_inputs_present && zlo_inputs_present) {
            Abort("Both legacy unqualified and zlo-qualified surface-layer inputs "
                  "are present. Use only sim.zlo.most.* and/or "
                  "sim.zlo.sfc_layer.* when multiple surface-layer faces "
                  "are enabled.");
        }

        if (legacy_inputs_present) {
            legacy_zlo_prefix_on = true;
            Warning("Multiple surface-layer faces are enabled while using legacy "
                    "unqualified surface-layer inputs. Applying sim.most.* and "
                    "sim.sfc_layer.* to zlo; migrate them to sim.zlo.most.* "
                    "and sim.zlo.sfc_layer.*.");
        }
    }

    bool any_sfc_layer = false;
    for (OrientationIter oit; oit; ++oit) {
        Orientation ori = oit();
        const bool eb_sfc_layer = static_cast<int>(ori) == Orientation::zlo() && eb_sfc_layer_on();
        if ((physical_bc_kind[ori] == ATMSIM_BC::sfc_layer) || eb_sfc_layer) {
            any_sfc_layer = true;
            bool has_diffusion = ( (solveConfig.diffusionSettings.transport_coeff_mode != TransportCoeffMode::None) ||
                              (solveConfig.turbSettings[0].large_eddy_model  != SubgridType::None)          ||
                              (solveConfig.turbSettings[0].rans_model != ClosureType::None)         ||
                              (solveConfig.turbSettings[0].pbl_scheme  != LayerScheme::None) );
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(has_diffusion,
                "A sfc_layer boundary applies its fluxes through the diffusion operator, so it "
                "needs a diffusive closure: set sim.transport_coeff_mode, sim.large_eddy_model, sim.rans_model "
                "or sim.pbl_scheme.");

            bool rotate = solveConfig.rotate_surface_flux;
            if (rotate) {
                Print() << "Using surface layer model with stress rotations" << std::endl;
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ori.coordDir() == 2 && ori.faceDir() == Orientation::Side::low,
                                                 "Surface layer with stress rotations can only be enabled for the bottom z face");
            }

            amrex::Vector<const eb_*> eb_handles;
            eb_handles.resize(max_level + 1, nullptr);
            if (solveConfig.terrain_mode == TerrainKind::EB) {
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ori.coordDir() == 2 && ori.faceDir() == Orientation::Side::low,
                                                 "Surface layer with EB can only be enabled for the bottom z face");
                for (int lev = 0; lev <= max_level; lev++) {
                    eb_handles[lev] = eb[lev] ? eb[lev].get() : nullptr;
                }
            }

            std::string face_pp_root(input_namespace + "." + FaceLabelNames[ori]);
            if ((n_sfc_faces == 1 || legacy_zlo_prefix_on) &&
                static_cast<int>(ori) == Orientation::zlo()) {
                face_pp_root = input_namespace;
            }
            if (static_cast<int>(ori) == Orientation::zlo() &&
                solveConfig.perturb_auto && solveConfig.perturbation_active_anywhere()) {
                ParmParse face_params(face_pp_root);
                if (!face_params.contains("most.pblh_calc")) {
                    face_params.add("most.pblh_calc", std::string("TWOHALF"));
                }
            }
            m_SurfaceLayer[ori] = std::make_unique<SurfaceBoundary>(ori, geom, rotate, face_pp_root, vapor_mix_prim,
                                                                 z_phys_nd,
                                                                 level_heights_stag,
                                                                 solveConfig.grid_kind,
                                                                 solveConfig.terrain_mode,
                                                                 solveConfig.turbSettings[finest_level],
                                                                 solveConfig.rdOverCp,
                                                                 zero, zero, zero,
                                                                 eb_handles,
                                                                 (static_cast<int>(ori) == Orientation::zlo())
                                                                     ? m_SfcBoundaryModel.get() : nullptr,
                                                                 solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing);
            m_SurfaceLayer[ori]->set_surface_boundary_faces(sfc_layer_faces);
            if (static_cast<int>(ori) == Orientation::zlo() &&
                solveConfig.radiationSettings.ebal_radiation_selected() &&
                solveConfig.radiationSettings.ebal_land_roughness > 0.0) {
                const Real z0 = solveConfig.radiationSettings.ebal_land_roughness;
                const bool taken = m_SurfaceLayer[ori]->set_fallback_roughness(z0);
                Print() << "NOTE: the zlo surface layer's "
                        << (!m_SurfaceLayer[ori]->rough_from_table()
                            ? "land rough_len is "
                            : m_SurfaceLayer[ori]->sea_rough_is_const()
                            ? "one rough_len (that of the water columns, with "
                              "sim.most.roughness_type_sea = constant; the land columns take "
                              "sim.most.roughness_type_land = vegetation_table) is "
                            : "one rough_len (the starting value of the water columns, whose "
                              "rough_len follows sim.most.roughness_type_sea; the land columns "
                              "take sim.most.roughness_type_land = vegetation_table) is ")
                        << m_SurfaceLayer[ori]->rough_len() << " m"
                        << (taken ? ", from LSM-MP's tables for the surface energy balance's "
                                    "soil and veg_type_map"
                                  : " as given (sim.most.z0); LSM-MP's tables for the surface "
                                    "energy balance's soil and veg_type_map give " + std::to_string(z0))
                        << ".\n";
            }
            m_SurfaceLayer[ori]->set_coupled_sst_on(solveConfig.use_coupled_sea &&
                                                        static_cast<int>(ori) == Orientation::zlo());
            m_SurfaceLayer[ori]->set_coupled_drift_active(solveConfig.couple_currents &&
                                                            static_cast<int>(ori) == Orientation::zlo());

            for (int lev = 0; lev <= finest_level; lev++)
            {
                load_raw_surface_fields(lev, true);
                Vector<MultiFab*> old_state_ptrs = {&vars_prev[lev][Vars::cons], &vars_prev[lev][Vars::xvel],
                                             &vars_prev[lev][Vars::yvel], &vars_prev[lev][Vars::zvel]};
                m_SurfaceLayer[ori]->make_SurfaceBoundary_at_level(lev,finest_level+1,
                                                                old_state_ptrs, pot_temp_prim[lev], vapor_mix_prim[lev],
                                                                rain_mix_prim[lev], z_phys_nd[lev],
                                                                sig_wave_height[lev].get(),WaveLength[lev].get(),turbDiffusivity_lev[lev].get(),
                                                                land_store[lev], landsurf_data_name, land_flux[lev], landsurf_flux_name,
                                                                sst_by_lev[lev], tsk_by_lev[lev], land_flag_lev[lev], &mapfac[lev]);
            }

            if (static_cast<int>(ori) == Orientation::zlo()) {
                for (int lev = 0; lev <= finest_level; ++lev) { init_ebal_roughness_map(lev); }
            }

            if (m_SurfaceLayer[ori]->flux_method == SurfaceBoundary::FluxMethod::USER_SPEC ||
                m_SurfaceLayer[ori]->flux_method == SurfaceBoundary::FluxMethod::SEA_FLUX) {
                for (const auto& tc : solveConfig.turbSettings) {
                    if (tc.pbl_scheme != LayerScheme::None && !tc.uses_tke_family()) {
                        Abort("sim.pbl_scheme = " + std::string(amrex::getEnumNameString(tc.pbl_scheme)) +
                              " requires a SIMILARITY-consistent u* and Obukhov length;"
                              " it cannot be combined with sfc_layer.flux_method = user_spec or sea_flux"
                              " (note that most.use_forcing_fluxes selects the user_spec flux type)");
                    }
                }
            }

            const auto layer_height_mode = m_SurfaceLayer[ori]->layer_height_mode;
            if (layer_height_mode == SurfaceBoundary::BLHeightMethod::TWOHALF_EDMF ||
                layer_height_mode == SurfaceBoundary::BLHeightMethod::YSU ||
                layer_height_mode == SurfaceBoundary::BLHeightMethod::MRF) {
                const LayerScheme needed = (layer_height_mode == SurfaceBoundary::BLHeightMethod::TWOHALF_EDMF)
                                     ? LayerScheme::TWOHALF_EDMF
                                     : (layer_height_mode == SurfaceBoundary::BLHeightMethod::YSU)
                                     ? LayerScheme::YSU : LayerScheme::MRF;
                for (const auto& tc : solveConfig.turbSettings) {
                    if (tc.pbl_scheme == needed) { continue; }
                    Abort("sim.most.pblh_calc = " + std::string(amrex::getEnumNameString(needed)) +
                          " takes its PBL height from sim.pbl_scheme = " +
                          std::string(amrex::getEnumNameString(needed)) +
                          ", but sim.pbl_scheme = " + std::string(amrex::getEnumNameString(tc.pbl_scheme)));
                }
            }

            if (n_sfc_faces == 1 && static_cast<int>(ori) == Orientation::zlo()) {
                if (solveConfig.startup_mode == InitialSource::Sounding_File) {
                    const Real theta_lowest = sounding_profile_data.theta_ref_sounding;
                    const Real qv0    = sounding_profile_data.qv_ref_sounding;
                    for (int lev = 0; lev <= finest_level; lev++) {
                        m_SurfaceLayer[ori]->set_t_boundary(lev, theta_lowest);
                        m_SurfaceLayer[ori]->set_qv_boundary(lev, qv0);
                    }
                }
            }

            for (int lev = 0; lev <= finest_level; ++lev)
            {
                IntVect ng = pot_temp_prim[lev]->nGrowVect();

                if (!prim_refreshed) {
                    MultiFab::Copy(  *pot_temp_prim[lev], vars_next[lev][Vars::cons], RhoPotTemp_comp, 0, 1, ng);
                    MultiFab::Divide(*pot_temp_prim[lev], vars_next[lev][Vars::cons],      ConsDensity_comp, 0, 1, ng);

                    if (solveConfig.moist_physics_kind != MoistureScheme::None) {
                        ng = vapor_mix_prim[lev]->nGrowVect();

                        MultiFab::Copy(  *vapor_mix_prim[lev], vars_next[lev][Vars::cons], RhoMoist1_comp, 0, 1, ng);
                        MultiFab::Divide(*vapor_mix_prim[lev], vars_next[lev][Vars::cons],   ConsDensity_comp, 0, 1, ng);

                        int rain_rho_comp = solveConfig.humid_indices.qr;
                        if (rain_rho_comp > -1) {
                            MultiFab::Copy(  *rain_mix_prim[lev], vars_next[lev][Vars::cons], rain_rho_comp, 0, 1, ng);
                            MultiFab::Divide(*rain_mix_prim[lev], vars_next[lev][Vars::cons],   ConsDensity_comp, 0, 1, ng);
                        } else {
                            rain_mix_prim[lev]->setVal(0.0);
                        }
                    }
                }
                m_SurfaceLayer[ori]->update_mean_ptrs(lev, vars_next, pot_temp_prim, vapor_mix_prim, rain_mix_prim);

                if (restart_chkfile == "") {
                    m_SurfaceLayer[ori]->update_bl_height(lev, vars_next, z_phys_center[lev].get(),
                                                     solveConfig.humid_indices);
                    double elapsed_low_time = t_new[lev] + start_time;
                    if (static_cast<int>(ori) == Orientation::zlo()) {
                        set_sfc_layer_skin(lev);
                        set_sfc_layer_snow_z0(lev);
                    }
                    m_SurfaceLayer[ori]->refresh_fluxes(lev, t_new[lev], elapsed_low_time,
                                                       vars_next[lev][Vars::cons],
                                                       z_phys_nd[lev],
                                                       wall_dist_mf[lev]);

                    if (ori.coordDir() == 2 && ori.faceDir() == Orientation::Side::low) {
                        if (solveConfig.turbSettings[lev].init_tke_from_u_scale) {
                            Real tke_scale = one;
                            if (solveConfig.turbSettings[lev].pbl_scheme == LayerScheme::TWOHALF ||
                                solveConfig.turbSettings[lev].pbl_scheme == LayerScheme::TWOHALF_EDMF)
                            {
                                const Real B1 = solveConfig.turbSettings[lev].pbl_mynn_prognostic.B1;
                                tke_scale = half_value * Real(1.5) * std::pow(B1, two/three);
                            }
                            m_SurfaceLayer[ori]->init_tke_from_u_scale(lev, vars_next[lev][Vars::cons], z_phys_nd[lev], tke_scale);
                        }
                    }
                }
            }
            prim_refreshed = true;
        } else {
            m_SurfaceLayer[ori] = nullptr;
        }
    }

    {
        const SurfaceBoundary* zlo_sfc_layer = m_SurfaceLayer[Orientation::zlo()].get();
        const std::string zlo_root = (n_sfc_faces == 1 || legacy_zlo_prefix_on)
            ? input_namespace : input_namespace + "." + FaceLabelNames[Orientation::zlo()];
        const std::string zlo_curr_key = zlo_root + ".most.surface_current";
        const std::string suffix(".most.surface_current");
        const std::string atmsim_prefix = input_namespace + ".";
        for (const auto& key : user_input_keys) {
            if (key.size() < suffix.size() ||
                key.compare(key.size() - suffix.size(), suffix.size(), suffix) != 0 ||
                key.compare(0, atmsim_prefix.size(), atmsim_prefix) != 0) {
                continue;
            }
            if (!zlo_sfc_layer) {
                Abort(key + " is read only by a sfc_layer boundary at zlo, and zlo is "
                      "not one: set zlo.type = \"sfc_layer\".");
            }
            if (key != zlo_curr_key) {
                Abort(key + " is not read: the surface current applies only to the zlo "
                      "surface layer, which reads it as " + zlo_curr_key + ".");
            }
        }

        if (solveConfig.couple_currents) {
            if (!zlo_sfc_layer) {
                Abort("sim.couple_currents is read only by a sfc_layer boundary at "
                      "zlo, and zlo is not one: set zlo.type = \"sfc_layer\".");
            }
            if (max_level > 0) {
                Print() << "WARNING: the coupled surface current is applied on level 0 only; "
                        << "the surface of the refined levels is at rest." << std::endl;
            }
        }
    }

    if (solveConfig.land_model_type != LandModelScheme::None && !any_sfc_layer) {
        amrex::Print() << "WARNING: sim.land_surface_model = "
                       << amrex::getEnumNameString(solveConfig.land_model_type)
                       << " but no boundary is a sfc_layer. The land model's heat, "
                          "humidity_in and momentum fluxes reach the atmosphere only through "
                          "the surface layer, so they will not be applied; set "
                          "zlo.type = \"sfc_layer\".\n";
    }

    if (!restart_chkfile.empty()) {
        LoadSurfaceLayerRestart();
    }

    if (!restart_chkfile.empty()) {
        for (int lev = 0; lev <= finest_level; ++lev) {
            apply_ebal_roughness_map(lev);
            set_sfc_layer_snow_z0(lev, true);
        }
    }

    if (solveConfig.radiationSettings.ebal_radiation_selected() &&
        solveConfig.radiationSettings.ebal_precipitation_source == EbalPrecipitationSource::Microphysics) {
        for (int lev = 0; lev <= finest_level; ++lev) {
            if (!micro || !sfc_precip_has_any_source(micro->Get_SurfPrecipTallyPtrs(lev))) {
                amrex::Abort("sim.radiativetransfer.ebal_precipitation_source = microphysics needs a "
                             "microphysics scheme that accumulates surface precipitation "
                             "(sim.humidity_treatment = WarmRain, SAM, TwoMomentMoist, SNGLMOM6, DBLMOM6, ...)");
            }
        }
    }
    if (solveConfig.radiationSettings.ebal_radiation_selected() &&
        solveConfig.radiationSettings.ebal_hydrology_enabled() &&
        (solveConfig.land_model_type == LandModelScheme::SLM ||
         solveConfig.land_model_type == LandModelScheme::MULTIPHYS)) {
        amrex::Abort("sim.radiativetransfer.ebal_precipitation_source and ebal_deep_prognostic_enable act "
                     "on the two-stream force-restore state, which sim.land_surface_model = SLM "
                     "or MULTIPHYS replaces; turn them off with a land-surface model");
    }
    if (solveConfig.radiationSettings.ebal_radiation_selected() &&
        solveConfig.radiationSettings.ebal_moisture_c1_from_soil &&
        (solveConfig.land_model_type == LandModelScheme::SLM ||
         solveConfig.land_model_type == LandModelScheme::MULTIPHYS)) {
        amrex::Abort("sim.radiativetransfer.ebal_moisture_c1_from_soil acts on the two-stream "
                     "force-restore balance, which sim.land_surface_model = SLM or MULTIPHYS "
                     "replaces; turn it off with a land-surface model");
    }

    {
        amrex::ParmParse pp("sim.dust"); bool want = false; pp.query("enable", want);
        if (want) { amrex::Abort("sim.dust.enable = true but this executable was built without the dust coupling"
                                 "; rebuild with it (CMake ATMSIM_ENABLE_DUST=ON, GNU make USE_DUST=TRUE)"
                                 " and a dust model directory (CMake ATMSIM_DUST_MODEL_DIRS, GNU make DUST_HOME)"); }
    }

    if (solveConfig.moist_physics_kind != MoistureScheme::None) {
        const bool particle_based =
            Microphysics::moistureModelClass(solveConfig.moist_physics_kind) == MicroFrameType::Lagrangian;
        if (particle_based) {
            for (int lev = 0; lev <= finest_level; ++lev) {
                const amrex::MultiFab* base = solveConfig.compressibility_mode[lev] != CompressionMode::DensityEvolving ? &background_state[lev] : nullptr;
                micro->Sync_Micro_Fields_Lev(lev, vars_next[lev][Vars::cons], base);
            }
        }
        for (int lev = 0; lev <= finest_level; ++lev) {
            if (!particle_based) {
                const amrex::MultiFab* base = solveConfig.compressibility_mode[lev] != CompressionMode::DensityEvolving ? &background_state[lev] : nullptr;
                micro->Sync_Micro_Fields_Lev(lev, vars_next[lev][Vars::cons], base);
            }
            micro->FinishSetup(lev, vars_next[lev][Vars::cons], z_phys_nd);
        }

        if (restart_chkfile.empty() &&
            solveConfig.coupling_mode == FeedbackMode::Feedback &&
            Microphysics::moistureModelClass(solveConfig.moist_physics_kind) == MicroFrameType::Lagrangian &&
            finest_level >= 1) {
            micro->CoarsenMicroFields(finest_level);
            for (int flev = finest_level-1; flev >= 0; --flev) {
                CoarsenMoistState(flev);
            }
        }
    }

    if (solveConfig.land_model_type != LandModelScheme::None) {
        for (int lev = 0; lev <= finest_level; ++lev) {
            if (solveConfig.land_model_type == LandModelScheme::SLM) {
                lsm.get_model_at_level<SLM>(lev)->set_timestep_val(dt[lev]);
            }
            lsm.set_LAND_terrain_inputs(lev, tsk_by_lev, land_flag_lev);
            lsm.Update_Land_Vars_Lev(lev, vars_next[lev][Vars::cons],
                                     vars_next[lev][Vars::xvel], vars_next[lev][Vars::yvel]);
        }
    }

    if (solveConfig.time_avg_velocity && restart_chkfile.empty()) {
        for (int lev = 0; lev <= finest_level; ++lev) {
            Mean_Vel_atCC(dt[lev], t_avg_count[lev], vel_time_mean[lev].get(),
                              vars_next[lev][Vars::xvel],
                              vars_next[lev][Vars::yvel],
                              vars_next[lev][Vars::zvel]);
        }
    }

    if (solveConfig.accumulate_mean_vars) {
        if (solveConfig.mean_vars_restart_mode == "time" &&
            static_cast<double>(t_new[0]) >=
            static_cast<double>(solveConfig.mean_vars_restart_time)) {
            if (interval_reset_applied == 0) {
                ClearWindowAverages();
                interval_reset_applied = 1;
            }
        }
        if (restart_chkfile.empty()) {
            for (int lev = 0; lev <= finest_level; ++lev) {
                Accumulate_Window_Means(dt[lev], t_mean_count[lev], interval_averages[lev].get(),
                                          vars_next[lev][Vars::xvel],
                                          vars_next[lev][Vars::yvel],
                                          vars_next[lev][Vars::zvel],
                                          vars_next[lev][Vars::cons]);
            }
        }
    }

    if (finest_level > 0) {
        particleStore.Redistribute(z_phys_nd);
        if (restart_chkfile.empty() && solveConfig.diffusionSettings.nonmoist_species_count > 0) {
            for (int lev = 0; lev <= finest_level; ++lev) {
                micro->Sync_Diagnostic_Field_Lev(lev, vars_next[lev][Vars::cons], *z_phys_nd[lev]);
            }
            if (solveConfig.coupling_mode == FeedbackMode::Feedback &&
                Microphysics::moistureModelClass(solveConfig.moist_physics_kind) == MicroFrameType::Lagrangian) {
                micro->CoarsenMicroFields(finest_level);
                for (int flev = finest_level-1; flev >= 0; --flev) {
                    CoarsenMoistState(flev);
                }
            }
        }
    }

    if (solveConfig.moist_physics_kind != MoistureScheme::None) {
        micro->WriteStepOutputs(istep[0], static_cast<Real>(t_new[0]), z_phys_nd, file_name_digits);
    }

    if (verbose > 0) {
        for (int lev = 0; lev <= finest_level; ++lev) {
            if (lev == 0) {
                report_peak_pressure_gradient(lev);
                report_peak_buoyancy_gradp(lev);
            }
        }
    }

    for (int lev = 0; lev <= finest_level; ++lev) {
        assert_hse_base_state(lev, restart_chkfile.empty() ? "at initialization" : "on restart",
                             restart_chkfile.empty());
    }

    const std::string& plot3d_key_1 = "plot_vars_1"  ; addPlotVariables(plot3d_key_1,snap3d_var_names_1);
    const std::string& plot3d_key_2 = "plot_vars_2"  ; addPlotVariables(plot3d_key_2,snap3d_var_names_2);
    const std::string& plot2d_key_1 = "plot2d_vars_1"; addPlotVariables(plot2d_key_1,snap2d_var_names_1);
    const std::string& plot2d_key_2 = "plot2d_vars_2"; addPlotVariables(plot2d_key_2,snap2d_var_names_2);

    if (!m_ebal_surface_layer_checked) { validate_ebal_surface_layer(); }

    if ( (restart_chkfile.empty()) ||
         (!restart_chkfile.empty() && snap_file_on_restart) )
    {
        if (m_volume_plot_stride_1 > 0 || m_volume_plot_period_1 > zero)
        {
            Save3DPlotFile(1,volume_type_1,snap3d_var_names_1);
            if (m_volume_plot_period_1 > zero) {recent_plot3d_time_1 += m_volume_plot_period_1;}
            recent_plot3d_step_1 = istep[0];
        }
        if (m_volume_plot_stride_2 > 0 || m_volume_plot_period_2 > zero)
        {
            Save3DPlotFile(2,volume_type_2,snap3d_var_names_2);
            if (m_volume_plot_period_2 > zero) {recent_plot3d_time_2 += m_volume_plot_period_2;}
            recent_plot3d_step_2 = istep[0];
        }
        if (m_planar_plot_stride_1 > 0 || m_planar_plot_period_1 > zero)
        {
            Save2DPlotFile(1,slab_type_1,snap2d_var_names_1);
            if (m_planar_plot_period_1 > zero) {recent_plot2d_time_1 += m_planar_plot_period_1;}
            recent_plot2d_step_1 = istep[0];
        }
        if (m_planar_plot_stride_2 > 0 || m_planar_plot_period_2 > zero)
        {
            Save2DPlotFile(2,slab_type_2,snap2d_var_names_2);
            if (m_planar_plot_period_2 > zero) {recent_plot2d_time_2 += m_planar_plot_period_2;}
            recent_plot2d_step_2 = istep[0];
        }
        for (int i = 0; i < m_subvol_int.size(); i++) {
            if (m_subvol_int[i] > 0 || m_subvol_cadence[i] > zero) {
                SaveSubvolume(i,subbox3d_var_list);
                recent_subvol_step[i] = istep[0];
                if (m_subvol_cadence[i] > zero) {recent_subvol_time[i] += m_subvol_cadence[i];}
            }
        }
    }

    if (atmsim_interval_means::startup_clears_window(
            !restart_chkfile.empty(), solveConfig.accumulate_mean_vars,
            solveConfig.mean_vars_restart_mode)) {
        ClearWindowAverages();
    }

    if ( restart_chkfile.empty() && (m_check_int > 0 || m_checkpoint_period > zero) )
    {
        WriteCheckpointFile();
        recent_chkpt_step = 0;
        if (m_checkpoint_period > zero) {recent_chkpt_time += m_checkpoint_period;}
    }

    ParmParse pp("sim");
    if (pp.contains("data_log"))
    {
        int num_datalogs = pp.countval("data_log");
        datalog.resize(num_datalogs);
        datalogname.resize(num_datalogs);
        pp.queryarr("data_log",datalogname,0,num_datalogs);
        for (int i = 0; i < num_datalogs; i++) {
            setRecordDataInfo(i,datalogname[i]);
        }
        if (num_datalogs > 3 && Tau[0][StressIndex::stress_xx] == nullptr) {
            amrex::Print() << "WARNING: sim.data_log names a fourth (stress) log, but there is no molecular"
                           << " diffusion or turbulence closure at level 0, so it stays empty" << std::endl;
        }
    }

    if (pp.contains("der_data_log"))
    {
        int n_der_logs = pp.countval("der_data_log");
        derived_log_streams.resize(n_der_logs);
        derived_log_names.resize(n_der_logs);
        pp.queryarr("der_data_log",derived_log_names,0,n_der_logs);
        for (int i = 0; i < n_der_logs; i++) {
            setDerLogInfo(i,derived_log_names[i]);
        }
    }

    if (pp.contains("energy_data_log"))
    {
        int n_energy_logs = pp.countval("energy_data_log");
        energy_log_list.resize(n_energy_logs);
        energy_log_names.resize(n_energy_logs);
        pp.queryarr("energy_data_log",energy_log_names,0,n_energy_logs);
        for (int i = 0; i < n_energy_logs; i++) {
            setEnergyLogInfo(i,energy_log_names[i]);
        }
    }

    if (pp.query("acoustic_energy_data_log", acoustic_energy_path))
    {
        do_acoustic_record = true;
        setAcousticLogInfo(acoustic_energy_path);
        Vector<Real> reference_velocity(AMREX_SPACEDIM, zero);
        pp.queryarr("acoustic_energy_ref_vel", reference_velocity, 0, AMREX_SPACEDIM);
        for (int d = 0; d < AMREX_SPACEDIM; ++d) { acoustic_ref_drift[d] = reference_velocity[d]; }
    }

    if (solveConfig.rad_uses_iface())
    {
        rad[0]->openDataLog();
    }

    if (restart_chkfile.empty() && profile_int > 0) {
        if (use_cell_center_profiles) {
            dump_1D_profiles(t_new[0]);
        } else {
            dump_1D_profiles_stag(t_new[0]);
        }
    }

    bool has_probe_pt = pp.contains("sample_point");
    bool has_probe_pt_real = pp.contains("sample_point_real");
    bool has_probe_pt_latlon = pp.contains("sample_point_latlon");
    if (int(has_probe_pt) + int(has_probe_pt_real) + int(has_probe_pt_latlon) > 1) {
        Abort("Specify only one of sim.sample_point, sim.sample_point_real or sim.sample_point_latlon");
    }
    bool probe_pt_z_agl = false;
    pp.queryAdd("probe_pt_z_agl", probe_pt_z_agl);
    if (probe_pt_z_agl && has_probe_pt) {
        Abort("sim.probe_pt_z_agl applies to sim.sample_point_real and sim.sample_point_latlon,"
              " not to points given by cell indices");
    }

    if (pp.contains("sample_point_log") && (has_probe_pt || has_probe_pt_real || has_probe_pt_latlon))
    {
        const std::string key = has_probe_pt      ? "sample_point"
                              : has_probe_pt_real ? "sample_point_real" : "sample_point_latlon";
        const int n_key_vals = pp.countval(key.c_str());
        if (n_key_vals % AMREX_SPACEDIM != 0) {
            Abort("sim." + key + " must be specified as " +
                  (has_probe_pt ? "(i,j,k)" : has_probe_pt_real ? "(x,y,z)" : "(lat,long,z)") +
                  " triples");
        }
        const int n_probe_pts = n_key_vals / AMREX_SPACEDIM;

        Vector<IntVect> cells;
        Vector<RealVect> points;
        const Box& domain = geom[0].Domain();
        if (has_probe_pt) {
            Vector<int> index;
            pp.getarr("sample_point", index, 0, n_key_vals);
            for (int i = 0; i < n_probe_pts; i++) {
                IntVect iv(index[AMREX_SPACEDIM*i+0],index[AMREX_SPACEDIM*i+1],index[AMREX_SPACEDIM*i+2]);
                if (!domain.contains(iv)) {
                    Abort("sim.sample_point " + std::to_string(i) + " is not a cell of the level-0 domain");
                }
                cells.push_back(iv);
            }
        } else {
            Vector<Real> vals;
            pp.getarr(key.c_str(), vals, 0, n_key_vals);
            std::unique_ptr<GeoGridMap> geo_map;
            if (has_probe_pt_latlon) {
                if (north_mf.empty() || north_mf[0] == nullptr || lon_fields.empty() || lon_fields[0] == nullptr) {
                    Abort("sim.sample_point_latlon needs a run with geo_latitude/geo_longitude arrays "
                          "(a MESO or preprocfiles initialization, or a restart from one).  Give the "
                          "points with sim.sample_point_real in domain coordinates instead");
                }
                geo_map = std::make_unique<GeoGridMap>(*north_mf[0], *lon_fields[0], ba2d[0], dmap[0], geom[0]);
            }
            const auto* prob_lo = geom[0].ProbLo();
            const auto* prob_hi = geom[0].ProbHi();
            for (int i = 0; i < n_probe_pts; i++) {
                const std::string what = "sim." + key + " " + std::to_string(i);
                RealVect p(vals[AMREX_SPACEDIM*i+0], vals[AMREX_SPACEDIM*i+1], vals[AMREX_SPACEDIM*i+2]);
                if (geo_map) {
                    const GeoLocation where = geo_map->locate_or_fail(p[0], p[1], what);
                    Print() << what << " at lat=" << p[0] << " long=" << p[1]
                            << " reaches lat=" << where.lat << " long=" << where.lon
                            << " (x=" << where.x << " y=" << where.y << ")" << std::endl;
                    p[0] = where.x;
                    p[1] = where.y;
                }
                if (p[0] < prob_lo[0] || p[0] > prob_hi[0] || p[1] < prob_lo[1] || p[1] > prob_hi[1]) {
                    Abort(what + " must lie within the level-0 domain in x and y");
                }
                const bool height_indexed = probe_pt_z_agl || SolverSettings::grid_kind != MeshType::UniformSpacing;
                if (!height_indexed && (p[2] < prob_lo[2] || p[2] >= prob_hi[2])) {
                    Abort(what + " must lie within the level-0 domain in z");
                }
                points.push_back(p);
            }
        }

        const int n_probe_pt_logs = pp.countval("sample_point_log");
        if (n_probe_pt_logs != n_probe_pts) {
            Abort("sim.sample_point_log must give exactly one log name per point of sim." + key);
        }
        if (n_probe_pt_logs > 0) {
            Vector<std::string> probe_pt_logname;
            pp.getarr("sample_point_log", probe_pt_logname, 0, n_probe_pt_logs);
            sample_point_obj = std::make_unique<LineProbeSet>(cells, points, probe_pt_logname,
                                                                 probe_pt_z_agl);
        }
    }

    bool has_probe_line = pp.contains("sample_line");
    bool has_probe_line_real = pp.contains("sample_line_real");
    bool has_probe_line_latlon = pp.contains("sample_line_latlon");
    if (int(has_probe_line) + int(has_probe_line_real) + int(has_probe_line_latlon) > 1) {
        Abort("Specify only one of sim.sample_line, sim.sample_line_real or sim.sample_line_latlon");
    }

    if (pp.contains("sample_line_log") && (has_probe_line || has_probe_line_real || has_probe_line_latlon))
    {
        int lev = 0;

        int n_probe_lines = 0;
        Vector<IntVect> probe_lines;
        if (has_probe_line) {
            n_probe_lines = pp.countval("sample_line") / AMREX_SPACEDIM;
            if (n_probe_lines > 0) {
                Vector<int> index; index.resize(n_probe_lines*AMREX_SPACEDIM);
                probe_lines.resize(n_probe_lines);

                pp.queryarr("sample_line",index,0,n_probe_lines*AMREX_SPACEDIM);
                for (int i = 0; i < n_probe_lines; i++) {
                    IntVect iv(index[AMREX_SPACEDIM*i+0],index[AMREX_SPACEDIM*i+1],index[AMREX_SPACEDIM*i+2]);
                    probe_lines[i] = iv;
                }
            }
        } else {
            const std::string key = has_probe_line_real ? "sample_line_real" : "sample_line_latlon";
            const int n_per_pt = has_probe_line_real ? AMREX_SPACEDIM : 2;
            int n_real_entries = pp.countval(key.c_str());
            if (n_real_entries % n_per_pt != 0) {
                Abort(has_probe_line_real ? "sim.sample_line_real must be specified as (x,y,z) triples"
                                           : "sim.sample_line_latlon must be specified as (lat,long) pairs");
            }

            n_probe_lines = n_real_entries / n_per_pt;
            if (n_probe_lines > 0) {
                Vector<Real> location; location.resize(n_probe_lines*AMREX_SPACEDIM);
                probe_lines.resize(n_probe_lines);

                if (has_probe_line_real) {
                    pp.queryarr("sample_line_real",location,0,n_real_entries);
                } else {
                    if (north_mf.empty() || north_mf[0] == nullptr || lon_fields.empty() || lon_fields[0] == nullptr) {
                        Abort("sim.sample_line_latlon needs a run with geo_latitude/geo_longitude arrays "
                              "(a MESO or preprocfiles initialization, or a restart from one).  Give the "
                              "lines with sim.sample_line_real in domain coordinates instead");
                    }
                    Vector<Real> geo_position;
                    pp.getarr("sample_line_latlon",geo_position,0,n_real_entries);
                    const GeoGridMap geo_map(*north_mf[0], *lon_fields[0], ba2d[0], dmap[0], geom[0]);
                    for (int i = 0; i < n_probe_lines; i++) {
                        const std::string what = "sim.sample_line_latlon line " + std::to_string(i);
                        const GeoLocation where = geo_map.locate_or_fail(geo_position[2*i], geo_position[2*i+1], what);
                        location[AMREX_SPACEDIM*i+0] = where.x;
                        location[AMREX_SPACEDIM*i+1] = where.y;
                        location[AMREX_SPACEDIM*i+2] = Real(0.0);
                        Print() << what << " at lat=" << geo_position[2*i] << " long=" << geo_position[2*i+1]
                                << " reaches lat=" << where.lat << " long=" << where.lon
                                << " (x=" << where.x << " y=" << where.y << ")" << std::endl;
                    }
                }

                const Box& domain = geom[lev].Domain();
                const auto* prob_lo = geom[lev].ProbLo();
                const auto* prob_hi = geom[lev].ProbHi();
                const auto* dx = geom[lev].CellSize();

                for (int i = 0; i < n_probe_lines; i++) {
                    Real x_loc_arr = location[AMREX_SPACEDIM*i+0];
                    Real y_loc_arr = location[AMREX_SPACEDIM*i+1];

                    if (x_loc_arr < prob_lo[0] || x_loc_arr > prob_hi[0] ||
                        y_loc_arr < prob_lo[1] || y_loc_arr > prob_hi[1]) {
                        Abort(has_probe_line_real ? "sim.sample_line_real must lie within the level-0 domain in x and y"
                                                   : "sim.sample_line_latlon must lie within the level-0 domain");
                    }

                    int x_cell = domain.smallEnd(0) + static_cast<int>(std::floor((x_loc_arr - prob_lo[0]) / dx[0]));
                    int y_cell = domain.smallEnd(1) + static_cast<int>(std::floor((y_loc_arr - prob_lo[1]) / dx[1]));

                    x_cell = std::min(x_cell, domain.bigEnd(0));
                    y_cell = std::min(y_cell, domain.bigEnd(1));

                    probe_lines[i] = IntVect(x_cell, y_cell, domain.smallEnd(2));
                }
            }
        }

        int n_probe_line_logs = pp.countval("sample_line_log");
        AMREX_ALWAYS_ASSERT(n_probe_line_logs == n_probe_lines);
        if (n_probe_line_logs > 0) {
            Vector<std::string> probe_line_logname(n_probe_line_logs);
            pp.queryarr("sample_line_log",probe_line_logname,0,n_probe_line_logs);

            sample_line_obj = std::make_unique<LineProbeSet>(probe_lines, probe_line_logname,
                                                                geom[lev].Domain());
        }

    }

    if (interval_action_due(istep[0], t_new[0], dt[0], tally_interval, tally_period)) {
        tally_integrated_quantities(t_new[0]);
        tally_derived_quantities(t_new[0]);
        tally_energy_quantities(t_new[0]);
        tally_acoustic_energy(t_new[0]);
    }

    bool do_probe_line = false; bool do_probe_plane = false;
    pp.queryAdd("do_line_sampling",do_probe_line); pp.queryAdd("do_plane_sampling",do_probe_plane);
    if (do_probe_line) {
        if (line_probe_interval < 0 && line_sample_period < 0) {
            Abort("Need to specify line_probe_interval or line_sample_period");
        }
        line_probe = std::make_unique<LineProbeSet>();
        if (line_probe->needs_latlon()) {
            if (north_mf.empty() || north_mf[0] == nullptr || lon_fields.empty() || lon_fields[0] == nullptr) {
                Abort("sim.sample_line_lo/hi_latlon need a run with geo_latitude/geo_longitude arrays "
                      "(a MESO or preprocfiles initialization, or a restart from one).  Give the "
                      "lines with sim.sample_line_lo/hi_real in domain coordinates instead");
            }
            const GeoGridMap geo_map(*north_mf[0], *lon_fields[0], ba2d[0], dmap[0], geom[0]);
            line_probe->bind_latlon_grid(geo_map, geom[0]);
        }
        line_probe->dump_coords(z_phys_center, z_phys_nd, geom,
                                   line_probe->wants_ground() ? &station_floor_mf(0) : nullptr,
                                   sampler_ground_mf(*line_probe), sampler_volfrac_mf());
    }
    if (do_probe_plane) {
        if (sheet_sampling_interval < 0 && sheet_sampling_per < 0) {
            Abort("Need to specify sheet_sampling_interval or sheet_sampling_per");
        }
        sheet_sampler = std::make_unique<PlaneProbeSet>();
    }

    {
        bool do_station_on = (pp.countval("station_names") > 0);
        pp.queryAdd("do_station_sampling", do_station_on);
        if (do_station_on && pp.countval("station_names") == 0) {
            Abort("sim.do_station_sampling is true but sim.station_names is empty, "
                  "so there is nothing to sample");
        }
        if (do_station_on) {
            if (station_stride_steps < 0 && station_stride_period < 0) {
                Abort("Need to specify station_stride_steps or station_stride_period");
            }
            station_sampler_obj = std::make_unique<ProbeSampler>(input_namespace);
            station_sampler_obj->setResumed(!restart_chkfile.empty());
            setup_station_sampler();
            if (restart_chkfile.empty() && t_new[0] >= station_stride_start) {
                sample_station_set(static_cast<Real>(t_new[0]));
            }
        }
    }

    if (solveConfig.relax_from_observations) {
        configure_obs_nudging();
    }

    if ( solveConfig.terrain_mode == TerrainKind::EB ||
         solveConfig.terrain_mode == TerrainKind::BodyForcing  ||
         solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing )
    {
        bool dump_eb_surface = false;
        pp.queryAdd("dump_eb_surface", dump_eb_surface);
        if (dump_eb_surface) {
            if (verbose > 0) {
                amrex::Print() << "Writing the geometry to a vtp file.\n" << std::endl;
            }
            WriteEBSurface(grids[finest_level],dmap[finest_level],Geom(finest_level),&EBFactory(finest_level));
            if (solveConfig.terrain_mode == TerrainKind::EB) {
                if (verbose > 0) {
                    amrex::Print() << "Writing the nodal level set to eb_levelset.vtm.\n" << std::endl;
                }
                SaveEBLevelSet();
            }
        }
    }

#ifdef ATMSIM_SBM_AMR_QUALIFICATION
    sbm_qual_log_inventory();
#endif
    log_sbm_budget_ref();
}

void
ATMSIM::configure_obs_nudging ()
{
    AMREX_ALWAYS_ASSERT(solveConfig.relax_from_observations);

    obs_relax = std::make_unique<ObsRelax>(solveConfig.terrain_mode, prob.get(),
                                               datetime_on, start_time);

    const bool latlon_avail = (north_mf[0] != nullptr && lon_fields[0] != nullptr);
    std::unique_ptr<GeoGridMap> geo_position;
    if (latlon_avail && obs_relax->requests_latlon()) {
        geo_position = std::make_unique<GeoGridMap>(*north_mf[0], *lon_fields[0], ba2d[0], dmap[0], geom[0]);
    }
    obs_relax->bind_positions(geom[0], geo_position.get());
    obs_relax->report_summary();

    for (int lev = 0; lev <= finest_level; ++lev) {
        obs_relax->stage_level_inputs(lev, geom[lev], vars_next[lev][Vars::cons],
                                   z_phys_nd[lev].get(), t_new[lev]);
    }
}

void
ATMSIM::restart ()
{
    auto dRestartTime0 = amrex::second();

    ReadCheckpointFile();

    flag_started_nest_regions();

    seedTracers((ParGDBBase*)GetParGDB(),z_phys_nd,t_new[0]);

    double cur_time = t_new[0];
    auto prev_multiple = [&] (double per) {
        return std::floor((cur_time + 0.1*dt[0])/per) * per;
    };
    auto next_event_time = [&] (double per) {
        return prev_multiple(per) + per;
    };
    if (m_checkpoint_period > zero) {recent_chkpt_time = next_event_time(m_checkpoint_period);}

    auto plot_due_time = [&] (double per) {
        return snap_file_on_restart ? prev_multiple(per) : next_event_time(per);
    };
    if (m_planar_plot_period_1 > zero) {recent_plot2d_time_1 = plot_due_time(m_planar_plot_period_1);}
    if (m_planar_plot_period_2 > zero) {recent_plot2d_time_2 = plot_due_time(m_planar_plot_period_2);}
    if (m_volume_plot_period_1 > zero) {recent_plot3d_time_1 = plot_due_time(m_volume_plot_period_1);}
    if (m_volume_plot_period_2 > zero) {recent_plot3d_time_2 = plot_due_time(m_volume_plot_period_2);}

    for (int i = 0; i < m_subvol_cadence.size(); i++) {
        if (m_subvol_cadence[i] > zero) {recent_subvol_time[i] = plot_due_time(m_subvol_cadence[i]);}
    }

    if (m_check_int    > zero) {recent_chkpt_step    = istep[0];}
    if (m_planar_plot_stride_1 > zero) {recent_plot2d_step_1 = istep[0];}
    if (m_planar_plot_stride_2 > zero) {recent_plot2d_step_2 = istep[0];}
    if (m_volume_plot_stride_1 > zero) {recent_plot3d_step_1 = istep[0];}
    if (m_volume_plot_stride_2 > zero) {recent_plot3d_step_2 = istep[0];}

    for (int i = 0; i < m_subvol_int.size(); i++) {
        if (m_subvol_int[i] > 0) {recent_subvol_step[i] = istep[0];}
    }

    if (verbose > 0)
    {
        auto dRestartTime = amrex::second() - dRestartTime0;
        ParallelDescriptor::ReduceRealMax(dRestartTime,ParallelDescriptor::IOProcessorNumber());
        amrex::Print() << "Restart time = " << dRestartTime << " seconds." << '\n';
    }
}

void
ATMSIM::seed_level_state (int lev, double time_from_origin)
{
    t_new[lev] = time_from_origin;
    t_old[lev] = time_from_origin - sentinel_large_value;

    auto& state_vec_new = vars_next[lev];
    auto& state_vec_old = vars_prev[lev];

    state_vec_new[Vars::cons].setVal(0.0); state_vec_old[Vars::cons].setVal(0.0);
    state_vec_new[Vars::xvel].setVal(0.0); state_vec_old[Vars::xvel].setVal(0.0);
    state_vec_new[Vars::yvel].setVal(0.0); state_vec_old[Vars::yvel].setVal(0.0);
    state_vec_new[Vars::zvel].setVal(0.0); state_vec_old[Vars::zvel].setVal(0.0);

    if (solveConfig.startup_mode == InitialSource::Sounding_File) {
        make_boundary_functors(lev);

        load_state_from_sounding(lev);

        (*bcfuncs_base[lev])(background_state[lev],0,background_state[lev].nComp(),background_state[lev].nGrowVect());

        if (solveConfig.sounding_profile_type == ProfileKind::Parametric ||
            solveConfig.sounding_profile_type == ProfileKind::ThetaUniform ||
            solveConfig.sounding_profile_type == ProfileKind::DryThetaUniform) {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(solveConfig.apply_gravity,
                "Gravity should be on to be consistent with snd_profile initialization.");
        } else {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!solveConfig.apply_gravity || (solveConfig.compressibility_mode[lev] != CompressionMode::DensityEvolving),
                "Constant density probably doesn't make sense for compressible flow with gravity");
            setupHydrostaticState();
        }

    } else if (solveConfig.startup_mode == InitialSource::RawBinary) {
        make_boundary_functors(lev);
        load_binary_initial_state(lev, time_from_origin);
    } else if ( (solveConfig.startup_mode == InitialSource::Uniform        ) ||
                (solveConfig.startup_mode == InitialSource::HomogeneousDensity) ||
                (solveConfig.startup_mode == InitialSource::ThetaUniform     ) ||
                (solveConfig.startup_mode == InitialSource::HomogeneousDensityLinearTheta     ) ||
                (solveConfig.startup_mode == InitialSource::MoistHydrostatic ) ) {

        make_boundary_functors(lev);

        setupHydrostaticState(lev);

        fill_state_from_hydrostatic(lev);

        if (lev == 0 && chamber_setup.active &&
            chamber_setup.phys_init_enabled) {
            MultiFab p0(background_state[lev], make_alias, ReferenceProfile::pbase_comp, 1);
            const Real pbase_min = p0.min(0);
            const Real pbase_max = p0.max(0);
            if (ParallelDescriptor::IOProcessor()) {
                Print() << "CondenseVapor Chamber base pressure [Pa]: min=" << pbase_min
                        << " max=" << pbase_max
                        << " lower-boundary=" << pbase_max << "\n";
            }
        }

    } else {
        Abort("Unknown startup_mode!");
    }

    if (solveConfig.startup_mode != InitialSource::DatasetFile) {
        apply_custom_initial_state(lev);
    }

    state_vec_new[Vars::xvel].OverrideSync(geom[lev].periodicity());
    state_vec_new[Vars::yvel].OverrideSync(geom[lev].periodicity());
    state_vec_new[Vars::zvel].OverrideSync(geom[lev].periodicity());

    if (solveConfig.absorbSettings.sponge_mode == AbsorberKind::Sponge_File)
    {
        sponge_file(lev);
    }

    if (solveConfig.perturb_active(lev) && !solveConfig.perturb_auto &&
        !turb_pert_obj.horizontal_refresh_enabled(lev)) {
        turb_pert_fit_height_range(lev);
        turb_pert_refresh(lev, zero);
        if (solveConfig.wvel_perturb_active(lev)) {
            turb_pert_strength_w(lev);
        } else if (solveConfig.disturb_type[lev] == InjectionMode::CPM) {
            turb_pert_strength(lev);
        }
    }

    if (solveConfig.startup_mode != InitialSource::MESOInput &&
        solveConfig.startup_mode != InitialSource::PreprocFiles && embedded_forcing_enabled(lev)) {
        setup_embedded_forcing(lev);
    }
}
