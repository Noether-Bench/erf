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
ATMSIM::ReadParameters ()
{
    user_input_keys = ParmParse::getEntries(input_namespace);

    std::string case_tag = "Unassigned";
    ParmParse pp_problem("sim");
    pp_problem.queryAdd("case_tag", case_tag);
    ibebal_params.load_settings();
    Print() << "Problem name (from inputs file) is: "
            << " \"" << case_tag << "\" " << std::endl;

    ParmParse pp(input_namespace);
    ParmParse pp_mesh("amr");
    {
        pp.queryAdd("regrid_level_0_on_restart", regrid_level_0_on_restart);
        pp.queryAdd("regrid_int", regrid_int);
        pp.queryAdd("check_file", check_file);

        pp.queryAdd("check_int", m_check_int);
        pp.queryAdd("check_per", m_checkpoint_period);
        pp_mesh.queryAdd("check_int", m_check_int);
        pp_mesh.queryAdd("check_per", m_checkpoint_period);

        pp.queryAdd("restart", restart_chkfile);
        pp_mesh.queryAdd("restart", restart_chkfile);

        pp.queryAdd("v", verbose);
        pp.queryAdd("mg_v", mg_verbose);
        pp.queryAdd("fft_enabled", fft_enabled);
        if (fft_enabled) {
            Abort("You must build with USE_FFT in order to set fft_enabled = true in your inputs file");
        }

        pp.queryAdd("nan_scan_enabled", nan_scan_enabled);

        pp.queryAdd("tally_interval", tally_interval);
        pp.queryAdd("sum_period"  , tally_period);

        pp.queryAdd("disturb_interval", disturb_interval);

        pp.queryAdd("cfl", cfl);
        pp.queryAdd("substepping_cfl", sub_cfl_frac);
        pp.queryAdd("first_step_dt_scale", first_step_dt_scale);
        pp.queryAdd("change_max", change_max);
        pp.queryAdd("initial_max_timestep", initial_max_timestep);
        pp.queryAdd("dt_max", dt_max);

        pp.queryAdd("viscous_dt_check", viscous_dt_check);
        pp.queryAdd("viscous_dt_limit", viscous_dt_limit);
        const bool diff_cfl_given = pp.query("viscous_cfl", viscous_cfl);
        if (!(viscous_cfl > zero && viscous_cfl <= one)) {
            Abort("sim.viscous_cfl must be in (0, 1]");
        }
        if (diff_cfl_given && !viscous_dt_check && !viscous_dt_limit) {
            Abort("sim.viscous_cfl is used only with sim.viscous_dt_check = true "
                  "or sim.viscous_dt_limit = true");
        }

        pinned_dt.resize(max_level+1,-one);
        pinned_fast_dt.resize(max_level+1,-one);

        pp.queryAdd("pinned_dt", pinned_dt[0]);
        pp.queryAdd("pinned_fast_dt", pinned_fast_dt[0]);

        int nlevs_max = max_level + 1;
        istep.resize(nlevs_max, 0);
        level_birth_time.resize(nlevs_max, 0.0);
        nsubsteps.resize(nlevs_max, 1);
        rad_interp_pending.resize(nlevs_max, 0);
        for (int lev = 1; lev <= max_level; ++lev) {
            nsubsteps[lev] = MaxRefRatio(lev-1);
        }

        if (max_level > 0) {
            ParmParse pp_atmsim("sim");
            int count = pp_atmsim.countval("dt_ref_ratio");
            if (count > 0) {
                Vector<int> nsub;
                nsub.resize(nlevs_max, 0);
                if (count == 1) {
                    pp_atmsim.queryarr("dt_ref_ratio", nsub, 0, 1);
                    for (int lev = 1; lev <= max_level; ++lev) {
                        nsubsteps[lev] = nsub[0];
                    }
                } else {
                    pp_atmsim.queryarr("dt_ref_ratio", nsub, 0, max_level);
                    for (int lev = 1; lev <= max_level; ++lev) {
                        nsubsteps[lev] = nsub[lev-1];
                    }
                }
            }
        }

        for (int lev = 1; lev <= max_level; lev++)
        {
            pinned_dt[lev]      = pinned_dt[lev-1]      / static_cast<Real>(nsubsteps[lev]);
            pinned_fast_dt[lev] = pinned_fast_dt[lev-1] / static_cast<Real>(nsubsteps[lev]);
        }

        pp.queryAdd("pinned_mri_dt_ratio", pinned_mri_dt_ratio);
        pp.queryAdd("pinned_dt_cfl_limit", pinned_dt_cfl_limit);

        files_per_level.resize(max_level+1,0);

        boxes_per_level.resize(max_level+1,0);
            saved_boxes_by_level.resize(max_level+1);

        boxes_per_level[0] = 1;
        saved_boxes_by_level[0].resize(1);
        saved_boxes_by_level[0][0] = geom[0].Domain();


        pp.queryAdd("metsrc_debug_quiescent",  metsrc_debug_quiescent);
        pp.queryAdd("metsrc_debug_isothermal", metsrc_debug_isothermal);
        pp.queryAdd("metsrc_debug_dry",        metsrc_debug_dry);
        pp.queryAdd("metsrc_debug_surfpress",       metsrc_debug_surfpress);
        pp.queryAdd("metsrc_debug_mapscale",        metsrc_debug_mapscale);
        pp.queryAdd("metsrc_interp_theta",     metsrc_interp_theta);
        pp.queryAdd("metsrc_basic_linear",     metsrc_basic_linear);
        pp.queryAdd("metsrc_use_below_surface",    metsrc_use_below_surface);
        pp.queryAdd("metsrc_use_surface",          metsrc_use_surface);
        pp.queryAdd("metsrc_retain_surface",       metsrc_retain_surface);
        pp.queryAdd("metsrc_proximity",        metsrc_proximity);
        pp.queryAdd("metsrc_interp_order",            metsrc_interp_order);
        pp.queryAdd("metsrc_force_surface_k",      metsrc_force_surface_k);

        pp.queryAdd("atmsimbdy_file",              atmsimbdy_file);
        pp.queryAdd("use_atmsimbdy",               use_atmsimbdy);

        OutputFormat plot3d_kind_temp = OutputFormat::None;
        pp.query_enum_case_insensitive("plotfile_type"  ,plot3d_kind_temp);
        pp.query_enum_case_insensitive("plotfile_type_1",volume_type_1);
        pp.query_enum_case_insensitive("plotfile_type_2",volume_type_2);

        OutputFormat plot2d_kind_temp = OutputFormat::None;
        pp.query_enum_case_insensitive("plotfile2d_type"  ,plot2d_kind_temp);
        pp.query_enum_case_insensitive("slab_type_1",slab_type_1);
        pp.query_enum_case_insensitive("slab_type_2",slab_type_2);
        if (plot3d_kind_temp == OutputFormat::None) {
            if (volume_type_1 == OutputFormat::None) {
                volume_type_1  = OutputFormat::Amrex;
            }
            if (volume_type_2 == OutputFormat::None) {
                volume_type_2  = OutputFormat::Amrex;
            }
        } else {
            if (volume_type_1 == OutputFormat::None) {
                volume_type_1  = plot3d_kind_temp;
            } else {
                Abort("You must set either plotfile_type or plotfile_type_1, not both");
            }
            if (volume_type_2 == OutputFormat::None) {
                volume_type_2  = plot3d_kind_temp;
            } else {
                Abort("You must set either plotfile_type or plotfile_type_2, not both");
            }
        }
        if (plot2d_kind_temp == OutputFormat::None) {
            if (slab_type_1 == OutputFormat::None) {
                slab_type_1  = OutputFormat::Amrex;
            }
            if (slab_type_2 == OutputFormat::None) {
                slab_type_2  = OutputFormat::Amrex;
            }
        } else {
            if (slab_type_1 == OutputFormat::None) {
                slab_type_1  = plot2d_kind_temp;
            } else {
                Abort("You must set either plotfile2d_type or slab_type_1, not both");
            }
            if (slab_type_2 == OutputFormat::None) {
                slab_type_2  = plot2d_kind_temp;
            } else {
                Abort("You must set either plotfile2d_type or slab_type_2, not both");
            }
        }
        if (volume_type_1 == OutputFormat::Arrayfile ||
            volume_type_2 == OutputFormat::Arrayfile ||
            slab_type_1 == OutputFormat::Arrayfile ||
            slab_type_2 == OutputFormat::Arrayfile) {
            Abort("Plotfile type = Arrayfile is not allowed without USE_NETCDF = TRUE");
        }

        pp.queryAdd("plot_file_1"  ,   snap3d_prefix_1);
        pp.queryAdd("plot_file_2"  ,   snap3d_prefix_2);
        pp.queryAdd("snap2d_prefix_1",   snap2d_prefix_1);
        pp.queryAdd("snap2d_prefix_2",   snap2d_prefix_2);

        pp.queryAdd("plot_int_1"   , m_volume_plot_stride_1);
        pp.queryAdd("plot_int_2"   , m_volume_plot_stride_2);
        pp.queryAdd("plot_per_1"   , m_volume_plot_period_1);
        pp.queryAdd("plot_per_2"   , m_volume_plot_period_2);

        pp.queryAdd("plot2d_int_1" , m_planar_plot_stride_1);
        pp.queryAdd("plot2d_int_2" , m_planar_plot_stride_2);
        pp.queryAdd("plot2d_per_1",  m_planar_plot_period_1);
        pp.queryAdd("plot2d_per_2",  m_planar_plot_period_2);

        pp.queryAdd("snap_file_on_restart", snap_file_on_restart);

        optics_coefficients = plotfile_slab::read_optics_params();
        pbl_cloud_settings = plotfile_slab::read_cloudy_layer_params();


        pp.queryAdd("subbox_file_stem",   subbox_file_stem);

        pp.queryAdd("real_time_in_pltname", real_time_in_pltname);

        pp.queryAdd("file_name_digits", file_name_digits);

        m_subvol_int.resize(1); m_subvol_int[0] = -1;
        m_subvol_cadence.resize(1); m_subvol_cadence[0] = -one;
        recent_subvol_step.resize(1);
        recent_subvol_time.resize(1);

        int nsi = pp.countval("subvol_int");
        int nsr = pp.countval("subvol_per");

        AMREX_ALWAYS_ASSERT (!(nsi > 0 && nsr > 0));

        int nsub = -1;
        if (nsi > 0 || nsr > 0) {
            ParmParse pp_subvol("sim.subvol");
            int n1 = pp_subvol.countval("origin"); int n2 = pp_subvol.countval("nxnynz"); int n3 = pp_subvol.countval("dxdydz");
            if (n1 != n2 || n1 != n3 || n2 != n3) {
                Abort("SaveSubvolume: must have same number of entries in origin, nxnynz, and dxdydz.");
            }
            if ( n1%AMREX_SPACEDIM != 0) {
                Abort("SaveSubvolume: origin, nxnynz, and dxdydz must have multiples of AMReX_SPACEDIM");
            }
            nsub = n1/AMREX_SPACEDIM;
            recent_subvol_step.resize(nsub);
            recent_subvol_time.resize(nsub);
            m_subvol_int.resize(nsub);
            m_subvol_cadence.resize(nsub);
        }

        if (nsi > 0) {
            for (int i = 0; i < nsub; i++) m_subvol_cadence[i] = -one;
            if ( nsi == 1) {
                m_subvol_int[0] = -1;
                pp.get("subvol_int" , m_subvol_int[0]);
                for (int i = 1; i < nsub; i++) m_subvol_int[i] = m_subvol_int[0];
            } else if ( nsi == nsub) {
                pp.getarr("subvol_int" , m_subvol_int);
            } else {
                Abort("There must either be a single value of subvol_int or one for every subdomain");
            }
        }

        if (nsr > 0) {
            for (int i = 0; i < nsub; i++) m_subvol_int[i] = -1;
            if ( nsr == 1) {
                m_subvol_cadence[0] = -one;
                pp.get("subvol_per" , m_subvol_cadence[0]);
                for (int i = 1; i < nsub; i++) m_subvol_cadence[i] = m_subvol_cadence[0];
            } else if ( nsr == nsub) {
                pp.getarr("subvol_per" , m_subvol_cadence);
            } else {
                Abort("There must either be a single value of subvol_per or one for every subdomain");
            }
        }


        pp.queryAdd("plot_face_vels",m_face_plot_velocity);
        pp.queryAdd("plot_face_perturbations",m_face_plot_deviation);
        pp.queryAdd("plot_face_terrain_blanking",m_face_plot_terrain_mask);
        if (m_face_plot_deviation && !m_face_plot_velocity) {
            Abort("sim.plot_face_perturbations requires sim.plot_face_vels = true");
        }

        if ( (m_volume_plot_stride_1 > 0 && m_volume_plot_period_1 > 0) ||
             (m_volume_plot_stride_2 > 0 && m_volume_plot_period_2 > zero) ) {
            Abort("Must choose only one of plot_int or plot_per");
        }
        if ( (m_planar_plot_stride_1 > 0 && m_planar_plot_period_1 > 0) ||
             (m_planar_plot_stride_2 > 0 && m_planar_plot_period_2 > zero) ) {
            Abort("Must choose only one of plot_int or plot_per");
        }

        pp.queryAdd("profile_int", profile_int);
        pp.queryAdd("use_cell_center_profiles", use_cell_center_profiles);

        pp.queryAdd("plot_land", plot_land);

        pp.queryAdd("profile_rad_int", rad_datalog_int);

        int column_1d_out = 0;
        pp.query("column_1d_out", column_1d_out);
        if (column_1d_out) {
            amrex::Error("sim.column_1d_out is no longer supported; the 1D column output was removed");
        }

        pp.queryAdd("line_sample_period", line_sample_period);
        pp.queryAdd("line_probe_interval", line_probe_interval);
        pp.queryAdd("line_sample_onset_time", line_sample_onset_time);
        pp.queryAdd("sheet_sampling_per", sheet_sampling_per);
        pp.queryAdd("sheet_sampling_interval", sheet_sampling_interval);
        pp.queryAdd("sheet_sampling_start_time", sheet_sampling_start_time);
        pp.queryAdd("station_stride_period", station_stride_period);
        pp.queryAdd("station_stride_steps", station_stride_steps);
        pp.queryAdd("station_stride_start", station_stride_start);
        auto ensure_finite = [&] (const std::string& name, double t) {
            if (!std::isfinite(t)) { amrex::Abort(input_namespace + "." + name + " must be finite"); }
        };
        ensure_finite("line_sample_onset_time",    line_sample_onset_time);
        ensure_finite("sheet_sampling_start_time",   sheet_sampling_start_time);
        ensure_finite("station_stride_start", station_stride_start);

        pp.queryAdd("emit_boundary_planes", emit_boundary_planes);
        pp.queryAdd("boundary_snap_interval", boundary_snap_interval);
        pp.queryAdd("boundary_snap_period", boundary_snap_period);
        pp.queryAdd("bndry_output_start_time", boundary_snap_start);

        pp.queryAdd("boundary_plane_input_count", boundary_plane_input_count);

        pp.queryAdd("forcing_width", forcing_width);

        pp.queryAdd("bdy_extrap_w", bdy_extrap_w);

        pp.queryAdd("iface_fill_width", iface_fill_width);
        pp.queryAdd("iface_fill_set_width", iface_fill_set_width);
        pp.queryAdd("perturbational_interpolation", disturbance_interp);
        pp.queryAdd("perturbational_average_down", disturbance_avgdown);

        bool iterate(true);
        pp_mesh.queryAdd("iterate_grids",iterate);
        if (!iterate) SetIterateToFalse();
    }

    loadTracerInputs();

    solveConfig.load_settings(max_level,input_namespace);

    if (!lower_bdy_path.empty() && solveConfig.packed_input_surface_forcing) {
        Abort("sim.lower_bdy_path and sim.custom_binary.surface_forcing both give the SST; use one of them");
    }

    m_mass_injector = CylinderMassInjector::create_from_params();
    if (m_mass_injector) {
        for (int lev = 0; lev <= max_level; ++lev) {
            if (solveConfig.compressibility_mode[lev] != CompressionMode::DensityEvolving) {
                amrex::Abort("sim.mass_source needs sim.compressibility_mode = DensityEvolving at every "
                             "level: the basedensityweighted and pseudo-incompressible projections do not admit a mass source");
            }
        }
        if (solveConfig.terrain_mode == TerrainKind::EB ||
            solveConfig.terrain_mode == TerrainKind::BodyForcing ||
            solveConfig.terrain_mode == TerrainKind::DeformingMesh) {
            amrex::Abort("sim.mass_source is not supported with sim.terrain_mode = EB, BodyForcing "
                         "or DeformingMesh");
        }
        const auto plo = Geom(0).ProbLoArray();
        const auto phi = Geom(0).ProbHiArray();
        if (m_mass_injector->x0() < plo[0] || m_mass_injector->x0() > phi[0] ||
            m_mass_injector->y0() < plo[1] || m_mass_injector->y0() > phi[1]) {
            amrex::Abort("sim.mass_source.center is outside the domain");
        }
        if (!solveConfig.transport_passive) {
            amrex::Print() << "WARNING: sim.transport_passive = false: the passive scalar is not evolved, "
                           << "so the mass-source tracer is not added" << std::endl;
        }
    }

    bool built_active = false;
    for (const int enabled : solveConfig.urban_active_levels) {
        built_active = built_active || (enabled != 0);
    }
    plot_surf_model = solveConfig.land_model_type != LandModelScheme::None &&
                     solveConfig.urban_model_type != BuiltUpType::None &&
                     built_active;
    pp.queryAdd("plot_surf_model", plot_surf_model);

    for (int lev = 0; lev <= max_level; lev++) {
        if ( (solveConfig.stepping_scheme[lev] == IntegratorKind::Split_Implicit) &&
             (no_box_split_dir != 2) )
        {
            Abort("sim.stepping_scheme = Split_Implicit at level " + std::to_string(lev) +
                  " requires amr.no_box_split_dir = 2 (the ATMSIM default), so that no two grids "
                  "share a face normal to z: the implicit substep solve inverts one tridiagonal "
                  "system per column, and a column chopped at such a seam would instead be "
                  "solved in pieces, giving an answer that depends on the grid decomposition.  "
                  "(Boxes stacked over the same column are fine as long as they do not touch.)  "
                  "Either remove amr.no_box_split_dir = " +
                  std::to_string(no_box_split_dir) + " from the inputs file, or set "
                  "sim.stepping_scheme = RK3_NoSubcycle.");
        }
    }

    if (solveConfig.terrain_mode == TerrainKind::DeformingMesh) {
        if (no_box_split_dir != 2) {
            Abort("sim.terrain_mode = DeformingMesh requires amr.no_box_split_dir = 2 (the ATMSIM "
                  "default), so that every grid spans the full height of the domain; remove "
                  "amr.no_box_split_dir = " + std::to_string(no_box_split_dir) + " from the inputs file.");
        }
        if (geom[0].Domain().length(2) < 3) {
            Abort("sim.terrain_mode = DeformingMesh requires at least 3 cells in z (amr.n_cell)");
        }
    }

    {
        ParmParse pp_atmsimbdy(input_namespace);
        const bool resuming_run = !restart_chkfile.empty();
        if (!resuming_run && (solveConfig.startup_mode == InitialSource::PreprocFiles)) {
            write_atmsimbdy = true;
        }

        pp_atmsimbdy.queryAdd("write_atmsimbdy", write_atmsimbdy);

        if (resuming_run && write_atmsimbdy) {
            Abort("Cannot set sim.write_atmsimbdy = true during restart. atmsimbdy should only be written during initial runs.");
        }
    }

    {
        ParmParse pp_unprefixed;
        pp_unprefixed.queryAdd("max_step", max_step);
        if (max_step < 0) {
            max_step = std::numeric_limits<int>::max();
        }

        std::string begin_datetime, end_datetime;
        if (pp_unprefixed.queryAdd("begin_datetime", begin_datetime)) {
            if (begin_datetime.length() == 16) {
                begin_datetime += ":00";
            }
            if (begin_datetime.length() != 19) {
                Abort("Got begin_datetime = \"" + begin_datetime +
                      "\", format should be " + timestamp_pattern);
            }
            start_time = static_cast<double>(epochOfDatetime(begin_datetime, timestamp_pattern));

            Print() << "Start datetime   : " << begin_datetime << std::endl;

            datetime_on = true;

        } else {

        }

        if (pp_unprefixed.queryAdd("end_datetime", end_datetime)) {
            if (end_datetime.length() == 16) {
                end_datetime += ":00";
            }
            if (end_datetime.length() != 19) {
                Abort("Got end_datetime = \"" + end_datetime +
                      "\", format should be " + timestamp_pattern);
            }

            stop_time = static_cast<double>(epochOfDatetime(end_datetime, timestamp_pattern));
            Print() << "Stop  datetime : " << end_datetime << std::endl;

        } else {

            pp_unprefixed.queryAdd("stop_time", stop_time);
            if (stop_time < std::numeric_limits<double>::max()) {
                Print() << "Maximum simulation length based on stop_time: " << stop_time << " s (elapsed) " << std::endl;
                amrex::Print() <<" Adding stop time " << stop_time << " to start_time " << start_time << std::endl;
                stop_time += start_time;
            }
        }
    }

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(( (solveConfig.startup_mode != InitialSource::MESOInput) &&
                                       (solveConfig.startup_mode != InitialSource::PreprocFiles ) &&
                                       (solveConfig.startup_mode != InitialSource::DatasetFile  )  ),
                                     "startup_mode cannot be 'MESOInput', 'PreprocFiles' or 'DatasetFile' if we don't build with arrayfile!");

    {
        std::string canopyfile;
        std::string canopy_lai_file, canopy_top_path, canopy_cd_file;

        bool asked_canopy_drag = false;
        bool has_canopy_drag_switch = pp.query("forest_drag_enabled", asked_canopy_drag);

        bool has_canopy_file   = pp.query("forest_file",        canopyfile);
        bool has_canopy_lai    = pp.query("canopy_lai_file",    canopy_lai_file);
        bool has_canopy_height = pp.query("canopy_top_path", canopy_top_path);
        bool has_canopy_cd     = pp.query("canopy_cd_file",     canopy_cd_file);

        Real canopy_cd_const = -1.0;
        bool has_canopy_cd_const = pp.query("forest_cd", canopy_cd_const);

        if (has_canopy_cd && has_canopy_cd_const) {
            Abort("Cannot specify both 'canopy_cd_file' and 'forest_cd'. Choose one.");
        }

        int  canopy_tree_kind = 1;
        Real canopy_laimax    = 0.8;
        pp.query("canopy_tree_kind", canopy_tree_kind);
        pp.query("canopy_laimax",    canopy_laimax);

        if (has_canopy_file && (has_canopy_lai || has_canopy_height || has_canopy_cd || has_canopy_cd_const)) {
            Abort("Cannot specify both 'forest_file' and gridded forest options. Choose one mode.");
        }

        if (has_canopy_file) {
            solveConfig.forest_drag_enabled = true;
            for (int lev = 0; lev <= max_level; ++lev) {
                m_canopy_drag[lev] = std::make_unique<CanopyDrag>(canopyfile);
            }
            Print() << "CanopyDrag: Using discrete patch mode with file: " << canopyfile << "\n";

        } else if (has_canopy_lai && has_canopy_height && has_canopy_cd) {
            solveConfig.forest_drag_enabled = true;
            for (int lev = 0; lev <= max_level; ++lev) {
                m_canopy_drag[lev] = std::make_unique<CanopyDrag>(
                    canopy_lai_file, canopy_top_path, canopy_cd_file,
                    canopy_tree_kind, canopy_laimax);
            }
            Print() << "CanopyDrag: Using gridded ArrayFile mode\n"
                    << "  LAI file: " << canopy_lai_file << "\n"
                    << "  Height file: " << canopy_top_path << "\n"
                    << "  Cd file: " << canopy_cd_file << "\n"
                    << "  Tree type: " << canopy_tree_kind << "\n"
                    << "  LAImax: " << canopy_laimax << "\n";

        } else if (has_canopy_lai && has_canopy_height && has_canopy_cd_const) {
            solveConfig.forest_drag_enabled = true;
            for (int lev = 0; lev <= max_level; ++lev) {
                m_canopy_drag[lev] = std::make_unique<CanopyDrag>(
                    canopy_lai_file, canopy_top_path, canopy_cd_const,
                    canopy_tree_kind, canopy_laimax);
            }
            Print() << "CanopyDrag: Using gridded ArrayFile mode with constant Cd=" << canopy_cd_const << "\n"
                    << "  LAI file: " << canopy_lai_file << "\n"
                    << "  Height file: " << canopy_top_path << "\n"
                    << "  Tree type: " << canopy_tree_kind << "\n"
                    << "  LAImax: " << canopy_laimax << "\n";

        } else if (has_canopy_lai || has_canopy_height || has_canopy_cd || has_canopy_cd_const) {
            Abort("Gridded forest mode requires canopy_lai_file, canopy_top_path, "
                  "and either canopy_cd_file or forest_cd.");
        }

        if (has_canopy_drag_switch && asked_canopy_drag != solveConfig.forest_drag_enabled) {
            Abort("'forest_drag_enabled' must be true when a complete forest configuration is "
                  "provided, and false when no forest configuration is provided.");
        }

        if ((solveConfig.canopy_biophysics || solveConfig.canopy_biophysics_heat) &&
            !solveConfig.forest_drag_enabled) {
            Abort("Forest biophysics was requested (canopy_biophysics=" +
                  std::string(solveConfig.canopy_biophysics ? "true" : "false") +
                  ", canopy_biophysics_heat=" +
                  std::string(solveConfig.canopy_biophysics_heat ? "true" : "false") +
                  ") but no complete forest configuration was supplied. Provide "
                  "canopy_lai_file, canopy_top_path, and forest_cd or canopy_cd_file.");
        }

        bool tke_transport_all_levels = true;
        bool implicit_damp_all_levels = true;
        for (int lev = 0; lev <= max_level; ++lev) {
            tke_transport_all_levels = tke_transport_all_levels &&
                                  (solveConfig.turbSettings[lev].rans_model == ClosureType::tkeTransport);
            implicit_damp_all_levels = implicit_damp_all_levels &&
                                           solveConfig.turbSettings[lev].implicit_tke_sink;
        }
        solveConfig.canopyMixing.validate_canopy_setup(solveConfig.forest_drag_enabled, tke_transport_all_levels,
                                             implicit_damp_all_levels);

    }

    if ((solveConfig.startup_mode == InitialSource::MESOInput) ||
        (solveConfig.startup_mode == InitialSource::PreprocFiles)  ||
        (solveConfig.startup_mode == InitialSource::DatasetFile) ) {
        int n_init_files = static_cast<int>(init_data_paths[0].size());
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(n_init_files>0, "A file name must be present at level 0 for init type MESOInput, PreprocFiles or DatasetFile.");
        for (int j = 0; j < n_init_files; j++) {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!init_data_paths[0][j].empty(), "Valid file name must be present at level 0 for init type MESOInput, PreprocFiles or DatasetFile.");
        }

        for (int lev = 0; lev < static_cast<int>(init_data_paths.size()); lev++) {
            for (int j = 0; j < static_cast<int>(init_data_paths[lev].size()); j++) {
                const std::string& fname = init_data_paths[lev][j];
                if (!fname.empty() && !FileSystem::Exists(fname)) {
                    Abort("Could not find the file \"" + fname + "\" given as sim.nc_init_file_" +
                          std::to_string(lev) + " (entry " + std::to_string(j) + ")");
                }
            }
        }
    }

    init_nest_start_list();

    if (!lateral_bdy_path.empty() && !FileSystem::Exists(lateral_bdy_path)) {
        Abort("Could not find the file \"" + lateral_bdy_path + "\" given as sim.lateral_bdy_path");
    }

    if (!lower_bdy_path.empty() && !FileSystem::Exists(lower_bdy_path)) {
        Abort("Could not find the file \"" + lower_bdy_path + "\" given as sim.lower_bdy_path");
    }

    for (int lev = 1; lev < static_cast<int>(lower_bdy_paths_by_level.size()); lev++) {
        const std::string& fname = lower_bdy_paths_by_level[lev];
        if (fname.empty()) { continue; }
        const std::string key = "sim.nc_low_file_" + std::to_string(lev);
        if (!FileSystem::Exists(fname)) {
            Abort("Could not find the file \"" + fname + "\" given as " + key);
        }
        if (lower_bdy_path.empty()) {
            Abort(key + " is given but sim.lower_bdy_path (the mesolow file for level 0) is not");
        }
        if (solveConfig.startup_mode != InitialSource::MESOInput || !has_dedicated_init_file(lev)) {
            Abort(key + " requires sim.startup_mode = MESOInput and sim.nc_init_file_" +
                  std::to_string(lev) + " for that level");
        }
        if (init_data_paths[lev].size() != 1) {
            Abort(key + " is only supported for a level with a single init file (sim.nc_init_file_" +
                  std::to_string(lev) + " has " + std::to_string(init_data_paths[lev].size()) + ")");
        }
    }

    if (!lower_bdy_path.empty() && solveConfig.startup_mode == InitialSource::MESOInput) {
        for (int lev = 1; lev <= max_level; lev++) {
            if (!has_dedicated_init_file(lev) || has_own_lower_input(lev)) { continue; }
            Print() << "WARNING: no mesolow file was provided for level " << lev
                    << " (sim.nc_low_file_" << lev << "): its SST and TSK will be interpolated from level "
                    << lev-1 << " at every time, starting at the beginning of the run, instead of being "
                    << "taken from sim.nc_init_file_" << lev << std::endl;
        }
    }

    if (solveConfig.land_model_type == LandModelScheme::SLM) {
        lsm.installModel<SLM>();
        Print() << "SLM land surface model!\n";
    } else if (solveConfig.land_model_type == LandModelScheme::None) {
        lsm.installModel<NoLandSurf>();
        Print() << "Null land surface model!\n";
    } else {
        Abort("Dont know this LandModelScheme!") ;
    }


    urban_module.Set_Levels(max_level+1, solveConfig.urban_active_levels);
    urban_module.installModel<NullCityCanopy>();

    if (verbose > 0) {
        solveConfig.display(max_level,input_namespace);
    }

    ValidateParameters();

    pinned_dt_input      = pinned_dt;
    pinned_fast_dt_input = pinned_fast_dt;
}

void
ATMSIM::ValidateParameters ()
{
    AMREX_ALWAYS_ASSERT(cfl > zero || pinned_dt[0] > zero);

    if (viscous_dt_limit) {
        if (pinned_dt[0] > zero) {
            Abort("sim.viscous_dt_limit = true cannot change sim.pinned_dt; "
                  "remove one of them (sim.viscous_dt_check still reports the Fourier number)");
        }
        bool any_eddy_diff = false;
        for (int lev = 0; lev <= max_level; ++lev) {
            any_eddy_diff = any_eddy_diff || solveConfig.turbSettings[lev].use_eddy_diffusivity;
        }
        if (!any_eddy_diff && solveConfig.diffusionSettings.transport_coeff_mode == TransportCoeffMode::None) {
            Abort("sim.viscous_dt_limit = true needs diffusion to limit: an eddy-soil_vapor_diffusivity "
                  "closure (sim.large_eddy_model, sim.rans_model or sim.pbl_scheme) or sim.transport_coeff_mode");
        }
    }

    AMREX_ALWAYS_ASSERT( !solveConfig.use_file_driven_bcs ||
                        ((solveConfig.startup_mode == InitialSource::MESOInput) || (solveConfig.startup_mode == InitialSource::PreprocFiles)) );

    if (solveConfig.use_meso_bdy_density) {
        if (!solveConfig.use_file_driven_bcs || solveConfig.startup_mode != InitialSource::MESOInput) {
            Abort("sim.use_meso_bdy_density requires standard MESOInput real boundary conditions");
        }
        if (lateral_bdy_path.empty()) {
            Abort("sim.use_meso_bdy_density requires lateral_bdy_path");
        }
        if (!solveConfig.compressibility_mode.empty() && solveConfig.compressibility_mode[0] != CompressionMode::DensityEvolving) {
            Abort("sim.use_meso_bdy_density is not supported for basedensityweighted or pseudo-incompressible simulations");
        }
        if (boundary_plane_input_count) {
            Abort("sim.use_meso_bdy_density is not supported with generic boundary-plane input");
        }
        const Real rho_nudge_gain = (solveConfig.boundary_density_nudge_weight > zero)
                              ? solveConfig.boundary_density_nudge_weight
                              : solveConfig.boundary_nudge_weight;
        if (rho_nudge_gain <= zero) {
            Abort("sim.boundary_density_nudge_weight or sim.boundary_nudge_weight must be positive");
        }
        Print() << "MESO lateral boundary density forcing: enabled\n"
                << "MESO boundary density relax_on factor: " << rho_nudge_gain << std::endl;
    } else {
        Print() << "MESO lateral boundary density forcing: disabled" << std::endl;
    }

    AMREX_ALWAYS_ASSERT(forcing_width >= 0);

    if (iface_fill_set_width != 0) {
        Abort("You must set iface_fill_set_width == 0");
    }
    if (iface_fill_width < 0 || iface_fill_set_width < 0 || iface_fill_width < iface_fill_set_width) {
        Abort("You must set iface_fill_width >= iface_fill_set_width >= 0");
    }
    if (max_level > 0 && iface_fill_set_width > 0) {
        for (int lev = 1; lev <= max_level; lev++) {
            if (iface_fill_set_width%ref_ratio[lev-1][0] != 0 ||
                iface_fill_set_width%ref_ratio[lev-1][1] != 0 ||
                iface_fill_set_width%ref_ratio[lev-1][2] != 0 ) {
                Abort("You must set iface_fill_width to be a multiple of ref_ratio");
            }
        }
    }

    if (pinned_mri_dt_ratio > 0 && (pinned_mri_dt_ratio%2 != 0) )
    {
        Abort("If you specify pinned_mri_dt_ratio, it must be even");
    }

    for (int lev = 0; lev <= max_level; lev++)
    {
        if (solveConfig.stepping_scheme[lev] != IntegratorKind::Split_Implicit) {
            pinned_fast_dt[lev] = -one;
        }

        if (pinned_dt[lev] > zero && pinned_fast_dt[lev] > zero && pinned_mri_dt_ratio <= 0)
        {
            Real eps = Real(1.e-12);
            int ratio = static_cast<int>( ( (one+eps) * pinned_dt[lev] ) / pinned_fast_dt[lev] );
            if (pinned_dt[lev] / pinned_fast_dt[lev] != ratio)
            {
                Abort("Ratio of pinned_dt to pinned_fast_dt must be an even integer");
            }
        }

        if (pinned_dt[lev] > zero && pinned_fast_dt[lev] > zero &&  pinned_mri_dt_ratio > 0)
        {
            if (pinned_dt[lev] / pinned_fast_dt[lev] != pinned_mri_dt_ratio)
            {
                Abort("Dt is over-specfied");
            }
        }
    }

    if (solveConfig.coupling_mode == FeedbackMode::Feedback && iface_fill_width > 0) {
        Abort("For two-way coupling you must set iface_fill_width = 0");
    }
}

void
ATMSIM::validate_grid_kind (int lev)
{
   if (SolverSettings::grid_kind == MeshType::VaryingSpacing) {
       MultiFab height_slab(convert(ba2d[lev],IntVect(1,1,1)),dmap[lev],1,0);
       int klo = geom[lev].Domain().smallEnd(2);
       const auto z_ground_mf = clone_ground_plane(*z_phys_nd[lev], klo);
       for (MFIter mfi(height_slab); mfi.isValid(); ++mfi) {
           Box nbx = mfi.tilebox();
           Array4<Real const> const& z_field_view      = z_ground_mf->const_array(mfi);
           Array4<Real      > const& height_slab_arr = height_slab.array(mfi);
           ParallelFor(nbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
           {
               height_slab_arr(i,j,k) = z_field_view(i,j,klo);
           });
       }
       Real z_min = height_slab.min(0);
       Real z_max = height_slab.max(0);

       auto dz = geom[lev].CellSize()[2];
       if (z_max - z_min < Real(1.e-8) * dz) {
           SolverSettings::assign_mesh_type(MeshType::GradedSpacing);
           if (verbose > 0) {
               amrex::Print() << "Resetting mesh type to GradedSpacing since terrain is flat" << std::endl;
           }
       }
   }
}

bool
ATMSIM::surface_layer_inputs_given (const std::string& prefix) const
{
    const std::string mo_prefix = prefix + ".most.";
    const std::string sfc_layer_prefix = prefix + ".sfc_layer.";

    for (const auto& key : user_input_keys) {
        if (key.compare(0, mo_prefix.size(), mo_prefix) == 0 ||
            key.compare(0, sfc_layer_prefix.size(), sfc_layer_prefix) == 0) {
            return true;
        }
    }
    return false;
}

bool
ATMSIM::eb_sfc_layer_on () const
{
    return solveConfig.terrain_mode == TerrainKind::EB &&
           solveConfig.ebSettings.eb_wall_condition == EBWallCondition::SurfaceBoundary;
}
