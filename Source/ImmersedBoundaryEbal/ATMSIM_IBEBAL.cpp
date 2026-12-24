#include <ATMSIM.H>
#include <AtmSim_PlaneAverage.H>
#include <AtmSim_DirectionSelector.H>
#include <ATMSIM_RestartFieldLoader.H>
#include <AMReX_VisMF.H>
#include <AMReX_MultiFabUtil.H>
#include <AtmSim_IBEBALSolar.H>
#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>

using namespace amrex;

void
ATMSIM::init_ibebal ()
{
    if (!ibebal_params.enable) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!ibebal_params.roof_sweep,
            "sim.ibebal.roof_sweep = true needs sim.ibebal.enable = true: the roof_field the columns start on are the"
            " immersed_somewhere-boundary balance's faces");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!ibebal_params.ground_sees_sky,
            "sim.ibebal.ground_sees_sky = true needs sim.ibebal.enable = true: the walls that send to the ground are the"
            " immersed_somewhere-boundary balance's faces");
        if (ibebal_params.bldg_sweep_given) {
            Print() << "WARNING: sim.ibebal.bldg_sweep is given but sim.ibebal.enable is off, so it is"
                       " ignored: the two-stream columns see the building_mask only through the immersed_somewhere-boundary"
                       " balance.\n";
        }
        return;
    }
    if (solveConfig.buildings_repr_type != BuildingTreatment::BodyForcing) {
        Abort("sim.ibebal.enable needs sim.buildings_repr_type = BodyForcing");
    }
    if (solveConfig.terrain_mode == TerrainKind::BodyForcing) {
        Abort("sim.ibebal.enable does not support sim.terrain_mode = BodyForcing: "
              "the balance runs on building faces only");
    }
    if (solveConfig.terrain_mode == TerrainKind::DeformingMesh) {
        Abort("sim.ibebal.enable needs static terrain: building-face geometry is not updated as terrain moves");
    }
    if (solveConfig.grid_kind != MeshType::UniformSpacing &&
        (z_phys_nd.empty() || !z_phys_nd[0] || jacobian_cc.empty() || !jacobian_cc[0])) {
        Abort("sim.ibebal.enable needs the physical nodal heights and cell Jacobian on a terrain-fitted mesh");
    }
    if (solveConfig.immersed_init_surf_temp > 0.0 ||
        solveConfig.immersed_surf_temp_flux != Real(1.e-8) ||
        solveConfig.immersed_mo_len_in != Real(1.e-8)) {
        Abort("sim.ibebal.enable: remove sim.immersed_init_surf_temp, sim.immersed_surf_temp_flux and sim.if_Olen; "
              "the face balance sets the temperature condition at the building_mask");
    }
    ibebal_check_refined_levels();
    ibebal_check_sun_matches_two_stream();
    ibebal_check_two_stream_provider();
    ibebal_check_two_stream_buildings();
    m_ibebal.resize(finest_level + 1);
    for (int lev = 0; lev <= finest_level; ++lev) {
        m_ibebal[lev] = std::make_unique<ImmersedFaceSet>(ibebal_params, lev, solveConfig.humid_indices.qv);
        const double init_start = ParallelDescriptor::second();
        const MultiFab* node_heights = solveConfig.grid_kind == MeshType::UniformSpacing
                                       ? nullptr : z_phys_nd[lev].get();
        m_ibebal[lev]->build(*blank_mf_list[lev], geom[lev], node_heights);
        if (lev > 0) {
            std::vector<const ImmersedFaceSet*> below;
            for (int c = 0; c < lev; ++c) { below.push_back(m_ibebal[c].get()); }
            m_ibebal[lev]->append_lower_level_occluders(below);
            m_ibebal[lev]->map_buildings_to_root(*m_ibebal[lev-1], ref_ratio[lev-1]);
            m_ibebal[lev-1]->release_building_labels();
        }
        if (lev == finest_level) { m_ibebal[lev]->release_building_labels(); }
        if (ibebal_two_stream_buildings()) {
            twostream_solver.set_bldg_cover(lev, *blank_mf_list[lev], geom[lev].Domain(),
                                              ibebal_params.ground_sees_sky, ibebal_params.roof_sweep);
            if (ibebal_params.roof_sweep && !twostream_solver.columns_start_on_roof(lev)) {
                Print() << "NOTE: sim.ibebal.roof_sweep: level " << lev << " does not sweep its own columns: it"
                           " takes its layer_heating_rate rates and fluxes from the level below, whose columns start on"
                           " that level's roof_field.\n";
            }
            if (ibebal_params.ground_sees_sky && !twostream_solver.gets_wall_buffer(lev)) {
                Print() << "NOTE: sim.ibebal.ground_sees_sky: level " << lev << " has no ground balance on its own"
                           " two-stream sweep (its radiativetransfer comes from the level below), so its ground takes"
                           " nothing from the walls.\n";
            }
        }
        std::string face_state_path;
        if (!restart_chkfile.empty()) {
            const std::string name = MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "IBSEBFaces");
            if (atmsim_checkpoint::path_present_on_io(name)) {
                face_state_path = name;
                m_ibebal[lev]->load_face_state(face_state_path);
                Print() << "[IBSEB] Face state restored from " << restart_chkfile << "\n";
            } else if (atmsim_checkpoint::path_present_on_io(MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "IBSEBState") + "_H")) {
                Abort("sim.ibebal: " + restart_chkfile + " holds the face state as the cell field IBSEBState of an"
                      " earlier ATMSIM; this ATMSIM reads one record per face (Level_" + std::to_string(lev)
                      + "/IBSEBFaces) and cannot unpack it. Restart from a checkpoint written by this ATMSIM, or start"
                      " the run afresh.");
            } else if (m_ibebal[lev]->is_populated()) {
                Print() << "[IBSEB] Checkpoint has no face state; keeping the initial face state.\n";
            }
        }
        m_ibebal[lev]->assign_surface_types();
        m_ibebal[lev]->estimate_sky_visibility();
        m_ibebal[lev]->set_init_wall_time(ParallelDescriptor::second() - init_start);
        const bool faces_use_sweep = (ibebal_params.radiativetransfer == "two_stream");
        if (faces_use_sweep && m_ibebal[lev]->is_populated()) {
            Print() << "[IBSEB] Level " << lev << ": the faces take their radiativetransfer from the two-stream columns"
                    << (rad_needs_interp_lev(lev) ? " interpolated from the parent," : ",")
                    << " each at its own height (up to interface " << m_ibebal[lev]->top_iface_index() << ")."
                       " RadiativeTransfer arrives in the first step, so the initial report shows no "
                    << (ibebal_params.lw_method == "two_stream" ? "radiativetransfer" : "sw_flux") << " on the faces.\n";
        }
        ibebal_set_two_stream_sun(lev, t_new[lev]);
        m_ibebal[lev]->compute_solar_radiation(t_new[lev]);
        if (solveConfig.radiation_type == RadiationKind::BiStream) {
            if (MultiFab* shadow = twostream_solver.shadow_mask_for_step(lev, istep[lev])) {
                const MultiFab* geo_latitude  = lev < static_cast<int>(north_mf.size()) ? north_mf[lev].get() : nullptr;
                const MultiFab* geo_longitude = lev < static_cast<int>(lon_fields.size()) ? lon_fields[lev].get() : nullptr;
                m_ibebal[lev]->evaluate_ground_shade(*shadow, geo_latitude, geo_longitude);
            }
        }
        m_ibebal[lev]->compute_thermal_exchange(vars_next[lev][Vars::cons]);
        ibebal_give_ground_walls(lev);
        m_ibebal[lev]->compute_turbulent_heat_flux(vars_next[lev][Vars::cons], vars_next[lev][Vars::xvel],
                                       vars_next[lev][Vars::yvel], vars_next[lev][Vars::zvel], solveConfig.c_p);
        if (!face_state_path.empty()) { m_ibebal[lev]->load_face_state(face_state_path); }
        const bool restarting = !restart_chkfile.empty();
        if (faces_use_sweep && restarting && snap_file_on_restart && lev == 0) {
            const bool longwave_uses_sweep = (ibebal_params.lw_method == "two_stream");
            auto plot_has_radiation = [longwave_uses_sweep] (const Vector<std::string>& names) {
                return std::any_of(names.begin(), names.end(), [longwave_uses_sweep] (const std::string& n) {
                    return n == "ibseb_sw_abs" || n == "ibseb_shadow" || (longwave_uses_sweep && n == "ibseb_lw_net");
                });
            };
            const bool plot_one_rad = (m_volume_plot_stride_1 > 0 || m_volume_plot_period_1 > 0.0) && plot_has_radiation(snap3d_var_names_1);
            const bool plot_two_rad = (m_volume_plot_stride_2 > 0 || m_volume_plot_period_2 > 0.0) && plot_has_radiation(snap3d_var_names_2);
            if (plot_one_rad || plot_two_rad) {
                Print() << "[IBSEB] Restart: the plotfile written at this step shows no "
                        << (longwave_uses_sweep ? "radiativetransfer" : "sw_flux") << " on the faces (no sweep has run yet)."
                           " If the run before wrote a plotfile at this step, AMReX kept it, renamed with an"
                           " .old suffix.\n";
            }
        }
        m_ibebal[lev]->report(t_new[lev], istep[lev], ibebal_params.csv_int > 0 && !restarting);
    }
    ibebal_request_two_stream_canopy();
}

void
ATMSIM::ibebal_request_two_stream_canopy ()
{
    if (!ibebal_params.enable || ibebal_params.radiativetransfer != "two_stream") { return; }
    Vector<int> top(finest_level + 1, -1);
    for (int lev = finest_level; lev >= 0; --lev) {
        if (m_ibebal[lev] && m_ibebal[lev]->is_populated()) {
            top[lev] = std::max(top[lev], m_ibebal[lev]->top_iface_index());
        }
        if (lev > 0 && top[lev] >= 0) {
            const bool uses_parent = rad_needs_interp_lev(lev) ||
                (lev < static_cast<int>(rad_interp_pending.size()) && rad_interp_pending[lev]);
            if (uses_parent) {
                const int rz = ref_ratio[lev-1][2];
                const int parent_cells_z = geom[lev-1].Domain().length(2);
                const int parent_cell_ceiling = std::min(parent_cells_z, (top[lev] + rz - 1) / rz + 1);
                top[lev-1] = std::max(top[lev-1], parent_cell_ceiling);
            }
        }
    }
    for (int lev = 0; lev <= finest_level; ++lev) {
        if (top[lev] >= 0) {
            twostream_solver.supply_canopy_view(lev, top[lev], ibebal_params.ground_sees_shadow);
        }
    }
}

void
ATMSIM::ibebal_rebuild_after_regrid (const std::vector<ImmersedFaceSet::RegridSnapshot>& old_state)
{
    if (!ibebal_params.enable) { return; }
    ibebal_check_refined_levels();
    m_ibebal.resize(finest_level + 1);
    for (int lev = 0; lev <= finest_level; ++lev) {
        const double t0 = ParallelDescriptor::second();
        m_ibebal[lev] = std::make_unique<ImmersedFaceSet>(ibebal_params, lev, solveConfig.humid_indices.qv);
        const MultiFab* nodes = solveConfig.grid_kind == MeshType::UniformSpacing ? nullptr : z_phys_nd[lev].get();
        m_ibebal[lev]->build(*blank_mf_list[lev], geom[lev], nodes);
        if (lev > 0) {
            std::vector<const ImmersedFaceSet*> below;
            for (int c = 0; c < lev; ++c) { below.push_back(m_ibebal[c].get()); }
            m_ibebal[lev]->append_lower_level_occluders(below);
            m_ibebal[lev]->map_buildings_to_root(*m_ibebal[lev-1], ref_ratio[lev-1]);
            m_ibebal[lev-1]->release_building_labels();
        }
        if (lev == finest_level) { m_ibebal[lev]->release_building_labels(); }
        if (ibebal_two_stream_buildings()) {
            twostream_solver.set_bldg_cover(lev, *blank_mf_list[lev], geom[lev].Domain(),
                                              ibebal_params.ground_sees_sky, ibebal_params.roof_sweep);
        }
        m_ibebal[lev]->assign_surface_types();
        m_ibebal[lev]->estimate_sky_visibility();
        if (lev < static_cast<int>(old_state.size())) {
            m_ibebal[lev]->restore_regrid_snapshot(old_state[lev]);
        } else {
            Print() << "[IBSEB] Level " << lev << " created by regrid: "
                    << "faces start at T_surface_init until their first balance step.\n";
        }
        m_ibebal[lev]->set_init_wall_time(ParallelDescriptor::second() - t0);
    }
    ibebal_request_two_stream_canopy();
}

void
ATMSIM::validate_ibebal_level_grid (int lev, const BoxArray& ba) const
{
    if (ibebal_params.enable && is_vertically_partitioned(ba)) {
        Abort("sim.ibebal.enable does not support grids split in z: level " + std::to_string(lev) +
              " has at least one (i,j) column spread across multiple boxes, while IBSEB's"
              " building and ray maps require each column to belong to one box. Leave"
              " amr.no_box_split_dir = 2 (the default), or set amr.max_grid_size_z for"
              " this level to at least its number of cells in z.");
    }
}

void
ATMSIM::ibebal_check_refined_levels () const
{
    for (int lev = 1; lev <= finest_level; ++lev) {
        const MultiFab& crse = *blank_mf_list[lev-1];
        const iMultiFab covered = makeFineMask(crse.boxArray(), crse.DistributionMap(), IntVect(1),
                                               grids[lev], ref_ratio[lev-1], geom[lev-1].periodicity(), 0, 1);
        const Box& domain = geom[lev-1].Domain();
        const Dim3 dlo = lbound(domain);
        const Dim3 dhi = ubound(domain);
        const bool wrap_along_x = geom[lev-1].isPeriodic(0);
        const bool wrap_along_y = geom[lev-1].isPeriodic(1);
        const Long cells_y = domain.length(1), cells_z = domain.length(2);
        ReduceOps<ReduceOpSum, ReduceOpMin> reduce_op;
        ReduceData<int, Long> reduce_data(reduce_op);
        for (MFIter mfi(crse); mfi.isValid(); ++mfi) {
            const Box& bx = mfi.validbox();
            auto const& blank = crse.const_array(mfi);
            auto const& fine  = covered.const_array(mfi);
            reduce_op.eval(bx, reduce_data, [=] AMREX_GPU_DEVICE (int i, int j, int k) -> GpuTuple<int, Long>
            {
                constexpr Long none = std::numeric_limits<Long>::max();
                if (blank(i, j, k) < 0.5) { return {0, none}; }
                int n_in = 0, n_out = 0;
                for (int dk = -1; dk <= 1; ++dk) {
                for (int dj = -1; dj <= 1; ++dj) {
                for (int di = -1; di <= 1; ++di) {
                    const int ii = i + di, jj = j + dj, kk = k + dk;
                    if (kk < dlo.z || kk > dhi.z) { continue; }
                    if (!wrap_along_x && (ii < dlo.x || ii > dhi.x)) { continue; }
                    if (!wrap_along_y && (jj < dlo.y || jj > dhi.y)) { continue; }
                    if (fine(ii, jj, kk) == 0) { ++n_out; } else { ++n_in; }
                }}}
                if (n_in == 0 || n_out == 0) { return {0, none}; }
                return {1, (Long(i - dlo.x) * cells_y + (j - dlo.y)) * cells_z + (k - dlo.z)};
            });
        }
        const auto rv = reduce_data.value();
        int edge_cells = amrex::get<0>(rv);
        Long first = amrex::get<1>(rv);
        ParallelDescriptor::ReduceIntSum(edge_cells);
        ParallelDescriptor::ReduceLongMin(first);
        if (edge_cells > 0) {
            const int fk = static_cast<int>(first % cells_z);
            const int fj = static_cast<int>((first / cells_z) % cells_y);
            const int fi = static_cast<int>(first / (cells_z * cells_y));
            const Real* dxc = geom[lev-1].CellSize();
            const Real* plo = geom[lev-1].ProbLo();
            std::ostringstream where;
            where << " (the first at x = " << plo[0] + (fi + 0.5) * dxc[0] << " m, y = "
                  << plo[1] + (fj + 0.5) * dxc[1] << " m, z = " << plo[2] + (fk + 0.5) * dxc[2] << " m)";
            Print() << "WARNING: sim.ibebal: " << edge_cells << " solid cells of the building_mask on level "
                    << lev-1 << where.str() << " lie on the edge of level " << lev
                    << " or within one level-" << lev-1 << " cell of it. The refined level models"
                       " only faces within its grids; its rays use the coarser building map"
                       " outside its grids. Where the edge cuts a building face, that face supplies"
                       " no sensible heat to the atmosphere on either level: the refined level has"
                       " no face source, and averaging down replaces the coarse source beneath the"
                       " refined grids. Per-building reports and face CSV files then include only"
                       " the subgrid_rate part of the building.\n";
        }
    }
}

void
ATMSIM::ibebal_check_sun_matches_two_stream () const
{
    const IbEbalParams& p = ibebal_params;
    if (solveConfig.radiation_type != RadiationKind::BiStream) {
        if (p.solar_mode == "two_stream") {
            Abort("sim.ibebal.solar_mode = two_stream needs sim.radiation_model = BiStream; "
                  "use solar_mode = solar (or fixed) for the faces' own sun");
        }
        return;
    }
    const RadiationChoice& rc = solveConfig.radiationSettings;
    if (!rc.shortwave_enabled && p.solar_mode != "two_stream") { return; }
    if (rc.shortwave_enabled && rc.fixed_zenith_cosine > 0.0) {
        const Real solar_cos_zenith = std::cos(p.sun_zen_angle_deg * PI / Real(180.0));
        if (p.solar_mode != "fixed" || std::abs(solar_cos_zenith - rc.fixed_zenith_cosine) > Real(1.e-5)) {
            Abort("sim.ibebal: the two-stream sun is fixed at sim.fixed_zenith_cosine = "
                  + std::to_string(rc.fixed_zenith_cosine) + " (a cosine), so the faces need"
                    " sim.ibebal.solar_mode = fixed with sim.ibebal.sun_zen_angle_deg = "
                  + std::to_string(std::acos(rc.fixed_zenith_cosine) * Real(180.0) / PI)
                  + "; the deck has solar_mode = " + p.solar_mode + " and sun_zen_angle_deg = "
                  + std::to_string(p.sun_zen_angle_deg));
        }
        return;
    }
    if (p.solar_mode != "two_stream") {
        Abort("sim.ibebal: the two-stream sun follows begin_datetime, so the faces need sim.ibebal.solar_mode = two_stream"
              " (the two-stream sun has no equation of time, so even a matching solar_mode = solar would sit up to about"
              " 4 degrees off it); the deck has solar_mode = " + p.solar_mode);
    }
    if (!datetime_on) {
        Abort("sim.ibebal.solar_mode = two_stream: the two-stream sun follows the calendar and no start date is known;"
              " set begin_datetime = \"YYYY-MM-DD HH:MM:SS\" (UTC)");
    }
}

void
ATMSIM::ibebal_check_two_stream_provider () const
{
    if (ibebal_params.radiativetransfer != "two_stream") { return; }
    if (solveConfig.radiation_type != RadiationKind::BiStream) {
        Abort("sim.ibebal.radiativetransfer = two_stream needs sim.radiation_model = BiStream; "
              "use sim.ibebal.radiativetransfer = prescribed for the faces' own clear-sky radiativetransfer");
    }
    const RadiationChoice& rc = solveConfig.radiationSettings;
    if (!rc.shortwave_enabled) {
        Abort("sim.ibebal.radiativetransfer = two_stream needs the two-stream sw_flux (sim.radiativetransfer.shortwave_enabled = true):"
              " the faces take their direct and face_diffuse_flux light from it");
    }
    if (ibebal_params.lw_method == "two_stream" && !rc.longwave_enabled) {
        Abort("sim.ibebal.lw_method = two_stream needs the two-stream thermal_ir_flux (sim.radiativetransfer.longwave_enabled = true);"
              " without it the faces would see no sky or ground thermal_ir_flux. Use sim.ibebal.lw_method = gray or fixed");
    }
    const bool layered_tau   = (rc.optical_depth_model == OpticalDepthModel::LayerWise);
    const bool cloud_profile_active = (rc.optical_depth_profile_type == OpticalDepthProfileType::CloudSlab)
                          && (rc.cloud_coverage > 0.0 || rc.cloud_coverage_prognostic_enable);
    const bool sw_layered_tau = (layered_tau && rc.optical_depth_per_layer > 0.0)
                           || cloud_profile_active || rc.aerosol_active || rc.shortwave_depth_dynamic_enable;
    const bool lw_layered_tau = (ibebal_params.lw_method == "two_stream")
                           && ((layered_tau && !rc.longwave_mass_absorb_enable && rc.longwave_depth_per_layer > 0.0)
                               || cloud_profile_active || rc.aerosol_active || rc.longwave_depth_dynamic_enable);
    bool refined_in_z = false;
    for (int lev = 1; lev <= finest_level; ++lev) { refined_in_z = refined_in_z || ref_ratio[lev-1][2] > 1; }
    if (sw_layered_tau || lw_layered_tau) {
        const std::string temp_zones = (sw_layered_tau && lw_layered_tau) ? "sw_flux and thermal_ir_flux"
                                : (sw_layered_tau ? "sw_flux" : "thermal_ir_flux");
        Print() << "WARNING: sim.ibebal.radiativetransfer = two_stream with optical depth set per layer (" << temp_zones << "):"
                << " the light and sky the faces get depend on the number of layers above them, so on the domain's"
                << " depth" << (refined_in_z ? " and on the refinement in z, which differs between the levels here" : "")
                << ". sim.radiativetransfer.optical_depth_model = mass makes the clear-sky depth independent of the layers; a condensevapor"
                   " layer, the humidity_in terms and the aerosol stay per layer.\n";
    }
}

void
ATMSIM::ibebal_check_two_stream_buildings () const
{
    const IbEbalParams& p = ibebal_params;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !p.roof_sweep || (solveConfig.radiation_type == RadiationKind::BiStream && p.bldg_sweep &&
                                solveConfig.land_model_type == LandModelScheme::None),
        "sim.ibebal.roof_sweep = true needs sim.radiation_model = BiStream and sim.ibebal.bldg_sweep = true,"
        " and no land-surface model");
    if (p.ground_sees_sky) {
        const RadiationChoice& rc = solveConfig.radiationSettings;
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            solveConfig.radiation_type == RadiationKind::BiStream && p.bldg_sweep && p.radiativetransfer == "two_stream" &&
            rc.ebal_enable && rc.ebal_use_radiation_fluxes && rc.shortwave_enabled && rc.longwave_enabled &&
            solveConfig.land_model_type == LandModelScheme::None,
            "sim.ibebal.ground_sees_sky = true needs sim.radiation_model = BiStream, sim.ibebal.bldg_sweep = true,"
            " sim.ibebal.radiativetransfer = two_stream, sim.radiativetransfer.ebal_enable = true, sim.radiativetransfer.ebal_use_radiation_fluxes = true,"
            " sim.radiativetransfer.shortwave_enabled = true, sim.radiativetransfer.longwave_enabled = true and no land-surface model");
    }
    if (solveConfig.radiation_type != RadiationKind::BiStream) {
        if (p.bldg_sweep_given) {
            ParmParse pp_atmsim("sim");
            const std::string what = "sim.ibebal.bldg_sweep acts only on the two-stream radiativetransfer"
                                     " (sim.radiation_model = BiStream)";
            if (pp_atmsim.contains("radiation_model")) {
                Print() << "WARNING: " << what << "; the deck names another radiativetransfer model (or None), so it is ignored.\n";
            } else {
                Abort(what + ", and the deck sets no sim.radiation_model; remove it or set the model");
            }
        }
        return;
    }
    if (!p.bldg_sweep) { return; }
    const RadiationChoice& rc = solveConfig.radiationSettings;
    if (solveConfig.land_model_type != LandModelScheme::None) {
        Print() << "WARNING: sim.ibebal.bldg_sweep: the land-surface model keeps its own ground,"
                   " which the building_mask neither cover nor shade.\n";
    }
    if (rc.ebal_enable && !rc.ebal_use_radiation_fluxes) {
        Print() << "NOTE: sim.ibebal.bldg_sweep: the two-stream ground balance takes the fixed"
                   " sim.radiativetransfer.ebal_shortwave_flux_default (sim.radiativetransfer.ebal_use_radiation_fluxes is off), so"
                   " there is no beam to take off the ground the building_mask shade; only the ground under"
                   " the building_mask is held.\n";
    }
    if (rc.ebal_enable && rc.ebal_use_radiation_fluxes && !rc.shortwave_enabled) {
        Print() << "NOTE: sim.ibebal.bldg_sweep: the sw_flux is off (sim.radiativetransfer.shortwave_enabled), so"
                   " there is no beam to take off the ground the building_mask shade and no shadow is cast; only"
                   " the ground under the building_mask is held.\n";
    }
}

void
ATMSIM::ibebal_give_roofs (int lev)
{
    if (!ibebal_params.enable || lev >= static_cast<int>(m_ibebal.size()) || !m_ibebal[lev]) { return; }
    if (solveConfig.radiation_type != RadiationKind::BiStream) { return; }
    const iMultiFab* rooftop_id_map = twostream_solver.rooftop_id_map(lev);
    if (rooftop_id_map == nullptr) { return; }
    const bool first = !twostream_solver.roof_field_given(lev);
    if (MultiFab* roof_field = twostream_solver.roof_field_for_step(lev, istep[lev])) {
        ibebal_set_two_stream_sun(lev, t_old[lev]);
        m_ibebal[lev]->fill_rooftops(*roof_field, *rooftop_id_map, first, t_old[lev]);
    }
}

void
ATMSIM::ibebal_give_ground_walls (int lev)
{
    if (solveConfig.radiation_type != RadiationKind::BiStream) { return; }
    const bool first = (twostream_solver.ground_wall_view(lev) == nullptr);
    if (MultiFab* wall_buffer = twostream_solver.wall_buffer_for_step(lev, istep[lev])) {
        m_ibebal[lev]->compute_wall_components(*wall_buffer, first);
    }
}

void
ATMSIM::ibebal_set_two_stream_sun (int lev, Real time)
{
    if (ibebal_params.solar_mode != "two_stream" || lev >= static_cast<int>(m_ibebal.size()) || !m_ibebal[lev]) { return; }
    const RadiationChoice& rc = solveConfig.radiationSettings;
    const DualFluxSunDate sun = two_stream_calendar_info(rc, ibebal_orbit, start_time + static_cast<double>(time));
    const double solar_calendar_day = static_cast<Real>(sun.frac_day);
    const Real ha = ibebal::day_fraction_hour_angle(solar_calendar_day, rc.radiation_ref_longitude * PI / Real(180.0));
    const Real S0 = (rc.fixed_solar_constant >= 0.0)
                  ? rc.fixed_solar_constant
                  : dual_flux_tsi_reference * static_cast<Real>(sun.dist_correction);
    m_ibebal[lev]->set_two_stream_forcing(static_cast<Real>(sun.solar_declination_angle), ha, rc.radiation_ref_latitude, S0, solar_calendar_day);
}

void
ATMSIM::ibebal_advance (int lev, Real time, Real dt_lev, const MultiFab& cons,
                    const MultiFab& xvel, const MultiFab& yvel, const MultiFab& zvel)
{
    if (!ibebal_params.enable || lev >= static_cast<int>(m_ibebal.size()) || !m_ibebal[lev]) { return; }
    const double step_start = ParallelDescriptor::second();
    DualStreamCanopyView canopy_params;
    if (ibebal_params.radiativetransfer == "two_stream" && m_ibebal[lev]->is_populated()) {
        canopy_params = twostream_solver.canopy_view_for_step(lev, istep[lev]);
        canopy_params.fluxes = rad_flux_mf[lev].get();
        if (!canopy_params.valid()) {
            Abort("sim.ibebal.radiativetransfer = two_stream: level " + std::to_string(lev) + " has no two-stream"
                  " canopy_params forcing at step " + std::to_string(istep[lev])
                  + " for its faces; the balance must run after this step's radiativetransfer sweep or interpolation");
        }
        m_ibebal[lev]->verify_canopy_grid(cons, canopy_params);
    }
    const Real solar_eval_time = (ibebal_params.radiativetransfer == "two_stream" && m_ibebal[lev]->is_populated())
        ? static_cast<Real>(twostream_solver.canopy_sample_time(lev, istep[lev]) - start_time)
        : time;
    ibebal_set_two_stream_sun(lev, solar_eval_time);
    const MultiFab* geo_latitude  = lev < static_cast<int>(north_mf.size()) ? north_mf[lev].get() : nullptr;
    const MultiFab* geo_longitude = lev < static_cast<int>(lon_fields.size()) ? lon_fields[lev].get() : nullptr;
    m_ibebal[lev]->compute_solar_radiation(time, canopy_params, geo_latitude, geo_longitude);
    if (solveConfig.radiation_type == RadiationKind::BiStream) {
        if (MultiFab* shadow = twostream_solver.shadow_mask_for_step(lev, istep[lev])) {
            m_ibebal[lev]->evaluate_ground_shade(*shadow, geo_latitude, geo_longitude);
        }
    }
    m_ibebal[lev]->compute_thermal_exchange(cons, canopy_params);
    ibebal_give_ground_walls(lev);
    const MultiFab* mo_len_plane = nullptr;
    const MultiFab* mix_depth = nullptr;
    Real bulk_mixing_depth = 0.0;
    const auto& low_surface = m_SurfaceLayer[Orientation(Direction::z, Orientation::low)];
    if (low_surface && ibebal_params.stab_corr_on && ibebal_params.stab_method == "iterative") {
        mo_len_plane = low_surface->get_mo_len(lev);
    }
    if (ibebal_params.w_star_mode == "subgridtke") {
        if (low_surface && low_surface->computes_bl_height() && ibebal_params.mix_depth_mode == "bl_height") {
            mix_depth = low_surface->find_pbl_depth(lev);
        }
        if (ibebal_params.mix_depth_mode == "fixed") {
            bulk_mixing_depth = ibebal_params.z_i;
        } else if (lev == 0) {
            bulk_mixing_depth = ibebal_bulk_richardson_height(0, cons, xvel, yvel);
            ibebal_z_i_level0 = bulk_mixing_depth;
        } else {
            bulk_mixing_depth = ibebal_z_i_level0;
        }
        if (ibebal_params.debug) {
            Print() << "[IBSEB DEBUG] lev=" << lev << " mixed-layer depth for w*: " << bulk_mixing_depth << " m ("
                    << ibebal_params.mix_depth_mode << (mix_depth ? ", bl_height per column" : "") << ")\n";
        }
    }
    m_ibebal[lev]->compute_turbulent_heat_flux(cons, xvel, yvel, zvel, solveConfig.c_p, mo_len_plane, mix_depth, bulk_mixing_depth);
    if (ibebal_params.skin_solve.evolve) {
        m_ibebal[lev]->resolve_energy_budget(dt_lev);
    } else {
        m_ibebal[lev]->step_ground_conduction(dt_lev);
    }
    m_ibebal[lev]->tally_wall_time(ParallelDescriptor::second() - step_start);
}

void
ATMSIM::ibebal_write_checkpoint (const std::string& checkpointname, int lev) const
{
    if (!ibebal_params.enable || lev >= static_cast<int>(m_ibebal.size()) || !m_ibebal[lev]) { return; }
    if (!m_ibebal[lev]->is_populated()) { return; }
    m_ibebal[lev]->save_face_state(MultiFabFileFullPrefix(lev, checkpointname, "Level_", "IBSEBFaces"));
}

void
ATMSIM::ibebal_report (int nstep, Real time)
{
    if (!ibebal_params.enable) { return; }
    const bool report_due = (ibebal_params.csv_int > 0) && (nstep % ibebal_params.csv_int == 0);
    if (!report_due && !ibebal_params.debug) { return; }
    for (int lev = 0; lev <= finest_level && lev < static_cast<int>(m_ibebal.size()); ++lev) {
        if (m_ibebal[lev]) { m_ibebal[lev]->report(time, nstep, report_due); }
    }
}

Real
ATMSIM::ibebal_bulk_richardson_height (int lev, const MultiFab& cons, const MultiFab& xvel, const MultiFab& yvel)
{
    MultiFab c2(cons, make_alias, ConsDensity_comp, 2);
    PlaneMeanReducer rho_mean(&c2, geom[lev], 2);
    rho_mean.do_plane_averages(AxisZ(), rho_mean.field());
    PlaneMeanReducer uvel_mean(&xvel, geom[lev], 2);
    uvel_mean.do_plane_averages(AxisZ(), uvel_mean.field());
    PlaneMeanReducer vvel_mean(&yvel, geom[lev], 2);
    vvel_mean.do_plane_averages(AxisZ(), vvel_mean.field());
    const int nz = rho_mean.profile_cell_count();
    Gpu::HostVector<Real> rho(nz), rth(nz), uu(uvel_mean.profile_cell_count()), vv(vvel_mean.profile_cell_count());
    rho_mean.mean_profile(0, rho);
    rho_mean.mean_profile(1, rth);
    uvel_mean.mean_profile(0, uu);
    vvel_mean.mean_profile(0, vv);
    const Real z_top_val = level_heights_stag[lev].back() - level_heights_stag[lev].front();
    const Real th1 = rth[0] / rho[0];
    const Real ustar_sq_floor = 100.0 * 0.1 * 0.1;
    Real z_i = z_top_val;
    for (int k = 1; k < nz; ++k) {
        const Real th = rth[k] / rho[k];
        const Real dU2 = (uu[k] - uu[0]) * (uu[k] - uu[0]) + (vv[k] - vv[0]) * (vv[k] - vv[0]);
        const Real z_above_terrain = level_heights_stag[lev][k] - level_heights_stag[lev].front();
        const Real rib = GRAVITY_ACCEL * z_above_terrain * (th - th1) / (th1 * (dU2 + ustar_sq_floor));
        if (rib > ibebal_params.richardson_crit) {
            z_i = Real(0.5) * (level_heights_stag[lev][k] + level_heights_stag[lev][k+1]) - level_heights_stag[lev].front();
            break;
        }
    }
    return z_i;
}
