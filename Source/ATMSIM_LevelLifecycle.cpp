

#include <memory>
#include "AtmSim_Constants.H"

#include "AMReX_buildInfo.H"

#include "ATMSIM.H"
#include "ATMSIM_Utils.H"
#include "AtmSim_ProbCommon.H"
#include "ATMSIM_SBMStateManager.H"
#include "ATMSIM_SBMSpectralDriver.H"
#include "ATMSIM_SBMAMRSeamLedger.H"

using namespace amrex;

namespace {

void
fill_time_accumulation (const MultiFab* coarse_total, double coarse_count,
                       const MultiFab* old_total, double fine_count,
                       const Geometry& crse_geom, const Geometry& fine_geom, const IntVect& ratio,
                       MultiFab& new_total)
{
    const int ncomp = new_total.nComp();
    new_total.setVal(zero);

    if (coarse_total != nullptr && coarse_count > 0.0) {
        MultiFab coarse_scaled(coarse_total->boxArray(), coarse_total->DistributionMap(), ncomp, 0);
        MultiFab::Copy(coarse_scaled, *coarse_total, 0, 0, ncomp, 0);
        coarse_scaled.mult(static_cast<Real>(fine_count / coarse_count), 0, ncomp, 0);
        Vector<BCRec> bcs(ncomp);
        for (auto& bc : bcs) {
            for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
                bc.setLo(dir, BCType::foextrap);
                bc.setHi(dir, BCType::foextrap);
            }
        }
        InterpFromCoarseLevel(new_total, IntVect(0), IntVect(0), coarse_scaled, 0, 0, ncomp,
                              crse_geom, fine_geom, ratio, &pc_interp, bcs, 0);
    }

    if (old_total != nullptr) {
        new_total.ParallelCopy(*old_total, 0, 0, ncomp);
    }
}

}

void
ATMSIM::make_cut_cell_factories (int lev, const BoxArray& ba, const DistributionMapping& dm)
{
    if ( solveConfig.terrain_mode == TerrainKind::EB ||
         solveConfig.terrain_mode == TerrainKind::BodyForcing ||
         solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing)
    {
        if (is_fitted_building_eb_postponed()) { return; }
        if (lev >= static_cast<int>(eb_index_space.size()) || eb_index_space[lev] == nullptr) {
            amrex::Abort("The EB index space is unavailable before factory construction");
        }
        const amrex::EB2::IndexSpace& ebis = *eb_index_space[lev];
        const EB2::Level& eb_level = ebis.getLevel(geom[lev]);
        if (solveConfig.terrain_mode == TerrainKind::EB) {
            eb[lev]->create_all_factories(lev, geom[lev], ba, dm, eb_level,
                                        solveConfig.ebSettings.eb_fill_degenerate_faces);
        } else if (solveConfig.terrain_mode == TerrainKind::BodyForcing ||
                   solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing) {
            if (native_fc_factories_on()) {
                eb[lev]->create_all_factories(lev, geom[lev], ba, dm, eb_level);
            } else {
                eb[lev]->create_cell_factory(lev, geom[lev], ba, dm, eb_level);
            }
        }
    }
}

void
ATMSIM::regrid (int lbase, Real time, bool initial)
{
    AmrCore::regrid(lbase, time, initial);
}


void ATMSIM::MakeNewLevelFromScratch (int lev, Real time, const BoxArray& ba_in,
                                   const DistributionMapping& dist_map_in)
{
    level_birth_time[lev] = time;
    if (passive_tracer_model) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(restart_chkfile.empty(),
            "M2 auxiliary inert tracer fixture does not support checkpoint/restart");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(lev == 0,
            "M2 auxiliary inert tracer fixture supports level 0 only");
        for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(geom[lev].isPeriodic(dir),
                "M2 auxiliary inert tracer fixture requires triply periodic geometry");
        }
    }

    if (static_cast<int>(rad_interp_pending.size()) <= lev) {
        rad_interp_pending.resize(lev+1, 0);
    }
    rad_interp_pending[lev] = 0;

    BoxArray ba;
    DistributionMapping dm;
    Box domain(Geom(0).Domain());
    if (lev == 0 && restart_chkfile.empty() &&
        (max_grid_size[0][0] >= domain.length(0)) &&
        (max_grid_size[0][1] >= domain.length(1)) &&
        ba_in.size() != ParallelDescriptor::NProcs())
    {
        bool split_in_z = (max_grid_size[0][2] < domain.length(2)) &&
                              (no_box_split_dir != 2);

        ba = AtmSimPostProcessBaseGrids(Geom(0).Domain(),split_in_z);
        dm = DistributionMapping(ba);
    } else {
        ba = ba_in;
        dm = dist_map_in;
    }

    SetBoxArray(lev, ba);

    SetDistributionMap(lev, dm);

    if (verbose) {
        amrex::Print() <<            "BA FROM SCRATCH AT LEVEL " << lev << " " << ba << std::endl;
    }

    if (static_cast<int>(subdomains.size()) < lev+1) { subdomains.resize(lev+1); }
    partition_boxes_into_bins(ba.simplified_list(), subdomains[lev]);

    if (lev == 0) setup_domain_boundaries();

    if (lev == 0 && boundary_plane_input_count && restart_chkfile.empty()) {
        load_initial_edge_planes(time);
    }

    make_cut_cell_factories(lev, ba, dm);

    auto& state_vec_new = vars_next[lev];
    auto& state_vec_old = vars_prev[lev];

    allocate_level_state(lev, ba, dm, state_vec_new, state_vec_old, background_state[lev], z_phys_nd[lev]);

    if (lev < finest_level && !grids[lev+1].empty()) {
        make_reflux_buffer(lev+1);
    }

    if (lev > 0 && !has_dedicated_init_file(lev)) { resample_mapfac_from_coarse(lev); }

    if (passive_tracer_model) {
        passive_tracer_model->define(lev, ba, dm);
    }
    if (sbm_state_mgr) {
        const double sbm_start_time = restart_chkfile.empty()
                                            ? static_cast<double>(time)
                                            : t_new[lev];
        sbm_state_mgr->define(lev, ba, dm, sbm_start_time);
        for (int comp = 0; comp < static_cast<int>(solveConfig.sbm_seed_state.size()); ++comp) {
            sbm_state_mgr->writable_init_state(lev).setVal(
                solveConfig.sbm_seed_state[static_cast<std::size_t>(comp)], comp, 1, 0);
        }
        if (!solveConfig.sbm_seed_state_upper.empty()) {
            const auto& high_x_state = solveConfig.sbm_seed_state_upper;
            Gpu::DeviceVector<Real> upper(high_x_state.size());
            Gpu::copy(Gpu::hostToDevice, high_x_state.begin(), high_x_state.end(), upper.begin());
            const Real* high_x_values = upper.data();
            const int x_lo = geom[lev].Domain().smallEnd(0);
            const int nx = geom[lev].Domain().length(0);
            auto& spectrum = sbm_state_mgr->writable_init_state(lev);
            for (MFIter mfi(spectrum); mfi.isValid(); ++mfi) {
                const auto values = spectrum.array(mfi);
                ParallelFor(mfi.validbox(), spectrum.nComp(),
                    [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept {
                        if (2 * (i - x_lo) + 1 > nx) { values(i, j, k, n) = high_x_values[n]; }
                    });
            }
            Gpu::streamSynchronize();
        }
#ifdef ATMSIM_SBM_AMR_QUALIFICATION
        sbm_qual_seed_profile(lev);
#endif
        AMREX_ALWAYS_ASSERT(sbm_transport_obj != nullptr);
        sbm_transport_obj->define(lev, ba, dm);
        attach_sbm_flux_registers(lev);
        if (lev > 0) { attach_sbm_flux_registers(lev - 1); }
    }

    setup_land_model_at_level(lev, true, -1, solveConfig.startup_mode == InitialSource::MESOInput);

    const int urban_field_count = urban_module.Get_Field_Count();
    urban_store[lev].resize(urban_field_count);
    urban_flux_store[lev].resize(urban_field_count);
    if (solveConfig.urban_active_levels[lev] == 1) {
        urban_name_list.resize(urban_field_count);
        urban_module.Define(lev, solveConfig);
        if (solveConfig.urban_model_type != BuiltUpType::None) {
            urban_module.Init(lev, vars_next[lev][Vars::cons], vars_next[lev][Vars::xvel],
                       vars_next[lev][Vars::yvel], Geom(lev), zero, *z_phys_nd[lev],
                       *vegetation_class_lev[lev][0], *urban_share_lev[lev][0]);
        }
        for (int model_var = 0; model_var < urban_field_count; ++model_var) {
            urban_store[lev][model_var] = urban_module.Get_Field_Ptr(lev, model_var);
            urban_name_list[model_var] = urban_module.Get_FieldName(model_var);
            urban_flux_store[lev][model_var] = urban_module.Get_Surface_Flux_Ptr(lev, model_var);
        }
    }

    refresh_diffusive_fabs(lev, ba, dm);

    sst_by_lev[lev].resize(1);     sst_by_lev[lev][0] = nullptr;
    tsk_by_lev[lev].resize(1);     tsk_by_lev[lev][0] = nullptr;

    setup_thin_body_level(lev, ba, dm);

    initialize_integrator(lev, state_vec_new[Vars::cons],state_vec_new[Vars::xvel]);

    if (restart_chkfile.empty()) {
        if ( (solveConfig.startup_mode == InitialSource::MESOInput) || (solveConfig.startup_mode == InitialSource::PreprocFiles) )
        {
            AMREX_ALWAYS_ASSERT(solveConfig.terrain_mode == TerrainKind::StaticConforming);
            if (init_data_paths[lev].empty()) {
                build_physical_heights(lev, time);
                refresh_terrain_fabs(lev);
                make_boundary_functors(lev);
                seed_level_state(lev, time);
            } else {
                if (solveConfig.interp_atmos_from_parent && lev > 0 &&
                    solveConfig.startup_mode == InitialSource::MESOInput) {
                    if (ParallelDescriptor::IOProcessor()) {
                        amrex::Warning("sim.interp_atmos_from_parent = true is set, but both levels are starting "
                                       "from scratch at the same time. The atmospheric state at level " + std::to_string(lev) +
                                       " will be read from the mesoinput file instead of interpolated from coarse. "
                                       "This option is intended for time-mismatched MESO input files or regridding, "
                                       "not for initial startup with consistent files.");
                    }
                }
                seed_level_state(lev, time);
                build_physical_heights(lev, time);
                refresh_terrain_fabs(lev);
                make_boundary_functors(lev);
            }
        } else {
            build_physical_heights(lev, time);
            refresh_terrain_fabs(lev);
            seed_level_state(lev, time);
        }
    } else {
        if (lev == 0 && solveConfig.startup_mode == InitialSource::Sounding_File)
        {
            if (sounding_profile_data.input_profile_file.empty()) {
                Error("sounding_file file name must be provided via input");
            }

            sounding_profile_data.allocate_profile_arrays();

            bool moist_enabled = (solveConfig.moist_physics_kind != MoistureScheme::None);
            for (int n = 0; n < sounding_profile_data.n_profile_files; n++) {
                sounding_profile_data.load_from_file(geom[lev], level_heights_stag[lev], n, moist_enabled);
            }

            sounding_profile_data.shift_times_to_start(start_time);

            if (solveConfig.sounding_profile_type == ProfileKind::Parametric) {
                sounding_profile_data.integrate_density_pressure(0);
            } else if (solveConfig.sounding_profile_type == ProfileKind::ThetaUniform ||
                       solveConfig.sounding_profile_type == ProfileKind::DryThetaUniform) {
                sounding_profile_data.exclude_vapor = (solveConfig.sounding_profile_type == ProfileKind::DryThetaUniform);
                sounding_profile_data.integrate_density_pressure_isentropic(0);
            }
        }

        if (solveConfig.terrain_mode == TerrainKind::BodyForcing ||
            solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing) {
            if (!is_fitted_building_eb_postponed()) { make_terrain_masking(lev); }
        }
    }

    if (restart_chkfile.empty()) {
        fill_ebal_from_coarse(lev);
        init_ebal_skin_from_file(lev);
        init_ebal_t_deep_from_file(lev);
        init_ebal_soil_moisture_from_file(lev);
    }

    if (passive_tracer_model) {
        AMREX_ALWAYS_ASSERT(jacobian_cc[lev] != nullptr);
        AMREX_ALWAYS_ASSERT(mapfac[lev][MapFactorField::m_x] != nullptr);
        AMREX_ALWAYS_ASSERT(mapfac[lev][MapFactorField::m_y] != nullptr);
        std::string metric_diagnostic;
        if (!passive_tracer_model->recompute_level_measure(
                lev, *jacobian_cc[lev], *mapfac[lev][MapFactorField::m_x],
                *mapfac[lev][MapFactorField::m_y], metric_diagnostic)) {
            amrex::Abort("M2 auxiliary inert tracer static measure: " + metric_diagnostic);
        }
        passive_tracer_model->initialize(lev, state_vec_new[Vars::cons], geom[lev]);
    }
    if (sbm_transport_obj && restart_chkfile.empty()) {
        AMREX_ALWAYS_ASSERT(jacobian_cc[lev] != nullptr);
        AMREX_ALWAYS_ASSERT(mapfac[lev][MapFactorField::m_x] != nullptr);
        AMREX_ALWAYS_ASSERT(mapfac[lev][MapFactorField::m_y] != nullptr);
        std::string metric_diagnostic;
        if (!sbm_transport_obj->recompute_level_measure(
                lev, *jacobian_cc[lev], *mapfac[lev][MapFactorField::m_x],
                *mapfac[lev][MapFactorField::m_y], metric_diagnostic)) {
            amrex::Abort("SBM M3 static mapped measure: " + metric_diagnostic);
        }
        if (!sbm_transport_obj->validate_terrain_mesh(lev, *z_phys_nd[lev], metric_diagnostic)) {
            amrex::Abort(metric_diagnostic);
        }
    }

    if (solveConfig.turbine_array_type != WindParkKind::None) {
        setup_wind_turbines(lev);
    }

    if (restart_chkfile.empty()) {
        if (solveConfig.forest_drag_enabled) {
            m_canopy_drag[lev]->define_canopy_field(ba, dm, geom[lev],
                                                  z_phys_center[lev].get(), z_phys_nd[lev].get(),
                                                  solveConfig.canopy_biophysics &&
                                                  solveConfig.canopy_biophysics_heat, lev);
        }
    }

    int moisture_count  = micro->Get_MoistField_Size(lev);
    moist_mf_list[lev].resize(moisture_count);
    micro->Define(lev, solveConfig);
    if (solveConfig.moist_physics_kind != MoistureScheme::None)
    {
        micro->Init(lev, vars_next[lev][Vars::cons],
                    grids[lev], Geom(lev), zero,
                    z_phys_nd[lev], jacobian_cc[lev]);
        micro->Set_Cell_Mask(lev, (land_flag_lev[lev].empty()) ? nullptr : land_flag_lev[lev][0].get());
    }
    for (int model_var(0); model_var<moist_mf_list[lev].size(); ++model_var) {
        moist_mf_list[lev][model_var] = micro->Get_MoistField_Ptr(lev,model_var);
    }

    if (solveConfig.rad_uses_iface())
    {
        rad[lev]->Init(geom[lev], ba, &vars_next[lev][Vars::cons]);
    }

    if (lev > 0 && iface_fill_width >= 0) {
        Construct_AtmSimFillPatchers(lev);
           Define_AtmSimFillPatchers(lev);
    }

    if (restart_chkfile.empty() && lev > 0 && lev < finest_level && !grids[lev+1].empty()) {
        PopulateFineLevelPatch(lev, time, {&state_vec_new[Vars::cons], &state_vec_new[Vars::xvel],
                                       &state_vec_new[Vars::yvel], &state_vec_new[Vars::zvel]},
                           {&state_vec_new[Vars::cons], &mom_x_new[lev], &mom_y_new[lev], &mom_z_new[lev]},
                           false, true);
    }

    if (restart_chkfile.empty()) {
        if (lev == 0) {
            seedTracers((ParGDBBase*)GetParGDB(),z_phys_nd,time);
        }
    }

    if (sbm_state_mgr) {
        sbm_state_mgr->fill_core_from_state(lev, vars_next[lev][Vars::cons],
                                           solveConfig.humid_indices.qc,
                                           solveConfig.humid_indices.qr);
    }
}

static Vector<std::unique_ptr<MultiFab>>
stash_moisture_restart (const Vector<MultiFab*>& moisture_fields, const std::vector<int>& idx)
{
    Vector<std::unique_ptr<MultiFab>> saved;
    for (int i : idx) {
        const MultiFab* src = (i < moisture_fields.size()) ? moisture_fields[i] : nullptr;
        if (src == nullptr) { saved.push_back(nullptr); continue; }
        saved.push_back(std::make_unique<MultiFab>(src->boxArray(), src->DistributionMap(),
                                                   src->nComp(), 0));
        MultiFab::Copy(*saved.back(), *src, 0, 0, src->nComp(), 0);
    }
    return saved;
}

namespace {
void
fill_moisture_restart_field (MultiFab& dst, const MultiFab* old_field, const MultiFab* coarse_field,
                         const Geometry& crse_geom, const Geometry& fine_geom, const IntVect& ratio)
{
    const int ncomp = dst.nComp();
    if (coarse_field != nullptr) {
        MultiFab tmp(dst.boxArray(), dst.DistributionMap(), ncomp, 0);
        Vector<BCRec> bcs(ncomp);
        for (int n = 0; n < ncomp; ++n) {
            for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
                bcs[n].setLo(dir, BCType::foextrap);
                bcs[n].setHi(dir, BCType::foextrap);
            }
        }
        InterpFromCoarseLevel(tmp, IntVect(0), IntVect(0), *coarse_field, 0, 0, ncomp,
                              crse_geom, fine_geom, ratio, &pc_interp, bcs, 0);
        const int klo = fine_geom.Domain().smallEnd(2);
        for (MFIter mfi(dst, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            Box bx = mfi.tilebox();
            if (bx.smallEnd(2) > klo) { continue; }
            bx.setBig(2, klo);
            const auto& target_arr = dst.array(mfi);
            const auto& tmp_arr = tmp.const_array(mfi);
            ParallelFor(bx, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
            {
                target_arr(i,j,k,n) = tmp_arr(i,j,k,n);
            });
        }
    }
    if (old_field != nullptr) { dst.ParallelCopy(*old_field, 0, 0, ncomp); }
    dst.FillBoundary(fine_geom.periodicity());
}

void
fill_microphysics_heating (MultiFab& dst, const MultiFab* old_field, const MultiFab* coarse_field,
                 const Geometry& crse_geom, const Geometry& fine_geom, const IntVect& ratio)
{
    dst.setVal(0.0);
    if (coarse_field != nullptr) {
        Vector<BCRec> bcs(1);
        for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
            bcs[0].setLo(dir, BCType::foextrap);
            bcs[0].setHi(dir, BCType::foextrap);
        }
        InterpFromCoarseLevel(dst, IntVect(0), IntVect(0), *coarse_field, 0, 0, 1,
                              crse_geom, fine_geom, ratio, &pc_interp, bcs, 0);
    }
    if (old_field != nullptr) { dst.ParallelCopy(*old_field, 0, 0, 1); }
}
}

void
ATMSIM::MakeNewLevelFromCoarse (int lev, Real time, const BoxArray& ba,
                             const DistributionMapping& dm)
{
    level_birth_time[lev] = time;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!passive_tracer_model,
        "M2 auxiliary inert tracer fixture does not support coarse-to-fine initialization");
    AMREX_ALWAYS_ASSERT(lev > 0);
    bool ground_initialized = false;

    if (verbose) {
        amrex::Print() <<" NEW BA FROM COARSE AT LEVEL " << lev << " " << ba << std::endl;
    }

    subdomains.resize(lev+1);
    partition_boxes_into_bins(ba.simplified_list(), subdomains[lev]);

    SetBoxArray(lev, ba);
    SetDistributionMap(lev, dm);

    if (lev == 0) setup_domain_boundaries();

    make_cut_cell_factories(lev, ba, dm);

    allocate_level_state(lev, ba, dm, vars_next[lev], vars_prev[lev], background_state[lev], z_phys_nd[lev]);

    if (solveConfig.lagged_microphys_heating) {
        fill_microphysics_heating(*microphys_heating[lev], nullptr, microphys_heating[lev-1].get(),
                        geom[lev-1], geom[lev], refRatio(lev-1));
    }

    if (!has_dedicated_init_file(lev)) { resample_mapfac_from_coarse(lev); }

    if (solveConfig.terrain_mode == TerrainKind::EB) {
        for (int comp_var_idx : {Vars::xvel, Vars::yvel, Vars::zvel}) {
            vars_next[lev][comp_var_idx].setVal(zero);
            vars_prev[lev][comp_var_idx].setVal(zero);
        }
    }

    if (solveConfig.time_avg_velocity) {
        t_avg_count[lev] = t_avg_count[lev-1];
        fill_time_accumulation(vel_time_mean[lev-1].get(), t_avg_count[lev-1],
                              nullptr, t_avg_count[lev],
                              geom[lev-1], geom[lev], refRatio(lev-1),
                              *vel_time_mean[lev]);
    }
    if (solveConfig.accumulate_mean_vars) {
        t_mean_count[lev] = t_mean_count[lev-1];
        fill_time_accumulation(interval_averages[lev-1].get(), t_mean_count[lev-1],
                              nullptr, t_mean_count[lev],
                              geom[lev-1], geom[lev], refRatio(lev-1),
                              *interval_averages[lev]);
    }

    t_new[lev] = time;
    t_old[lev] = time - sentinel_large_value;

    const bool building_file_deferred =
        is_fitted_building_eb_postponed() && has_dedicated_init_file(lev);
    build_physical_heights(lev, time, !building_file_deferred);
    refresh_terrain_fabs(lev);

    if (solveConfig.turbine_array_type != WindParkKind::None) {
        place_windfarm_markers(lev);
    }

    if ( (SolverSettings::grid_kind != MeshType::UniformSpacing) && (solveConfig.coupling_mode == FeedbackMode::Feedback) ) {
        for (int crse_lev = lev-1; crse_lev >= 0; crse_lev--) {
            push_detJ_to_coarse(crse_lev);

            jacobian_cc[crse_lev]->FillBoundary(geom[crse_lev].periodicity());
        }
    }

    if (solveConfig.forest_drag_enabled) {
        m_canopy_drag[lev]->define_canopy_field(ba, dm, geom[lev],
                                              z_phys_center[lev].get(), z_phys_nd[lev].get(),
                                              solveConfig.canopy_biophysics &&
                                              solveConfig.canopy_biophysics_heat, lev);
    }

    if (solveConfig.rad_uses_iface())
    {
        rad[lev]->Init(geom[lev], ba, &vars_next[lev][Vars::cons]);
    }

    make_boundary_functors(lev);

    InterpFromCoarseLevel(background_state[lev], background_state[lev].nGrowVect(),
                          IntVect(0,0,0),
                          background_state[lev-1], 0, 0, background_state[lev].nComp(),
                          geom[lev-1], geom[lev],
                          refRatio(lev-1), &cell_cons_interp,
                          domain_bc_records, BoundaryFieldIds::state_bc);

    (*bcfuncs_base[lev])(background_state[lev],0,background_state[lev].nComp(),background_state[lev].nGrowVect());

    int moisture_count  = micro->Get_MoistField_Size(lev);
    moist_mf_list[lev].resize(moisture_count);
    micro->Define(lev, solveConfig);
    if (solveConfig.moist_physics_kind != MoistureScheme::None)
    {
        micro->Init(lev, vars_next[lev][Vars::cons],
                    grids[lev], Geom(lev), zero,
                    z_phys_nd[lev], jacobian_cc[lev]);
        micro->Set_Cell_Mask(lev, (land_flag_lev[lev].empty()) ? nullptr : land_flag_lev[lev][0].get());
    }
    for (int model_var(0); model_var<moist_mf_list[lev].size(); ++model_var) {
        moist_mf_list[lev][model_var] = micro->Get_MoistField_Ptr(lev,model_var);
    }

    {
        std::vector<int> moisture_keep_index;
        std::vector<std::string> moisture_keep_labels;
        micro->Get_MoistField_Restart_Vars(lev, solveConfig, moisture_keep_index, moisture_keep_labels);
        for (int i : moisture_keep_index) {
            if (i < moist_mf_list[lev].size() && moist_mf_list[lev][i] && i < moist_mf_list[lev-1].size() && moist_mf_list[lev-1][i]) {
                fill_moisture_restart_field(*moist_mf_list[lev][i], nullptr, moist_mf_list[lev-1][i],
                                        geom[lev-1], geom[lev], refRatio(lev-1));
            }
        }
    }

    refresh_diffusive_fabs(lev, ba, dm);

    sst_by_lev[lev].resize(1);     sst_by_lev[lev][0] = nullptr;
    tsk_by_lev[lev].resize(1);     tsk_by_lev[lev][0] = nullptr;




    refresh_ref_state(lev);

    FillCoarsePatch(lev, time);

    ResampleSurfaceArrays(lev,ba2d[lev],dm);

    meso_surface_fields.regrid_level(lev, ba2d[lev], dm, geom[lev].periodicity(), refRatio(lev-1),
                              !has_dedicated_init_file(lev), verbose);

    if (static_cast<int>(min_vert_spacing.size()) <= lev) { min_vert_spacing.resize(lev+1); }
    min_vert_spacing[lev] = geom[lev].CellSize(2);
    if ( SolverSettings::grid_kind != MeshType::UniformSpacing && jacobian_cc[lev] ) {
        min_vert_spacing[lev] *= (*jacobian_cc[lev]).min(0);
    }

    fill_ebal_from_coarse(lev);

    apply_ebal_surface_maps(lev);

    mri_substep_ratio[lev] = mri_substep_ratio[lev-1];
    initialize_integrator(lev, vars_next[lev][Vars::cons], vars_next[lev][Vars::xvel]);

    if (lev > 0 && iface_fill_width >= 0) {
        Construct_AtmSimFillPatchers(lev);
           Define_AtmSimFillPatchers(lev);
    }

    if (solveConfig.compressibility_mode[lev] != CompressionMode::DensityEvolving) {
        double dummy_dt = 1.0;
        enforce_initial_divergence_free(lev, time, dummy_dt);
        pp_incr[lev].setVal(0.0);
    }

    if (!ground_initialized) {
        bool run_lsm_setup_now = false;
        setup_land_model_at_level(lev, false, lev-1, false, run_lsm_setup_now);
    }

    const int urban_field_count = urban_module.Get_Field_Count();
    urban_store[lev].resize(urban_field_count);
    urban_flux_store[lev].resize(urban_field_count);
    if (solveConfig.urban_active_levels[lev] == 1) {
        urban_name_list.resize(urban_field_count);
        urban_module.Define(lev, solveConfig);
        if (solveConfig.urban_model_type != BuiltUpType::None) {
            urban_module.Init(lev, vars_next[lev][Vars::cons], vars_next[lev][Vars::xvel],
                       vars_next[lev][Vars::yvel], Geom(lev), zero, *z_phys_nd[lev],
                       *vegetation_class_lev[lev][0], *urban_share_lev[lev][0]);
        }
        for (int model_var = 0; model_var < urban_field_count; ++model_var) {
            urban_store[lev][model_var] = urban_module.Get_Field_Ptr(lev, model_var);
            urban_name_list[model_var] = urban_module.Get_FieldName(model_var);
            urban_flux_store[lev][model_var] = urban_module.Get_Surface_Flux_Ptr(lev, model_var);
        }
    }

    if (m_SfcBoundaryModel) {
        m_SfcBoundaryModel->setup_level(lev, grids[lev], geom[lev], dmap[lev], land_flag_lev[lev], domain_bc_records, refRatio());

        if (solveConfig.land_model_type != LandModelScheme::None) {
            m_SfcBoundaryModel->set_source_data(lev, land_store[lev], landsurf_data_name, SurfaceSourceKind::NATURAL_SURFACE);
            m_SfcBoundaryModel->set_source_fluxes(lev, land_flux[lev], landsurf_flux_name, SurfaceSourceKind::NATURAL_SURFACE);
            if (solveConfig.land_model_type == LandModelScheme::SLM) {
                m_SfcBoundaryModel->bind_field_map_pointers("mo_len", lev,
                                                       land_flux[lev][lsm.Get_FluxSlot(lev, "mo_len")], nullptr);
            }
        }

        if (solveConfig.urban_model_type != BuiltUpType::None && solveConfig.urban_active_levels[lev] == 1) {
            m_SfcBoundaryModel->set_source_data(lev, urban_store[lev], urban_name_list, SurfaceSourceKind::BUILT_UP);
        }

        m_SfcBoundaryModel->compute_blend_weights(lev, urban_share_lev[lev][0].get());
    }

    load_raw_surface_fields(lev, true);
    for (OrientationIter oit; oit; ++oit) {
        Orientation ori = oit();
        const bool eb_sfc_layer = static_cast<int>(ori) == Orientation::zlo() && eb_sfc_layer_on();
        if ((physical_bc_kind[ori] == ATMSIM_BC::sfc_layer) || eb_sfc_layer) {
            AMREX_ALWAYS_ASSERT(m_SurfaceLayer[ori]);
            Vector<MultiFab*> old_state_ptrs = {&vars_prev[lev][Vars::cons], &vars_prev[lev][Vars::xvel],
                                         &vars_prev[lev][Vars::yvel], &vars_prev[lev][Vars::zvel]};
            m_SurfaceLayer[ori]->make_SurfaceBoundary_at_level(lev,lev+1,
                                                            old_state_ptrs, pot_temp_prim[lev], vapor_mix_prim[lev],
                                                            rain_mix_prim[lev], z_phys_nd[lev],
                                                            sig_wave_height[lev].get(), WaveLength[lev].get(), turbDiffusivity_lev[lev].get(),
                                                            land_store[lev], landsurf_data_name, land_flux[lev], landsurf_flux_name,
                                                            sst_by_lev[lev], tsk_by_lev[lev], land_flag_lev[lev], &mapfac[lev]);
        }
    }
    apply_ebal_roughness_map(lev);

    compute_wall_dist(lev);

    if (solveConfig.dampingSettings.damp_x_velocity ||solveConfig.dampingSettings.damp_y_velocity ||
        solveConfig.dampingSettings.damp_z_velocity ||solveConfig.dampingSettings.damp_temperature)
    {
        setupRayleigh_at_level(lev);
    }

    if (solveConfig.absorbSettings.sponge_mode == AbsorberKind::Sponge_File) {
        setupSpongeLayer_at_level(lev);
        setSpongeRefLev(lev);
    }

    if (sbm_state_mgr) {
        populate_sbm_level_from_coarse(lev, time, ba, dm);
    }

    apply_custom_forcing(lev, time);

}

void
ATMSIM::RemakeLevel (int lev, Real time, const BoxArray& ba, const DistributionMapping& dm)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!passive_tracer_model,
        "M2 auxiliary inert tracer fixture does not support regrid/regrid_level");
    if (verbose) {
        amrex::Print() <<" REMAKING WITH NEW BA AT LEVEL " << lev << " " << ba << std::endl;
    }

    AMREX_ALWAYS_ASSERT(solveConfig.terrain_mode != TerrainKind::DeformingMesh);

    BoxArray            boxes_old(vars_next[lev][Vars::cons].boxArray());
    DistributionMapping dist_map_old(vars_next[lev][Vars::cons].DistributionMap());

    std::unique_ptr<MultiFab> old_vel_time_avg      = std::move(vel_time_mean[lev]);
    std::unique_ptr<MultiFab> old_window_averages = std::move(interval_averages[lev]);
    const double old_time_avg_count  = t_avg_count[lev];
    const double old_time_mean_count = t_mean_count[lev];

    std::vector<int> moisture_keep_index;
    std::vector<std::string> moisture_keep_labels;
    micro->Get_MoistField_Restart_Vars(lev, solveConfig, moisture_keep_index, moisture_keep_labels);
    Vector<std::unique_ptr<MultiFab>> old_moisture_keep =
        stash_moisture_restart(moist_mf_list[lev], moisture_keep_index);

    if (verbose) {
        amrex::Print() <<"               OLD BA AT LEVEL " << lev << " " << boxes_old << std::endl;
    }

    subdomains[lev].clear();
    partition_boxes_into_bins(ba.simplified_list(), subdomains[lev]);

    SetBoxArray(lev, ba);
    SetDistributionMap(lev, dm);

    int     state_ncomp  = vars_next[lev][Vars::cons].nComp();
    IntVect ngrow_cons = vars_next[lev][Vars::cons].nGrowVect();

    int ngrow_velocity = NeededGhostWidth(solveConfig);

    Vector<MultiFab> scratch_new_fields(Vars::NumTypes);
    Vector<MultiFab> scratch_old_fields(Vars::NumTypes);
    MultiFab init_base_mf;

    std::unique_ptr<MultiFab> zphys_nd_scratch;

    Vector<std::unique_ptr<MultiFab>> old_map_factors(mapfac[lev].size());
    for (int i = 0; i < mapfac[lev].size(); i++) {
        old_map_factors[i] = std::move(mapfac[lev][i]);
    }

    auto retain = [] (Vector<Vector<std::unique_ptr<iMultiFab>>>& v, int l)
                  { return (v[l].empty()) ? nullptr : std::move(v[l][0]); };

    std::unique_ptr<MultiFab>  old_bottom_pressure      = std::move(mf_surface_pressure[lev]);
    std::unique_ptr<iMultiFab> old_ground_mask     = retain(    land_flag_lev,lev);
    std::unique_ptr<iMultiFab> old_underlying_mask = std::move(base_lmask_lev[lev]);
    std::unique_ptr<iMultiFab> old_ground_class = retain(vegetation_class_lev,lev);
    std::unique_ptr<iMultiFab> old_soil_class = retain(soil_class_lev,lev);
    std::unique_ptr<MultiFab>  old_rainfall    = std::move(surface_precip_mf[lev]);

    Vector<std::unique_ptr<MultiFab>> old_ebal;
    if (land_relaxation_model.ebal_prognostic_active())
    {
        auto keep = [] (MultiFab* src) -> std::unique_ptr<MultiFab> {
            if (!src) { return nullptr; }
            auto dst = std::make_unique<MultiFab>(src->boxArray(), src->DistributionMap(),
                                                  src->nComp(), src->nGrowVect());
            MultiFab::Copy(*dst, *src, 0, 0, src->nComp(), src->nGrowVect());
            return dst;
        };
        for (MultiFab* f : land_relaxation_model.ebal_prognostic_vars(lev)) { old_ebal.push_back(keep(f)); }
    }

    make_cut_cell_factories(lev, ba, dm);

    std::unique_ptr<MultiFab> old_microphysics_heating = std::move(microphys_heating[lev]);

    allocate_level_state(lev, ba, dm, scratch_new_fields, scratch_old_fields, init_base_mf, zphys_nd_scratch);

    if (solveConfig.lagged_microphys_heating) {
        fill_microphysics_heating(*microphys_heating[lev], old_microphysics_heating.get(),
                        (lev > 0) ? microphys_heating[lev-1].get() : nullptr,
                        geom[(lev > 0) ? lev-1 : 0], geom[lev],
                        (lev > 0) ? refRatio(lev-1) : IntVect(1));
    }

    if (solveConfig.time_avg_velocity) {
        t_avg_count[lev] = old_time_avg_count;
        fill_time_accumulation((lev > 0) ? vel_time_mean[lev-1].get() : nullptr,
                              (lev > 0) ? t_avg_count[lev-1] : 0.0,
                              old_vel_time_avg.get(), t_avg_count[lev],
                              geom[(lev > 0) ? lev-1 : 0], geom[lev],
                              (lev > 0) ? refRatio(lev-1) : IntVect(1),
                              *vel_time_mean[lev]);
    }
    if (solveConfig.accumulate_mean_vars) {
        t_mean_count[lev] = old_time_mean_count;
        fill_time_accumulation((lev > 0) ? interval_averages[lev-1].get() : nullptr,
                              (lev > 0) ? t_mean_count[lev-1] : 0.0,
                              old_window_averages.get(), t_mean_count[lev],
                              geom[(lev > 0) ? lev-1 : 0], geom[lev],
                              (lev > 0) ? refRatio(lev-1) : IntVect(1),
                              *interval_averages[lev]);
    }

    if (lev < finest_level && !grids[lev+1].empty()) {
        make_reflux_buffer(lev+1);
    }

    if (lev > 0) { resample_mapfac_from_coarse(lev); }
    for (int i = 0; i < mapfac[lev].size(); i++) {
        if (!mapfac[lev][i] || !old_map_factors[i]) { continue; }
        IntVect ngv = mapfac[lev][i]->nGrowVect(); ngv[2] = 0;
        mapfac[lev][i]->ParallelCopy(*old_map_factors[i], 0, 0, 1, ngv, ngv, geom[lev].periodicity());
        mapfac[lev][i]->FillBoundary(geom[lev].periodicity());
    }

    if (lev > 0) {
        resample_psfc_from_coarse(lev);
        resample_land_masks_from_coarse(lev);
    }
    if (mf_surface_pressure[lev] && old_bottom_pressure) {
        IntVect ngv = mf_surface_pressure[lev]->nGrowVect(); ngv[2] = 0;
        mf_surface_pressure[lev]->ParallelCopy(*old_bottom_pressure, 0, 0, 1, ngv, ngv, geom[lev].periodicity());
        mf_surface_pressure[lev]->FillBoundary(geom[lev].periodicity());
    }
    {
        auto entry = [] (Vector<Vector<std::unique_ptr<iMultiFab>>>& v, int l) -> iMultiFab*
                     { return (v[l].empty()) ? nullptr : v[l][0].get(); };

        Vector<iMultiFab*> new_ground_fields = {entry(    land_flag_lev,lev),
                                       base_lmask_lev[lev].get(),
                                       entry(vegetation_class_lev,lev),
                                       entry(soil_class_lev,lev)};
        Vector<iMultiFab*> old_ground_fields = {old_ground_mask.get(), old_underlying_mask.get(),
                                       old_ground_class.get(), old_soil_class.get()};
        for (int i = 0; i < new_ground_fields.size(); i++) {
            if (!new_ground_fields[i] || !old_ground_fields[i]) { continue; }
            IntVect ngv = new_ground_fields[i]->nGrowVect(); ngv[2] = 0;
            new_ground_fields[i]->ParallelCopy(*old_ground_fields[i], 0, 0, 1, ngv, ngv, geom[lev].periodicity());
            new_ground_fields[i]->FillBoundary(geom[lev].periodicity());
        }
    }

    if (land_relaxation_model.ebal_prognostic_active())
    {
        if (lev > 0) { fill_ebal_from_coarse(lev); }

        const Vector<MultiFab*> new_ebal = land_relaxation_model.ebal_prognostic_vars(lev);
        AMREX_ALWAYS_ASSERT(new_ebal.size() == old_ebal.size());
        for (int i = 0; i < new_ebal.size(); i++) {
            if (!new_ebal[i] || !old_ebal[i]) { continue; }
            IntVect ngv = new_ebal[i]->nGrowVect(); ngv[2] = 0;
            new_ebal[i]->ParallelCopy(*old_ebal[i], 0, 0, new_ebal[i]->nComp(), IntVect(0), ngv,
                                     geom[lev].periodicity());
            new_ebal[i]->FillBoundary(geom[lev].periodicity());
        }
    }

    meso_surface_fields.regrid_level(lev, ba2d[lev], dm, geom[lev].periodicity(),
                              (lev > 0) ? refRatio(lev-1) : IntVect(1),
                              !has_dedicated_init_file(lev), verbose);

    rebuild_zphys(lev, time, zphys_nd_scratch);
    refresh_terrain_fabs(lev);

    if (solveConfig.turbine_array_type != WindParkKind::None) {
        place_windfarm_markers(lev);
    }

    if ( (SolverSettings::grid_kind != MeshType::UniformSpacing) && (solveConfig.coupling_mode == FeedbackMode::Feedback) ) {
        for (int crse_lev = lev-1; crse_lev >= 0; crse_lev--) {
            push_detJ_to_coarse(crse_lev);

            jacobian_cc[crse_lev]->FillBoundary(geom[crse_lev].periodicity());
        }
    }

    if (static_cast<int>(min_vert_spacing.size()) <= lev) { min_vert_spacing.resize(lev+1); }
    min_vert_spacing[lev] = geom[lev].CellSize(2);
    if ( (SolverSettings::grid_kind != MeshType::UniformSpacing) && jacobian_cc[lev] ) {
        min_vert_spacing[lev] *= (*jacobian_cc[lev]).min(0);
    }

    if (solveConfig.forest_drag_enabled) {
        m_canopy_drag[lev]->define_canopy_field(ba, dm, geom[lev],
                                              z_phys_center[lev].get(), z_phys_nd[lev].get(),
                                              solveConfig.canopy_biophysics &&
                                              solveConfig.canopy_biophysics_heat, lev);
    }

    make_boundary_functors(lev);

    if (lev > 0) {
        Interpolater* mapper = &cell_cons_interp;

        Vector<MultiFab*> fmf = {&background_state[lev  ], &background_state[lev  ]};
        Vector<MultiFab*> cmf = {&background_state[lev-1], &background_state[lev-1]};
        Vector<Real> ftime    = {time, time};
        Vector<Real> ctime    = {time, time};

        FillPatchTwoLevels(init_base_mf, init_base_mf.nGrowVect(), IntVect(0,0,0),
                           time, cmf, ctime, fmf, ftime,
                           0, 0, init_base_mf.nComp(), geom[lev-1], geom[lev],
                           refRatio(lev-1), mapper, domain_bc_records,
                           ReferenceBoundaryIds::ref_density_bc_comp);

        (*bcfuncs_base[lev])(init_base_mf,0,init_base_mf.nComp(),background_state[lev].nGrowVect());


        std::swap(init_base_mf, background_state[lev]);
        refresh_ref_state(lev);

        PopulateFineLevelPatch(lev, time, {&scratch_new_fields[Vars::cons],&scratch_new_fields[Vars::xvel],
                           &scratch_new_fields[Vars::yvel],&scratch_new_fields[Vars::zvel]},
                          {&scratch_new_fields[Vars::cons],&mom_x_new[lev],&mom_y_new[lev],&mom_z_new[lev]},
                           false, false, true, true);
    } else {
        init_base_mf.ParallelCopy(background_state[lev],0,0,background_state[lev].nComp(),
                                     background_state[lev].nGrowVect(),background_state[lev].nGrowVect());

        scratch_new_fields[Vars::cons].setBndry(sentinel_large_value);
        scratch_new_fields[Vars::xvel].setBndry(sentinel_large_value);
        scratch_new_fields[Vars::yvel].setBndry(sentinel_large_value);

        scratch_new_fields[Vars::cons].ParallelCopy(vars_next[lev][Vars::cons],0,0,state_ncomp,IntVect(0),ngrow_cons);
        scratch_new_fields[Vars::xvel].ParallelCopy(vars_next[lev][Vars::xvel],0,0,         1,          0,ngrow_velocity);
        scratch_new_fields[Vars::yvel].ParallelCopy(vars_next[lev][Vars::yvel],0,0,         1,          0,ngrow_velocity);

        scratch_new_fields[Vars::zvel].setVal(0.);
        scratch_new_fields[Vars::zvel].ParallelCopy(vars_next[lev][Vars::zvel],0,0,         1,
                                              IntVect(0),IntVect(ngrow_velocity,ngrow_velocity,0));
    }

    if (lev == 0) { std::swap(init_base_mf, background_state[lev]); }

    if (lev == 0 && has_nest_base_state(lev)) {
        build_nested_reference_state(lev, background_state[lev]);
    }

    MultiFab::Copy(scratch_old_fields[Vars::cons],scratch_new_fields[Vars::cons],0,0,state_ncomp,ngrow_cons);
    MultiFab::Copy(scratch_old_fields[Vars::xvel],scratch_new_fields[Vars::xvel],0,0,         1,ngrow_velocity);
    MultiFab::Copy(scratch_old_fields[Vars::yvel],scratch_new_fields[Vars::yvel],0,0,         1,ngrow_velocity);
    MultiFab::Copy(scratch_old_fields[Vars::zvel],scratch_new_fields[Vars::zvel],0,0,         1,IntVect(ngrow_velocity,ngrow_velocity,0));

    for (int comp_var_idx = 0; comp_var_idx < Vars::NumTypes; ++comp_var_idx) {
        std::swap(scratch_new_fields[comp_var_idx], vars_next[lev][comp_var_idx]);
        std::swap(scratch_old_fields[comp_var_idx], vars_prev[lev][comp_var_idx]);
    }

    t_new[lev] = time;
    t_old[lev] = time - sentinel_large_value;

    refresh_diffusive_fabs(lev, ba, dm);

    setup_thin_body_level(lev, ba, dm);

    int moisture_count = micro->Get_MoistField_Size(lev);
    moist_mf_list[lev].resize(moisture_count);
    micro->Define(lev, solveConfig);
    if (solveConfig.moist_physics_kind != MoistureScheme::None)
    {
        micro->Init(lev, vars_next[lev][Vars::cons],
                    grids[lev], Geom(lev), zero,
                    z_phys_nd[lev], jacobian_cc[lev]);
        micro->Set_Cell_Mask(lev, (land_flag_lev[lev].empty()) ? nullptr : land_flag_lev[lev][0].get());
    }
    for (int model_var(0); model_var<moist_mf_list[lev].size(); ++model_var) {
        moist_mf_list[lev][model_var] = micro->Get_MoistField_Ptr(lev,model_var);
    }

    for (int n = 0; n < static_cast<int>(moisture_keep_index.size()); ++n) {
        const int i = moisture_keep_index[n];
        if (i >= moist_mf_list[lev].size() || moist_mf_list[lev][i] == nullptr) { continue; }
        const MultiFab* crse = (lev > 0 && i < moist_mf_list[lev-1].size()) ? moist_mf_list[lev-1][i] : nullptr;
        fill_moisture_restart_field(*moist_mf_list[lev][i], old_moisture_keep[n].get(), crse,
                                (lev > 0) ? geom[lev-1] : geom[lev], geom[lev],
                                (lev > 0) ? refRatio(lev-1) : IntVect(1));
    }

    if (solveConfig.rad_uses_iface())
    {
        rad[lev]->Init(geom[lev], ba, &vars_next[lev][Vars::cons]);
    }

    initialize_integrator(lev, vars_next[lev][Vars::cons], vars_next[lev][Vars::xvel]);

    if ( (iface_fill_width >= 0) && ((ba != boxes_old) || (dm != dist_map_old)) ) {
        if (lev > 0) { Define_AtmSimFillPatchers(lev); }
        if ( (lev+1 <= finest_level) && (lev < static_cast<int>(CellPatchers.size())) ) {
            Define_AtmSimFillPatchers(lev+1);
        }
    }

    if (solveConfig.compressibility_mode[lev] != CompressionMode::DensityEvolving) {
        Real dummy_dt = Real(1.0);
        enforce_initial_divergence_free(lev, time, dummy_dt);
        pp_incr[lev].setVal(0.0);
    }

    for (auto& sst : sst_by_lev[lev]) { sst.reset(); }
    for (auto& tsk : tsk_by_lev[lev]) { tsk.reset(); }
    apply_ebal_surface_maps(lev);
    if (north_mf[lev]) {
        north_mf[lev].reset();
    }
    if (lon_fields[lev]) {
        lon_fields[lev].reset();
    }
    if (sinLatMap_m[lev]) {
        sinLatMap_m[lev].reset();
    }
    if (latCosine_m[lev]) {
        latCosine_m[lev].reset();
    }

    ResampleSurfaceArrays(lev,ba2d[lev],dm);


    if (surface_precip_mf[lev] && old_rainfall) {
        IntVect ngv = surface_precip_mf[lev]->nGrowVect(); ngv[2] = 0;
        surface_precip_mf[lev]->ParallelCopy(*old_rainfall, 0, 0, 1, ngv, ngv,
                                  geom[lev].periodicity());
        surface_precip_mf[lev]->FillBoundary(geom[lev].periodicity());
    }

    const int urban_field_count = urban_module.Get_Field_Count();
    urban_store[lev].resize(urban_field_count);
    urban_flux_store[lev].resize(urban_field_count);
    if (solveConfig.urban_active_levels[lev] == 1) {
        urban_name_list.resize(urban_field_count);
        urban_module.Define(lev, solveConfig);
        if (solveConfig.urban_model_type != BuiltUpType::None) {
            urban_module.Init(lev, vars_next[lev][Vars::cons], vars_next[lev][Vars::xvel],
                       vars_next[lev][Vars::yvel], Geom(lev), zero, *z_phys_nd[lev],
                       *vegetation_class_lev[lev][0], *urban_share_lev[lev][0]);
        }
        for (int model_var = 0; model_var < urban_field_count; ++model_var) {
            urban_store[lev][model_var] = urban_module.Get_Field_Ptr(lev, model_var);
            urban_name_list[model_var] = urban_module.Get_FieldName(model_var);
            urban_flux_store[lev][model_var] = urban_module.Get_Surface_Flux_Ptr(lev, model_var);
        }
    }

    if (m_SfcBoundaryModel) {
        m_SfcBoundaryModel->setup_level(lev, grids[lev], geom[lev], dmap[lev], land_flag_lev[lev], domain_bc_records, refRatio());
    }

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !((lev == 0) && (solveConfig.land_model_type == LandModelScheme::MULTIPHYS)),
        "RemakeLevel at level 0 would low_t_flag-start the LSM-MP soil state: "
        "LandIO_type redistribution onto a new DistributionMapping is not implemented");
    if (lev > 0 && solveConfig.land_model_type == LandModelScheme::MULTIPHYS && lsm.uses_private_ground_driver(lev)) {
        Abort("Regridding level " + std::to_string(lev) + " would rebuild its LSM-MP land "
              "state: the level runs the land model on a setup file of its own, and "
              "LandIO_type redistribution onto new grids is not implemented. Keep that "
              "level's grids fixed (a refinement box that does not move, sim.regrid_int "
              "< 0, and no sim.nc_init_file_<lev> entry at that level or below that starts "
              "after the run, which regrids when it starts), or drop its setup file so it "
              "takes its land state from level 0.");
    }

    if (solveConfig.land_model_type == LandModelScheme::SLM) {
        IntVect ground_ref_ratio(1);
        if (lev > 0) {
            ground_ref_ratio = refRatio(lev-1);
        }
        lsm.rebuild_level_state(lev, vars_next[lev][Vars::cons], vars_next[lev][Vars::xvel],
                         vars_next[lev][Vars::yvel], Geom(lev), Geom(0),
                         domain_bc_records, ground_ref_ratio, zero,
                         z_phys_nd[lev], init_data_paths, lev-1, ground_ref_ratio);
        for (int model_var = 0; model_var < land_store[lev].size(); ++model_var) {
            land_store[lev][model_var] = lsm.Get_Field_Ptr(lev, model_var);
        }
        for (int model_var = 0; model_var < land_flux[lev].size(); ++model_var) {
            land_flux[lev][model_var] = lsm.Get_Surface_Flux_Ptr(lev, model_var);
        }
    } else {
        setup_land_model_at_level(lev, true);
    }

    if (lev == 0) {
        for (int k = 1; k <= finest_level; ++k) {
            if (solveConfig.land_model_type == LandModelScheme::SLM) {
                lsm.bind_source_ptrs(k, 0);
            } else {
                lsm.bind_base_data_ptr(k);
                lsm.bind_base_flux_ptr(k);
            }
        }
    } else if (solveConfig.land_model_type == LandModelScheme::SLM) {
        lsm.bind_source_ptrs(lev, lev-1);
    }

    const bool has_urban_cells = solveConfig.urban_model_type != BuiltUpType::None &&
                               solveConfig.urban_active_levels[lev] == 1;
    if (m_SfcBoundaryModel && (solveConfig.land_model_type != LandModelScheme::None || has_urban_cells)) {
        const int start_level = (lev == 0) ? 0 : lev;
        const int final_level = (lev == 0) ? finest_level : lev;

        if (has_urban_cells) {
            m_SfcBoundaryModel->set_source_data(lev, urban_store[lev], urban_name_list,
                                           SurfaceSourceKind::BUILT_UP);
        }
        for (int k = start_level; k <= final_level; ++k) {
            if (solveConfig.land_model_type != LandModelScheme::None) {
                m_SfcBoundaryModel->set_source_data(k, land_store[k], landsurf_data_name, SurfaceSourceKind::NATURAL_SURFACE);
                m_SfcBoundaryModel->set_source_fluxes(k, land_flux[k], landsurf_flux_name, SurfaceSourceKind::NATURAL_SURFACE);
                if (solveConfig.land_model_type == LandModelScheme::SLM) {
                    m_SfcBoundaryModel->bind_field_map_pointers("mo_len", k,
                                                           land_flux[k][lsm.Get_FluxSlot(k, "mo_len")], nullptr);
                }
            }
            m_SfcBoundaryModel->compute_blend_weights(k, urban_share_lev[k][0].get());
        }
    }

    load_raw_surface_fields(lev, true);
    for (OrientationIter oit; oit; ++oit) {
        Orientation ori = oit();
        if (m_SurfaceLayer[ori] != nullptr) {
            const bool eb_sfc_layer = static_cast<int>(ori) == Orientation::zlo() && eb_sfc_layer_on();
            if ((physical_bc_kind[ori] == ATMSIM_BC::sfc_layer) || eb_sfc_layer) {
                int nlevs = finest_level+1;
                Vector<MultiFab*> old_state_ptrs = {&vars_prev[lev][Vars::cons], &vars_prev[lev][Vars::xvel],
                                             &vars_prev[lev][Vars::yvel], &vars_prev[lev][Vars::zvel]};
                m_SurfaceLayer[ori]->make_SurfaceBoundary_at_level(lev,nlevs,
                                                                old_state_ptrs, pot_temp_prim[lev], vapor_mix_prim[lev],
                                                                rain_mix_prim[lev], z_phys_nd[lev],
                                                                sig_wave_height[lev].get(),WaveLength[lev].get(),turbDiffusivity_lev[lev].get(),
                                                                land_store[lev], landsurf_data_name, land_flux[lev], landsurf_flux_name,
                                                                sst_by_lev[lev], tsk_by_lev[lev], land_flag_lev[lev], &mapfac[lev]);
            }
        }
    }
    apply_ebal_roughness_map(lev);

    compute_wall_dist(lev);

    if (solveConfig.dampingSettings.damp_x_velocity ||solveConfig.dampingSettings.damp_y_velocity ||
        solveConfig.dampingSettings.damp_z_velocity ||solveConfig.dampingSettings.damp_temperature)
    {
        setupRayleigh_at_level(lev);
    }

    if (solveConfig.absorbSettings.sponge_mode == AbsorberKind::Sponge_File) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(static_cast<int>(host_absorber_ptrs.size()) > lev &&
                                         static_cast<int>(host_absorber_ptrs[lev].size()) == Absorb_zone::sponge_field_count,
            "RemakeLevel: the input-absorb_zone profiles must be allocated before a regrid");
        setSpongeRefLev(lev);
    }

    if (sbm_state_mgr) {
        rebuild_sbm_level(lev, time, ba, dm);
    }

    apply_custom_forcing(lev, time);

    if (shoc_level_drivers[lev] && shoc_level_drivers[lev]->has_retained_values()) {
        MultiFab shoc_retained(ba, dm, ClosureDriver::RetainedSlotCount, 0);
        ClosureDriver::write_retained_unknown(shoc_retained);
        shoc_level_drivers[lev]->read_retained_values(shoc_retained);
        shoc_level_drivers[lev]->write_retained_values(shoc_retained);
    }

}

void
ATMSIM::ClearLevel (int lev)
{
    if (lev < static_cast<int>(edmf_level_states.size()) && edmf_level_states[lev]) {
        edmf_level_states[lev]->clear();
    }
    if (micro) {
        micro->ClearLevel(lev);
        if (lev < static_cast<int>(moist_mf_list.size())) { moist_mf_list[lev].clear(); }
    }
    for (int iface = lev; iface <= lev + 1; ++iface) {
        if (iface >= 0 && iface < static_cast<int>(sbm_level_fluxregs.size()) &&
            sbm_level_fluxregs[iface] &&
            sbm_level_fluxregs[iface]->has_unsettled_amount()) {
            Abort("SBM interface register was cleared with a pending reflux amount");
        }
    }
    if (passive_tracer_model && passive_tracer_model->is_defined(lev)) {
        passive_tracer_model->destroy(lev);
    }
    if (shoc_level_drivers[lev]) {
        shoc_level_drivers[lev] = std::make_unique<ClosureDriver>(lev, solveConfig);
    }
    if (sbm_state_mgr && sbm_state_mgr->is_defined(lev)) {
        sbm_state_mgr->destroy(lev);
    }
    if (sbm_transport_obj && sbm_transport_obj->is_defined(lev)) {
        sbm_transport_obj->destroy(lev);
    }
    if (lev >= 0 && lev < static_cast<int>(sbm_level_fluxregs.size())) {
        sbm_level_fluxregs[lev].reset();
    }
    if (lev + 1 >= 0 && lev + 1 < static_cast<int>(sbm_level_fluxregs.size())) {
        sbm_level_fluxregs[lev + 1].reset();
    }
    attach_sbm_flux_registers(lev - 1);
    attach_sbm_flux_registers(lev + 1);
    for (int comp_var_idx = 0; comp_var_idx < Vars::NumTypes; ++comp_var_idx) {
        vars_next[lev][comp_var_idx].clear();
        vars_prev[lev][comp_var_idx].clear();
    }

    background_state[lev].clear();
    if (lev < static_cast<int>(rhotheta_forcing.size())) { rhotheta_forcing[lev].reset(); }
    if (lev < static_cast<int>(rhoqt_forcing.size()))    { rhoqt_forcing[lev].reset(); }
    if (lev < static_cast<int>(host_subsidence_w.size()))   { host_subsidence_w[lev].clear(); }
    if (lev < static_cast<int>(d_subsidence_w.size()))   { d_subsidence_w[lev].clear(); }

    mom_x_new[lev].clear();
    mom_x_old[lev].clear();
    mom_y_new[lev].clear();
    mom_y_old[lev].clear();
    mom_z_new[lev].clear();
    mom_z_old[lev].clear();

    if (lev > 0) {
        zmom_crse_mf[lev].clear();
    }

    if ( (solveConfig.compressibility_mode[lev] != CompressionMode::DensityEvolving) || (solveConfig.enforce_initial_divergence_free[lev] == 1) ) {
        pp_incr[lev].clear();
    }
    if (solveConfig.compressibility_mode[lev] == CompressionMode::DensityEvolving) {
        lagged_rt_increment[lev].clear();
    }
    microphys_heating[lev].reset();
    mean_xmom[lev].clear();
    mean_ymom[lev].clear();
    mean_zmom[lev].clear();

    multirate_integrators[lev].reset();

    column_k_range[lev].reset();

    for (auto& m : iface_implicit_masks[lev]) { m.reset(); }

    bcfuncs_cons[lev].reset();
    bcfuncs_u[lev].reset();
    bcfuncs_v[lev].reset();
    bcfuncs_w[lev].reset();
    bcfuncs_base[lev].reset();
    bcfuncs_base_new[lev].reset();

    advective_flux_register[lev].reset();

    for (auto& sst : sst_by_lev[lev]) { sst.reset(); }
    for (auto& tsk : tsk_by_lev[lev]) { tsk.reset(); }
    base_lmask_lev[lev].reset();
    meso_surface_fields.clear(lev);
    if (north_mf[lev]) {
        north_mf[lev].reset();
    }
    if (lon_fields[lev]) {
        lon_fields[lev].reset();
    }
    if (sinLatMap_m[lev]) {
        sinLatMap_m[lev].reset();
    }
    if (latCosine_m[lev]) {
        latCosine_m[lev].reset();
    }


    if (lev < static_cast<int>(rad_interp_pending.size())) {
        rad_interp_pending[lev] = 0;
    }

    if (lev < static_cast<int>(eb.size()) && eb[lev]) {
        eb[lev]->reset_factories();
    }
    if (is_fitted_building_eb_postponed() &&
        lev < static_cast<int>(eb_index_space.size()) && eb_index_space[lev] != nullptr) {
        amrex::EB2::IndexSpace::erase(
            const_cast<amrex::EB2::IndexSpace*>(eb_index_space[lev]));
        eb_index_space[lev] = nullptr;
        building_roof_fields[lev].reset();
    }
    if (lev < static_cast<int>(obstacle_top_heights.size())) {
        obstacle_top_heights[lev].reset();
    }

    if (m_SfcBoundaryModel) {
        m_SfcBoundaryModel->clear_level(lev);
    }
}

void
ATMSIM::setup_land_model_at_level (int lev, bool regrid_triggered,
                        int src_level_idx, bool from_raw_input,
                        bool run_lsm_setup_now)
{
    amrex::ignore_unused(regrid_triggered, run_lsm_setup_now);
    int ground_data_size  = lsm.Get_Field_Count();
    int ground_flux_size  = lsm.flux_slot_count();
    land_store[lev].resize(ground_data_size);
    landsurf_data_name.resize(ground_data_size);
    land_flux[lev].resize(ground_flux_size);
    landsurf_flux_name.resize(ground_flux_size);
    lsm.Define(lev, solveConfig);

    bool use_boundary_only = false;

    if (solveConfig.land_model_type != LandModelScheme::None && !use_boundary_only) {
        IntVect RefRatio(1);
        for (int l = 0; l < lev; ++l) { RefRatio *= refRatio(l); }
        lsm.Init(lev, vars_next[lev][Vars::cons], vars_next[lev][Vars::xvel],
                 vars_next[lev][Vars::yvel], Geom(lev), Geom(0),
                 domain_bc_records, RefRatio, zero, z_phys_nd[lev],
                 init_data_paths);
    }

    if (solveConfig.land_model_type != LandModelScheme::None && !use_boundary_only) {
        for (int model_var(0); model_var<land_store[lev].size(); ++model_var) {
            land_store[lev][model_var] = lsm.Get_Field_Ptr(lev,model_var);
            landsurf_data_name[model_var] = lsm.Get_FieldName(model_var);
        }
        for (int model_var(0); model_var<land_flux[lev].size(); ++model_var) {
            land_flux[lev][model_var] = lsm.Get_Surface_Flux_Ptr(lev,model_var);
            landsurf_flux_name[model_var] = lsm.fetch_flux_label(model_var);
        }
        if (lev > 0) {
            if (solveConfig.land_model_type == LandModelScheme::SLM) {
                const int source = (src_level_idx >= 0) ? src_level_idx : 0;
                lsm.bind_source_ptrs(lev, source);

                if ((restart_chkfile.empty() || src_level_idx >= 0) &&
                    !has_dedicated_init_file(lev) &&
                    solveConfig.startup_mode != InitialSource::PreprocFiles) {
                    IntVect donor_ref_ratio(1);
                    if (src_level_idx < 0) {
                        for (int l = 0; l < lev; ++l) {
                            donor_ref_ratio *= refRatio(l);
                        }
                    } else {
                        donor_ref_ratio = refRatio(src_level_idx);
                    }

                    const LandTransferMode mode =
                        from_raw_input ? LandTransferMode::UntouchedInput
                                            : LandTransferMode::PreparedState;
                    lsm.populate_from_source(lev, source, donor_ref_ratio, mode);
                }
            } else {
                lsm.bind_base_data_ptr(lev);
                lsm.bind_base_flux_ptr(lev);
            }
        }
    }
}

namespace {
void
mask_sheet_faces (iMultiFab& imask, const Vector<IntVect>& faces, int dir, const char* name)
{
    if (faces.empty()) { return; }
    const int nf = static_cast<int>(faces.size());
    Gpu::DeviceVector<IntVect> device_faces(nf);
    Gpu::copy(Gpu::hostToDevice, faces.begin(), faces.end(), device_faces.begin());
    const IntVect* f = device_faces.data();
    for (MFIter mfi(imask, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        Array4<int> const& int_mask_arr = imask.array(mfi);
        const Box fbx = mfi.nodaltilebox(dir);
        ParallelFor(nf, [=] AMREX_GPU_DEVICE (int iv) noexcept
        {
            if (fbx.contains(f[iv])) { int_mask_arr(f[iv]) = 0; }
        });
        for (const auto& face_loc : faces) {
            if (fbx.contains(face_loc)) {
                amrex::AllPrint() << "  mask " << name << " at " << face_loc << std::endl;
            }
        }
    }
    Gpu::synchronize();
}
}

void
ATMSIM::setup_thin_body_level (int lev, const BoxArray& ba, const DistributionMapping& dm)
{

    if (solveConfig.advectionSettings.no_flux_x_faces.size() > 0) {
        amrex::Print() << "Setting up thin immersed_somewhere body for "
            << solveConfig.advectionSettings.no_flux_x_faces.size() << " xfaces" << std::endl;
        BoxArray boxes_xface(ba);
        boxes_xface.surroundingNodes(0);
        shell_xforce_mf[lev] = std::make_unique<MultiFab>(boxes_xface,dm,1,0);
        shell_xforce_mf[lev]->setVal(0.0);
        xflux_mask_mf[lev] = std::make_unique<iMultiFab>(boxes_xface,dm,1,0);
        xflux_mask_mf[lev]->setVal(1);
        mask_sheet_faces(*xflux_mask_mf[lev], solveConfig.advectionSettings.no_flux_x_faces, 0, "xface");
    } else {
        shell_xforce_mf[lev] = nullptr;
        xflux_mask_mf[lev] = nullptr;
    }

    if (solveConfig.advectionSettings.no_flux_y_faces.size() > 0) {
        amrex::Print() << "Setting up thin immersed_somewhere body for "
            << solveConfig.advectionSettings.no_flux_y_faces.size() << " yfaces" << std::endl;
        BoxArray boxes_yface(ba);
        boxes_yface.surroundingNodes(1);
        shell_yforce_mf[lev] = std::make_unique<MultiFab>(boxes_yface,dm,1,0);
        shell_yforce_mf[lev]->setVal(0.0);
        yflux_mask_mf[lev] = std::make_unique<iMultiFab>(boxes_yface,dm,1,0);
        yflux_mask_mf[lev]->setVal(1);
        mask_sheet_faces(*yflux_mask_mf[lev], solveConfig.advectionSettings.no_flux_y_faces, 1, "yface");
    } else {
        shell_yforce_mf[lev] = nullptr;
        yflux_mask_mf[lev] = nullptr;
    }

    if (solveConfig.advectionSettings.no_flux_z_faces.size() > 0) {
        amrex::Print() << "Setting up thin immersed_somewhere body for "
            << solveConfig.advectionSettings.no_flux_z_faces.size() << " z_face_list" << std::endl;
        BoxArray boxes_zface(ba);
        boxes_zface.surroundingNodes(2);
        shell_zforce_mf[lev] = std::make_unique<MultiFab>(boxes_zface,dm,1,0);
        shell_zforce_mf[lev]->setVal(0.0);
        zflux_mask_mf[lev] = std::make_unique<iMultiFab>(boxes_zface,dm,1,0);
        zflux_mask_mf[lev]->setVal(1);
        mask_sheet_faces(*zflux_mask_mf[lev], solveConfig.advectionSettings.no_flux_z_faces, 2, "z_face_mf");
    } else {
        shell_zforce_mf[lev] = nullptr;
        zflux_mask_mf[lev] = nullptr;
    }
}
