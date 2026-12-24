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

bool
ATMSIM::rad_needs_interp_lev (int lev) const
{
    if (lev <= 0) { return false; }
    return !rad_boxes_cover_column(grids[lev], geom[lev].Domain());
}

bool
ATMSIM::ebal_runs_on (int lev) const
{
    if (!rad_needs_interp_lev(lev)) { return true; }
    return solveConfig.radiation_type == RadiationKind::BiStream &&
           !ibebal_two_stream_buildings() &&
           twostream_solver.nest_balance_active(lev, grids[lev], geom[lev].Domain()) &&
           ebal_runs_on(lev-1);
}

bool
ATMSIM::fill_ebal_nest_forcing (int lev)
{
    AMREX_ALWAYS_ASSERT(lev > 0);
    MultiFab* fine = land_relaxation_model.nest_down_rad(lev);
    if (!fine) { return true; }
    if (!land_relaxation_model.sfc_downwelling(lev-1)) { return false; }
    MultiFab* crse = land_relaxation_model.nest_down_rad(lev-1);
    ebal_extend_halo(*crse, geom[lev-1]);
    const IntVect ratio_2d(refRatio(lev-1)[0], refRatio(lev-1)[1], 1);
    const Vector<BCRec> bcs(fine->nComp(), domain_bc_records[BoundaryFieldIds::state_bc]);
    InterpFromCoarseLevel(*fine, fine->nGrowVect(),
                          IntVect(0,0,0),
                          *crse, 0, 0, fine->nComp(),
                          geom[lev-1], geom[lev],
                          ratio_2d, &cell_cons_interp,
                          bcs, 0);
    return true;
}

void
ATMSIM::validate_radiation_grids (int lev, const BoxArray& ba)
{
    if (solveConfig.radiation_type == RadiationKind::None) { return; }

    const Box& dom = geom[lev].Domain();
    const bool spans = rad_boxes_cover_column(ba, dom);

    if (lev == 0) {
        if (!spans) {
            amrex::Abort("RadiativeTransfer cannot run on a level 0 whose grids are decomposed in z: "
                         "a box there holds only part of a column, and level 0 has no parent "
                         "to interpolate from. Set amr.max_grid_size_z to at least the number "
                         "of cells in z, or leave amr.no_box_split_dir at its default of 2 so "
                         "grids are never split in z.");
        }
        return;
    }

    if (lev >= static_cast<int>(m_radiation_zlimit_warned.size())) {
        m_radiation_zlimit_warned.resize(lev + 1, 0);
    }
    const Box bbox = ba.minimalBox();
    const bool z_partial = !spans && bbox.smallEnd(2) == dom.smallEnd(2)
                                 && bbox.bigEnd(2)   == dom.bigEnd(2);
    if (z_partial) {
        if (!m_radiation_zlimit_warned[lev]) {
            Print() << "WARNING: level " << lev << " has grids reaching both the bottom and the "
                       "top of the domain, but not every box spans the column (grids split in z, "
                       "e.g. by amr.max_grid_size, or full-column boxes beside partial-height "
                       "ones). RadiativeTransfer cannot sweep it, so its radiativetransfer is interpolated from "
                       "level " << lev - 1 << ". To compute it on this level, set "
                       "amr.max_grid_size_z there to at least its number of cells in z, or "
                       "leave amr.no_box_split_dir at its default of 2.\n";
            m_radiation_zlimit_warned[lev] = 1;
        }
    } else {
        m_radiation_zlimit_warned[lev] = 0;
    }
}

void
ATMSIM::set_sfc_layer_skin (int lev)
{
    SurfaceBoundary* sfc_layer = m_SurfaceLayer[Orientation::zlo()].get();
    if (!sfc_layer) { return; }
    if (!solveConfig.radiationSettings.ebal_radiation_selected() ||
        !solveConfig.radiationSettings.ebal_surface_layer_uses_skin) {
        sfc_layer->set_skin_temp(lev, nullptr);
        sfc_layer->set_skin_humidity(lev, nullptr);
        return;
    }
    if (!m_ebal_surface_layer_checked) { validate_ebal_surface_layer(); }
    if (lev >= static_cast<int>(m_surface_unlinked_warned.size())) {
        m_surface_unlinked_warned.resize(lev + 1, 0);
    }
    if (!ebal_runs_on(lev)) {
        if (!m_surface_unlinked_warned[lev]) {
            Print() << "WARNING: sim.radiativetransfer.ebal_surface_layer_uses_skin: level " << lev
                    << " takes its radiativetransfer from its parent and runs no ground balance (a "
                       "box that does not start on the ground, or "
                       "sim.ibebal.bldg_sweep), so it evolves no skin_surf temperature "
                       "and its surface layer keeps its own surface temperature.\n";
            m_surface_unlinked_warned[lev] = 1;
        }
        sfc_layer->set_skin_temp(lev, nullptr);
        sfc_layer->set_skin_humidity(lev, nullptr);
        return;
    }
    m_surface_unlinked_warned[lev] = 0;
    sfc_layer->set_skin_temp(lev, land_relaxation_model.ebal_t_sfc(lev));
    const RadiationChoice& rc = solveConfig.radiationSettings;
    sfc_layer->set_skin_humidity(lev, land_relaxation_model.ebal_surface_moist(lev, ebal_type_maps(lev)),
                                     rc.ebal_soil_type != 0,
                                     land_relaxation_model.ebal_ground_evap_share(lev));
}

void
ATMSIM::validate_ebal_surface_layer ()
{
    m_ebal_surface_layer_checked = true;
    const RadiationChoice& rc = solveConfig.radiationSettings;
    if (solveConfig.radiation_type != RadiationKind::BiStream) {
        ParmParse pp(input_namespace);
        bool skin_read = false;
        pp.query("radiativetransfer.ebal_init_skin_from_file", skin_read);
        if (skin_read) {
            Abort("sim.radiativetransfer.ebal_init_skin_from_file = true needs sim.radiation_model = "
                  "BiStream: the balance reads the file only with the two-stream model");
        }
        bool t_subsoil_read = false;
        pp.query("radiativetransfer.ebal_init_t_deep_from_file", t_subsoil_read);
        if (t_subsoil_read) {
            Abort("sim.radiativetransfer.ebal_init_t_deep_from_file = true needs sim.radiation_model = "
                  "BiStream: the balance reads the file only with the two-stream model");
        }
        bool soil_moist_read = false;
        pp.query("radiativetransfer.ebal_init_soil_moisture_from_file", soil_moist_read);
        if (soil_moist_read) {
            Abort("sim.radiativetransfer.ebal_init_soil_moisture_from_file = true needs "
                  "sim.radiation_model = BiStream: the balance reads the file only with the "
                  "two-stream model");
        }
        bool reflectance_read = false;
        pp.query("radiativetransfer.ebal_albedo_from_file", reflectance_read);
        if (reflectance_read) {
            Abort("sim.radiativetransfer.ebal_albedo_from_file = true needs sim.radiation_model = "
                  "BiStream: the balance reads the file only with the two-stream model");
        }
        bool emissivity_read = false;
        pp.query("radiativetransfer.ebal_emissivity_from_file", emissivity_read);
        if (emissivity_read) {
            Abort("sim.radiativetransfer.ebal_emissivity_from_file = true needs sim.radiation_model = "
                  "BiStream: the balance reads the file only with the two-stream model");
        }
        for (const char* kind : {"soil", "veg_type_map"}) {
            bool kind_read = false;
            pp.query((std::string("radiativetransfer.seb_") + kind + "_type_from_file").c_str(),
                     kind_read);
            if (kind_read) {
                Abort(std::string("sim.radiativetransfer.seb_") + kind + "_type_from_file = true needs "
                      "sim.radiation_model = BiStream: the balance reads the file only with "
                      "the two-stream model");
            }
        }
    }
    if (!land_relaxation_model.active()) { return; }
    if (solveConfig.radiation_type == RadiationKind::CORRELATED_K) {
        if (solveConfig.land_model_type != LandModelScheme::None ||
            solveConfig.urban_model_type != BuiltUpType::None || m_SfcBoundaryModel) {
            Abort("The force-restore ground (sim.radiativetransfer.seb_*) with sim.radiation_model = CORRELATED_K cannot be used with "
                  "a land-surface, urban_module or surface model: it owns the surface");
        }
        if (solveConfig.topoShadeSettings.active()) {
            Abort("The force-restore ground (sim.radiativetransfer.seb_*) with sim.radiation_model = CORRELATED_K cannot be used with "
                  "the topographic radiativetransfer correction (sim.terrain_shading_enabled, sim.slope_correction)");
        }
    }
    if (rc.ebal_init_skin_from_file &&
        (solveConfig.land_model_type != LandModelScheme::None ||
         solveConfig.urban_model_type != BuiltUpType::None || m_SfcBoundaryModel)) {
        Abort("sim.radiativetransfer.ebal_init_skin_from_file = true cannot be used with a land-surface, "
              "urban_module or surface model: it owns the surface temperature, and the two-stream "
              "balance does not advance its skin_surf then");
    }
    if (rc.ebal_init_t_deep_from_file &&
        (solveConfig.land_model_type != LandModelScheme::None ||
         solveConfig.urban_model_type != BuiltUpType::None || m_SfcBoundaryModel)) {
        Abort("sim.radiativetransfer.ebal_init_t_deep_from_file = true cannot be used with a "
              "land-surface, urban_module or surface model: it owns the surface temperature, and the "
              "two-stream balance does not restore its skin_surf toward the deep temperature then");
    }
    if (rc.ebal_init_soil_moisture_from_file &&
        (solveConfig.land_model_type != LandModelScheme::None ||
         solveConfig.urban_model_type != BuiltUpType::None || m_SfcBoundaryModel)) {
        Abort("sim.radiativetransfer.ebal_init_soil_moisture_from_file = true cannot be used with a "
              "land-surface, urban_module or surface model: it owns the surface, and the two-stream "
              "balance does not advance its soil water then");
    }
    SurfaceBoundary* sfc_layer = m_SurfaceLayer[Orientation::zlo()].get();

    if (rc.ebal_turbulent_flux_source == EbalTurbulentFluxSource::SurfaceBoundary) {
        const MultiFab* sensible_flux_src = nullptr;
        const MultiFab* evap_flux = nullptr;
        ebal_sfc_layer_fluxes(0, sensible_flux_src, evap_flux);
        if (sensible_flux_src && rc.ebal_sensible_default != 0.0) {
            Print() << "WARNING: sim.radiativetransfer.ebal_sensible_default = " << rc.ebal_sensible_default
                    << " is not used: the surface energy balance takes H from the zlo surface "
                       "layer's applied flux (sim.radiativetransfer.ebal_turbulent_flux_source = "
                       "sfc_layer). Set ebal_turbulent_flux_source = defaults to use it.\n";
        }
        if (evap_flux && rc.ebal_latent_default != 0.0) {
            Print() << "WARNING: sim.radiativetransfer.ebal_latent_default = " << rc.ebal_latent_default
                    << " is not used: the surface energy balance takes LE from the zlo surface "
                       "layer's applied flux (sim.radiativetransfer.ebal_turbulent_flux_source = "
                       "sfc_layer). Set ebal_turbulent_flux_source = defaults to use it.\n";
        }
        if (sensible_flux_src && sfc_layer->rotates_sfc_fluxes()) {
            Print() << "WARNING: sim.rotate_surface_flux: the surface energy balance removes "
                       "only the vertical-face part of the surface layer's flux, cos(slope) of "
                       "H and LE, as the sensible_heat_flux and latent_heat_flux outputs report.\n";
        }
    }

    if (rc.ebal_init_skin_from_file && !restart_chkfile.empty()) {
        Print() << "NOTE: sim.radiativetransfer.ebal_init_skin_from_file is not used on a restart: the "
                   "skin_surf temperature comes from the checkpoint, or is sim.water_skin_temp where "
                   "the checkpoint holds none.\n";
    }
    if (rc.ebal_init_t_deep_from_file && !restart_chkfile.empty()) {
        Print() << "NOTE: sim.radiativetransfer.ebal_init_t_deep_from_file is not used on a restart: "
                   "the deep temperature comes from the checkpoint, or is "
                   "sim.radiativetransfer.ebal_t_deep_default where the checkpoint holds none.\n";
    }
    if (rc.ebal_init_soil_moisture_from_file && !restart_chkfile.empty()) {
        Print() << "NOTE: sim.radiativetransfer.ebal_init_soil_moisture_from_file is not used on a "
                   "restart: the soil water comes from the checkpoint, or is "
                   "sim.radiativetransfer.ebal_q_surface_default and ebal_q_deep_default where the "
                   "checkpoint holds none.\n";
    }

    if (rc.ebal_snow_roughness) {
        if (!sfc_layer) {
            Abort("sim.radiativetransfer.ebal_snow_roughness = true needs zlo.type = sfc_layer: the "
                  "snowfall_src changes that layer's rough_len length");
        }
        const std::string snow_clash_msg = sfc_layer->snow_rough_clash();
        if (!snow_clash_msg.empty()) {
            Abort("sim.radiativetransfer.ebal_snow_roughness = true cannot be used: " + snow_clash_msg);
        }
    }

    if (!rc.ebal_surface_layer_uses_skin) { return; }
    if (!sfc_layer) {
        Abort("sim.radiativetransfer.ebal_surface_layer_uses_skin = true needs zlo.type = sfc_layer");
    }
    const std::string conflict = sfc_layer->skin_temp_clash();
    if (!conflict.empty()) {
        Abort("sim.radiativetransfer.ebal_surface_layer_uses_skin = true cannot be used: " + conflict);
    }
    if (rc.ebal_surface_layer_uses_moisture) {
        const std::string moist_clash_msg = sfc_layer->skin_moist_clash();
        if (!moist_clash_msg.empty()) {
            Abort("sim.radiativetransfer.ebal_surface_layer_uses_moisture = true cannot be used: " +
                  moist_clash_msg);
        }
    }
    if (solveConfig.land_model_type != LandModelScheme::None || m_SfcBoundaryModel) {
        Abort("sim.radiativetransfer.ebal_surface_layer_uses_skin = true cannot be used with a land-surface "
              "or surface model: it owns the surface temperature, and the two-stream balance "
              "does not advance its skin_surf then");
    }
}

void
ATMSIM::ebal_sfc_layer_fluxes (int lev,
                               const MultiFab*& sens_flux_out,
                               const MultiFab*& evap_flux_ptr) const
{
    sens_flux_out = nullptr;
    evap_flux_ptr = nullptr;
    if (!m_SurfaceLayer[Orientation::zlo()] ||
        solveConfig.terrain_mode == TerrainKind::EB) {
        return;
    }
    collect_surface_fluxes(lev, sens_flux_out, evap_flux_ptr);
}

void
ATMSIM::fill_ebal_from_coarse (int lev)
{
    if (lev == 0) { return; }
    if (!land_relaxation_model.ebal_prognostic_active()) { return; }

    const IntVect ratio_2d(refRatio(lev-1)[0], refRatio(lev-1)[1], 1);
    iMultiFab* coarse_surf_mask = land_flag_lev[lev-1].empty() ? nullptr : land_flag_lev[lev-1][0].get();
    const iMultiFab* fine_surf_mask = land_flag_lev[lev].empty() ? nullptr : land_flag_lev[lev][0].get();
    const bool coarse_has_water = ebal_surface_mask_has_water(coarse_surf_mask);
    if (coarse_has_water) { coarse_surf_mask->FillBoundary(geom[lev-1].periodicity()); }
    Long n_unsourced_cells = 0;
    bool counted = false;
    auto fill_pair = [&] (MultiFab* fine, MultiFab* crse)
    {
        if (!fine || !crse) { return; }
        ebal_extend_halo(*crse, geom[lev-1]);
        const Vector<BCRec> bcs(fine->nComp(), domain_bc_records[BoundaryFieldIds::state_bc]);
        if (!coarse_has_water) {
            InterpFromCoarseLevel(*fine, fine->nGrowVect(),
                                  IntVect(0,0,0),
                                  *crse, 0, 0, fine->nComp(),
                                  geom[lev-1], geom[lev],
                                  ratio_2d, &cell_cons_interp,
                                  bcs, 0);
        } else {
            const Long n = ebal_fill_from_coarse_over_land(*fine, *crse, *coarse_surf_mask, fine_surf_mask,
                                                          geom[lev-1], geom[lev], ratio_2d, bcs);
            if (!counted) { n_unsourced_cells = n; counted = true; }
        }
    };
    const Vector<MultiFab*> fine_vars = land_relaxation_model.ebal_prognostic_vars(lev);
    const Vector<MultiFab*> coarse_vars = land_relaxation_model.ebal_prognostic_vars(lev-1);
    AMREX_ALWAYS_ASSERT(fine_vars.size() == coarse_vars.size());
    for (int n = 0; n < fine_vars.size(); ++n) { fill_pair(fine_vars[n], coarse_vars[n]); }
    if (coarse_has_water) {
        ParallelDescriptor::ReduceLongSum(n_unsourced_cells);
        if (n_unsourced_cells > 0) {
            amrex::Print() << "ATMSIM::fill_ebal_from_coarse: level " << lev << ": " << n_unsourced_cells
                           << " land column(s) lie over a coarse water column with no land column"
                           << " next to it. They take the coarse water column's held values"
                           << " (RemakeLevel then puts back the old values of the columns the"
                           << " level already had).\n";
        }
    }
}

void
ATMSIM::init_ebal_skin_from_file (int lev)
{
    const RadiationChoice& rc = solveConfig.radiationSettings;
    if (!rc.ebal_init_skin_from_file) { return; }
    if (lev > 0) {
        if (!has_dedicated_init_file(lev)) { return; }
        if (!ebal_runs_on(lev)) { return; }
        if (!lower_bdy_path.empty() && !has_own_lower_input(lev)) {
            Print() << "ATMSIM::init_ebal_skin_from_file: level " << lev << ": the skin_surf temperature "
                       "is that of level " << lev-1 << ", interpolated: with sim.lower_bdy_path and "
                       "no sim.nc_low_file_" << lev << " the level's surface temperature "
                       "follows its parent's.\n";
            return;
        }
    }

    const MultiFab* skin_read_src = tsk_by_lev[lev].empty() ? nullptr : tsk_by_lev[lev][0].get();
    if (!skin_read_src) {
        Abort("sim.radiativetransfer.ebal_init_skin_from_file = true: the initial file of level " +
              std::to_string(lev) + " gave no skin_surf temperature. It needs sim.startup_mode = "
              "MESOInput with TSK in the file, or sim.startup_mode = PreprocFiles with SKINTEMP");
    }
    MultiFab* t_sfc_mf = land_relaxation_model.ebal_t_sfc(lev);
    if (!t_sfc_mf) {
        Abort("sim.radiativetransfer.ebal_init_skin_from_file = true: the two-stream balance has no "
              "skin_surf temperature at level " + std::to_string(lev));
    }
    const iMultiFab* land_flag = land_flag_lev[lev].empty() ? nullptr : land_flag_lev[lev][0].get();

    EBALSkinInitReport report = ebal_init_skin_from_file(*t_sfc_mf, *skin_read_src, land_flag,
                                                       rc.ebal_prognostic_t_min_k,
                                                       rc.ebal_prognostic_t_max_k);
    ParallelDescriptor::ReduceLongSum({report.set_count, report.refused_count});
    ParallelDescriptor::ReduceRealMin(report.temp_min);
    ParallelDescriptor::ReduceRealMax(report.t_exit_top);
    if (report.refused_count > 0) {
        Abort("sim.radiativetransfer.ebal_init_skin_from_file = true: at level " + std::to_string(lev) +
              " the skin_surf temperature of the initial file is not finite or lies outside "
              "[sim.radiativetransfer.ebal_prognostic_t_min_k, sim.radiativetransfer.ebal_prognostic_t_max_k] = [" +
              std::to_string(rc.ebal_prognostic_t_min_k) + ", " +
              std::to_string(rc.ebal_prognostic_t_max_k) + "] K on " +
              std::to_string(report.refused_count) + " land column(s)");
    }
    t_sfc_mf->FillBoundary(geom[lev].periodicity());

    Print() << "ATMSIM::init_ebal_skin_from_file: level " << lev << ": the skin_surf temperature of "
            << report.set_count << " land column(s) starts from the initial file";
    if (report.set_count > 0) {
        Print() << " (" << report.temp_min << " K to " << report.t_exit_top << " K)";
    }
    if (lev == 0) {
        Print() << "; water columns keep sim.water_skin_temp = " << rc.water_skin_temp << " K.";
    } else {
        Print() << "; water columns keep what level " << lev-1 << " gave them.";
    }
    if (rc.ebal_init_t_deep_from_file) {
        Print() << "\n";
        return;
    }
    Print() << " The restoring temperature stays sim.radiativetransfer.ebal_t_deep_default = "
            << rc.ebal_t_deep_default << " K in every column";
    if (report.set_count > 0) {
        const Real far = std::max(std::abs(report.temp_min - rc.ebal_t_deep_default),
                                  std::abs(report.t_exit_top - rc.ebal_t_deep_default));
        Print() << ", up to " << far << " K from the values set";
    }
    Print() << "; the skin_surf relaxes toward it.\n";
}

EBALSurfaceMaps
ATMSIM::ebal_sfc_maps (int lev) const
{
    EBALSurfaceMaps maps;
    const RadiationChoice& rc = solveConfig.radiationSettings;
    if (solveConfig.radiation_type != RadiationKind::BiStream) { return maps; }
    if (!rc.ebal_albedo_from_file && !rc.ebal_emissivity_from_file) { return maps; }

    const auto stop = [&] (const std::string& input, const std::string& missing)
    {
        Abort(input + ": " + ((restart_chkfile.empty())
                  ? "the initial file gave level " + std::to_string(lev)
                  : "the checkpoint holds for level " + std::to_string(lev)) +
              " no usable " + missing + ". It needs sim.startup_mode = MESOInput with the field "
              "in the mesoinput file of level 0 and of every finer level that has a file of "
              "its own, on every column and inside [0, 1] (see the reader's report), and on "
              "a restart a checkpoint of a run that read it");
    };
    if (rc.ebal_albedo_from_file) {
        maps.shortwave_refl = meso_surface_fields.get(lev, MesoSurfaceFields::Field::BARE_REFLECT);
        if (!maps.shortwave_refl) {
            if (rc.ebal_snow_enable) {
                stop("sim.radiativetransfer.ebal_albedo_from_file = true with "
                     "sim.radiativetransfer.ebal_snow_enable = true",
                     "BARE_REFLECT, the snowfall_src-free shortwave_refl the snowfall_src shortwave_refl is blended onto");
            }
            maps.shortwave_refl = meso_surface_fields.get(lev, MesoSurfaceFields::Field::SHORTWAVE_REFL);
        }
        if (!maps.shortwave_refl) {
            stop("sim.radiativetransfer.ebal_albedo_from_file = true", "BARE_REFLECT or SHORTWAVE_REFL");
        }
    }
    if (rc.ebal_emissivity_from_file) {
        maps.emit_factor = meso_surface_fields.get(lev, MesoSurfaceFields::Field::EMISSIVITY);
        if (!maps.emit_factor) {
            stop("sim.radiativetransfer.ebal_emissivity_from_file = true",
                 "EMISSIVITY (a mesoinput file written by real.exe holds none; a mesoout file does)");
        }
    }
    return maps;
}

void
ATMSIM::apply_ebal_surface_maps (int lev)
{
    const EBALSurfaceMaps maps = ebal_sfc_maps(lev);
    if (!maps.shortwave_refl && !maps.emit_factor) { return; }
    land_relaxation_model.install_surface_maps(lev, maps);
}

void
ATMSIM::init_ebal_surface_maps (int lev)
{
    const RadiationChoice& rc = solveConfig.radiationSettings;
    if (solveConfig.radiation_type == RadiationKind::BiStream &&
        (rc.ebal_albedo_from_file || rc.ebal_emissivity_from_file) &&
        (solveConfig.land_model_type != LandModelScheme::None ||
         solveConfig.urban_model_type != BuiltUpType::None)) {
        Abort(std::string("sim.radiativetransfer.seb_") +
              (rc.ebal_albedo_from_file ? "shortwave_refl" : "emit_factor") + "_from_file = true cannot "
              "be used with a land-surface, urban_module or surface model: it supplies the shortwave_refl and "
              "the emit_factor of the surface, and the file's map would not be used");
    }
    const EBALSurfaceMaps maps = ebal_sfc_maps(lev);
    if (!maps.shortwave_refl && !maps.emit_factor) { return; }
    apply_ebal_surface_maps(lev);

    const bool own = (lev == 0) || has_dedicated_init_file(lev);
    const auto report = [&] (const MultiFab& map, const char* input, const std::string& field,
                             const char* scalar, Real fallback_scalar)
    {
        EBALSurfaceMapRange r = ebal_surface_map_range(map);
        ParallelDescriptor::ReduceLongSum(r.map_col_total);
        ParallelDescriptor::ReduceRealMin(r.value_min);
        ParallelDescriptor::ReduceRealMax(r.val_range_max);
        Print() << "ATMSIM::init_ebal_surface_maps: level " << lev << ": " << input
                << " = true: the ground of " << r.map_col_total << " column(s), land and water, "
                << "takes the " << field << " of "
                << (!restart_chkfile.empty() ? "the checkpoint"
                    : (own ? "the initial file" : "the level below"))
                << " (" << r.value_min << " to " << r.val_range_max << ") in place of " << scalar << " = "
                << fallback_scalar << ".\n";
    };
    if (maps.shortwave_refl) {
        const bool bck = maps.shortwave_refl == meso_surface_fields.get(lev, MesoSurfaceFields::Field::BARE_REFLECT);
        report(*maps.shortwave_refl, "sim.radiativetransfer.ebal_albedo_from_file", bck ? "BARE_REFLECT" : "SHORTWAVE_REFL",
               "sim.radiativetransfer.surface_albedo_shortwave", rc.surface_albedo_shortwave);
        if (lev > 0) {
            const bool bare_below =
                meso_surface_fields.get(lev-1, MesoSurfaceFields::Field::BARE_REFLECT) != nullptr;
            if (bck != bare_below) {
                Print() << "WARNING: sim.radiativetransfer.ebal_albedo_from_file = true: level " << lev
                        << " takes " << (bck ? "BARE_REFLECT" : "SHORTWAVE_REFL") << " and level " << lev-1
                        << " takes " << (bare_below ? "BARE_REFLECT" : "SHORTWAVE_REFL") << ". BARE_REFLECT is the "
                        << "snowfall_src-free shortwave_refl and SHORTWAVE_REFL includes the snowfall_src on the ground at "
                        << "the file's time, so the two levels can differ where there was "
                        << "snowfall_src.\n";
            }
        }
    }
    if (maps.emit_factor) {
        report(*maps.emit_factor, "sim.radiativetransfer.ebal_emissivity_from_file", "EMISSIVITY",
               "sim.radiativetransfer.surface_emissivity_longwave", rc.surface_emissivity_longwave);
    }
    if (!ebal_runs_on(lev)) {
        Print() << "NOTE: level " << lev << " takes its radiativetransfer from level " << lev-1
                << " and runs no ground balance (a box that does not start on the ground, "
                << "sim.ibebal.bldg_sweep, or a land-surface model): the two fields "
                << "are held for the "
                << "output of the level, and its sweep and balance are those of level "
                << lev-1 << ".\n";
    }
    if (lev == 0 && !rc.ebal_use_radiation_fluxes) {
        Print() << "NOTE: sim.radiativetransfer.ebal_use_radiation_fluxes = false: the balance takes "
                << "its net sw_flux and thermal_ir_flux from sim.radiativetransfer.ebal_shortwave_flux_default and "
                << "ebal_longwave_flux_default, so the fields of the file act on the sweep (the "
                << "layer_heating_rate rates and the upward fluxes) and not on the balance.\n";
    }
}

EBALTypeMaps
ATMSIM::ebal_type_maps (int lev) const
{
    EBALTypeMaps maps;
    const RadiationChoice& rc = solveConfig.radiationSettings;
    if (solveConfig.radiation_type != RadiationKind::BiStream) { return maps; }
    const auto entry = [lev] (const Vector<Vector<std::unique_ptr<iMultiFab>>>& v) -> const iMultiFab*
    {
        return (lev < static_cast<int>(v.size()) && !v[lev].empty()) ? v[lev][0].get() : nullptr;
    };
    if (rc.ebal_soil_type_from_file) { maps.soil = entry(soil_class_lev); }
    if (rc.ebal_vegetation_type_from_file) { maps.veg_type_map = entry(vegetation_class_lev); }
    if (maps.soil || maps.veg_type_map) { maps.land_flag_map = entry(land_flag_lev); }
    return maps;
}

void
ATMSIM::init_ebal_type_maps (int lev)
{
    const RadiationChoice& rc = solveConfig.radiationSettings;
    if (solveConfig.radiation_type != RadiationKind::BiStream ||
        (!rc.ebal_soil_type_from_file && !rc.ebal_vegetation_type_from_file)) {
        return;
    }
    const std::string input = std::string("sim.radiativetransfer.seb_") +
                              (rc.ebal_soil_type_from_file ? "soil" : "veg_type_map") +
                              "_type_from_file = true";
    if (solveConfig.startup_mode != InitialSource::MESOInput) {
        Abort(input + " needs sim.startup_mode = MESOInput: the categories are the ISLTYP and "
              "IVGTYP of the mesoinput file");
    }
    if (solveConfig.land_model_type != LandModelScheme::None ||
        solveConfig.urban_model_type != BuiltUpType::None) {
        Abort(input + " cannot be used with a land-surface, urban_module or surface model: it owns "
              "the surface, and the two-stream balance does not supply the surface's humidity_in");
    }
    const EBALTypeMaps maps = ebal_type_maps(lev);
    if ((rc.ebal_soil_type_from_file && !maps.soil) ||
        (rc.ebal_vegetation_type_from_file && !maps.veg_type_map) ||
        lev >= static_cast<int>(land_flag_lev.size()) || land_flag_lev[lev].empty()) {
        Abort(input + ": level " + std::to_string(lev) + " holds no categories or land mask");
    }

    const bool own = (lev == 0) || has_dedicated_init_file(lev);
    const std::string from = !restart_chkfile.empty() ? "the checkpoint"
                           : (own ? "the initial file" : "the level below");

    EBALTypeCounts counts = ebal_type_counts(maps.soil, maps.veg_type_map, *land_flag_lev[lev][0]);
    ParallelDescriptor::ReduceLongSum(counts.soil.data(), static_cast<int>(counts.soil.size()));
    ParallelDescriptor::ReduceLongSum(counts.veg.data(), static_cast<int>(counts.veg.size()));

    const EBALTypeTables tables = make_ebal_type_tables();
    const auto list = [] (const auto& n, const auto& keep) -> std::string
    {
        std::string out;
        for (int c = 1; c < static_cast<int>(n.size()); ++c) {
            if (n[c] > 0 && keep(c)) {
                out += (out.empty() ? "" : ", ") + std::to_string(c) + ": " + std::to_string(n[c]);
            }
        }
        return out;
    };
    if (maps.soil) {
        const std::string bad = list(counts.soil, [&] (int c) { return !tables.soil[c].usable; });
        if (counts.soil[0] > 0 || !bad.empty()) {
            Abort("sim.radiativetransfer.ebal_soil_type_from_file = true: level " + std::to_string(lev) +
                  " has land columns (land mask >= 1) whose soil category from " + from +
                  " is not a LSM-MP STAS category with a field capacity above its wilting "
                  "point (1-19, not 14, water): " + std::to_string(counts.soil[0]) +
                  " column(s) outside 1-19" + (bad.empty() ? "" : "; category: columns " + bad) +
                  (!restart_chkfile.empty()
                   ? ". The checkpoint holds no category there; a checkpoint written without "
                     "SOILTYPE_0 holds none"
                   : ". The land mask and ISLTYP of the file disagree there"));
        }
        Print() << "ATMSIM::init_ebal_type_maps: level " << lev
                << ": sim.radiativetransfer.ebal_soil_type_from_file = true: the land columns take the "
                << "soil category of " << from << " (category: columns "
                << list(counts.soil, [] (int) { return true; }) << ") in place of "
                << "sim.radiativetransfer.ebal_soil_type = " << rc.ebal_soil_type
                << " for their surface humidity_in"
                << (rc.ebal_heat_capacity_from_soil_water ? ", their heat capacity" : "")
                << (rc.ebal_moisture_c1_from_soil ? ", their C1" : "")
                << "; the water columns, the water_budget_enabled"
                << (rc.ebal_heat_capacity_from_soil_water ? "" : ", the heat capacity")
                << " and the rough_len keep ebal_soil_type.\n";
    }
    if (maps.veg_type_map) {
        if (counts.veg[0] > 0) {
            Abort("sim.radiativetransfer.ebal_vegetation_type_from_file = true: level " +
                  std::to_string(lev) + " has " + std::to_string(counts.veg[0]) +
                  " land column(s) (land mask >= 1) whose land-use category from " + from +
                  " is not a LSM-MP MODIS category (1-20)");
        }
        Long bare = 0;
        for (int c = 1; c < EBALTypeTables::veg_row_count; ++c) {
            if (!tables.veg[c].canopy_present) { bare += counts.veg[c]; }
        }
        Print() << "ATMSIM::init_ebal_type_maps: level " << lev
                << ": sim.radiativetransfer.ebal_vegetation_type_from_file = true: the land columns take "
                << "the land-use category of " << from << " (category: columns "
                << list(counts.veg, [] (int) { return true; }) << ") in place of "
                << "sim.radiativetransfer.ebal_vegetation_type = " << rc.ebal_vegetation_type
                << " for their canopy_params; " << bare << " of them have no veg_type_map (13, 15, 16, 17, 20) and "
                << "are bare ground. sim.radiativetransfer.ebal_vegetation_fraction = "
                << rc.ebal_vegetation_fraction << " and ebal_leaf_area_index = "
                << rc.ebal_leaf_area_index
                << (rc.ebal_leaf_area_index_follows_date
                    ? " (at the start date; it follows the model date)" : "")
                << " stay one value for the canopy_present columns; the "
                << "rough_len keeps ebal_vegetation_type unless sim.most.roughness_type_land = "
                << "vegetation_table.\n";
    }
    if (!ebal_runs_on(lev)) {
        Print() << "NOTE: level " << lev << " takes its radiativetransfer from level " << lev-1
                << " and runs no ground balance (a box that does not start on the ground, "
                << "sim.ibebal.bldg_sweep, or a land-surface model): its surface "
                << "layer keeps its own "
                << "surface humidity_in, and the categories act on level " << lev-1 << " only.\n";
    }
}

MultiFab
ATMSIM::apply_ebal_roughness_map (int lev)
{
    if (m_SurfaceLayer.empty()) { return MultiFab{}; }
    SurfaceBoundary* sl = m_SurfaceLayer[Orientation::zlo()].get();
    if (!sl || !sl->rough_from_table()) { return MultiFab{}; }
    const EBALTypeMaps maps = ebal_type_maps(lev);
    if (!maps.veg_type_map || !maps.land_flag_map) {
        Abort(sl->input_namespace() + ".most.roughness_type_land = vegetation_table: level " +
              std::to_string(lev) +
              " holds no land-use categories or land mask");
    }
    MultiFab z0 = ebal_rough_map(*maps.veg_type_map, *maps.land_flag_map,
                                    solveConfig.radiationSettings.ebal_vegetation_fraction);
    sl->set_land_rough(lev, z0);
    return z0;
}

void
ATMSIM::set_sfc_layer_snow_z0 (int lev, bool restart_just_done)
{
    const RadiationChoice& rc = solveConfig.radiationSettings;
    if (!rc.ebal_radiation_selected() || !rc.ebal_snow_enable) { return; }
    const bool blend = rc.ebal_snow_roughness;
    if (!blend && !restart_just_done) { return; }
    SurfaceBoundary* sl = m_SurfaceLayer.empty() ? nullptr : m_SurfaceLayer[Orientation::zlo()].get();
    if (!sl) { return; }
    if (!m_ebal_surface_layer_checked) { validate_ebal_surface_layer(); }
    if (!blend && (sl->rough_from_table() || !sl->snow_rough_clash().empty())) {
        return;
    }
    const MultiFab* swe = land_relaxation_model.snow_swe_mass(lev);
    if (!swe) { return; }
    if (lev >= static_cast<int>(m_snow_z0_flags.size())) {
        m_snow_z0_flags.resize(lev + 1, 0);
    }
    if (!ebal_runs_on(lev)) {
        if (blend && !(m_snow_z0_flags[lev] & 1)) {
            Print() << "WARNING: sim.radiativetransfer.ebal_snow_roughness: level " << lev
                    << " takes its radiativetransfer from its parent and runs no ground balance (a "
                       "box that does not start on the ground, or "
                       "sim.ibebal.bldg_sweep), so it holds no snowfall_src and its surface "
                       "layer keeps the snowfall_src-free rough_len.\n";
            m_snow_z0_flags[lev] |= 1;
        }
        return;
    }
    if (blend && !(m_snow_z0_flags[lev] & 2)) {
        const MultiFab* ref_height = sl->get_ref_height(lev);
        if (ref_height) {
            const Real ref_height_min = ref_height->min(0);
            if (!(rc.ebal_snow_roughness_length_m < ref_height_min)) {
                Abort("sim.radiativetransfer.ebal_snow_roughness_length_m (" +
                      std::to_string(rc.ebal_snow_roughness_length_m) + " m) must be below " +
                      sl->input_namespace() + ".most.ref_height (or the first cell center), " +
                      std::to_string(ref_height_min) + " m at its lowest on level " +
                      std::to_string(lev));
            }
        }
        m_snow_z0_flags[lev] |= 2;
    }

    MultiFab z0(swe->boxArray(), swe->DistributionMap(), 1, 0);
    if (sl->rough_from_table()) {
        const EBALTypeMaps maps = ebal_type_maps(lev);
        if (!maps.veg_type_map || !maps.land_flag_map) {
            Abort("sim.radiativetransfer.ebal_snow_roughness = true with " + sl->input_namespace() +
                  ".most.roughness_type_land = "
                  "vegetation_table: level " + std::to_string(lev) +
                  " holds no land-use categories or land mask");
        }
        const MultiFab map = ebal_rough_map(*maps.veg_type_map, *maps.land_flag_map,
                                               rc.ebal_vegetation_fraction);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            map.boxArray() == z0.boxArray() && map.DistributionMap() == z0.DistributionMap(),
            "ATMSIM::set_sfc_layer_snow_z0: the land-use rough_len map and the snowfall_src "
            "are on different grids");
        MultiFab::Copy(z0, map, 0, 0, 1, 0);
    } else {
        const Real rough_land = sl->rough_len();
        const iMultiFab* land_flag_map = land_flag_lev[lev].empty() ? nullptr : land_flag_lev[lev][0].get();
        ebal_assert_surface_mask_layout(land_flag_map, z0, "ATMSIM::set_sfc_layer_snow_z0");
        for (MFIter mfi(z0, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const Array4<Real> z = z0.array(mfi);
            const EBALLandMaskView mask = ebal_surface_mask_view(land_flag_map, mfi);
            ParallelFor(mfi.tilebox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                z(i, j, k) = mask.water(i, j) ? Real(-1.0) : rough_land;
            });
        }
    }
    if (blend) { land_relaxation_model.adjust_z0_for_snow_cover(lev, z0, rc); }
    sl->set_land_rough(lev, z0);
}

void
ATMSIM::init_ebal_roughness_map (int lev)
{
    if (m_SurfaceLayer.empty()) { return; }
    SurfaceBoundary* sl = m_SurfaceLayer[Orientation::zlo()].get();
    if (!sl || !sl->rough_from_table()) { return; }
    const std::string input = sl->input_namespace() + ".most.roughness_type_land = vegetation_table";
    if (solveConfig.radiation_type != RadiationKind::BiStream ||
        !solveConfig.radiationSettings.ebal_vegetation_type_from_file) {
        Abort(input + " needs sim.radiation_model = BiStream and "
              "sim.radiativetransfer.ebal_vegetation_type_from_file = true: the rough_len is that of "
              "each column's land-use category (IVGTYP)");
    }
    const Real vegetated_area_fraction = solveConfig.radiationSettings.ebal_vegetation_fraction;
    const MultiFab z0 = apply_ebal_roughness_map(lev);

    Real rough_min = std::numeric_limits<Real>::max();
    Real rough_max = -std::numeric_limits<Real>::max();
    {
        ReduceOps<ReduceOpMin, ReduceOpMax> reduce_op;
        ReduceData<Real, Real> reduce_data(reduce_op);
        using ReduceTuple = typename decltype(reduce_data)::Type;
        for (MFIter mfi(z0, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const auto a = z0.const_array(mfi);
            reduce_op.eval(mfi.tilebox(), reduce_data,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept -> ReduceTuple
            {
                const Real v = a(i, j, k);
                return (v > Real(0.0)) ? ReduceTuple{v, v}
                                       : ReduceTuple{std::numeric_limits<Real>::max(),
                                                     -std::numeric_limits<Real>::max()};
            });
        }
        const ReduceTuple r = reduce_data.value(reduce_op);
        rough_min = amrex::get<0>(r);
        rough_max = amrex::get<1>(r);
    }
    ParallelDescriptor::ReduceRealMin(rough_min);
    ParallelDescriptor::ReduceRealMax(rough_max);
    Print() << "ATMSIM::init_ebal_roughness_map: level " << lev << ": " << input
            << ": the land columns take the rough_len of their land-use category (LSM-MP "
            << "Z0MVT and Z0SOIL, ebal_vegetation_fraction = " << vegetated_area_fraction << "): ";
    if (rough_max > Real(0.0)) {
        Print() << rough_min << " m to " << rough_max << " m";
    } else {
        Print() << "no land column";
    }
    Print() << "; the water columns keep the sea rough_len.\n";
}

void
ATMSIM::init_ebal_t_deep_from_file (int lev)
{
    const RadiationChoice& rc = solveConfig.radiationSettings;
    if (!rc.ebal_init_t_deep_from_file) { return; }
    if (lev > 0) {
        if (!has_dedicated_init_file(lev)) { return; }
        if (!ebal_runs_on(lev)) { return; }
    }

    if (solveConfig.land_model_type != LandModelScheme::None ||
        solveConfig.urban_model_type != BuiltUpType::None) {
        Abort("sim.radiativetransfer.ebal_init_t_deep_from_file = true cannot be used with a "
              "land-surface, urban_module or surface model: it owns the surface temperature, and the "
              "two-stream balance does not restore its skin_surf toward the deep temperature then");
    }
    const MultiFab* tmn = meso_surface_fields.get(lev, MesoSurfaceFields::Field::TMN);
    if (!tmn) {
        Abort("sim.radiativetransfer.ebal_init_t_deep_from_file = true: the initial file of level " +
              std::to_string(lev) + " gave no usable TMN. It needs sim.startup_mode = MESOInput "
              "with TMN in the file, on every column of the level and inside the range the "
              "reader accepts (see the reader's report above)");
    }
    MultiFab* t_subsoil = land_relaxation_model.ebal_t_subsoil_state(lev);
    if (!t_subsoil) {
        Abort("sim.radiativetransfer.ebal_init_t_deep_from_file = true: the two-stream balance has no "
              "deep temperature at level " + std::to_string(lev));
    }
    const iMultiFab* land_flag = land_flag_lev[lev].empty() ? nullptr : land_flag_lev[lev][0].get();

    EBALSkinInitReport report = ebal_init_skin_from_file(*t_subsoil, *tmn, land_flag,
                                                       rc.ebal_prognostic_t_min_k,
                                                       rc.ebal_prognostic_t_max_k);
    ParallelDescriptor::ReduceLongSum({report.set_count, report.refused_count});
    ParallelDescriptor::ReduceRealMin(report.temp_min);
    ParallelDescriptor::ReduceRealMax(report.t_exit_top);
    if (report.refused_count > 0) {
        Abort("sim.radiativetransfer.ebal_init_t_deep_from_file = true: at level " + std::to_string(lev) +
              " the TMN of the initial file is not finite or lies outside "
              "[sim.radiativetransfer.ebal_prognostic_t_min_k, sim.radiativetransfer.ebal_prognostic_t_max_k] = [" +
              std::to_string(rc.ebal_prognostic_t_min_k) + ", " +
              std::to_string(rc.ebal_prognostic_t_max_k) + "] K on " +
              std::to_string(report.refused_count) + " land column(s)");
    }
    t_subsoil->FillBoundary(geom[lev].periodicity());

    Print() << "ATMSIM::init_ebal_t_deep_from_file: level " << lev << ": the deep temperature of "
            << report.set_count << " land column(s) is the TMN of the initial file";
    if (report.set_count > 0) {
        Print() << " (" << report.temp_min << " K to " << report.t_exit_top << " K)";
    }
    if (lev == 0) {
        Print() << "; water columns keep sim.radiativetransfer.ebal_t_deep_default = "
                << rc.ebal_t_deep_default << " K.";
    } else {
        Print() << "; water columns keep what level " << lev-1 << " gave them.";
    }
    if (rc.ebal_deep_prognostic_enable) {
        Print() << " It is the first value of the deep reservoir, which evolves.\n";
    } else {
        Print() << " The balance does not evolve it.\n";
    }
}

void
ATMSIM::init_ebal_soil_moisture_from_file (int lev)
{
    const RadiationChoice& rc = solveConfig.radiationSettings;
    if (!rc.ebal_init_soil_moisture_from_file) { return; }
    const std::string input = "sim.radiativetransfer.ebal_init_soil_moisture_from_file = true";
    if (lev > 0) {
        if (!has_dedicated_init_file(lev)) { return; }
        if (!ebal_runs_on(lev)) { return; }
    }

    if (solveConfig.land_model_type != LandModelScheme::None ||
        solveConfig.urban_model_type != BuiltUpType::None) {
        Abort(input + " cannot be used with a land-surface, urban_module or surface model: it owns "
              "the surface, and the two-stream balance does not advance its soil water then");
    }
    const MultiFab* soil_moist_mf = meso_surface_fields.get(lev, MesoSurfaceFields::Field::SOIL_MOIST);
    if (!soil_moist_mf) {
        Abort(input + ": the initial file of level " + std::to_string(lev) +
              " gave no usable SOIL_MOIST. It needs sim.startup_mode = MESOInput with SOIL_MOIST in the "
              "file, on every column of the level and inside the range the reader accepts "
              "(see the reader's report above)");
    }
    const Vector<Real>& dzs = meso_surface_fields.layer_width(lev);
    if (dzs.empty()) {
        Abort(input + ": the initial file of level " + std::to_string(lev) +
              " gave no usable DZS (the soil layer thicknesses), which the means of SOIL_MOIST "
              "over the depths of the balance need (see the reader's report above)");
    }
    if (static_cast<int>(dzs.size()) != soil_moist_mf->nComp()) {
        Abort(input + ": at level " + std::to_string(lev) + " DZS has " +
              std::to_string(dzs.size()) + " layer(s) and SOIL_MOIST " +
              std::to_string(soil_moist_mf->nComp()));
    }
    MultiFab* q_topsoil = land_relaxation_model.ebal_q_topsoil_state(lev);
    MultiFab* q_subsoil = land_relaxation_model.ebal_q_subsoil_state(lev);
    if (!q_topsoil || !q_subsoil) {
        Abort(input + ": the two-stream balance has no soil water at level " +
              std::to_string(lev));
    }

    Real soil_total_depth = Real(0.0);
    for (const Real dz : dzs) { soil_total_depth += dz; }
    Vector<Real> w_topsoil;
    Vector<Real> w_subsoil;
    if (!ebal_soil_layer_weights(dzs, rc.ebal_moisture_layer_depth_m, w_topsoil) ||
        !ebal_soil_layer_weights(dzs, rc.ebal_deep_layer_depth_m, w_subsoil)) {
        Abort(input + ": at level " + std::to_string(lev) + " the soil layers of the initial "
              "file (DZS, " + std::to_string(dzs.size()) + " layer(s), " +
              std::to_string(soil_total_depth) + " m in all) must each be finite and > 0 and "
              "together reach sim.radiativetransfer.ebal_deep_layer_depth_m = " +
              std::to_string(rc.ebal_deep_layer_depth_m) + " m (and "
              "sim.radiativetransfer.ebal_moisture_layer_depth_m = " +
              std::to_string(rc.ebal_moisture_layer_depth_m) + " m)");
    }

    const Real q_lo = rc.ebal_prognostic_q_min;
    const bool pore_capped = rc.ebal_soil_porosity > Real(0.0);
    const Real q_hi = pore_capped ? std::min(rc.ebal_prognostic_q_max, rc.ebal_soil_porosity)
                               : rc.ebal_prognostic_q_max;
    const iMultiFab* land_flag = land_flag_lev[lev].empty() ? nullptr : land_flag_lev[lev][0].get();

    EBALSoilInitReport r_topsoil = ebal_init_soil_moisture_from_file(*q_topsoil, *soil_moist_mf, w_topsoil, land_flag,
                                                               q_lo, q_hi);
    EBALSoilInitReport r_subsoil = ebal_init_soil_moisture_from_file(*q_subsoil, *soil_moist_mf, w_subsoil, land_flag,
                                                                q_lo, q_hi);
    ParallelDescriptor::ReduceLongSum({r_topsoil.set_count, r_topsoil.refused_count,
                                       r_subsoil.set_count, r_subsoil.refused_count});
    ParallelDescriptor::ReduceRealMin({r_topsoil.q_min, r_subsoil.q_min});
    ParallelDescriptor::ReduceRealMax({r_topsoil.q_max, r_subsoil.q_max,
                                       r_topsoil.refused_moisture_max, r_subsoil.refused_moisture_max});
    if (r_topsoil.refused_count > 0 || r_subsoil.refused_count > 0) {
        const Real q_rejected = std::max(r_topsoil.refused_moisture_max, r_subsoil.refused_moisture_max);
        Abort(input + ": at level " + std::to_string(lev) + " the mean of the initial file's "
              "SOIL_MOIST is not finite or lies outside [sim.radiativetransfer.ebal_prognostic_q_min, " +
              (pore_capped ? "min(sim.radiativetransfer.ebal_prognostic_q_max, the pore_capped)"
                        : "sim.radiativetransfer.ebal_prognostic_q_max") + "] = [" +
              std::to_string(q_lo) + ", " + std::to_string(q_hi) + "] m3/m3 on " +
              std::to_string(r_topsoil.refused_count) + " land column(s) over the top " +
              std::to_string(rc.ebal_moisture_layer_depth_m) + " m and on " +
              std::to_string(r_subsoil.refused_count) + " over the top " +
              std::to_string(rc.ebal_deep_layer_depth_m) + " m" +
              (q_rejected > q_hi ? "; the largest such mean is " + std::to_string(q_rejected) +
                                  " m3/m3" : std::string()) +
              (pore_capped && q_rejected > q_hi
                   ? ". The pore_capped (sim.radiativetransfer.ebal_soil_porosity, or MAXSMC of "
                     "sim.radiativetransfer.ebal_soil_type) is one value for the domain: give one "
                     "at or above the file's largest mean, or run without the water_budget_enabled"
                   : std::string()));
    }
    q_topsoil->FillBoundary(geom[lev].periodicity());
    q_subsoil->FillBoundary(geom[lev].periodicity());

    Print() << "ATMSIM::init_ebal_soil_moisture_from_file: level " << lev << ": the soil water of "
            << r_topsoil.set_count << " land column(s) is the mean of the initial file's SOIL_MOIST over "
            << "the top " << rc.ebal_moisture_layer_depth_m << " m for q_s";
    if (r_topsoil.set_count > 0) { Print() << " (" << r_topsoil.q_min << " to " << r_topsoil.q_max << " m3/m3)"; }
    Print() << " and over the top " << rc.ebal_deep_layer_depth_m << " m for q_subsoil";
    if (r_subsoil.set_count > 0) {
        Print() << " (" << r_subsoil.q_min << " to " << r_subsoil.q_max << " m3/m3)";
    }
    if (lev == 0) {
        Print() << "; water columns keep sim.radiativetransfer.ebal_q_surface_default = "
                << rc.ebal_q_surface_default << " and ebal_q_deep_default = "
                << rc.ebal_q_deep_default << ".";
    } else {
        Print() << "; water columns keep what level " << lev-1 << " gave them.";
    }
    if (rc.ebal_deep_prognostic_enable) {
        Print() << " q_subsoil is the first value of the deep reservoir.\n";
    } else {
        Print() << " q_subsoil holds its value in each column; q_s relaxes toward it.\n";
    }

    const EBALTypeMaps kind_maps = ebal_type_maps(lev);
    if (kind_maps.soil) {
        EBALAbovePorosity above = ebal_above_porosity(*q_topsoil, *kind_maps.soil, land_flag);
        ParallelDescriptor::ReduceLongSum(above.map_col_total);
        ParallelDescriptor::ReduceRealMax(above.peak_excess);
        if (above.map_col_total > 0) {
            Print() << "NOTE: sim.radiativetransfer.ebal_soil_type_from_file = true: at level " << lev
                    << " q_s starts above the pore_capped (MAXSMC) of the column's own soil "
                    << "category on " << above.map_col_total << " land column(s), by up to "
                    << above.peak_excess << " m3/m3. Their surface humidity_in is that of "
                    << "reached_saturation soil until q_s falls below it; the water_budget_enabled keeps the "
                    << "pore_capped of sim.radiativetransfer.ebal_soil_type.\n";
        }
    }
}
