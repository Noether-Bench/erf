#include <AtmSim_ForceRestoreLand.H>
#include <AtmSim_ForceRestoreLSMFields.H>
#include <AtmSim_Constants.H>
#include <ATMSIM_RestartFieldLoader.H>
#include <ATMSIM_SimplifiedEBAL.H>
#include <ATMSIM_SurfaceWetness.H>
#include <ATMSIM_EBALTurbulentFlux.H>
#include <ATMSIM_EBALLandMask.H>
#include <AMReX_VisMF.H>
#include <AMReX_PlotFileUtil.H>
#include <AMReX_Utility.H>
#include <AMReX_Print.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Gpu.H>
#include <cmath>
#include <limits>
#include <string>

using namespace amrex;

namespace {
void
require_footprint_grid (const MultiFab* footprint, const FabArrayBase& field, const char* who)
{
    if (footprint == nullptr) { return; }
    if (footprint->boxArray() != field.boxArray() ||
        footprint->DistributionMap() != field.DistributionMap()) {
        Abort(std::string(who) + ": the building footprints are not on the level's 2D grids");
    }
}
}


void
LandEbalModel::resize (int nlevs_max, const RadiationChoice& radiation_options)
{
    m_radiation_options = &radiation_options;
    m_shortwave_albedo.resize(nlevs_max);
    m_longwave_emissivity.resize(nlevs_max);
    m_surface_temperature.resize(nlevs_max);
    m_shortwave_net_flux.resize(nlevs_max);
    m_longwave_net_flux.resize(nlevs_max);
    m_sensible_heat_flux.resize(nlevs_max);
    m_latent_heat_flux.resize(nlevs_max);
    m_ground_heat_flux.resize(nlevs_max);
    m_relaxation_flux.resize(nlevs_max);
    m_soil_coeff.resize(nlevs_max);
    m_soil_moisture_terms.resize(nlevs_max);
    m_ground_evap_fraction.resize(nlevs_max);
    m_moist_coeff_noted.resize(nlevs_max, 0);
    m_moist_coeff_ready.resize(nlevs_max, 0);
    m_evap_fraction_formed.resize(nlevs_max, 0);
    m_canopy_foliage.resize(nlevs_max, std::numeric_limits<Real>::quiet_NaN());
    m_canopy_foliage_time.resize(nlevs_max, std::numeric_limits<double>::quiet_NaN());
    m_surface_moisture.resize(nlevs_max);
    m_deep_temperature.resize(nlevs_max);
    m_deep_moisture.resize(nlevs_max);
    m_soil_water_state.resize(nlevs_max);
    m_restart_shortwave_flux.resize(nlevs_max);
    m_surface_down.resize(nlevs_max);
    m_surface_down_set.resize(nlevs_max, 0);
    m_ebal_updated.resize(nlevs_max, 0);
    m_precip_forcing.resize(nlevs_max);
    m_water_budget.resize(nlevs_max);
    m_snowpack.resize(nlevs_max);
    m_frozen_soil.resize(nlevs_max);
}

void
LandEbalModel::allocate_level_flags (int lev,
                                const RadiationChoice& radiation_options,
                                const BoxArray& ba2d,
                                const DistributionMapping& dm)
{
    m_radiation_options = &radiation_options;
    if (!active()) { return; }

    const IntVect surface_ghosts{1,1,0};
    m_shortwave_albedo[lev]   = std::make_unique<MultiFab>(ba2d, dm, 1, surface_ghosts);
    m_longwave_emissivity[lev] = std::make_unique<MultiFab>(ba2d, dm, 1, surface_ghosts);
    m_surface_temperature[lev]    = std::make_unique<MultiFab>(ba2d, dm, 1, surface_ghosts);
    m_shortwave_albedo[lev]->setVal(radiation_options.surface_albedo_shortwave);
    m_longwave_emissivity[lev]->setVal(radiation_options.surface_emissivity_longwave);
    m_surface_temperature[lev]->setVal(radiation_options.water_skin_temp);

    m_shortwave_net_flux[lev] = std::make_unique<MultiFab>(ba2d, dm, 1, surface_ghosts);
    m_longwave_net_flux[lev] = std::make_unique<MultiFab>(ba2d, dm, 1, surface_ghosts);
    m_sensible_heat_flux[lev]     = std::make_unique<MultiFab>(ba2d, dm, 1, surface_ghosts);
    m_latent_heat_flux[lev]      = std::make_unique<MultiFab>(ba2d, dm, 1, surface_ghosts);
    m_ground_heat_flux[lev]  = std::make_unique<MultiFab>(ba2d, dm, 1, surface_ghosts);
    m_relaxation_flux[lev] = std::make_unique<MultiFab>(ba2d, dm, 1, 0);
    m_surface_moisture[lev]       = std::make_unique<MultiFab>(ba2d, dm, 1, surface_ghosts);
    m_deep_temperature[lev]      = std::make_unique<MultiFab>(ba2d, dm, 1, surface_ghosts);
    m_deep_moisture[lev]      = std::make_unique<MultiFab>(ba2d, dm, 1, surface_ghosts);
    m_shortwave_net_flux[lev]->setVal(radiation_options.ebal_shortwave_flux_default);
    m_longwave_net_flux[lev]->setVal(radiation_options.ebal_longwave_flux_default);
    m_sensible_heat_flux[lev]->setVal(radiation_options.ebal_sensible_default);
    m_latent_heat_flux[lev]->setVal(radiation_options.ebal_latent_default);
    m_ground_heat_flux[lev]->setVal(radiation_options.ebal_ground_flux_default);
    m_relaxation_flux[lev]->setVal(Real(0.0));
    m_surface_moisture[lev]->setVal(radiation_options.ebal_q_surface_default);
    m_deep_temperature[lev]->setVal(radiation_options.ebal_t_deep_default);
    m_deep_moisture[lev]->setVal(radiation_options.ebal_q_deep_default);
    if (radiation_options.ebal_surface_layer_uses_moisture) {
        m_soil_water_state[lev] = std::make_unique<MultiFab>(ba2d, dm,
                                                     atmsim_surface_moisture::MoistFieldCount, surface_ghosts);
        m_soil_water_state[lev]->setVal(0.0);
    } else {
        m_soil_water_state[lev].reset();
    }
    if (radiation_options.ebal_heat_capacity_from_soil_water) {
        if (!m_surface_type_tables) {
            m_surface_type_tables = std::make_unique<EBALTypeTablesOnDevice>();
        }
        m_soil_coeff[lev] = std::make_unique<MultiFab>(ba2d, dm, 1, 0);
    } else {
        m_soil_coeff[lev].reset();
    }
    if (radiation_options.ebal_moisture_c1_from_soil) {
        if (!m_surface_type_tables) {
            m_surface_type_tables = std::make_unique<EBALTypeTablesOnDevice>();
        }
        m_soil_moisture_terms[lev] = std::make_unique<MultiFab>(ba2d, dm, EbalMoistureCurve::MoistFieldCount, 0);
    } else {
        m_soil_moisture_terms[lev].reset();
    }
    if (lev < static_cast<int>(m_moist_coeff_ready.size())) { m_moist_coeff_ready[lev] = 0; }
    if (lev < static_cast<int>(m_moist_coeff_noted.size())) { m_moist_coeff_noted[lev] = 0; }
    if (radiation_options.ebal_moisture_c1_from_soil && radiation_options.ebal_surface_layer_uses_moisture) {
        m_ground_evap_fraction[lev] = std::make_unique<MultiFab>(ba2d, dm, 1, 0);
        m_ground_evap_fraction[lev]->setVal(Real(1.0));
    } else {
        m_ground_evap_fraction[lev].reset();
    }
    if (lev < static_cast<int>(m_evap_fraction_formed.size())) { m_evap_fraction_formed[lev] = 0; }
    {
        double t = std::numeric_limits<double>::quiet_NaN();
        if (lev > 0 && lev - 1 < static_cast<int>(m_canopy_foliage_time.size())) { t = m_canopy_foliage_time[lev - 1]; }
        if (lev == 0) { t = m_canopy_foliage_time[0]; }
        if (!std::isnan(t)) {
            set_model_clock(lev, t);
        } else {
            m_canopy_foliage[lev] = radiation_options.ebal_leaf_area_index;
        }
    }
    m_restart_shortwave_flux[lev].reset();
    m_precip_forcing.allocate_level_flags(lev, radiation_options, ba2d, dm);
    m_water_budget.allocate_level_flags(lev, radiation_options, ba2d, dm, surface_ghosts);
    m_snowpack.allocate_level_flags(lev, radiation_options, ba2d, dm, surface_ghosts);
    m_frozen_soil.allocate_level_flags(lev, radiation_options, ba2d, dm, surface_ghosts);

    if (radiation_options.ebal_prognostic_enable && radiation_options.ebal_use_radiation_fluxes) {
        m_surface_down[lev] = std::make_unique<MultiFab>(ba2d, dm, SURFACE_DOWN_COUNT, surface_ghosts);
        m_surface_down[lev]->setVal(0.0);
    } else {
        m_surface_down[lev].reset();
    }
    m_surface_down_set[lev] = 0;
    m_ebal_updated[lev] = 0;
}

void
LandEbalModel::populate_surface_forcing (int lev,
                                LandModelHost& lsm,
                                const Vector<const MultiFab*>& radiation_input_fields,
                                bool multilayer_land_active,
                                bool shortwave_from_radiation,
                                bool longwave_from_radiation,
                                const MultiFab* surface_sensible_flux,
                                const MultiFab* surface_latent_flux,
                                int surface_level_index,
                                const EBALSurfaceMaps& surface_map_set,
                                const MultiFab* footprint,
                                const iMultiFab* land_flag_map)
{
    if (!active()) { return; }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(defined(lev),
        "LandEbalModel::populate_surface_forcing called on a level allocate_level_flags has not built");
    const RadiationChoice& radiation_options = *m_radiation_options;
    using namespace soil_relax_land;

    copy_or_default(m_shortwave_albedo[lev].get(), lsm, lev, albedo_field_name, radiation_options.surface_albedo_shortwave);
    if (surface_map_set.shortwave_refl) {
        ebal_apply_surface_map(*m_shortwave_albedo[lev], *surface_map_set.shortwave_refl, "shortwave_refl");
    }
    if (radiation_options.ebal_snow_enable && m_snowpack.defined(lev)) {
        if ((multilayer_land_active && has_land_field(lsm, lev, albedo_field_name)) ||
            (radiation_input_fields.size() > 2 && radiation_input_fields[2] != nullptr)) {
            amrex::Abort("sim.radiativetransfer.ebal_snow_enable acts on the two-stream surface "
                         "shortwave_refl, but a land-surface model supplies the shortwave_refl here; turn "
                         "it off with a land-surface model");
        }
        const bool masking = radiation_options.ebal_snow_canopy_masking;
        m_snowpack.fill_albedo(lev, *m_shortwave_albedo[lev], RelaxSnow::params(radiation_options),
                            footprint, land_flag_map, masking ? m_soil_water_state[lev].get() : nullptr,
                            atmsim_surface_moisture::VegCover,
                            atmsim_surface_moisture::FoliageRoughness);
    }
    copy_or_default(m_longwave_emissivity[lev].get(), lsm, lev, "sfc_emis", radiation_options.surface_emissivity_longwave);
    if (surface_map_set.emit_factor) {
        ebal_apply_surface_map(*m_longwave_emissivity[lev], *surface_map_set.emit_factor, "emit_factor");
    }

    if (!radiation_options.ebal_prognostic_enable) {
        copy_or_default(m_surface_temperature[lev].get(), lsm, lev, "t_sfc_mf", radiation_options.water_skin_temp);
    }

    if (!shortwave_from_radiation) {
        copy_or_default(m_shortwave_net_flux[lev].get(), lsm, lev, "sav",
                     radiation_options.ebal_shortwave_flux_default, 1.0, "sag");
    }
    if (!longwave_from_radiation) {
        copy_or_default(m_longwave_net_flux[lev].get(), lsm, lev, "fira",
                     radiation_options.ebal_longwave_flux_default, -1.0);
    }
    fill_ebal_turbulent_flux(*m_sensible_heat_flux[lev], EBALTurbulentFlux::TempFlux,
                            field(lsm, lev, "hfx"), surface_sensible_flux, surface_level_index,
                            radiation_options.ebal_turbulent_flux_source,
                            radiation_options.ebal_sensible_default);
    fill_ebal_turbulent_flux(*m_latent_heat_flux[lev], EBALTurbulentFlux::VaporFlux,
                            field(lsm, lev, "lh"), surface_latent_flux, surface_level_index,
                            radiation_options.ebal_turbulent_flux_source,
                            radiation_options.ebal_latent_default);
    copy_or_default(m_ground_heat_flux[lev].get(), lsm, lev, "soil_heat_flux", radiation_options.ebal_ground_flux_default);

    if (!radiation_options.ebal_prognostic_enable) {
        copy_or_default(m_surface_moisture[lev].get(), lsm, lev, "lsmmp_water_vapor_mixing_ratio_2m_vegetated", radiation_options.ebal_q_surface_default);
    }
    if (!ebal_deep_temperature_is_state()) {
        m_deep_temperature[lev]->setVal(radiation_options.ebal_t_deep_default);
    }
    if (!ebal_deep_moisture_is_state()) {
        m_deep_moisture[lev]->setVal(radiation_options.ebal_q_deep_default);
    }
}

LandEbalModel::Residual
LandEbalModel::residual (int lev, const MultiFab* footprint, const iMultiFab* land_flag_map) const
{
    Residual out;
    if (!defined(lev)) { return out; }
    ebal_assert_surface_mask_layout(land_flag_map, *m_shortwave_net_flux[lev], "LandEbalModel::residual");
    require_footprint_grid(footprint, *m_shortwave_net_flux[lev], "LandEbalModel::residual");
    ReduceOps<ReduceOpSum, ReduceOpMax, ReduceOpSum> ebal_reduce_ops;
    ReduceData<amrex::Real, amrex::Real, amrex::Long> ebal_reduce_data(ebal_reduce_ops);
    using EbalReduceTuple = typename decltype(ebal_reduce_data)::Type;

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(*m_shortwave_net_flux[lev], TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        const auto& lo = bx.loVect();
        const auto& hi = bx.hiVect();
        Box plane_box(IntVect(lo[0], lo[1], 0), IntVect(hi[0], hi[1], 0));

        Array4<const amrex::Real> solar_flux_arr = m_shortwave_net_flux[lev]->const_array(mfi);
        Array4<const amrex::Real> thermal_flux_arr = m_longwave_net_flux[lev]->const_array(mfi);
        Array4<const amrex::Real> sensible_flux_arr = m_sensible_heat_flux[lev]->const_array(mfi);
        Array4<const amrex::Real> evap_arr = m_latent_heat_flux[lev]->const_array(mfi);
        Array4<const amrex::Real> ground_flux_arr = m_ground_heat_flux[lev]->const_array(mfi);
        const bool has_footprint_mask = (footprint != nullptr);
        Array4<const amrex::Real> cover_fraction_arr;
        if (has_footprint_mask) { cover_fraction_arr = footprint->const_array(mfi); }
        const EBALLandMaskView land_flag = ebal_surface_mask_view(land_flag_map, mfi);

        ebal_reduce_ops.eval(plane_box, ebal_reduce_data,
            [=] AMREX_GPU_DEVICE (int i, int j, int  ) -> EbalReduceTuple {
                if ((has_footprint_mask && cover_fraction_arr(i, j, 0) > amrex::Real(0.5)) ||
                    land_flag.water(i, j)) {
                    return {amrex::Real(0.0), amrex::Real(0.0), amrex::Long(0)};
                }
                amrex::Real solar_net = solar_flux_arr(i, j, 0);
                amrex::Real thermal_net = thermal_flux_arr(i, j, 0);
                amrex::Real hfx = sensible_flux_arr(i, j, 0);
                amrex::Real lh = evap_arr(i, j, 0);
                amrex::Real soil_heat_flux = ground_flux_arr(i, j, 0);

                amrex::Real res = diagnose_ebal_residual(solar_net, thermal_net, hfx, lh, soil_heat_flux);

                return {res, std::abs(res), amrex::Long(1)};
            }
        );
    }

    auto ebal_reduce_tuple = ebal_reduce_data.value(ebal_reduce_ops);
    out.sum = amrex::get<0>(ebal_reduce_tuple);
    out.max = std::max(out.max, amrex::get<1>(ebal_reduce_tuple));
    out.columns = amrex::get<2>(ebal_reduce_tuple);
    ParallelDescriptor::ReduceRealSum(out.sum);
    ParallelDescriptor::ReduceRealMax(out.max);
    ParallelDescriptor::ReduceLongSum(out.columns);
    return out;
}

bool
LandEbalModel::fill_soil_heat_flux (int lev, MultiFab& dst, int dst_comp) const
{
    if (!defined(lev)) { return false; }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        dst.boxArray() == m_ground_heat_flux[lev]->boxArray() &&
        dst.DistributionMap() == m_ground_heat_flux[lev]->DistributionMap(),
        "LandEbalModel::fill_soil_heat_flux: the destination is not on the level's 2D grids");
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(dst, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        const Array4<Real> out = dst.array(mfi);
        const Array4<const Real> g = m_ground_heat_flux[lev]->const_array(mfi);
        const Array4<const Real> r = m_relaxation_flux[lev]->const_array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            out(i, j, k, dst_comp) = g(i, j, 0) + r(i, j, 0);
        });
    }
    return true;
}

bool
LandEbalModel::fill_sfc_heat_capacity (int lev, MultiFab& dst, int dst_comp,
                                              const MultiFab* footprint,
                                              const iMultiFab* land_flag_map) const
{
    if (!defined(lev) || !ebal_prognostic_active()) { return false; }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        dst.boxArray() == m_deep_moisture[lev]->boxArray() &&
        dst.DistributionMap() == m_deep_moisture[lev]->DistributionMap(),
        "LandEbalModel::fill_sfc_heat_capacity: the destination is not on the level's 2D grids");
    ebal_assert_surface_mask_layout(land_flag_map, dst, "LandEbalModel::fill_sfc_heat_capacity");
    require_footprint_grid(footprint, dst, "LandEbalModel::fill_sfc_heat_capacity");
    const RadiationChoice& rc = *m_radiation_options;
    const bool use_soil_params = rc.ebal_heat_capacity_from_soil_water;
    const LandSoilParams* soil = use_soil_params ? soil_category_params(rc.ebal_soil_type) : nullptr;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!use_soil_params || (soil != nullptr && m_surface_type_tables != nullptr),
        "LandEbalModel::fill_sfc_heat_capacity: no soil category or no category tables");
    const Real fixed_heat_cap = rc.ebal_surface_heat_capacity;
    const Real max_soil_water = use_soil_params ? soil->max_soil_water : Real(0.0);
    const Real quartz_frac = use_soil_params ? soil->quartz_frac : Real(0.0);
    const Real solid_heat_cap = land_soil_heat_capacity;
    const Real tau = rc.ebal_restore_timescale_s;
    const EBALTypeMaps maps = (use_soil_params && rc.ebal_soil_type_from_file && m_type_map_provider)
                           ? m_type_map_provider(lev) : EBALTypeMaps{};
    const bool soil_map_on = (maps.soil != nullptr);
    const bool use_mask = soil_map_on && (maps.land_flag_map != nullptr);
    for (const iMultiFab* m : {maps.soil, use_mask ? maps.land_flag_map : nullptr}) {
        if (m && (m->boxArray() != dst.boxArray() || m->DistributionMap() != dst.DistributionMap())) {
            Abort("LandEbalModel::fill_sfc_heat_capacity: the soil categories or the land "
                  "mask of level " + std::to_string(lev) + " are not on the grids of the surface fields");
        }
    }
    const EBALTypeTables* const tables = use_soil_params ? m_surface_type_tables->data() : nullptr;
    const bool has_footprint_mask = (footprint != nullptr);
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(dst, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        const Array4<Real> out = dst.array(mfi);
        const Array4<const Real> q_subsoil = m_deep_moisture[lev]->const_array(mfi);
        const auto soil_idx_view = soil_map_on ? maps.soil->const_array(mfi) : Array4<const int>{};
        const auto mask_arr = use_mask ? maps.land_flag_map->const_array(mfi) : Array4<const int>{};
        const auto cover_fraction_arr = has_footprint_mask ? footprint->const_array(mfi) : Array4<const Real>{};
        const EBALLandMaskView land_flag = ebal_surface_mask_view(land_flag_map, mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            if ((has_footprint_mask && cover_fraction_arr(i, j, 0) > Real(0.5)) || land_flag.water(i, j)) {
                out(i, j, k, dst_comp) = Real(-999.0);
                return;
            }
            if (!use_soil_params) {
                out(i, j, k, dst_comp) = fixed_heat_cap;
                return;
            }
            Real cell_max_soil_water = max_soil_water;
            Real cell_quartz_frac = quartz_frac;
            if (soil_map_on && (!use_mask || mask_arr(i, j, k) >= 1)) {
                const EBALSoilColumnParams& sp = tables->soil_row_for(soil_idx_view(i, j, k));
                if (sp.usable) {
                    cell_max_soil_water = sp.max_soil_water;
                    cell_quartz_frac = sp.quartz_frac;
                }
            }
            out(i, j, k, dst_comp) = ebal_soil_surface_heat_capacity(q_subsoil(i, j, k), cell_max_soil_water,
                                                                    cell_quartz_frac, solid_heat_cap, tau);
        });
    }
    return true;
}

void
LandEbalModel::populate_moist_coeff_terms (int lev, MultiFab& dst) const
{
    const RadiationChoice& rc = *m_radiation_options;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        rc.ebal_moisture_c1_from_soil && defined(lev) &&
        dst.nComp() == EbalMoistureCurve::MoistFieldCount &&
        dst.boxArray() == m_surface_moisture[lev]->boxArray() &&
        dst.DistributionMap() == m_surface_moisture[lev]->DistributionMap(),
        "LandEbalModel::populate_moist_coeff_terms: no C1 from the soil, or the destination is "
        "not the C1 terms on the level's 2D grids");
    const LandSoilParams* soil = soil_category_params(rc.ebal_soil_type);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(soil != nullptr && m_surface_type_tables != nullptr,
        "LandEbalModel::populate_moist_coeff_terms: no soil category or no category tables");
    const Real max_soil_water = soil->max_soil_water;
    const Real wilt_mois_ref = soil->soil_wilt_limit;
    const Real bb = soil->bb;
    const Real storage_at_sat = ebal_soil_class_curve_sat(rc.ebal_soil_type);
    const Real d_s = rc.ebal_moisture_layer_depth_m;
    const EBALTypeMaps maps = (rc.ebal_soil_type_from_file && m_type_map_provider)
                           ? m_type_map_provider(lev) : EBALTypeMaps{};
    const bool soil_map_on = (maps.soil != nullptr);
    const bool use_mask = soil_map_on && (maps.land_flag_map != nullptr);
    for (const iMultiFab* m : {maps.soil, use_mask ? maps.land_flag_map : nullptr}) {
        if (m && (m->boxArray() != dst.boxArray() || m->DistributionMap() != dst.DistributionMap())) {
            Abort("LandEbalModel::populate_moist_coeff_terms: the soil categories or the land mask "
                  "of level " + std::to_string(lev) + " are not on the grids of the surface fields");
        }
    }
    const EBALTypeTables* const tables = m_surface_type_tables->data();
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(dst, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        const Array4<Real> out = dst.array(mfi);
        const auto soil_idx_view = soil_map_on ? maps.soil->const_array(mfi) : Array4<const int>{};
        const auto mask_arr = use_mask ? maps.land_flag_map->const_array(mfi) : Array4<const int>{};
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real cell_max_soil_water = max_soil_water, cell_wilt = wilt_mois_ref, cell_b_exp = bb, cell_storage_at_sat = storage_at_sat;
            if (soil_map_on && (!use_mask || mask_arr(i, j, k) >= 1)) {
                const EBALSoilColumnParams& sp = tables->soil_row_for(soil_idx_view(i, j, k));
                if (sp.usable) {
                    cell_max_soil_water = sp.max_soil_water;
                    cell_wilt = sp.wilt_mois_ref;
                    cell_b_exp = sp.bb;
                    cell_storage_at_sat = sp.storage_at_sat;
                }
            }
            const EbalMoistureCurve c = EbalMoistureCurve::from_soil_params(cell_max_soil_water, cell_wilt, cell_b_exp, cell_storage_at_sat, d_s);
            out(i, j, k, EbalMoistureCurve::K) = c.k;
            out(i, j, k, EbalMoistureCurve::N) = c.n;
            out(i, j, k, EbalMoistureCurve::WiltWater) = c.wilt_mois_val;
            out(i, j, k, EbalMoistureCurve::SatWater) = c.sat_content;
        });
    }
}

bool
LandEbalModel::fill_moisture_coeff (int lev, MultiFab& dst, int dst_comp,
                                    const MultiFab* footprint,
                                    const iMultiFab* land_flag_map) const
{
    if (!defined(lev) || !ebal_prognostic_active()) { return false; }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        dst.boxArray() == m_surface_moisture[lev]->boxArray() &&
        dst.DistributionMap() == m_surface_moisture[lev]->DistributionMap(),
        "LandEbalModel::fill_moisture_coeff: the destination is not on the level's 2D grids");
    ebal_assert_surface_mask_layout(land_flag_map, dst, "LandEbalModel::fill_moisture_coeff");
    require_footprint_grid(footprint, dst, "LandEbalModel::fill_moisture_coeff");
    const bool use_soil_params = m_radiation_options->ebal_moisture_c1_from_soil;
    std::unique_ptr<MultiFab> owned_terms_mf;
    const MultiFab* terms = nullptr;
    if (use_soil_params && m_moist_coeff_ready[lev]) {
        terms = m_soil_moisture_terms[lev].get();
    } else if (use_soil_params) {
        owned_terms_mf = std::make_unique<MultiFab>(dst.boxArray(), dst.DistributionMap(),
                                                 EbalMoistureCurve::MoistFieldCount, 0);
        populate_moist_coeff_terms(lev, *owned_terms_mf);
        terms = owned_terms_mf.get();
    }
    const bool has_footprint_mask = (footprint != nullptr);
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(dst, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        const Array4<Real> out = dst.array(mfi);
        const Array4<const Real> q_s = m_surface_moisture[lev]->const_array(mfi);
        const auto tstar_view = use_soil_params ? terms->const_array(mfi) : Array4<const Real>{};
        const auto cover_fraction_arr = has_footprint_mask ? footprint->const_array(mfi) : Array4<const Real>{};
        const EBALLandMaskView land_flag = ebal_surface_mask_view(land_flag_map, mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            if ((has_footprint_mask && cover_fraction_arr(i, j, 0) > Real(0.5)) || land_flag.water(i, j)) {
                out(i, j, k, dst_comp) = Real(-999.0);
                return;
            }
            out(i, j, k, dst_comp) = tstar_view ? EbalMoistureCurve::read_from_field(tstar_view, i, j, k).at(q_s(i, j, k))
                                           : Real(1.0);
        });
    }
    return true;
}

bool
LandEbalModel::fill_soil_evap_fraction (int lev, MultiFab& dst, int dst_comp,
                                                 const MultiFab* footprint,
                                                 const iMultiFab* land_flag_map) const
{
    if (!defined(lev) || lev >= static_cast<int>(m_ground_evap_fraction.size()) ||
        !m_ground_evap_fraction[lev]) { return false; }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        dst.boxArray() == m_ground_evap_fraction[lev]->boxArray() &&
        dst.DistributionMap() == m_ground_evap_fraction[lev]->DistributionMap(),
        "LandEbalModel::fill_soil_evap_fraction: the destination is not on the level's "
        "2D grids");
    ebal_assert_surface_mask_layout(land_flag_map, dst, "LandEbalModel::fill_soil_evap_fraction");
    require_footprint_grid(footprint, dst, "LandEbalModel::fill_soil_evap_fraction");
    const MultiFab& share = *m_ground_evap_fraction[lev];
    const bool formed = m_evap_fraction_formed[lev] != 0;
    const bool has_footprint_mask = (footprint != nullptr);
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(dst, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        const Array4<Real> out = dst.array(mfi);
        const auto s = share.const_array(mfi);
        const auto cover_fraction_arr = has_footprint_mask ? footprint->const_array(mfi) : Array4<const Real>{};
        const EBALLandMaskView land_flag = ebal_surface_mask_view(land_flag_map, mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const bool skip = (has_footprint_mask && cover_fraction_arr(i, j, 0) > Real(0.5)) || land_flag.water(i, j);
            out(i, j, k, dst_comp) = (skip || !formed) ? Real(-999.0) : s(i, j, k);
        });
    }
    return true;
}

MultiFab*
LandEbalModel::ebal_ground_evap_share (int lev) noexcept
{
    return (lev >= 0 && lev < static_cast<int>(m_ground_evap_fraction.size()))
           ? m_ground_evap_fraction[lev].get() : nullptr;
}

void
LandEbalModel::note_columns_without_moist_coeff (int lev, const iMultiFab* land_flag_map) const
{
    const RadiationChoice& rc = *m_radiation_options;
    if (!rc.ebal_soil_type_from_file || !m_type_map_provider || !m_surface_type_tables) { return; }
    const EBALTypeMaps maps = m_type_map_provider(lev);
    if (maps.soil == nullptr) { return; }
    const iMultiFab* mask = (maps.land_flag_map != nullptr) ? maps.land_flag_map : land_flag_map;
    if (mask && (mask->boxArray() != maps.soil->boxArray() ||
                 mask->DistributionMap() != maps.soil->DistributionMap())) { mask = nullptr; }
    const EBALTypeTables* const tables = m_surface_type_tables->data();
    ReduceOps<ReduceOpSum> op;
    ReduceData<Long> data(op);
    for (MFIter mfi(*maps.soil); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        const auto soil = maps.soil->const_array(mfi);
        const auto m = mask ? mask->const_array(mfi) : Array4<const int>{};
        op.eval(bx, data, [=] AMREX_GPU_DEVICE (int i, int j, int k) -> GpuTuple<Long> {
            if (m && m(i, j, k) < 1) { return {Long(0)}; }
            const EBALSoilColumnParams& sp = tables->soil_row_for(soil(i, j, k));
            return {(sp.usable && !(sp.storage_at_sat > Real(0.0))) ? Long(1) : Long(0)};
        });
    }
    Long n = amrex::get<0>(data.value(op));
    ParallelDescriptor::ReduceLongSum(n);
    if (n > 0 && ParallelDescriptor::IOProcessor()) {
        Print() << "NOTE: sim.radiativetransfer.ebal_moisture_c1_from_soil: " << n << " land columns of "
                << "level " << lev << " have a soil category without a texture in Noilhan and "
                << "Planton (1989), Table 2 (5, 13, 15-19) and keep C1 = 1.\n";
    }
}

void
LandEbalModel::set_model_clock (int lev, double unix_seconds)
{
    const RadiationChoice& rc = *m_radiation_options;
    if (!rc.ebal_leaf_area_index_follows_date || rc.ebal_vegetation_type == 0) { return; }
    AMREX_ALWAYS_ASSERT(lev >= 0 && lev < static_cast<int>(m_canopy_foliage.size()));
    const LandVegetationParams* veg = vegetation_category_params(rc.ebal_vegetation_type);
    AMREX_ALWAYS_ASSERT(veg != nullptr);
    std::string date;
    if (!canopy_lai_at_date(*veg, unix_seconds, rc.radiation_ref_latitude < 0.0, m_canopy_foliage[lev], date)) {
        Abort("sim.radiativetransfer.ebal_leaf_area_index_follows_date: the model date " + date +
              " of level " + std::to_string(lev) + " cannot be read");
    }
    m_canopy_foliage_time[lev] = unix_seconds;
}

Real
LandEbalModel::canopy_foliage_area (int lev) const
{
    if (lev < 0 || lev >= static_cast<int>(m_canopy_foliage.size()) || std::isnan(m_canopy_foliage[lev])) {
        return m_radiation_options->ebal_leaf_area_index;
    }
    return m_canopy_foliage[lev];
}

bool
LandEbalModel::fill_canopy_lai (int lev, MultiFab& dst, int dst_comp,
                                        const MultiFab* footprint,
                                        const iMultiFab* land_flag_map) const
{
    const RadiationChoice& rc = *m_radiation_options;
    if (!defined(lev) || rc.ebal_vegetation_type == 0) { return false; }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        dst.boxArray() == m_surface_moisture[lev]->boxArray() &&
        dst.DistributionMap() == m_surface_moisture[lev]->DistributionMap(),
        "LandEbalModel::fill_canopy_lai: the destination is not on the level's 2D grids");
    ebal_assert_surface_mask_layout(land_flag_map, dst, "LandEbalModel::fill_canopy_lai");
    require_footprint_grid(footprint, dst, "LandEbalModel::fill_canopy_lai");
    const bool canopy_present = (rc.ebal_soil_type != 0);
    const EBALTypeMaps maps = (rc.ebal_vegetation_type_from_file && m_type_map_provider)
                           ? m_type_map_provider(lev) : EBALTypeMaps{};
    const bool has_canopy_map = (maps.veg_type_map != nullptr) && canopy_present;
    const bool use_mask = has_canopy_map && (maps.land_flag_map != nullptr);
    for (const iMultiFab* m : {has_canopy_map ? maps.veg_type_map : nullptr, use_mask ? maps.land_flag_map : nullptr}) {
        if (m && (m->boxArray() != dst.boxArray() || m->DistributionMap() != dst.DistributionMap())) {
            Abort("LandEbalModel::fill_canopy_lai: the land-use categories or the land "
                  "mask of level " + std::to_string(lev) + " are not on the grids of the surface fields");
        }
    }
    if (has_canopy_map && !m_surface_type_tables) { m_surface_type_tables = std::make_unique<EBALTypeTablesOnDevice>(); }
    const EBALTypeTables* const tables = has_canopy_map ? m_surface_type_tables->data() : nullptr;
    const Real lai = canopy_foliage_area(lev);
    const bool has_footprint_mask = (footprint != nullptr);
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(dst, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        const Array4<Real> out = dst.array(mfi);
        const auto canopy_type_arr = has_canopy_map ? maps.veg_type_map->const_array(mfi) : Array4<const int>{};
        const auto mask_arr = use_mask ? maps.land_flag_map->const_array(mfi) : Array4<const int>{};
        const auto cover_fraction_arr = has_footprint_mask ? footprint->const_array(mfi) : Array4<const Real>{};
        const EBALLandMaskView land_flag = ebal_surface_mask_view(land_flag_map, mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            if ((has_footprint_mask && cover_fraction_arr(i, j, 0) > Real(0.5)) || land_flag.water(i, j)) {
                out(i, j, k, dst_comp) = Real(-999.0);
                return;
            }
            bool cell_canopy_present = canopy_present;
            if (has_canopy_map && (!use_mask || mask_arr(i, j, k) >= 1)) {
                const EBALVegetationColumnParams& vp = tables->veg_row_for(canopy_type_arr(i, j, k));
                if (vp.valid) { cell_canopy_present = (vp.canopy_present != 0); }
            }
            out(i, j, k, dst_comp) = cell_canopy_present ? lai : Real(0.0);
        });
    }
    return true;
}

LandEbalModel::StepDiagnostics
LandEbalModel::step (int lev, int nstep, Real step_duration,
                        bool surface_temp_is_external,
                        const MultiFab* footprint,
                        const iMultiFab* land_flag_map)
{
    StepDiagnostics stats;
    if (!ebal_prognostic_active()) { return stats; }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(defined(lev),
        "LandEbalModel::step called on a level allocate_level_flags has not built");
    ebal_assert_surface_mask_layout(land_flag_map, *m_surface_temperature[lev], "LandEbalModel::step");
    require_footprint_grid(footprint, *m_surface_temperature[lev], "LandEbalModel::step");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(step_duration > 0.0 && std::isfinite(step_duration),
        "LandEbalModel: the force-restore update needs a positive, finite step_duration");
    const RadiationChoice& radiation_options = *m_radiation_options;

    if (lev == 0 && !m_snow_step_notice_shown && radiation_options.ebal_snow_enable &&
        radiation_options.ebal_snow_ageing_enable) {
        m_snow_step_notice_shown = true;
        const amrex::Real snow_step_cap = relax_snow_max_dt(RelaxSnow::params(radiation_options));
        if (step_duration > snow_step_cap) {
            amrex::Print() << "WARNING: sim.radiativetransfer.ebal_snow_ageing_enable: the level-0 step of "
                           << step_duration << " s is above " << snow_step_cap << " s, the step above which "
                           << "the explicit surface balance can oscillate under new snowfall_src (heat "
                           << "capacity of the surface with "
                           << radiation_options.ebal_snow_thermal_swe_kg_m2 << " kg/m^2 of snowfall_src of density "
                           << radiation_options.ebal_snow_density_min_kg_m3 << " kg/m^3, and a change of "
                           << "the surface layer_heating_rate of " << relax_snow_feedback_coeff
                           << " W/m^2/K). Check ebal_t_sfc for a step-to-step oscillation, or use "
                           << "a shorter step.\n";
        }
    }

    if (surface_temp_is_external) {
        if (radiation_options.ebal_hydrology_enabled()) {
            amrex::Abort("sim.radiativetransfer.ebal_precipitation_source and "
                         "ebal_deep_prognostic_enable act on the two-stream force-restore "
                         "state, but a land-surface model supplies the surface temperature "
                         "here; turn them off with a land-surface model");
        }
        m_relaxation_flux[lev]->setVal(Real(0.0));
        return stats;
    }

    const bool snow_adds_cap = radiation_options.ebal_snow_enable && m_snowpack.defined(lev) &&
                              radiation_options.ebal_snow_ageing_enable && m_snowpack.age(lev) != nullptr;
    std::unique_ptr<MultiFab> surf_heat_field;
    if (snow_adds_cap && radiation_options.ebal_soil_freezing_enable && m_frozen_soil.defined(lev)) {
        surf_heat_field = std::make_unique<MultiFab>(m_surface_temperature[lev]->boxArray(),
                                               m_surface_temperature[lev]->DistributionMap(), 1, 0);
        surf_heat_field->setVal(radiation_options.ebal_surface_heat_capacity);
    }
    const bool snow_active = radiation_options.ebal_snow_enable && m_snowpack.defined(lev);
    const bool freezing_active = radiation_options.ebal_soil_freezing_enable && m_frozen_soil.defined(lev);
    std::unique_ptr<MultiFab> snow_water_start;
    if (snow_active && freezing_active) {
        const MultiFab& swe = *m_snowpack.swe(lev);
        snow_water_start = std::make_unique<MultiFab>(swe.boxArray(), swe.DistributionMap(), 1, 0);
        MultiFab::Copy(*snow_water_start, swe, 0, 0, 1, 0);
    }

    const MultiFab* soil_heat_cap_field = nullptr;
    if (radiation_options.ebal_heat_capacity_from_soil_water) {
        AMREX_ALWAYS_ASSERT(m_soil_coeff[lev] != nullptr);
        const bool filled = fill_sfc_heat_capacity(lev, *m_soil_coeff[lev], 0);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(filled,
            "LandEbalModel::step: the surface heat capacity of the level was not formed");
        soil_heat_cap_field = m_soil_coeff[lev].get();
    }

    const MultiFab* moist_storage_field = nullptr;
    const MultiFab* ground_share_field = nullptr;
    if (radiation_options.ebal_moisture_c1_from_soil) {
        AMREX_ALWAYS_ASSERT(m_soil_moisture_terms[lev] != nullptr);
        if (!m_moist_coeff_ready[lev]) {
            populate_moist_coeff_terms(lev, *m_soil_moisture_terms[lev]);
            m_moist_coeff_ready[lev] = 1;
        }
        moist_storage_field = m_soil_moisture_terms[lev].get();
        ground_share_field = m_ground_evap_fraction[lev].get();
        if (ground_share_field) { m_evap_fraction_formed[lev] = 1; }
        if (!m_moist_coeff_noted[lev]) {
            m_moist_coeff_noted[lev] = 1;
            note_columns_without_moist_coeff(lev, land_flag_map);
        }
    }

    ReduceOps<ReduceOpSum, ReduceOpMax, ReduceOpSum, ReduceOpMax, ReduceOpSum> prognostic_stats_ops;
    ReduceData<amrex::Real, amrex::Real, amrex::Real, amrex::Real, amrex::Long> prognostic_stats_data(prognostic_stats_ops);
    using PrognosticStatsTuple = typename decltype(prognostic_stats_data)::Type;

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(*m_surface_temperature[lev], TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        const auto& lo = bx.loVect();
        const auto& hi = bx.hiVect();
        Box plane_box(IntVect(lo[0], lo[1], 0), IntVect(hi[0], hi[1], 0));

        Array4<const amrex::Real> solar_flux_arr = m_shortwave_net_flux[lev]->const_array(mfi);
        Array4<const amrex::Real> thermal_flux_arr = m_longwave_net_flux[lev]->const_array(mfi);
        Array4<const amrex::Real> sensible_flux_arr = m_sensible_heat_flux[lev]->const_array(mfi);
        Array4<const amrex::Real> evap_arr = m_latent_heat_flux[lev]->const_array(mfi);
        Array4<const amrex::Real> ground_flux_arr = m_ground_heat_flux[lev]->const_array(mfi);
        Array4<const amrex::Real> deep_temp_arr = m_deep_temperature[lev]->const_array(mfi);
        Array4<const amrex::Real> deep_moist_arr = m_deep_moisture[lev]->const_array(mfi);
        Array4<const amrex::Real> soil_heat_cap_arr;
        if (soil_heat_cap_field) { soil_heat_cap_arr = soil_heat_cap_field->const_array(mfi); }
        Array4<const amrex::Real> moisture_coef_arr;
        if (moist_storage_field) { moisture_coef_arr = moist_storage_field->const_array(mfi); }
        Array4<const amrex::Real> ground_frac_arr;
        if (ground_share_field) { ground_frac_arr = ground_share_field->const_array(mfi); }

        Array4<amrex::Real> tsoil_sfc_view = m_surface_temperature[lev]->array(mfi);
        Array4<amrex::Real> qsnow_view = m_surface_moisture[lev]->array(mfi);
        Array4<amrex::Real> restore_flux_arr = m_relaxation_flux[lev]->array(mfi);
        const bool footprint_hold = (footprint != nullptr);
        Array4<const amrex::Real> cover_fraction_arr;
        if (footprint_hold) { cover_fraction_arr = footprint->const_array(mfi); }
        const bool snow_melts_first = radiation_options.ebal_snow_enable && m_snowpack.defined(lev);
        Array4<const amrex::Real> snow_water_arr;
        if (snow_melts_first) { snow_water_arr = m_snowpack.swe(lev)->const_array(mfi); }
        const bool snow_cap_on = snow_adds_cap;
        Array4<const amrex::Real> snow_state_arr;
        if (snow_cap_on) { snow_state_arr = m_snowpack.age(lev)->const_array(mfi); }
        const bool snow_canopy_on = snow_cap_on && radiation_options.ebal_vegetation_type != 0 &&
                              m_soil_water_state[lev] != nullptr;
        Array4<const amrex::Real> canopy_type_arr;
        if (snow_canopy_on) {
            AMREX_ALWAYS_ASSERT(m_soil_water_state[lev]->boxArray() == m_snowpack.age(lev)->boxArray() &&
                                m_soil_water_state[lev]->DistributionMap() == m_snowpack.age(lev)->DistributionMap());
            canopy_type_arr = m_soil_water_state[lev]->const_array(mfi);
        }
        const RelaxSnowParams snow_params = RelaxSnow::params(radiation_options);
        const bool keep_surf_heat = surf_heat_field != nullptr;
        Array4<amrex::Real> surf_heat_arr;
        if (keep_surf_heat) { surf_heat_arr = surf_heat_field->array(mfi); }
        const EBALLandMaskView land_flag = ebal_surface_mask_view(land_flag_map, mfi);

        prognostic_stats_ops.eval(plane_box, prognostic_stats_data,
                [=,  Surf_hcap=radiation_options.ebal_surface_heat_capacity,
                tau=radiation_options.ebal_restore_timescale_s,
                d_s=radiation_options.ebal_moisture_layer_depth_m,
                moist_timescale=radiation_options.ebal_moisture_restore_timescale_s,
                temp_min=radiation_options.ebal_prognostic_t_min_k,
                t_exit_top=radiation_options.ebal_prognostic_t_max_k,
                q_min=radiation_options.ebal_prognostic_q_min,
                q_max=radiation_options.ebal_prognostic_q_max]
                AMREX_GPU_DEVICE (int i, int j, int  ) -> PrognosticStatsTuple {
                if ((footprint_hold && cover_fraction_arr(i, j, 0) > amrex::Real(0.5)) ||
                    land_flag.water(i, j)) {
                    restore_flux_arr(i, j, 0) = amrex::Real(0.0);
                    constexpr amrex::Real lowest = std::numeric_limits<amrex::Real>::lowest();
                    return {amrex::Real(0.0), lowest, amrex::Real(0.0), lowest, amrex::Long(0)};
                }
                amrex::Real t_surf_old = tsoil_sfc_view(i, j, 0);
                amrex::Real q_surf_old = qsnow_view(i, j, 0);

                amrex::Real solar_net = solar_flux_arr(i, j, 0);
                amrex::Real thermal_net = thermal_flux_arr(i, j, 0);
                amrex::Real hfx = sensible_flux_arr(i, j, 0);
                amrex::Real lh = evap_arr(i, j, 0);
                amrex::Real soil_heat_flux = ground_flux_arr(i, j, 0);
                amrex::Real deep_temp_val = deep_temp_arr(i, j, 0);
                amrex::Real deep_moist_val = deep_moist_arr(i, j, 0);

                amrex::Real C_s = soil_heat_cap_arr ? soil_heat_cap_arr(i, j, 0) : Surf_hcap;
                if (snow_cap_on) {
                    const amrex::Real w_n = snow_water_arr(i, j, 0);
                    const amrex::Real snow_dens = snow_state_arr(i, j, 0, RelaxSnow::Density);
                    const amrex::Real veg = snow_canopy_on
                        ? relax_snow_exposed_veg(
                              canopy_type_arr(i, j, 0, atmsim_surface_moisture::VegCover), w_n, snow_dens,
                              canopy_type_arr(i, j, 0, atmsim_surface_moisture::FoliageRoughness), snow_params)
                        : amrex::Real(0.0);
                    C_s = relax_snow_surface_capacity(w_n, snow_dens, veg, snow_params);
                    if (keep_surf_heat) { surf_heat_arr(i, j, 0) = C_s; }
                }

                amrex::Real ebal_res = diagnose_ebal_residual(solar_net, thermal_net, hfx, lh, soil_heat_flux);

                amrex::Real dT_surf_dt = compute_surface_temp_rate(ebal_res, t_surf_old, deep_temp_val,
                                                         C_s, tau);
                const EbalMoistureTendency dq_terms = split_surface_moisture_tendency(lh, q_surf_old, deep_moist_val,
                                                                          d_s, moist_timescale);
                amrex::Real dq_surf_dt = dq_terms.evap_total - dq_terms.restore;
                restore_flux_arr(i, j, 0) = ground_heat_flux_restoring(t_surf_old, deep_temp_val,
                                                                      C_s, tau);

                amrex::Real t_surf_new = t_surf_old + step_duration * dT_surf_dt;
                amrex::Real q_surf_new = q_surf_old + step_duration * dq_surf_dt;
                const EbalMoistureCurve c1 = moisture_coef_arr ? EbalMoistureCurve::read_from_field(moisture_coef_arr, i, j, 0)
                                                : EbalMoistureCurve{};
                if (c1.active() && dq_terms.valid) {
                    amrex::Real share = ground_frac_arr ? ground_frac_arr(i, j, 0) : amrex::Real(1.0);
                    if (!amrex::Math::isfinite(share)) { share = amrex::Real(1.0); }
                    q_surf_new = c1.advance(q_surf_old, share * dq_terms.evap_total * step_duration)
                            - step_duration * dq_terms.restore;
                }

                const bool covered_by_snow = snow_melts_first && snow_water_arr(i, j, 0) > amrex::Real(0.0);
                t_surf_new = amrex::max(temp_min, covered_by_snow ? t_surf_new : amrex::min(t_exit_top, t_surf_new));
                q_surf_new = amrex::max(q_min, amrex::min(q_max, q_surf_new));

                tsoil_sfc_view(i, j, 0) = t_surf_new;
                qsnow_view(i, j, 0) = q_surf_new;

                return {t_surf_new, std::abs(t_surf_new), q_surf_new, std::abs(q_surf_new), amrex::Long(1)};
            });
    }

    auto prognostic_stats_tuple = prognostic_stats_data.value(prognostic_stats_ops);
    amrex::Real t_surf_sum = amrex::get<0>(prognostic_stats_tuple);
    amrex::Real t_surf_max_val = amrex::get<1>(prognostic_stats_tuple);
    amrex::Real q_surf_sum = amrex::get<2>(prognostic_stats_tuple);
    amrex::Real q_surf_max_val = amrex::get<3>(prognostic_stats_tuple);
    amrex::Long prognostic_col_count = amrex::get<4>(prognostic_stats_tuple);

    if (m_surface_temperature[lev]->contains_nan(0, 1, 0) || m_surface_moisture[lev]->contains_nan(0, 1, 0)) {
        amrex::Abort("LandEbalModel: non-finite surface temperature or humidity_in "
                     "after the force-restore update at level " + std::to_string(lev) +
                     ", step " + std::to_string(nstep));
    }

    if (snow_active) {
        amrex::Real t_surf_sum_snow = 0.0;
        amrex::Real t_surf_max_snow = -std::numeric_limits<amrex::Real>::max();
        const RelaxSnow::StepBudget ss = m_snowpack.step(
            lev, *m_surface_temperature[lev], *m_latent_heat_flux[lev],
            footprint, step_duration,
            RelaxSnow::params(radiation_options), m_precip_forcing.solid_precip(lev, step_duration),
            t_surf_sum_snow, t_surf_max_snow, land_flag_map,
            (radiation_options.ebal_vegetation_type != 0 && m_soil_water_state[lev] != nullptr)
                ? m_soil_water_state[lev].get() : nullptr,
            atmsim_surface_moisture::VegCover,
            atmsim_surface_moisture::FoliageRoughness, m_deep_temperature[lev].get());
        t_surf_sum = t_surf_sum_snow;
        t_surf_max_val = t_surf_max_snow;
        if (ss.invalid_columns > 0) {
            amrex::Abort("LandEbalModel: non-finite surface temperature, or "
                         "non-finite or negative snowfall_src water equivalent, after the force-restore snowfall_src step at level " +
                         std::to_string(lev) + ", step " + std::to_string(nstep) +
                         (radiation_options.ebal_snow_ageing_enable
                          ? "; or, with sim.radiativetransfer.ebal_snow_ageing_enable, a snowfall_src density outside "
                            "[ebal_snow_density_min_kg_m3, ebal_snow_density_max_kg_m3], a snowfall_src shortwave_refl "
                            "outside [ebal_snow_albedo_min, ebal_snow_albedo_max] (a restart with other "
                            "bounds than the checkpoint was written with), or a non-finite one"
                          : ""));
        }
        if (radiation_options.verbosity >= 2 && ss.columns > 0) {
            const amrex::Real inv_count = amrex::Real(1.0) / static_cast<amrex::Real>(ss.columns);
            amrex::Print() << "Force-restore snowfall_src at level " << lev << ", step " << nstep
                           << " (column means, kg/m^2): snow_input = " << ss.snow_input * inv_count
                           << ", vapor_loss = " << ss.vapor_loss * inv_count
                           << ", thaw_mass = " << ss.thaw_mass * inv_count
                           << ", snowfall_src water equivalent = " << ss.swe * inv_count
                           << "; max column budget residual = " << ss.budget_residual_max
                           << " kg/m^2\n";
        }
    }

    if (freezing_active) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE((surf_heat_field != nullptr) == snow_adds_cap,
            "LandEbalModel: the heat capacity of the surface for the soil ice does not "
            "match the balance's (snowfall_src in the heat capacity or not)");
        amrex::Real t_surf_sum_ice = 0.0;
        amrex::Real t_surf_max_ice = -std::numeric_limits<amrex::Real>::max();
        amrex::Real q_surf_sum_ice = 0.0;
        amrex::Real q_surf_max_ice = -std::numeric_limits<amrex::Real>::max();
        const bool canopy_present = radiation_options.ebal_vegetation_type != 0 && m_soil_water_state[lev] != nullptr;
        RelaxSoilIceParams soil_ice_params = SoilIceState::params(radiation_options);
        if (radiation_options.ebal_vegetation_type != 0) { soil_ice_params.lai = canopy_foliage_area(lev); }
        const SoilIceState::StepBudget is = m_frozen_soil.step(
            lev, *m_surface_temperature[lev], *m_deep_temperature[lev], *m_surface_moisture[lev], *m_deep_moisture[lev],
            snow_water_start.get(),
            canopy_present ? m_soil_water_state[lev].get() : nullptr, atmsim_surface_moisture::VegCover,
            footprint, surf_heat_field.get(), step_duration, soil_ice_params,
            t_surf_sum_ice, t_surf_max_ice, q_surf_sum_ice, q_surf_max_ice, land_flag_map);
        t_surf_sum = t_surf_sum_ice;
        t_surf_max_val = t_surf_max_ice;
        q_surf_sum = q_surf_sum_ice;
        q_surf_max_val = q_surf_max_ice;
        if (is.invalid_columns > 0) {
            amrex::Abort("LandEbalModel: non-finite temperature or soil water, or "
                         "non-finite or negative soil ice, at the force-restore soil ice step at level " +
                         std::to_string(lev) + ", step " + std::to_string(nstep));
        }
        if (radiation_options.verbosity >= 2 && is.columns > 0) {
            const amrex::Real inv_count = amrex::Real(1.0) / static_cast<amrex::Real>(is.columns);
            amrex::Print() << "Force-restore soil ice at level " << lev << ", step " << nstep
                           << " (column means, kg/m^2): surface freeze = " << is.surface_ice_gain * inv_count
                           << ", surface thaw_mass = " << is.surface_ice_loss * inv_count
                           << ", deep freeze = " << is.deep_ice_gain * inv_count
                           << ", deep thaw_mass = " << is.deep_ice_loss * inv_count
                           << ", surface ice = " << is.surf_frozen_sum * inv_count
                           << ", deep ice = " << is.deep_frozen_sum * inv_count
                           << "; max layer water budget residual = " << is.peak_water_imbalance
                           << " kg/m^2, heat = " << is.peak_heat_imbalance << " J/m^2\n";
        }
    }

    if (radiation_options.ebal_hydrology_enabled()) {
        const SoilRelaxHydrology::StepBudget hs = m_water_budget.step(
            lev, *m_surface_temperature[lev], *m_surface_moisture[lev], *m_deep_moisture[lev], *m_deep_temperature[lev],
            *m_latent_heat_flux[lev], footprint,
            step_duration, SoilRelaxHydrology::params(radiation_options),
            m_precip_forcing.rainfall_src(lev, step_duration),
            snow_active ? m_snowpack.update_soil_water(lev) : nullptr,
            land_flag_map, freezing_active ? m_frozen_soil.ice(lev) : nullptr, moist_storage_field);
        if (m_surface_moisture[lev]->contains_nan(0, 1, 0) || m_deep_moisture[lev]->contains_nan(0, 1, 0) ||
            m_deep_temperature[lev]->contains_nan(0, 1, 0)) {
            amrex::Abort("LandEbalModel: non-finite soil water or deep temperature "
                         "after the force-restore water_budget_enabled at level " + std::to_string(lev) +
                         ", step " + std::to_string(nstep));
        }
        if (radiation_options.verbosity >= 2 && hs.columns > 0) {
            const amrex::Real inv_count = amrex::Real(1.0) / static_cast<amrex::Real>(hs.columns);
            amrex::Print() << "Force-restore water_budget_enabled at level " << lev << ", step " << nstep
                           << " (column means, kg/m^2 this step): rainfall_src = " << hs.rainfall_src * inv_count
                           << ", evap_total = " << hs.evap_total * inv_count
                           << ", overland_flow = " << hs.overland_flow * inv_count
                           << ", percolation = " << hs.percolation * inv_count
                           << ", water_shortfall = " << hs.water_shortfall * inv_count
                           << "; max column budget residual = " << hs.budget_residual_max
                           << " kg/m^2\n";
        }
    }
    m_precip_forcing.note_level_used(lev);

    {
        amrex::Real sums[2] = {t_surf_sum, q_surf_sum};
        ParallelDescriptor::ReduceRealSum(sums, 2);
        t_surf_sum = sums[0]; q_surf_sum = sums[1];
        ParallelDescriptor::ReduceRealMax(t_surf_max_val);
        ParallelDescriptor::ReduceRealMax(q_surf_max_val);
        ParallelDescriptor::ReduceLongSum(prognostic_col_count);
    }

    if (prognostic_col_count > 0) {
        stats.surface_temp_mean = t_surf_sum / static_cast<amrex::Real>(prognostic_col_count);
        stats.surface_temp_max = t_surf_max_val;
        stats.surface_moisture_mean = q_surf_sum / static_cast<amrex::Real>(prognostic_col_count);
        stats.surface_moisture_max = q_surf_max_val;
    }
    return stats;
}

const MultiFab*
LandEbalModel::ebal_surface_moist (int lev, const EBALTypeMaps& maps)
{
    if (!active() || !m_radiation_options->ebal_surface_layer_uses_moisture ||
        lev >= static_cast<int>(m_soil_water_state.size()) || !m_soil_water_state[lev] || !m_surface_moisture[lev]) {
        return nullptr;
    }
    using namespace atmsim_surface_moisture;
    const Real wilt_limit = m_radiation_options->ebal_soil_moisture_wilting;
    const Real field_cap = m_radiation_options->ebal_soil_moisture_field_capacity;

    const LandVegetationParams* veg = (m_radiation_options->ebal_vegetation_type != 0)
                                      ? vegetation_category_params(m_radiation_options->ebal_vegetation_type) : nullptr;
    const LandSoilParams* soil = (m_radiation_options->ebal_soil_type != 0)
                                 ? soil_category_params(m_radiation_options->ebal_soil_type) : nullptr;
    const bool soil_present = (soil != nullptr);
    const bool canopy_present = (veg != nullptr && soil_present);
    const Real vegetated_area_fraction = canopy_present ? m_radiation_options->ebal_vegetation_fraction : Real(0.0);
    const Real lai = canopy_foliage_area(lev);
    const Real stoma_res_min = canopy_present ? veg->stoma_res_min : Real(0.0);
    const Real stoma_res_max = canopy_present ? veg->stoma_res_max : Real(0.0);
    const Real rgl = canopy_present ? veg->rgl : Real(0.0);
    const Real opt_temp = canopy_present ? veg->opt_temp : Real(0.0);
    const Real hs = canopy_present ? veg->hs : Real(0.0);
    const Real canopy_z0 = canopy_present ? veg->z0 : Real(0.0);
    const Real max_soil_water = soil_present ? soil->max_soil_water : Real(0.0);
    const Real bb = soil_present ? soil->bb : Real(0.0);
    const Real sat_matric_pot = soil_present ? soil->sat_matric_pot : Real(0.0);
    const Real d1 = m_radiation_options->ebal_moisture_layer_depth_m;
    const Real soil_res_exp = land_soil_resistance_exponent;

    MultiFab& out = *m_soil_water_state[lev];

    const bool soil_map_on = (maps.soil != nullptr) && soil_present;
    const bool has_canopy_map = (maps.veg_type_map != nullptr) && canopy_present;
    const bool use_mask = (soil_map_on || has_canopy_map) && (maps.land_flag_map != nullptr);
    for (const iMultiFab* m : {soil_map_on ? maps.soil : nullptr, has_canopy_map ? maps.veg_type_map : nullptr,
                               use_mask ? maps.land_flag_map : nullptr}) {
        if (m && (m->boxArray() != out.boxArray() || m->DistributionMap() != out.DistributionMap())) {
            Abort("LandEbalModel::ebal_surface_moist: the soil or land-use categories or "
                  "the land mask of "
                  "level " + std::to_string(lev) + " are not on the grids of the surface fields");
        }
    }
    if (!m_surface_type_tables) { m_surface_type_tables = std::make_unique<EBALTypeTablesOnDevice>(); }
    const EBALTypeTables* const tables = m_surface_type_tables->data();

    const MultiFab& q_s = *m_surface_moisture[lev];
    const MultiFab& t_s = *m_surface_temperature[lev];
    const MultiFab* soil_frozen_field = m_frozen_soil.ice(lev);
    const Real user_porosity = m_radiation_options->ebal_soil_porosity;
    const MultiFab* solar_net = m_shortwave_net_flux[lev].get();
    const MultiFab* shortwave_refl = m_shortwave_albedo[lev].get();
    const MultiFab* restart_solar_down = (lev < static_cast<int>(m_restart_shortwave_flux.size()))
                                ? m_restart_shortwave_flux[lev].get() : nullptr;
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(out, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        const auto diagnostics_arr = out.array(mfi);
        const auto moisture_arr = q_s.const_array(mfi);
        const auto tstar_view = t_s.const_array(mfi);
        const auto solar_arr = (canopy_present && solar_net) ? solar_net->const_array(mfi) : Array4<const Real>{};
        const auto albedo_arr = (canopy_present && shortwave_refl) ? shortwave_refl->const_array(mfi) : Array4<const Real>{};
        const auto restart_solar_arr = (canopy_present && restart_solar_down) ? restart_solar_down->const_array(mfi) : Array4<const Real>{};
        const auto soil_idx_view = soil_map_on ? maps.soil->const_array(mfi) : Array4<const int>{};
        const auto canopy_type_arr = has_canopy_map ? maps.veg_type_map->const_array(mfi) : Array4<const int>{};
        const auto mask_arr = use_mask ? maps.land_flag_map->const_array(mfi) : Array4<const int>{};
        const auto soil_ice_arr = soil_frozen_field ? soil_frozen_field->const_array(mfi) : Array4<const Real>{};
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const bool land = !use_mask || mask_arr(i, j, k) >= 1;
            Real cell_wilt = wilt_limit, cell_field_cap = field_cap, cell_max_soil_water = max_soil_water, cell_b_exp = bb, cell_sat_matric_pot = sat_matric_pot;
            if (soil_map_on && land) {
                const EBALSoilColumnParams& sp = tables->soil_row_for(soil_idx_view(i, j, k));
                if (sp.usable) {
                    cell_wilt = sp.wilt_mois_ref;
                    cell_field_cap = sp.fc;
                    cell_max_soil_water = sp.max_soil_water;
                    cell_b_exp = sp.bb;
                    cell_sat_matric_pot = sp.sat_matric_pot;
                }
            }
            bool cell_canopy_present = canopy_present;
            Real cell_stoma_res_min = stoma_res_min, cell_stoma_res_max = stoma_res_max, cell_light_limit = rgl, cell_opt_temp = opt_temp, cell_vpd_sens = hs;
            Real cell_canopy_z0 = canopy_z0;
            if (has_canopy_map && land) {
                const EBALVegetationColumnParams& vp = tables->veg_row_for(canopy_type_arr(i, j, k));
                if (vp.valid) {
                    cell_canopy_present = (vp.canopy_present != 0);
                    cell_stoma_res_min = vp.stoma_res_min;
                    cell_stoma_res_max = vp.stoma_res_max;
                    cell_light_limit = vp.rgl;
                    cell_opt_temp = vp.opt_temp;
                    cell_vpd_sens = cell_canopy_present ? vp.hs : Real(0.0);
                    cell_canopy_z0 = vp.z0;
                }
            }

            if (soil_ice_arr) {
                const Real ice_surface = soil_ice_arr(i, j, k, SoilIceState::Surface);
                const Real sat_content = soil_present ? cell_max_soil_water : user_porosity;
                if (ice_surface > Real(0.0) && sat_content > Real(0.0)) {
                    const Real ratio = relax_soil_ice_porosity(sat_content, ice_surface) / sat_content;
                    cell_wilt *= ratio;
                    cell_field_cap *= ratio;
                    cell_max_soil_water *= ratio;
                }
            }

            const Real soil_moist_factor = ebal_moisture_availability(moisture_arr(i, j, k), cell_wilt, cell_field_cap);
            diagnostics_arr(i, j, k, SoilMoistScale) = soil_moist_factor;
            diagnostics_arr(i, j, k, VegCover) = cell_canopy_present ? vegetated_area_fraction : Real(0.0);
            Real r_c = infinite_resistance;
            Real soil_evap_res = infinite_resistance;
            if (cell_canopy_present) {
                const Real a = (albedo_arr) ? albedo_arr(i, j, k) : Real(0.0);
                const Real solar_down = restart_solar_arr ? restart_solar_arr(i, j, k)
                                   : ((solar_arr && a < Real(1.0)) ? solar_arr(i, j, k) / (Real(1.0) - a) : Real(0.0));
                r_c = ebal_canopy_resistance_no_vpd(cell_stoma_res_min, cell_stoma_res_max, cell_light_limit, cell_opt_temp, lai,
                                                        solar_down, tstar_view(i, j, k), soil_moist_factor);
            }
            Real ground_rh = Real(1.0);
            if (soil_present) {
                soil_evap_res = ebal_soil_evap_resistance(moisture_arr(i, j, k), cell_max_soil_water, cell_wilt, cell_b_exp, d1,
                                                         soil_res_exp);
                ground_rh = ebal_soil_surface_humidity(moisture_arr(i, j, k), cell_max_soil_water, cell_sat_matric_pot,
                                                               cell_b_exp, tstar_view(i, j, k));
            }
            diagnostics_arr(i, j, k, CanopyStomatalBase) = r_c;
            diagnostics_arr(i, j, k, SoilEvapBarrier) = soil_evap_res;
            diagnostics_arr(i, j, k, SoilSurfaceHumidity) = ground_rh;
            diagnostics_arr(i, j, k, VpdSensitivity) = cell_canopy_present ? cell_vpd_sens : Real(0.0);
            diagnostics_arr(i, j, k, FoliageRoughness) = cell_canopy_present ? cell_canopy_z0 : Real(0.0);
        });
    }
    return m_soil_water_state[lev].get();
}

void
LandEbalModel::dump_checkpoint (int lev, const std::string& checkpointname) const
{
    if (!active()) { return; }
    if (m_surface_temperature[lev]) {
        VisMF::Write(*m_surface_temperature[lev],
                     MultiFabFileFullPrefix(lev, checkpointname, "Level_", "TwoStream_TSfc"));
    }
    if (m_surface_moisture[lev]) {
        VisMF::Write(*m_surface_moisture[lev],
                     MultiFabFileFullPrefix(lev, checkpointname, "Level_", "TwoStream_QSfc"));
    }
    if (ebal_deep_temperature_is_state() && m_deep_temperature[lev]) {
        VisMF::Write(*m_deep_temperature[lev],
                     MultiFabFileFullPrefix(lev, checkpointname, "Level_", "TwoStream_TDeep"));
    }
    if (ebal_deep_moisture_is_state() && m_deep_moisture[lev]) {
        VisMF::Write(*m_deep_moisture[lev],
                     MultiFabFileFullPrefix(lev, checkpointname, "Level_", "TwoStream_QDeep"));
    }
    if (canopy_needs_shortwave() && m_shortwave_net_flux[lev] && m_shortwave_albedo[lev]) {
        const MultiFab& net = *m_shortwave_net_flux[lev];
        const MultiFab& alb = *m_shortwave_albedo[lev];
        MultiFab down(net.boxArray(), net.DistributionMap(), 1, 0);
        const MultiFab* restored = m_restart_shortwave_flux[lev].get();
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(down, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const Box& bx = mfi.tilebox();
            const auto d = down.array(mfi);
            const auto n = net.const_array(mfi);
            const auto a = alb.const_array(mfi);
            const auto r = restored ? restored->const_array(mfi) : Array4<const Real>{};
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                d(i, j, k) = r ? r(i, j, k)
                           : ((a(i, j, k) < Real(1.0)) ? n(i, j, k) / (Real(1.0) - a(i, j, k)) : Real(0.0));
            });
        }
        VisMF::Write(down, MultiFabFileFullPrefix(lev, checkpointname, "Level_", "TwoStream_SWDown"));
    }
    m_water_budget.dump_checkpoint(lev, checkpointname);
    m_snowpack.dump_checkpoint(lev, checkpointname);
    m_frozen_soil.dump_checkpoint(lev, checkpointname);
}

void
LandEbalModel::restore_surface_fields (int lev, const std::string& restart_chkfile,
                                   const amrex::Periodicity& period)
{
    if (!active()) { return; }
    const std::string tsurf_file =
        MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "TwoStream_TSfc");
    if (m_surface_temperature[lev] && atmsim_checkpoint::path_present_on_io(tsurf_file + "_H")) {
        atmsim_checkpoint::load_field_multifab(*m_surface_temperature[lev], tsurf_file, 0, 0, 1,
                                                 m_surface_temperature[lev]->nGrowVect(), true, period);
    }
    const std::string qsurf_file =
        MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "TwoStream_QSfc");
    if (m_surface_moisture[lev] && atmsim_checkpoint::path_present_on_io(qsurf_file + "_H")) {
        atmsim_checkpoint::load_field_multifab(*m_surface_moisture[lev], qsurf_file, 0, 0, 1,
                                                 m_surface_moisture[lev]->nGrowVect(), true, period);
    }
    if (ebal_deep_temperature_is_state()) {
        const bool reservoir = m_radiation_options->ebal_deep_prognostic_enable;
        const bool from_file = m_radiation_options->ebal_init_t_deep_from_file;
        bool deep_temp_loaded = false;
        MultiFab* deep[] = {m_deep_temperature[lev].get(), m_deep_moisture[lev].get()};
        const char* deep_field_names[] = {"TwoStream_TDeep", "TwoStream_QDeep"};
        for (int n = 0; n < (reservoir ? 2 : 1); ++n) {
            const std::string name =
                MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", deep_field_names[n]);
            if (deep[n] && atmsim_checkpoint::path_present_on_io(name + "_H")) {
                atmsim_checkpoint::load_field_multifab(*deep[n], name, 0, 0, 1,
                                                         deep[n]->nGrowVect(), true, period);
                if (n == 0) { deep_temp_loaded = true; }
            } else if (deep[n] && lev == 0 && n == 0 && from_file) {
                amrex::Print() << "NOTE: the checkpoint has no " << deep_field_names[n]
                               << ": sim.radiativetransfer.ebal_init_t_deep_from_file is not used on "
                                  "this restart and the deep temperature "
                               << (reservoir ? "starts from " : "is ")
                               << "sim.radiativetransfer.ebal_t_deep_default = "
                               << m_radiation_options->ebal_t_deep_default << " K in every column\n";
            } else if (deep[n] && lev == 0 && n == 1 && deep_temp_loaded) {
                amrex::Print() << "NOTE: the checkpoint has no " << deep_field_names[n]
                               << "; the deep temperature is the checkpoint's and "
                                  "sim.radiativetransfer.ebal_q_deep_default starts the deep humidity_in\n";
            } else if (deep[n] && lev == 0 && n == 0 && atmsim_checkpoint::path_present_on_io(
                           MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", deep_field_names[1]) + "_H")) {
                amrex::Print() << "NOTE: the checkpoint has no " << deep_field_names[n]
                               << "; sim.radiativetransfer.ebal_t_deep_default starts the deep "
                                  "temperature and the deep humidity_in is the checkpoint's\n";
            } else if (deep[n] && lev == 0) {
                amrex::Print() << "NOTE: the checkpoint has no " << deep_field_names[n]
                               << "; sim.radiativetransfer.ebal_t_deep_default and ebal_q_deep_default "
                                  "start the deep reservoir\n";
            }
        }
    } else if (lev == 0 && atmsim_checkpoint::path_present_on_io(
                   MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "TwoStream_TDeep") + "_H")) {
        amrex::Print() << "NOTE: the checkpoint holds TwoStream_TDeep, which is not read: "
                          "neither sim.radiativetransfer.ebal_deep_prognostic_enable nor "
                          "sim.radiativetransfer.ebal_init_t_deep_from_file is set, and the deep "
                          "temperature is sim.radiativetransfer.ebal_t_deep_default in every column\n";
    }
    const std::string deep_moist_file =
        MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "TwoStream_QDeep");
    if (ebal_deep_moisture_is_state() && !m_radiation_options->ebal_deep_prognostic_enable) {
        if (m_deep_moisture[lev] && atmsim_checkpoint::path_present_on_io(deep_moist_file + "_H")) {
            atmsim_checkpoint::load_field_multifab(*m_deep_moisture[lev], deep_moist_file, 0, 0, 1,
                                                     m_deep_moisture[lev]->nGrowVect(), true, period);
        } else if (m_deep_moisture[lev] && lev == 0) {
            amrex::Print() << "NOTE: the checkpoint has no TwoStream_QDeep: "
                              "sim.radiativetransfer.ebal_init_soil_moisture_from_file is not used on "
                              "this restart and the deep humidity_in is "
                              "sim.radiativetransfer.ebal_q_deep_default = "
                           << m_radiation_options->ebal_q_deep_default << " in every column\n";
        }
    } else if (!ebal_deep_moisture_is_state() && lev == 0 && atmsim_checkpoint::path_present_on_io(deep_moist_file + "_H")) {
        amrex::Print() << "NOTE: the checkpoint holds TwoStream_QDeep, which is not read: "
                          "neither sim.radiativetransfer.ebal_deep_prognostic_enable nor "
                          "sim.radiativetransfer.ebal_init_soil_moisture_from_file is set, and the "
                          "deep humidity_in is sim.radiativetransfer.ebal_q_deep_default in every column\n";
        if (ebal_deep_temperature_is_state() && atmsim_checkpoint::path_present_on_io(
                MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "TwoStream_TDeep") + "_H")) {
            amrex::Print() << "NOTE: the deep temperature of the checkpoint is read and does "
                              "not evolve in this run. If the checkpoint was written with "
                              "sim.radiativetransfer.ebal_deep_prognostic_enable, it is the reservoir's "
                              "evolved temperature, kept fixed from here on\n";
        }
    }
    const std::string solar_down_file =
        MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "TwoStream_SWDown");
    m_restart_shortwave_flux[lev].reset();
    if (canopy_needs_shortwave() && m_shortwave_net_flux[lev] && atmsim_checkpoint::path_present_on_io(solar_down_file + "_H")) {
        m_restart_shortwave_flux[lev] = std::make_unique<MultiFab>(m_shortwave_net_flux[lev]->boxArray(),
                                                            m_shortwave_net_flux[lev]->DistributionMap(), 1, 0);
        atmsim_checkpoint::load_field_multifab(*m_restart_shortwave_flux[lev], solar_down_file, 0, 0, 1,
                                                 IntVect(0), false, period);
    } else if (canopy_needs_shortwave() && m_shortwave_net_flux[lev] && lev == 0) {
        amrex::Print() << "NOTE: the checkpoint has no TwoStream_SWDown: until the first "
                          "radiativetransfer step the canopy_params resistance reads "
                          "sim.radiativetransfer.ebal_shortwave_flux_default = " << m_radiation_options->ebal_shortwave_flux_default
                       << " W/m^2, so this restart does not continue the run bit for bit\n";
    }
    m_water_budget.restore_surface_fields(lev, restart_chkfile, period);
    m_snowpack.restore_surface_fields(lev, restart_chkfile, period);
    m_frozen_soil.restore_surface_fields(lev, restart_chkfile, period);
}

Vector<MultiFab*>
LandEbalModel::ebal_prognostic_vars (int lev)
{
    Vector<MultiFab*> out;
    if (!ebal_prognostic_active() || lev >= static_cast<int>(m_surface_temperature.size())) { return out; }
    out.push_back(m_surface_temperature[lev].get());
    out.push_back(m_surface_moisture[lev].get());
    if (ebal_deep_temperature_is_state()) { out.push_back(m_deep_temperature[lev].get()); }
    if (ebal_deep_moisture_is_state()) { out.push_back(m_deep_moisture[lev].get()); }
    if (m_water_budget.totals(lev)) { out.push_back(m_water_budget.totals(lev)); }
    if (m_snowpack.defined(lev)) {
        out.push_back(m_snowpack.swe(lev));
        out.push_back(m_snowpack.totals(lev));
        if (m_snowpack.age(lev)) { out.push_back(m_snowpack.age(lev)); }
    }
    if (m_frozen_soil.defined(lev)) {
        out.push_back(m_frozen_soil.ice(lev));
        out.push_back(m_frozen_soil.totals(lev));
    }
    return out;
}

void
LandEbalModel::water_begin_step (int lev, const SfcPrecipAccumFields& sources,
                                        int klo)
{
    if (!active() || m_radiation_options->ebal_precipitation_source == EbalPrecipitationSource::None) { return; }
    m_precip_forcing.open_step(lev, sources, klo);
}

void
LandEbalModel::water_end_step (int lev, const SfcPrecipAccumFields& sources,
                                      int klo, Real dt)
{
    if (!active() || m_radiation_options->ebal_precipitation_source == EbalPrecipitationSource::None) { return; }
    m_precip_forcing.finish_step(lev, sources, klo, dt);
}

SoilRelaxColumn
LandEbalModel::soil_view (int lev) const
{
    SoilRelaxColumn v;
    if (!ebal_prognostic_active() || lev < 0 || lev >= static_cast<int>(m_surface_temperature.size()) ||
        !m_surface_moisture[lev]) {
        return v;
    }
    const RadiationChoice& rc = *m_radiation_options;
    v.q_topsoil  = m_surface_moisture[lev].get();
    v.q_subsoil = m_deep_moisture[lev].get();
    v.t_sfc_mf  = m_surface_temperature[lev].get();
    v.rain_flux_rate = m_precip_forcing.rate(lev);
    v.d_s  = rc.ebal_moisture_layer_depth_m;
    v.deep = rc.ebal_deep_prognostic_enable;
    v.d_2  = v.deep ? rc.ebal_deep_layer_depth_m : Real(0.0);
    v.pore_capped = (rc.ebal_soil_porosity > 0.0) ? rc.ebal_soil_porosity
               : (rc.ebal_soil_type != 0 ? soil_category_params(rc.ebal_soil_type)->max_soil_water : Real(-1.0));
    v.fc   = rc.ebal_soil_moisture_field_capacity;
    v.wilt_mois_ref = rc.ebal_soil_moisture_wilting;
    return v;
}

void
LandEbalModel::install_surface_maps (int lev, const EBALSurfaceMaps& surface_map_set)
{
    if (!active()) { return; }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(defined(lev),
        "LandEbalModel::install_surface_maps called on a level allocate_level_flags has not built");
    if (surface_map_set.shortwave_refl) {
        ebal_apply_surface_map(*m_shortwave_albedo[lev], *surface_map_set.shortwave_refl, "shortwave_refl");
    }
    if (surface_map_set.emit_factor) {
        ebal_apply_surface_map(*m_longwave_emissivity[lev], *surface_map_set.emit_factor, "emit_factor");
    }
}
