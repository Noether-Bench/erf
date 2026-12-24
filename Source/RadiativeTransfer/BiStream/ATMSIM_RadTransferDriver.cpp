#include <ATMSIM_RadTransferDriver.H>
#include <AtmSim_RadiationIface.H>
#include <AtmSim_RadStruct.H>
#include <AMReX_VisMF.H>
#include <AMReX_PlotFileUtil.H>
#include <AMReX_Utility.H>
#include <AMReX_Math.H>
#include <array>
#include <AtmSim_RadiationDiagnostics.H>
#include <ATMSIM_RadiativeColumn.H>
#include <ATMSIM_CanopyRadForcing.H>
#include <AtmSim_Constants.H>
#include <ATMSIM_RestartFieldLoader.H>
#include <AtmSim_PrognosticCloudFraction.H>
#include <AtmSim_AerosolOpticalDepth.H>
#include <AtmSim_ForceRestoreLSMFields.H>
#include <ATMSIM_EBALLandMask.H>
#include <ATMSIM_EBALNestForcing.H>
#include <AtmSim_OrbCosZenith.H>
#include <AMReX_Print.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Gpu.H>
#include <AtmSim_IndexMap.H>
#include <ATMSIM_STATE_LAW.H>
#include <algorithm>
#include <cmath>
#include <ctime>
#include <limits>

using namespace amrex;

namespace {
constexpr amrex::Real reference_irradiance = dual_flux_tsi_reference;

void apply_solar_settings (ColumnRadParams& p, const RadiationChoice& rc,
                      DualFluxRadiation::OrbitParamCache& orbit_params,
                      double unix_seconds, bool datetime_known, int lev, int nstep)
{
    const bool has_fixed_zenith = (rc.fixed_zenith_cosine > 0.0);
    const bool has_fixed_irradiance = (rc.fixed_solar_constant >= 0.0);
    p.time_varying_sun    = !has_fixed_zenith;
    p.fixed_solar_cosine = rc.fixed_zenith_cosine;
    p.constant_latitude_rad     = rc.radiation_ref_latitude * PI / 180.0;
    p.constant_longitude_rad     = rc.radiation_ref_longitude * PI / 180.0;
    p.S0               = has_fixed_irradiance ? rc.fixed_solar_constant : reference_irradiance;
    if (!rc.shortwave_enabled || (has_fixed_zenith && has_fixed_irradiance)) { return; }

    if (has_fixed_zenith && !datetime_known) {
        if (!orbit_params.logged_unscaled) {
            if (ParallelDescriptor::IOProcessor()) {
                Print() << "NOTE: sim.fixed_zenith_cosine is set, sim.fixed_solar_constant "
                           "is not, and no begin_datetime is known: the two-stream model uses the "
                           "unscaled reference irradiance of " << reference_irradiance << " W/m^2.\n";
            }
            orbit_params.logged_unscaled = true;
        }
        return;
    }
    if (!datetime_known) {
        amrex::Abort("DualFluxRadiation (level " + std::to_string(lev) + ", step " +
                     std::to_string(nstep) + "): the sun follows the calendar because "
                     "sim.fixed_zenith_cosine is not set, and no start date is known. "
                     "Set begin_datetime = \"YYYY-MM-DD HH:MM:SS\" (UTC), as for CORRELATED_K, or fix "
                     "the sun with sim.fixed_zenith_cosine (the cosine of the angle).");
    }

    const DualFluxSunDate sun = two_stream_calendar_info(rc, orbit_params, unix_seconds);
    const double frac_day = sun.frac_day, delta = sun.solar_declination_angle, dist_correction = sun.dist_correction;

    p.frac_day = static_cast<amrex::Real>(frac_day);
    p.solar_declination_angle = static_cast<amrex::Real>(delta);
    if (!has_fixed_irradiance) { p.S0 = reference_irradiance * static_cast<amrex::Real>(dist_correction); }
}
}

DualFluxSunDate two_stream_calendar_info (const RadiationChoice& rc, DualFluxRadiation::OrbitParamCache& orbit_params,
                                      double unix_seconds)
{
    time_t timestamp = time_t(unix_seconds);
    struct tm broken_down_time{};
#if defined(_WIN32)
    epoch_to_utc_s(&broken_down_time, &timestamp);
#else
    gmtime_r(&timestamp, &broken_down_time);
#endif
    const int year = (rc.orbit_year >= 0) ? rc.orbit_year : broken_down_time.tm_year + 1900;
    const int mon = broken_down_time.tm_mon + 1;
    const int day = broken_down_time.tm_mday;
    const int sec = broken_down_time.tm_hour*3600 + broken_down_time.tm_min*60 + broken_down_time.tm_sec;

    if (orbit_params.year != year) {
        int  calendar_year = year;
        double ellipticity = rc.orbit_eccentricity;
        double axial_tilt = rc.orbit_axial_tilt;
        double perihelion_lon = rc.orbit_perihelion_angle;
        double axial_tilt_rad = 0.0, mean_lon_equinox = 0.0, perihelion_lon_rad = 0.0;
        load_orbit_params(calendar_year, ellipticity, axial_tilt, perihelion_lon, axial_tilt_rad, mean_lon_equinox, perihelion_lon_rad);
        orbit_params.year = year;
        orbit_params.ellipticity = ellipticity; orbit_params.axial_tilt_rad = axial_tilt_rad; orbit_params.mean_lon_equinox = mean_lon_equinox; orbit_params.perihelion_lon_rad = perihelion_lon_rad;
    }

    double frac_day = calday_from_date(year, mon, day, sec);
    double ellipticity = orbit_params.ellipticity, perihelion_lon_rad = orbit_params.perihelion_lon_rad, mean_lon_equinox = orbit_params.mean_lon_equinox, axial_tilt_rad = orbit_params.axial_tilt_rad;
    double delta = 0.0, dist_correction = 1.0;
    compute_sun_geometry(frac_day, ellipticity, perihelion_lon_rad, mean_lon_equinox, axial_tilt_rad, delta, dist_correction);

    DualFluxSunDate out;
    out.frac_day = frac_day;
    out.solar_declination_angle = delta;
    out.dist_correction   = dist_correction;
    return out;
}



void
DualFluxRadiation::resize (int nlevs_max)
{
    m_shortwave_albedo.resize(nlevs_max);
    m_longwave_emissivity.resize(nlevs_max);
    m_surface_temperature.resize(nlevs_max);
    m_sw_down_surface.resize(nlevs_max);
    m_sw_direct_surface.resize(nlevs_max);
    m_lw_down_sfc.resize(nlevs_max);
    m_zenith_cosine.resize(nlevs_max);
    m_solar_day_of_year.resize(nlevs_max, 0.0);
    m_solar_decl_angle.resize(nlevs_max, 0.0);
    m_veg.resize(nlevs_max);
    m_veg_zenith_cosine.resize(nlevs_max);
    m_veg_albedo.resize(nlevs_max);
    m_veg_top_level.resize(nlevs_max, -1);
    m_veg_step.resize(nlevs_max, -1);
    m_solid_mask.resize(nlevs_max);
    m_bldg_footprint.resize(nlevs_max);
    m_ground_shade.resize(nlevs_max);
    m_sw_beam_surface.resize(nlevs_max);
    m_shade_step.resize(nlevs_max, -1);
    m_ground_facades.resize(nlevs_max);
    m_ground_retain.resize(nlevs_max);
    m_facades_step.resize(nlevs_max, -1);
    m_bldg_top_k.resize(nlevs_max);
    m_bldg_top.resize(nlevs_max);
    m_bldg_top_step.resize(nlevs_max, -1);
    m_recalc_step.resize(nlevs_max, -1);
    m_occluded_step.resize(nlevs_max, -1);
    m_has_bldg_cover.resize(nlevs_max, 0);
    m_water_notice.resize(nlevs_max, -1);
    m_veg_epoch_time.resize(nlevs_max, 0.0);
    m_flux_tally.resize(nlevs_max);
    m_diagnostic_values.resize(nlevs_max);
}

void
DualFluxRadiation::allocate_level_flags (int lev,
                                  const RadiationChoice& radiation_options,
                                  const amrex::Real rdOverCp,
                                  const BoxArray& ba2d,
                                  const DistributionMapping& dm,
                                  const BoxArray& ba,
                                  const Box& domain,
                                  bool with_land_forcing,
                                  bool keep_direct_shortwave)
{
    if (!radiation_options.enabled) { return; }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!keep_direct_shortwave || with_land_forcing,
        "Two-stream direct-sw_flux retention requires land-model radiativetransfer forcing");
    m_radiation_options = &radiation_options;
    m_rdOverCp = rdOverCp;

    AMREX_ASSERT(lev > 0 || rad_boxes_cover_column(ba, domain));
    amrex::ignore_unused(ba, domain);

    if (radiation_options.ebal_enable) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_restore_ground != nullptr,
            "DualFluxRadiation::allocate_level_flags: sim.radiativetransfer.ebal_enable is set but no "
            "force-restore ground is attached (bind_land_source)");
        m_shortwave_albedo[lev].reset();
        m_longwave_emissivity[lev].reset();
        m_surface_temperature[lev].reset();
    } else {
        const IntVect surface_ghosts{1,1,0};
        m_shortwave_albedo[lev]   = std::make_unique<MultiFab>(ba2d, dm, 1, surface_ghosts);
        m_longwave_emissivity[lev] = std::make_unique<MultiFab>(ba2d, dm, 1, surface_ghosts);
        m_surface_temperature[lev]    = std::make_unique<MultiFab>(ba2d, dm, 1, surface_ghosts);
        m_shortwave_albedo[lev]->setVal(radiation_options.surface_albedo_shortwave);
        m_longwave_emissivity[lev]->setVal(radiation_options.surface_emissivity_longwave);
        m_surface_temperature[lev]->setVal(radiation_options.water_skin_temp);
    }

    if (with_land_forcing) {
        m_sw_down_surface[lev]  = std::make_unique<MultiFab>(ba2d, dm, 1, 0);
        m_lw_down_sfc[lev]  = std::make_unique<MultiFab>(ba2d, dm, 1, 0);
        m_zenith_cosine[lev] = std::make_unique<MultiFab>(ba2d, dm, 1, 0);
        m_sw_down_surface[lev]->setVal(landsurf_missing);
        m_lw_down_sfc[lev]->setVal(landsurf_missing);
        m_zenith_cosine[lev]->setVal(landsurf_missing);
        if (keep_direct_shortwave) {
            m_sw_direct_surface[lev] = std::make_unique<MultiFab>(ba2d, dm, 1, 0);
            m_sw_direct_surface[lev]->setVal(landsurf_missing);
        } else {
            m_sw_direct_surface[lev].reset();
        }
    } else {
        m_sw_down_surface[lev].reset();
        m_sw_direct_surface[lev].reset();
        m_lw_down_sfc[lev].reset();
        m_zenith_cosine[lev].reset();
    }
    m_veg[lev].reset();
    m_veg_zenith_cosine[lev].reset();
    m_veg_albedo[lev].reset();
    m_veg_top_level[lev] = -1;
    m_veg_step[lev] = -1;
    m_solid_mask[lev].reset();
    m_bldg_footprint[lev].reset();
    m_ground_shade[lev].reset();
    m_sw_beam_surface[lev].reset();
    m_ground_facades[lev].reset();
    m_ground_retain[lev].reset();
    m_bldg_top_k[lev].reset();
    m_bldg_top[lev].reset();
    m_bldg_top_step[lev] = -1;
    m_facades_step[lev] = -1;
    m_shade_step[lev] = -1;
    m_recalc_step[lev] = -1;
    m_occluded_step[lev] = -1;
    m_has_bldg_cover[lev] = 0;
    m_water_notice[lev] = -1;
    m_veg_epoch_time[lev] = 0.0;
    m_solar_day_of_year[lev] = 0.0;
    m_solar_decl_angle[lev] = 0.0;
    m_flux_tally[lev] = FluxTally{};
}

bool
DualFluxRadiation::nest_balance_active (int lev, const BoxArray& ba, const Box& dom) const
{
    return lev > 0 && m_restore_ground != nullptr && m_restore_ground->ebal_prognostic_active() &&
           !rad_boxes_cover_column(ba, dom) && rad_boxes_at_sfc(ba, dom) &&
           !has_bldg_cover(lev) && !has_land_forcing(lev);
}

void
DualFluxRadiation::supply_canopy_view (int lev, int m_top, bool albedo_from_ground)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(active(),
        "DualFluxRadiation::supply_canopy_view: sim.radiation_model is not BiStream");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(lev >= 0 && lev < static_cast<int>(m_shortwave_albedo.size()) && shortwave_albedo_data(lev),
        "DualFluxRadiation::supply_canopy_view: level " + std::to_string(lev) + " has not been defined");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_top >= 0,
        "DualFluxRadiation::supply_canopy_view: the top of the canopy_params must be at or above the surface");
    BoxList canopy_box_list = shortwave_albedo_data(lev)->boxArray().boxList();
    for (Box& b : canopy_box_list) { b.setRange(2, 0, m_top + 1); }
    m_veg[lev] = std::make_unique<MultiFab>(BoxArray(std::move(canopy_box_list)), shortwave_albedo_data(lev)->DistributionMap(),
                                               1, IntVect(1,1,1));
    m_veg_zenith_cosine[lev] = std::make_unique<MultiFab>(shortwave_albedo_data(lev)->boxArray(), shortwave_albedo_data(lev)->DistributionMap(),
                                                    1, IntVect(1,1,0));
    m_veg_albedo[lev].reset();
    if (albedo_from_ground) {
        m_veg_albedo[lev] = std::make_unique<MultiFab>(shortwave_albedo_data(lev)->boxArray(), shortwave_albedo_data(lev)->DistributionMap(),
                                                       2, IntVect(1,1,0));
        m_veg_albedo[lev]->setVal(0.0);
    }
    m_veg[lev]->setVal(0.0);
    m_veg_zenith_cosine[lev]->setVal(0.0);
    m_veg_top_level[lev] = m_top;
    m_veg_step[lev] = -1;
    m_veg_epoch_time[lev] = 0.0;
}

void
DualFluxRadiation::set_bldg_cover (int lev, const MultiFab& solid_mask, const Box& domain, bool take_ground_facades,
                                        bool start_on_bldg_tops)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(active(),
        "DualFluxRadiation::set_bldg_cover: sim.radiation_model is not BiStream");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(lev >= 0 && lev < static_cast<int>(m_shortwave_albedo.size()) && shortwave_albedo_data(lev),
        "DualFluxRadiation::set_bldg_cover: level " + std::to_string(lev) + " has not been defined");
    BoxList flat = solid_mask.boxArray().boxList();
    for (Box& b : flat) { b.setRange(2, 0); }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(BoxArray(std::move(flat)) == shortwave_albedo_data(lev)->boxArray() &&
                                     solid_mask.DistributionMap() == shortwave_albedo_data(lev)->DistributionMap(),
        "DualFluxRadiation::set_bldg_cover: the solid_mask is not on the level's grids");
    const BoxArray& ba2d = shortwave_albedo_data(lev)->boxArray();
    const DistributionMapping& dm = shortwave_albedo_data(lev)->DistributionMap();
    const int k0 = domain.smallEnd(2);
    int solid_ceiling_k = k0 - 1;
    {
        ReduceOps<ReduceOpMax> reduce_op;
        ReduceData<int> reduce_data(reduce_op);
        for (MFIter mfi(solid_mask); mfi.isValid(); ++mfi) {
            const auto blank = solid_mask.const_array(mfi);
            reduce_op.eval(mfi.validbox(), reduce_data, [=] AMREX_GPU_DEVICE (int i, int j, int k) -> GpuTuple<int> {
                return {(blank(i, j, k) >= Real(0.5)) ? k : std::numeric_limits<int>::lowest()};
            });
        }
        solid_ceiling_k = amrex::max(solid_ceiling_k, amrex::get<0>(reduce_data.value(reduce_op)));
        ParallelDescriptor::ReduceIntMax(solid_ceiling_k);
    }
    BoxList blank_box_list = solid_mask.boxArray().boxList();
    for (Box& b : blank_box_list) {
        const int hi = amrex::max(b.smallEnd(2), amrex::min(b.bigEnd(2), solid_ceiling_k));
        b.setBig(2, hi);
    }
    m_solid_mask[lev] = std::make_unique<iMultiFab>(BoxArray(std::move(blank_box_list)), dm, 1, 0);
    m_bldg_footprint[lev] = std::make_unique<MultiFab>(ba2d, dm, 1, 0);
    for (MFIter mfi(solid_mask); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        const auto blank = solid_mask.const_array(mfi);
        const auto solid = m_solid_mask[lev]->array(mfi);
        const auto cover_map_arr = m_bldg_footprint[lev]->array(mfi);
        ParallelFor((*m_solid_mask[lev])[mfi].box(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            solid(i, j, k) = (blank(i, j, k) >= Real(0.5)) ? 1 : 0;
        });
        if (bx.smallEnd(2) == k0) {
            ParallelFor(makeSlab(bx, 2, 0), [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept {
                cover_map_arr(i, j, 0) = (blank(i, j, k0) >= Real(0.5)) ? Real(1.0) : Real(0.0);
            });
        } else {
            ParallelFor(makeSlab(bx, 2, 0), [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept {
                cover_map_arr(i, j, 0) = Real(0.0);
            });
        }
    }
    m_has_bldg_cover[lev] = 1;
    bool sweeps = true;
    for (int ibox = 0; ibox < solid_mask.boxArray().size(); ++ibox) {
        const Box& b = solid_mask.boxArray()[ibox];
        sweeps = sweeps && b.smallEnd(2) == k0 && b.bigEnd(2) == domain.bigEnd(2);
    }
    if (m_radiation_options->ebal_enable && m_radiation_options->ebal_use_radiation_fluxes && m_radiation_options->shortwave_enabled && sweeps) {
        m_ground_shade[lev] = std::make_unique<MultiFab>(ba2d, dm, 1, 0);
        m_sw_beam_surface[lev] = std::make_unique<MultiFab>(ba2d, dm, 1, 0);
        m_ground_shade[lev]->setVal(0.0);
        m_sw_beam_surface[lev]->setVal(0.0);
    } else {
        m_ground_shade[lev].reset();
        m_sw_beam_surface[lev].reset();
    }
    m_ground_facades[lev].reset();
    m_ground_retain[lev].reset();
    if (take_ground_facades && m_ground_shade[lev] && m_radiation_options->longwave_enabled) {
        m_ground_facades[lev] = std::make_unique<MultiFab>(ba2d, dm, 3, 0);
        m_ground_retain[lev] = std::make_unique<MultiFab>(ba2d, dm, 3, 0);
        m_ground_facades[lev]->setVal(0.0);
        m_ground_retain[lev]->setVal(0.0);
    }
    m_facades_step[lev] = -1;
    m_bldg_top_k[lev].reset();
    m_bldg_top[lev].reset();
    if (start_on_bldg_tops && sweeps) {
        m_bldg_top_k[lev] = std::make_unique<iMultiFab>(ba2d, dm, 1, 0);
        m_bldg_top[lev] = std::make_unique<MultiFab>(ba2d, dm, BLDG_TOP_NCOMP, 0);
        m_bldg_top[lev]->setVal(0.0);
        for (MFIter mfi(*m_bldg_top_k[lev]); mfi.isValid(); ++mfi) {
            const auto solid = m_solid_mask[lev]->const_array(mfi);
            const auto roof_index_mf = m_bldg_top_k[lev]->array(mfi);
            const int zbox_hi = (*m_solid_mask[lev])[mfi].box().bigEnd(2);
            ParallelFor(makeSlab(mfi.validbox(), 2, 0), [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept {
                int k = k0;
                while (k <= zbox_hi && solid(i, j, k) != 0) { ++k; }
                roof_index_mf(i, j, 0) = k;
            });
        }
        Gpu::streamSynchronize();
    }
    m_bldg_top_step[lev] = -1;
    m_shade_step[lev] = -1;
    m_occluded_step[lev] = -1;
}

MultiFab*
DualFluxRadiation::roof_field_for_step (int lev, int nstep)
{
    if (!has_bldg_cover(lev) || !columns_start_on_roof(lev)) { return nullptr; }
    m_bldg_top_step[lev] = nstep;
    return m_bldg_top[lev].get();
}

MultiFab*
DualFluxRadiation::wall_buffer_for_step (int lev, int nstep)
{
    if (!has_bldg_cover(lev) || !gets_wall_buffer(lev)) { return nullptr; }
    m_facades_step[lev] = nstep;
    return m_ground_facades[lev].get();
}

MultiFab*
DualFluxRadiation::shadow_mask_for_step (int lev, int nstep)
{
    if (!has_bldg_cover(lev) || !m_ground_shade[lev]) { return nullptr; }
    m_shade_step[lev] = nstep;
    return m_ground_shade[lev].get();
}

void
DualFluxRadiation::mask_bldg_heating (int lev, MultiFab& heating_tendency) const
{
    if (!has_bldg_cover(lev)) { return; }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(heating_tendency.nComp() == 2 && heating_tendency.boxArray().size() == m_solid_mask[lev]->boxArray().size() &&
                                     heating_tendency.DistributionMap() == m_solid_mask[lev]->DistributionMap(),
        "DualFluxRadiation::mask_bldg_heating: the layer_heating_rate rates are not on the level's grids");
    for (MFIter mfi(heating_tendency); mfi.isValid(); ++mfi) {
        const Box sbx = (*m_solid_mask[lev])[mfi].box() & mfi.validbox();
        if (sbx.isEmpty()) { continue; }
        const auto q = heating_tendency.array(mfi);
        const auto solid = m_solid_mask[lev]->const_array(mfi);
        ParallelFor(sbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            if (solid(i, j, k) != 0) { q(i, j, k, 0) = 0.0; q(i, j, k, 1) = 0.0; }
        });
    }
}

void
transfer_surface_plane (const MultiFab& src_plane, MultiFab& dst)
{
    BoxList flat = dst.boxArray().boxList();
    for (Box& b : flat) { b.setRange(2, 0); }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        BoxArray(std::move(flat)) == src_plane.boxArray() &&
        dst.DistributionMap() == src_plane.DistributionMap(),
        "transfer_surface_plane: the destination's horizontal grids differ from the source's");
    for (MFIter mfi(dst); mfi.isValid(); ++mfi) {
        const Box& fab_box = dst[mfi].box();
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(fab_box.smallEnd(2) <= 0 && fab_box.bigEnd(2) >= 0,
            "transfer_surface_plane: the destination must hold the k = 0 plane in its valid or ghost region");
        const Box plane = makeSlab(mfi.validbox(), 2, 0);
        dst[mfi].template copy<RunOn::Device>(src_plane[mfi], plane, 0, plane, 0, 1);
    }
}

void
write_sland_shortwave_plane (const MultiFab& sw_plane, const MultiFab& beam_plane,
                           Real vis_band_fraction, MultiFab* beam_vis, MultiFab* beam_nir,
                           MultiFab* scattered_vis_mf, MultiFab* scattered_nir_mf)
{
    if (!beam_vis && !beam_nir && !scattered_vis_mf && !scattered_nir_mf) { return; }
    auto validate = [&] (const MultiFab* dst) {
        if (!dst) { return; }
        BoxList flat = dst->boxArray().boxList();
        for (Box& b : flat) { b.setRange(2, 0); }
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(BoxArray(std::move(flat)) == sw_plane.boxArray() &&
                                         dst->DistributionMap() == sw_plane.DistributionMap(),
            "BiStream SLM sw_flux destination grids differ from the sweep's surface grids");
    };
    validate(beam_vis);
    validate(beam_nir);
    validate(scattered_vis_mf);
    validate(scattered_nir_mf);
    for (MFIter mfi(sw_plane); mfi.isValid(); ++mfi) {
        auto output = [&] (MultiFab* dst) -> Array4<Real> {
            if (!dst) { return {}; }
            const Box& fab_box = (*dst)[mfi].box();
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(fab_box.smallEnd(2) <= 0 && fab_box.bigEnd(2) >= 0,
                "BiStream SLM sw_flux destination does not contain the k = 0 surface plane");
            return dst->array(mfi);
        };
        const bool wants_sun_vis = beam_vis != nullptr, wants_sun_nir = beam_nir != nullptr;
        const bool wants_sky_vis = scattered_vis_mf != nullptr, wants_sky_nir = scattered_nir_mf != nullptr;
        const auto dv = output(beam_vis), dn = output(beam_nir);
        const auto fv = output(scattered_vis_mf), fn = output(scattered_nir_mf);
        const auto sw = sw_plane.const_array(mfi), beam = beam_plane.const_array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const Real total = sw(i, j, k), raw_sun_flux = beam(i, j, k);
            Real sun_vis = landsurf_missing, sun_nir = landsurf_missing;
            Real vis_scatter_rad = landsurf_missing, nir_scatter_rad = landsurf_missing;
            if (amrex::Math::isfinite(total) && total >= 0.0 &&
                amrex::Math::isfinite(raw_sun_flux) && raw_sun_flux >= 0.0) {
                const Real direct = amrex::min(raw_sun_flux, total);
                const Real face_diffuse_flux = total - direct;
                sun_vis = vis_band_fraction * direct;
                sun_nir = direct - sun_vis;
                vis_scatter_rad = vis_band_fraction * face_diffuse_flux;
                nir_scatter_rad = face_diffuse_flux - vis_scatter_rad;
            }
            if (wants_sun_vis) { dv(i, j, k) = sun_vis; }
            if (wants_sun_nir) { dn(i, j, k) = sun_nir; }
            if (wants_sky_vis) { fv(i, j, k) = vis_scatter_rad; }
            if (wants_sky_nir) { fn(i, j, k) = nir_scatter_rad; }
        });
    }
}

void
DualFluxRadiation::store_land_forcing (int lev,
                                        MultiFab* sw_flux_down,
                                        MultiFab* lw_flux_down,
                                        MultiFab* zenith_cosine_dst,
                                        MultiFab* sw_direct_vis,
                                        MultiFab* sw_direct_nir,
                                        MultiFab* sw_diffuse_vis,
                                        MultiFab* sw_diffuse_nir) const
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(has_land_forcing(lev),
        "DualFluxRadiation::store_land_forcing: level " + std::to_string(lev) +
        " was not defined to supply a land-surface model's forcing");
    if (sw_flux_down != nullptr)       { transfer_surface_plane(*m_sw_down_surface[lev], *sw_flux_down); }
    if (lw_flux_down != nullptr)       { transfer_surface_plane(*m_lw_down_sfc[lev], *lw_flux_down); }
    if (zenith_cosine_dst != nullptr) { transfer_surface_plane(*m_zenith_cosine[lev], *zenith_cosine_dst); }
    if (sw_direct_vis || sw_direct_nir || sw_diffuse_vis || sw_diffuse_nir) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_sw_direct_surface[lev] != nullptr,
            "BiStream SLM sw_flux outputs need direct-beam storage");
        write_sland_shortwave_plane(*m_sw_down_surface[lev], *m_sw_direct_surface[lev], m_radiation_options->shortwave_visible_share,
                                  sw_direct_vis, sw_direct_nir, sw_diffuse_vis, sw_diffuse_nir);
    }
}

void
DualFluxRadiation::advance (int lev,
                             int nstep,
                             amrex::Real time,
                             amrex::Real step_duration,
                             const std::string& call_site,
                             const MultiFab& q_cell_prev,
                             const MultiFab* z_phys_nd,
                             const Geometry& geom,
                             LandModelHost& lsm,
                             const Vector<const MultiFab*>& radiation_input_fields,
                             bool multilayer_land_active,
                             MultiFab* heating_tendency,
                             MultiFab* rad_flux_mf,
                             const MultiFab* temp_surf,
                             const MultiFab* surface_sensible_flux,
                             const MultiFab* surface_latent_flux,
                             const MultiFab* north_mf,
                             const MultiFab* lon_fields,
                             double unix_seconds,
                             bool datetime_known,
                             const iMultiFab* land_flag_map,
                             const EBALSurfaceMaps& surface_map_set)
{
    BL_PROFILE("DualFluxRadiation::advance()");

    if (!active()) { return; }
    const RadiationChoice& radiation_options = *m_radiation_options;

    if (m_restore_ground != nullptr) { m_restore_ground->release_shortwave_restart(lev); }

    const bool on_child_level = lev > 0 && !rad_boxes_cover_column(q_cell_prev.boxArray(), geom.Domain());
    if (on_child_level && !nest_balance_active(lev, q_cell_prev.boxArray(), geom.Domain())) { return; }

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(call_site == "pre_dycore" || call_site == "post_dycore",
        "DualFluxRadiation::advance: call_site must be pre_dycore or post_dycore");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(lev < m_shortwave_albedo.size() && shortwave_albedo_data(lev) != nullptr,
        "DualFluxRadiation::advance called on a level allocate_level_flags has not built");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        shortwave_albedo_data(lev)->boxArray().size() == q_cell_prev.boxArray().size() &&
        shortwave_albedo_data(lev)->DistributionMap() == q_cell_prev.DistributionMap(),
        "DualFluxRadiation: the 2D surface fields and the 3D state are laid out differently");
    if (heating_tendency != nullptr) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(heating_tendency->nComp() == 2 &&
                                         heating_tendency->boxArray() == q_cell_prev.boxArray() &&
                                         heating_tendency->DistributionMap() == q_cell_prev.DistributionMap(),
            "DualFluxRadiation: heating_tendency must be the 2-component (SW, LW) field on the state's grids");
    }
    if (radiation_options.ebal_enable) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(land_engaged() && m_restore_ground->defined(lev),
            "DualFluxRadiation: ebal_enable is set but the force-restore ground of this level "
            "was not defined");
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!has_land_forcing(lev) || rad_flux_mf != nullptr ||
                                     call_site == "post_dycore",
        "DualFluxRadiation: supplying a land-surface model's forcing needs the rad_flux_mf array");
    if (call_site == "post_dycore" && radiation_options.ebal_prognostic_enable) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(step_duration > 0.0 && std::isfinite(step_duration),
            "DualFluxRadiation: the force-restore update needs a positive, finite step_duration");
    }

    const bool ebal_active = radiation_options.ebal_enable;
    const iMultiFab* const surface_balance_mask = ebal_active ? land_flag_map : nullptr;
    if (surface_balance_mask != nullptr) {
        AMREX_ALWAYS_ASSERT(shortwave_albedo_data(lev));
        ebal_assert_surface_mask_layout(surface_balance_mask, *shortwave_albedo_data(lev), "DualFluxRadiation::advance");
        if (m_water_notice[lev] < 0) {
            m_water_notice[lev] = ebal_surface_mask_has_water(surface_balance_mask) ? 1 : 0;
            if (m_water_notice[lev] == 1) {
                amrex::Print() << "DualFluxRadiation: level " << lev
                               << " has water columns in its land mask. The force-restore "
                               << "balance does not run on them; their thermal_ir_flux boundary is "
                               << (temp_surf != nullptr
                                   ? "the surface layer's surface temperature.\n"
                                   : "sim.water_skin_temp (there is no surface layer at the lower boundary).\n");
            }
        }
    }
    const bool surface_temp_is_external =
        (radiation_input_fields.size() > 0 && radiation_input_fields[0] != nullptr) ||
        (multilayer_land_active && soil_relax_land::has_land_field(lsm, lev, "t_sfc_mf"));
    if (call_site == "pre_dycore") {
        ReduceOps<ReduceOpMin, ReduceOpMin> dens_theta_ops;
        ReduceData<amrex::Real, amrex::Real> state_data(dens_theta_ops);
        using DensThetaTuple = typename decltype(state_data)::Type;
        for (MFIter mfi(q_cell_prev, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const auto& arr = q_cell_prev.const_array(mfi);
            dens_theta_ops.eval(mfi.tilebox(), state_data,
                [=] AMREX_GPU_DEVICE (int i, int j, int k) -> DensThetaTuple {
                    constexpr amrex::Real minus_infinity = -std::numeric_limits<amrex::Real>::infinity();
                    const amrex::Real rho = arr(i,j,k,ConsDensity_comp);
                    const amrex::Real rth = arr(i,j,k,RhoPotTemp_comp);
                    return {amrex::Math::isfinite(rho) ? rho : minus_infinity,
                            amrex::Math::isfinite(rth) ? rth : minus_infinity};
                });
        }
        auto dens_theta_tuple = state_data.value(dens_theta_ops);
        std::array<amrex::Real, 2> mins = {amrex::get<0>(dens_theta_tuple), amrex::get<1>(dens_theta_tuple)};
        ParallelDescriptor::ReduceRealMin(mins.data(), 2);
        const amrex::Real density_min = mins[0];
        const amrex::Real min_rho_theta = mins[1];
        if (!std::isfinite(density_min) || !std::isfinite(min_rho_theta)) {
            amrex::Abort("DualFluxRadiation: the state handed to the column sweep at level " +
                         std::to_string(lev) + ", step " + std::to_string(nstep) +
                         " has a non-finite density or rho*pottemp");
        }
        if (!(density_min > 0.0) || !(min_rho_theta > 0.0)) {
            amrex::Abort("DualFluxRadiation: the state handed to the column sweep at level " +
                         std::to_string(lev) + ", step " + std::to_string(nstep) +
                         " has a non-positive density (min " + std::to_string(density_min) +
                         ") or rho*pottemp (min " + std::to_string(min_rho_theta) + ")");
        }
    }

    const bool run_column_sweep = !on_child_level && (call_site != "post_dycore");

    if (!m_diagnostic_values[lev]) {
        m_diagnostic_values[lev] = std::make_unique<RadiationRecorder>(
            radiation_options.verbosity, radiation_options.diagnostic_file, lev,
            radiation_options.diagnostic_enable, radiation_options.diagnostic_stdout_enable,
            radiation_options.diagnostic_tagged_enable, radiation_options.diagnostic_regtest_line_enable,
            radiation_options.diagnostic_csv_enable, radiation_options.diagnostic_callsite_mode,
            radiation_options.diagnostic_dedup_tolerance);
    }
    RadiationRecorder& rad_diagnostics = *m_diagnostic_values[lev];


    amrex::Real SHORTWAVE_surface = 0.0;
    amrex::Real SOLAR_TOP = 0.0;
    amrex::Real SHORTWAVE_reflected_top = 0.0;
    amrex::Real LONGWAVE_net_surface = 0.0;
    amrex::Real LONGWAVE_emitted_top = 0.0;
    amrex::Real heating_peak_value = 0.0;
    amrex::Real ebal_residual_mean = std::numeric_limits<amrex::Real>::quiet_NaN();
    amrex::Real ebal_residual_max  = std::numeric_limits<amrex::Real>::quiet_NaN();

    amrex::Real surface_temp_mean = std::numeric_limits<amrex::Real>::quiet_NaN();
    amrex::Real surface_temp_max  = std::numeric_limits<amrex::Real>::quiet_NaN();
    amrex::Real surface_moisture_mean = std::numeric_limits<amrex::Real>::quiet_NaN();
    amrex::Real surface_moisture_max  = std::numeric_limits<amrex::Real>::quiet_NaN();

    const MultiFab& cons_ref_mf = q_cell_prev;

    if (cons_ref_mf.nComp() > 0 ) {

    ColumnRadParams sweep_params = make_column_rad_params(radiation_options, m_rdOverCp);
    if (run_column_sweep) {
        apply_solar_settings(sweep_params, radiation_options, m_orbit_params, unix_seconds, datetime_known, lev, nstep);
        m_solar_day_of_year[lev] = sweep_params.frac_day;
        m_solar_decl_angle[lev] = sweep_params.solar_declination_angle;
    }

        amrex::Real peak_heating_global = 0.0;
        amrex::Real sw_surface_total = 0.0;
        amrex::Real sw_up_toa_total = 0.0;
        amrex::Real lw_net_total = 0.0;
        amrex::Real lw_up_toa_total = 0.0;
        amrex::Real sw_toa_total = 0.0;
        amrex::Long column_count_total = 0;

        amrex::Real ebal_imbalance_sum = 0.0;
        amrex::Long ebal_column_count = 0;

        amrex::Real cloud_coverage = radiation_options.cloud_coverage;

        MultiFab* qheating_out_mf = heating_tendency;

        const bool shortwave_from_radiation = ebal_active &&
                                      radiation_options.ebal_use_radiation_fluxes &&
                                      !(multilayer_land_active && soil_relax_land::has_land_field(lsm, lev, "sav"));
        const bool longwave_from_radiation = ebal_active &&
                                      radiation_options.ebal_use_radiation_fluxes &&
                                      !(multilayer_land_active && soil_relax_land::has_land_field(lsm, lev, "fira"));

        if (ebal_active) {
            m_restore_ground->populate_surface_forcing(lev, lsm, radiation_input_fields, multilayer_land_active,
                                 shortwave_from_radiation, longwave_from_radiation,
                                 surface_sensible_flux, surface_latent_flux, geom.Domain().smallEnd(2),
                                 surface_map_set,
                                 has_bldg_cover(lev) ? m_bldg_footprint[lev].get() : nullptr,
                                 surface_balance_mask);
        }

        const Box& grid_domain = geom.Domain();
        const amrex::Real cell_height_z = geom.CellSize(2);
        const MultiFab* const sw_albedo_mf   = shortwave_albedo_data(lev);
        const MultiFab* const emissivity_lw_mf = longwave_emissivity_data(lev);
        const MultiFab* const skin_temp_mf     = skin_temp_view(lev);
        if (run_column_sweep) {
        for (MFIter mfi(cons_ref_mf, false); mfi.isValid(); ++mfi)
        {
            const Box& bx = mfi.validbox();

            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                bx.smallEnd(2) == grid_domain.smallEnd(2) &&
                bx.bigEnd(2)   == grid_domain.bigEnd(2),
                "BiStream radiativetransfer requires grids that span the domain in z; "
                "set amr.max_grid_size_z to at least amr.n_cell in z");
            const auto& state_cell_view = cons_ref_mf.const_array(mfi);

            Array4<const amrex::Real> height_nd_arr;
            if (z_phys_nd != nullptr) {
                height_nd_arr = z_phys_nd->const_array(mfi);
            }

            FArrayBox scratch_fab(column_rad_scratch_box(bx), ColumnRadScratch::COMPONENT_COUNT);
            Array4<amrex::Real> workspace_arr = scratch_fab.array();


            bool has_hetero_albedo_shortwave = false;
            Array4<const amrex::Real> spatial_albedo_sw_arr;
            const bool sland_albedo_split = m_sw_direct_surface[lev] && radiation_input_fields.size() > 5 &&
                radiation_input_fields[2] && radiation_input_fields[3] && radiation_input_fields[4] && radiation_input_fields[5];
            Array4<const amrex::Real> sland_albedo_sun_vis_arr, sland_albedo_sun_nir_arr;
            Array4<const amrex::Real> sland_albedo_sky_vis_arr, sland_albedo_sky_nir_arr;
            if (sland_albedo_split) {
                sland_albedo_sun_vis_arr = radiation_input_fields[2]->const_array(mfi);
                sland_albedo_sun_nir_arr = radiation_input_fields[3]->const_array(mfi);
                sland_albedo_sky_vis_arr = radiation_input_fields[4]->const_array(mfi);
                sland_albedo_sky_nir_arr = radiation_input_fields[5]->const_array(mfi);
            }
            {
                const MultiFab* land_albedo_mf = multilayer_land_active
                                           ? soil_relax_land::field(lsm, lev, soil_relax_land::albedo_field_name)
                                           : nullptr;
                if (land_albedo_mf != nullptr) {
                    spatial_albedo_sw_arr = land_albedo_mf->const_array(mfi);
                    has_hetero_albedo_shortwave = true;
                } else if (radiation_input_fields.size() > 2 && radiation_input_fields[2]) {
                    spatial_albedo_sw_arr = radiation_input_fields[2]->const_array(mfi);
                    has_hetero_albedo_shortwave = true;
                } else if (sw_albedo_mf) {
                    spatial_albedo_sw_arr = sw_albedo_mf->const_array(mfi);
                    has_hetero_albedo_shortwave = true;
                }
            }

            bool has_hetero_emissivity_longwave = false;
            Array4<const amrex::Real> spatial_emissivity_lw_arr;
            {
                std::string emissivity_var_name = "sfc_emis";
                int landsurf_field_idx = multilayer_land_active ? lsm.Get_FieldIndex(lev, emissivity_var_name) : -1;
                if (radiation_input_fields.size() > 1 && radiation_input_fields[1]) {
                    spatial_emissivity_lw_arr = radiation_input_fields[1]->const_array(mfi);
                    has_hetero_emissivity_longwave = true;
                } else if (landsurf_field_idx >= 0) {
                    auto land_data_ptr = lsm.Get_Field_Ptr(lev, landsurf_field_idx);
                    if (land_data_ptr) {
                        spatial_emissivity_lw_arr = land_data_ptr->const_array(mfi);
                        has_hetero_emissivity_longwave = true;
                    }
                } else if (emissivity_lw_mf) {
                    spatial_emissivity_lw_arr = emissivity_lw_mf->const_array(mfi);
                    has_hetero_emissivity_longwave = true;
                }
            }

            bool has_land_t_sfc = false;
            Array4<const amrex::Real> land_surface_temp_arr;
            bool has_ebal_t_sfc = false;
            Array4<const amrex::Real> ebal_surface_temp_arr;
            bool has_sfc_layer_model = false;
            Array4<const amrex::Real> surface_theta_arr;
            {
                std::string surface_temp_var_name = "t_sfc_mf";
                int landsurf_field_idx = multilayer_land_active ? lsm.Get_FieldIndex(lev, surface_temp_var_name) : -1;
                if (radiation_input_fields.size() > 0 && radiation_input_fields[0]) {
                    land_surface_temp_arr = radiation_input_fields[0]->const_array(mfi);
                    has_land_t_sfc = true;
                } else if (landsurf_field_idx >= 0) {
                    auto land_data_ptr = lsm.Get_Field_Ptr(lev, landsurf_field_idx);
                    if (land_data_ptr) {
                        land_surface_temp_arr = land_data_ptr->const_array(mfi);
                        has_land_t_sfc = true;
                    }
                }
                if (!has_land_t_sfc && radiation_options.ebal_prognostic_enable &&
                    ebal_active && skin_temp_mf) {
                    ebal_surface_temp_arr = skin_temp_mf->const_array(mfi);
                    has_ebal_t_sfc = true;
                }
                if (temp_surf != nullptr) {
                    surface_theta_arr = temp_surf->const_array(mfi);
                    has_sfc_layer_model = true;
                }
            }
            const EBALLandMaskView surface_mask_view = ebal_surface_mask_view(has_ebal_t_sfc ? surface_balance_mask : nullptr, mfi);

            const bool has_coordinates = (north_mf != nullptr) && (lon_fields != nullptr);
            Array4<const amrex::Real> latitude_arr, longitude_arr;
            if (has_coordinates) {
                latitude_arr = north_mf->const_array(mfi);
                longitude_arr = lon_fields->const_array(mfi);
            }

            const bool store_fluxes = (rad_flux_mf != nullptr);
            Array4<amrex::Real> rad_flux_cloudless_arr;
            FArrayBox rad_flux_overcast_fab;
            Array4<amrex::Real> rad_flux_overcast_arr;
            if (store_fluxes) {
                rad_flux_cloudless_arr = rad_flux_mf->array(mfi);
                if (cloud_coverage > 0.0) {
                    rad_flux_overcast_fab.resize(column_rad_scratch_box(bx), 4);
                    rad_flux_overcast_arr = rad_flux_overcast_fab.array();
                }
            }


            Array4<amrex::Real> sw_net_surface_out;
            Array4<amrex::Real> lw_net_surface_out;
            if (shortwave_from_radiation) {
                sw_net_surface_out = m_restore_ground->shortwave_net_data(lev)->array(mfi);
            }
            if (longwave_from_radiation) {
                lw_net_surface_out = m_restore_ground->longwave_net_data(lev)->array(mfi);
            }

            const bool feeds_land = has_land_forcing(lev);
            const bool feeds_sun_split = m_sw_direct_surface[lev] != nullptr;
            Array4<amrex::Real> sw_incoming_out, sw_sun_surface_out, lw_incoming_out, solar_cosine_out;
            if (feeds_land) {
                sw_incoming_out  = m_sw_down_surface[lev]->array(mfi);
                lw_incoming_out  = m_lw_down_sfc[lev]->array(mfi);
                solar_cosine_out = m_zenith_cosine[lev]->array(mfi);
                if (feeds_sun_split) { sw_sun_surface_out = m_sw_direct_surface[lev]->array(mfi); }
            }

            const bool feeds_canopy = supplies_veg_forcing(lev);
            const int  m_canopy_upper_k = feeds_canopy ? m_veg_top_level[lev] : 0;
            const bool shortwave_on = radiation_options.shortwave_enabled;
            Array4<amrex::Real> canopy_forcing_out, canopy_solar_cosine_out, canopy_albedo_out;
            const bool feeds_canopy_albedo = feeds_canopy && m_veg_albedo[lev];
            if (feeds_canopy_albedo) { canopy_albedo_out = m_veg_albedo[lev]->array(mfi); }
            if (feeds_canopy) {
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(store_fluxes,
                    "DualFluxRadiation: the canopy_params forcing of the building faces needs the rad_flux_mf array");
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_canopy_upper_k <= bx.length(2),
                    "DualFluxRadiation: the canopy_params reaches above the top of the column");
                canopy_forcing_out = m_veg[lev]->array(mfi);
                canopy_solar_cosine_out = m_veg_zenith_cosine[lev]->array(mfi);
            }

            const bool cover = has_bldg_cover(lev);
            const bool store_sun = cover && shortwave_from_radiation && m_sw_beam_surface[lev];
            Array4<const int> solid_mask_arr;
            Array4<amrex::Real> sw_sun_flux_out;
            int column_solid_top_k = bx.smallEnd(2) - 1;
            if (cover) {
                solid_mask_arr = m_solid_mask[lev]->const_array(mfi);
                column_solid_top_k = amrex::min(bx.bigEnd(2), (*m_solid_mask[lev])[mfi].box().bigEnd(2));
            }
            if (store_sun) { sw_sun_flux_out = m_sw_beam_surface[lev]->array(mfi); }
            MultiFab* const sfc_downwell_mf = land_engaged() ? m_restore_ground->nest_down_rad(lev) : nullptr;
            const bool store_incoming = store_fluxes && sfc_downwell_mf;
            Array4<amrex::Real> surface_downwelling_out;
            if (store_incoming) { surface_downwelling_out = sfc_downwell_mf->array(mfi); }
            const bool store_wall_ground = store_sun && gets_wall_buffer(lev);
            Array4<amrex::Real> ground_wall_out;
            if (store_wall_ground) {
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(store_fluxes,
                    "DualFluxRadiation: the walls' thermal_ir_flux on the ground (sim.ibebal.ground_sees_sky) needs the rad_flux_mf array");
                ground_wall_out = m_ground_retain[lev]->array(mfi);
            }

            const bool uses_roofs = cover && columns_start_on_roof(lev);
            Array4<const int> roof_index_arr;
            Array4<const amrex::Real> roof_field_arr;
            if (uses_roofs) {
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_bldg_top_step[lev] == nstep,
                    "DualFluxRadiation: the roof_field of level " + std::to_string(lev) + " are of step " +
                    std::to_string(m_bldg_top_step[lev]) + ", the sweep of step " + std::to_string(nstep) +
                    "; the immersed_somewhere-boundary balance must give them before the sweep (ATMSIM::Advance())");
                roof_index_arr = m_bldg_top_k[lev]->const_array(mfi);
                roof_field_arr = m_bldg_top[lev]->const_array(mfi);
            }

            const auto& lo = bx.loVect();
            const auto& hi = bx.hiVect();
            Box plane_box(IntVect(lo[0], lo[1], 0), IntVect(hi[0], hi[1], 0));

            amrex::Long column_count_box = static_cast<amrex::Long>(bx.length(0)) *
                                 static_cast<amrex::Long>(bx.length(1));
            column_count_total += column_count_box;

            FArrayBox qheating_local_fab;
            Array4<amrex::Real> qheating_cloudless_arr;
            if (qheating_out_mf != nullptr) {
                qheating_cloudless_arr = qheating_out_mf->array(mfi);
            } else {
                qheating_local_fab.resize(bx, 2);
                qheating_cloudless_arr = qheating_local_fab.array();
            }

            FArrayBox qheating_overcast_fab;
            Array4<amrex::Real> qheating_overcast_arr;
            if (cloud_coverage > 0.0) {
                qheating_overcast_fab.resize(bx, 2);
                qheating_overcast_arr = qheating_overcast_fab.array();
            }

            amrex::Real peak_heating_box = 0.0;
            amrex::Real sw_box_total = 0.0;
            amrex::Real sw_up_box_total = 0.0;
            amrex::Real lw_box_total = 0.0;
            amrex::Real lw_up_box_total = 0.0;
            amrex::Real sw_toa_box_total = 0.0;

            ReduceOps<ReduceOpMax, ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum> reduce_ops;
            ReduceData<amrex::Real, amrex::Real, amrex::Real, amrex::Real, amrex::Real, amrex::Real> reduce_data(reduce_ops);

            using ReduceTuple = typename decltype(reduce_data)::Type;

            reduce_ops.eval(plane_box, reduce_data,
                [=] AMREX_GPU_DEVICE (int i, int j, int  ) -> ReduceTuple
                {
                    amrex::Real peak_heating_cloudless = 0.0;
                    amrex::Real sw_flux_cloudless = 0.0;
                    amrex::Real sw_up_cloudless = 0.0;
                    amrex::Real lw_net_cloudless = 0.0;
                    amrex::Real lw_up_cloudless = 0.0;
                    amrex::Real sw_toa_cloudless = 0.0;
                    amrex::Real solar_cosine_col = 0.0;
                    amrex::Real sw_sun_cloudless = 0.0;
                    ColumnRadRoof roof_props;
                    const bool is_roof_column = uses_roofs && roof_field_arr(i, j, 0, BLDG_TOP_SET) > amrex::Real(0.5)
                                          && column_rad_starts_on_roof(roof_index_arr(i, j, 0), bx.smallEnd(2));
                    if (is_roof_column) {
                        roof_props.roof_base_index = roof_index_arr(i, j, 0);
                        roof_props.shortwave_refl = roof_field_arr(i, j, 0, BLDG_TOP_ALBEDO);
                        roof_props.emit_factor = roof_field_arr(i, j, 0, BLDG_TOP_EMISSIVITY);
                        roof_props.temperature = roof_field_arr(i, j, 0, BLDG_TOP_TEMPERATURE);
                        roof_props.lit = roof_field_arr(i, j, 0, BLDG_TOP_LIT);
                    }
                    const ColumnRadRoof* roof_props_ptr = is_roof_column ? &roof_props : nullptr;
                    column_rad_vertical_sweep(
                        i, j, bx, cell_height_z, state_cell_view, sweep_params,  false,
                        qheating_cloudless_arr,
                        peak_heating_cloudless, sw_flux_cloudless, sw_up_cloudless, lw_net_cloudless, lw_up_cloudless,
                        sw_toa_cloudless,
                        height_nd_arr, workspace_arr,
                        has_hetero_albedo_shortwave, &spatial_albedo_sw_arr,
                        has_hetero_emissivity_longwave, &spatial_emissivity_lw_arr,
                        has_land_t_sfc, &land_surface_temp_arr,
                        has_ebal_t_sfc && !surface_mask_view.water(i, j), &ebal_surface_temp_arr,
                        has_sfc_layer_model, &surface_theta_arr,
                        has_coordinates, &latitude_arr, &longitude_arr,
                        store_fluxes ? &rad_flux_cloudless_arr : nullptr,
                        &solar_cosine_col,
                        store_sun ? &sw_sun_cloudless : nullptr,
                        roof_props_ptr,
                        sland_albedo_split ? &sland_albedo_sun_vis_arr : nullptr,
                        sland_albedo_split ? &sland_albedo_sun_nir_arr : nullptr,
                        sland_albedo_split ? &sland_albedo_sky_vis_arr : nullptr,
                        sland_albedo_split ? &sland_albedo_sky_nir_arr : nullptr);

                    const amrex::Real sun_cloudless = (feeds_sun_split && shortwave_on && solar_cosine_col > 0.0)
                        ? workspace_arr(i, j, bx.smallEnd(2), ColumnRadScratch::BEAM_FLUX) : 0.0;
                    amrex::Real sun_mixed = sun_cloudless;
                    const bool column_lit = shortwave_on && solar_cosine_col > amrex::Real(0.0);
                    const amrex::Real sun_ground_cloudless = (store_incoming && column_lit)
                        ? workspace_arr(i, j, bx.smallEnd(2), ColumnRadScratch::BEAM_FLUX) : amrex::Real(0.0);
                    amrex::Real sun_ground_mixed = sun_ground_cloudless;
                    if (feeds_canopy) {
                        dual_stream_canopy_beam(i, j, bx.smallEnd(2), m_canopy_upper_k, workspace_arr,
                                               ColumnRadScratch::BEAM_FLUX, shortwave_on, solar_cosine_col,
                                               cloud_coverage, false, canopy_forcing_out);
                    }

                    amrex::Real peak_heating_mixed = peak_heating_cloudless;
                    amrex::Real sw_flux_mixed = sw_flux_cloudless;
                    amrex::Real sw_up_mixed = sw_up_cloudless;
                    amrex::Real lw_net_mixed = lw_net_cloudless;
                    amrex::Real lw_up_mixed = lw_up_cloudless;
                    amrex::Real sw_sun_mixed = sw_sun_cloudless;

                    if (cloud_coverage > 0.0) {
                         amrex::Real peak_heating_overcast = 0.0;
                         amrex::Real sw_flux_overcast = 0.0;
                         amrex::Real sw_up_overcast = 0.0;
                         amrex::Real lw_net_overcast = 0.0;
                         amrex::Real lw_up_overcast = 0.0;
                         amrex::Real sw_toa_overcast = 0.0;
                         amrex::Real sw_sun_overcast = 0.0;
                         column_rad_vertical_sweep(
                            i, j, bx, cell_height_z, state_cell_view, sweep_params,  true,
                            qheating_overcast_arr,
                            peak_heating_overcast, sw_flux_overcast, sw_up_overcast, lw_net_overcast, lw_up_overcast,
                            sw_toa_overcast,
                            height_nd_arr, workspace_arr,
                            has_hetero_albedo_shortwave, &spatial_albedo_sw_arr,
                            has_hetero_emissivity_longwave, &spatial_emissivity_lw_arr,
                            has_land_t_sfc, &land_surface_temp_arr,
                            has_ebal_t_sfc && !surface_mask_view.water(i, j), &ebal_surface_temp_arr,
                            has_sfc_layer_model, &surface_theta_arr,
                            has_coordinates, &latitude_arr, &longitude_arr,
                            store_fluxes ? &rad_flux_overcast_arr : nullptr,
                            nullptr,
                            store_sun ? &sw_sun_overcast : nullptr,
                            roof_props_ptr,
                            sland_albedo_split ? &sland_albedo_sun_vis_arr : nullptr,
                            sland_albedo_split ? &sland_albedo_sun_nir_arr : nullptr,
                            sland_albedo_split ? &sland_albedo_sky_vis_arr : nullptr,
                            sland_albedo_split ? &sland_albedo_sky_nir_arr : nullptr);

                        sw_flux_mixed = (1.0 - cloud_coverage) * sw_flux_cloudless +
                                      cloud_coverage * sw_flux_overcast;
                        sw_up_mixed = (1.0 - cloud_coverage) * sw_up_cloudless +
                                    cloud_coverage * sw_up_overcast;
                        lw_net_mixed = (1.0 - cloud_coverage) * lw_net_cloudless +
                                     cloud_coverage * lw_net_overcast;
                        lw_up_mixed = (1.0 - cloud_coverage) * lw_up_cloudless +
                                    cloud_coverage * lw_up_overcast;
                        sw_sun_mixed = (1.0 - cloud_coverage) * sw_sun_cloudless +
                                      cloud_coverage * sw_sun_overcast;
                        if (feeds_sun_split) {
                            const amrex::Real sun_overcast = (shortwave_on && solar_cosine_col > 0.0)
                                ? workspace_arr(i, j, bx.smallEnd(2), ColumnRadScratch::BEAM_FLUX) : 0.0;
                            sun_mixed = (1.0 - cloud_coverage) * sun_cloudless + cloud_coverage * sun_overcast;
                        }
                        const amrex::Real sun_ground_overcast = (store_incoming && column_lit)
                            ? workspace_arr(i, j, bx.smallEnd(2), ColumnRadScratch::BEAM_FLUX) : amrex::Real(0.0);
                        sun_ground_mixed = (1.0 - cloud_coverage) * sun_ground_cloudless +
                                        cloud_coverage * sun_ground_overcast;
                        peak_heating_mixed = std::max(peak_heating_cloudless, peak_heating_overcast);
                        if (feeds_canopy) {
                            dual_stream_canopy_beam(i, j, bx.smallEnd(2), m_canopy_upper_k, workspace_arr,
                                                   ColumnRadScratch::BEAM_FLUX, shortwave_on, solar_cosine_col,
                                                   cloud_coverage, true, canopy_forcing_out);
                        }

                        int kmin = bx.smallEnd(2);
                        int kmax = bx.bigEnd(2);
                        for (int k = kmin; k <= kmax; ++k) {
                            for (int comp = 0; comp < 2; ++comp) {
                                amrex::Real q_cloudless_val = qheating_cloudless_arr(i, j, k, comp);
                                amrex::Real q_overcast_val = qheating_overcast_arr(i, j, k, comp);
                                qheating_cloudless_arr(i, j, k, comp) =
                                    (1.0 - cloud_coverage) * q_cloudless_val +
                                    cloud_coverage * q_overcast_val;
                            }
                        }
                        if (store_fluxes) {
                            for (int k = kmin; k <= kmax + 1; ++k) {
                                for (int comp = 0; comp < 4; ++comp) {
                                    rad_flux_cloudless_arr(i, j, k, comp) =
                                        (1.0 - cloud_coverage) * rad_flux_cloudless_arr(i, j, k, comp) +
                                        cloud_coverage * rad_flux_overcast_arr(i, j, k, comp);
                                }
                            }
                        }
                    }

                    if (cover) {
                        bool column_has_solid = false;
                        for (int k = bx.smallEnd(2); k <= column_solid_top_k; ++k) {
                            if (solid_mask_arr(i, j, k) != 0) {
                                qheating_cloudless_arr(i, j, k, 0) = 0.0;
                                qheating_cloudless_arr(i, j, k, 1) = 0.0;
                                column_has_solid = true;
                            }
                        }
                        if (column_has_solid) {
                            amrex::Real q_max = 0.0;
                            for (int k = bx.smallEnd(2); k <= bx.bigEnd(2); ++k) {
                                q_max = amrex::max(q_max, std::abs(qheating_cloudless_arr(i, j, k, 0)) +
                                                          std::abs(qheating_cloudless_arr(i, j, k, 1)));
                            }
                            peak_heating_mixed = q_max;
                        }
                    }

                    if (shortwave_from_radiation) {
                        sw_net_surface_out(i, j, 0) = sw_flux_mixed;
                    }
                    if (store_sun) sw_sun_flux_out(i, j, 0) = sw_sun_mixed;
                    if (longwave_from_radiation) {
                        lw_net_surface_out(i, j, 0) = -lw_net_mixed;
                    }
                    if (store_incoming) {
                        const int bottom_cell_k = bx.smallEnd(2);
                        surface_downwelling_out(i, j, 0, LandEbalModel::SURFACE_DOWN_BEAM) = sun_ground_mixed;
                        surface_downwelling_out(i, j, 0, LandEbalModel::SURFACE_DOWN_DIFFUSE) =
                            amrex::max(amrex::Real(0.0), rad_flux_cloudless_arr(i, j, bottom_cell_k, 1) - sun_ground_mixed);
                        surface_downwelling_out(i, j, 0, LandEbalModel::SURFACE_DOWN_LONGWAVE) = rad_flux_cloudless_arr(i, j, bottom_cell_k, 3);
                    }

                    if (feeds_land) {
                        column_rad_land_forcing(i, j, bx.smallEnd(2), rad_flux_cloudless_arr,
                                                solar_cosine_col, sw_incoming_out(i, j, 0),
                                                lw_incoming_out(i, j, 0), solar_cosine_out(i, j, 0));
                        if (feeds_sun_split) {
                            sw_sun_surface_out(i, j, 0) = amrex::min(amrex::max(sun_mixed, amrex::Real(0.0)),
                                                               amrex::max(sw_incoming_out(i, j, 0), amrex::Real(0.0)));
                        }
                    }

                    if (store_wall_ground) {
                        const ColumnRadSurfaceAlbedos surface_albedo_pair = pick_column_rad_albedos(
                            i, j, &spatial_albedo_sw_arr, sweep_params, has_hetero_albedo_shortwave,
                            sland_albedo_split ? &sland_albedo_sun_vis_arr : nullptr,
                            sland_albedo_split ? &sland_albedo_sun_nir_arr : nullptr,
                            sland_albedo_split ? &sland_albedo_sky_vis_arr : nullptr,
                            sland_albedo_split ? &sland_albedo_sky_nir_arr : nullptr);
                        ground_wall_out(i, j, 0, 0) = rad_flux_cloudless_arr(i, j, bx.smallEnd(2), 3);
                        ground_wall_out(i, j, 0, 1) = amrex::Real(1.0) - surface_albedo_pair.face_diffuse_flux;
                        ground_wall_out(i, j, 0, 2) = pick_longwave_emissivity(
                            i, j, &spatial_emissivity_lw_arr, sweep_params,
                            has_hetero_emissivity_longwave ? SurfaceMap::PerColumn : SurfaceMap::Uniform);
                    }

                    if (feeds_canopy) {
                        canopy_solar_cosine_out(i, j, 0) = (solar_cosine_col > amrex::Real(0.0)) ? solar_cosine_col : amrex::Real(0.0);
                    }
                    if (feeds_canopy_albedo) {
                        if (is_roof_column) {
                            canopy_albedo_out(i, j, 0, 0) = roof_props.shortwave_refl * roof_props.lit;
                            canopy_albedo_out(i, j, 0, 1) = static_cast<amrex::Real>(roof_props.roof_base_index - bx.smallEnd(2));
                        } else {
                            const ColumnRadSurfaceAlbedos surface_albedo_pair = pick_column_rad_albedos(
                                i, j, &spatial_albedo_sw_arr, sweep_params, has_hetero_albedo_shortwave,
                                sland_albedo_split ? &sland_albedo_sun_vis_arr : nullptr,
                                sland_albedo_split ? &sland_albedo_sun_nir_arr : nullptr,
                                sland_albedo_split ? &sland_albedo_sky_vis_arr : nullptr,
                                sland_albedo_split ? &sland_albedo_sky_nir_arr : nullptr);
                            canopy_albedo_out(i, j, 0, 0) = surface_albedo_pair.direct;
                            canopy_albedo_out(i, j, 0, 1) = amrex::Real(0.0);
                        }
                    }

                    return {peak_heating_mixed, sw_flux_mixed, sw_up_mixed, lw_net_mixed, lw_up_mixed, sw_toa_cloudless};
                }
            );

            amrex::Gpu::synchronize();
            auto reduce_results = reduce_data.value(reduce_ops);
            peak_heating_box = amrex::get<0>(reduce_results);
            sw_box_total = amrex::get<1>(reduce_results);
            sw_up_box_total = amrex::get<2>(reduce_results);
            lw_box_total = amrex::get<3>(reduce_results);
            lw_up_box_total = amrex::get<4>(reduce_results);
            sw_toa_box_total = amrex::get<5>(reduce_results);

            peak_heating_global = std::max(peak_heating_global, peak_heating_box);
            sw_surface_total += sw_box_total;
            sw_up_toa_total += sw_up_box_total;
            lw_net_total += lw_box_total;
            lw_up_toa_total += lw_up_box_total;
            sw_toa_total += sw_toa_box_total;

        }
        if (run_column_sweep) {
            amrex::Real sums[5] = {sw_surface_total, sw_up_toa_total, lw_net_total, lw_up_toa_total, sw_toa_total};
            ParallelDescriptor::ReduceRealSum(sums, 5);
            sw_surface_total = sums[0]; sw_up_toa_total = sums[1];
            lw_net_total = sums[2];     lw_up_toa_total = sums[3];
            sw_toa_total = sums[4];
            ParallelDescriptor::ReduceLongSum(column_count_total);
            ParallelDescriptor::ReduceRealMax(peak_heating_global);
            if (supplies_veg_forcing(lev)) {
                const IntVect per = geom.periodicity().intVect();
                const Periodicity xy_periodicity(IntVect(per[0],per[1],0));
                m_veg[lev]->FillBoundary(xy_periodicity);
                m_veg_zenith_cosine[lev]->FillBoundary(xy_periodicity);
                if (m_veg_albedo[lev]) { m_veg_albedo[lev]->FillBoundary(xy_periodicity); }
                m_veg_step[lev] = nstep;
                m_veg_epoch_time[lev] = unix_seconds;
            }
            m_recalc_step[lev] = nstep;
            if (land_engaged() && rad_flux_mf != nullptr) { m_restore_ground->flag_surface_down_set(lev); }
        }
        }

        if (on_child_level && ebal_active && call_site == "pre_dycore") {
            const MultiFab* const child_downwelling = m_restore_ground->nest_down_rad(lev);
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!(shortwave_from_radiation || longwave_from_radiation) || child_downwelling,
                "DualFluxRadiation: the ground balance of nest level " + std::to_string(lev) +
                " takes the radiativetransfer, but the level keeps no downwelling field");
            const amrex::Real sigma = blackbody_sigma;
            amrex::Real sw_total = 0.0;
            amrex::Real lw_total = 0.0;
            amrex::Long column_count_box = 0;
            if (shortwave_from_radiation || longwave_from_radiation) {
                ReduceOps<ReduceOpSum, ReduceOpSum, ReduceOpSum> child_ops;
                ReduceData<amrex::Real, amrex::Real, amrex::Long> child_data(child_ops);
                using ChildFluxTuple = typename decltype(child_data)::Type;
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
                for (MFIter mfi(*child_downwelling, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                    const Box plane_box = makeSlab(mfi.tilebox(), 2, 0);
                    const auto down = child_downwelling->const_array(mfi);
                    const auto alb = (radiation_input_fields.size() > 2 && radiation_input_fields[2])
                                   ? radiation_input_fields[2]->const_array(mfi) : m_restore_ground->shortwave_albedo_data(lev)->const_array(mfi);
                    const auto emit_coef = (radiation_input_fields.size() > 1 && radiation_input_fields[1])
                                    ? radiation_input_fields[1]->const_array(mfi) : m_restore_ground->longwave_emissivity_data(lev)->const_array(mfi);
                    const auto t_s = (radiation_input_fields.size() > 0 && radiation_input_fields[0])
                                   ? radiation_input_fields[0]->const_array(mfi) : m_restore_ground->ebal_t_sfc(lev)->const_array(mfi);
                    const auto sw_net_out = shortwave_from_radiation ? m_restore_ground->shortwave_net_data(lev)->array(mfi) : Array4<amrex::Real>{};
                    const auto lw_net_out = longwave_from_radiation ? m_restore_ground->longwave_net_data(lev)->array(mfi) : Array4<amrex::Real>{};
                    const bool write_sw_child = shortwave_from_radiation;
                    const bool write_lw_child = longwave_from_radiation;
                    child_ops.eval(plane_box, child_data,
                        [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept -> ChildFluxTuple {
                            const amrex::Real direct_albedo = pick_shortwave_albedo(i, j, &alb, sweep_params, SurfaceMap::PerColumn);
                            const amrex::Real diffuse_albedo =
                                pick_diffuse_albedo(direct_albedo, sweep_params.surface_albedo_shortwave_diffuse);
                            const amrex::Real eps = pick_longwave_emissivity(i, j, &emit_coef, sweep_params, SurfaceMap::PerColumn);
                            amrex::Real solar_net = 0.0;
                            amrex::Real thermal_net = 0.0;
                            ebal_nest_net_radiation(down(i, j, 0, LandEbalModel::SURFACE_DOWN_BEAM), down(i, j, 0, LandEbalModel::SURFACE_DOWN_DIFFUSE),
                                                   down(i, j, 0, LandEbalModel::SURFACE_DOWN_LONGWAVE), direct_albedo, diffuse_albedo, eps,
                                                   t_s(i, j, 0), sigma, solar_net, thermal_net);
                            if (write_sw_child) { sw_net_out(i, j, 0) = solar_net; }
                            if (write_lw_child) { lw_net_out(i, j, 0) = thermal_net; }
                            return {solar_net, thermal_net, amrex::Long(1)};
                        });
                }
                auto child_tuple = child_data.value(child_ops);
                sw_total = amrex::get<0>(child_tuple);
                lw_total = amrex::get<1>(child_tuple);
                column_count_box = amrex::get<2>(child_tuple);
                amrex::Real sums[2] = {sw_total, lw_total};
                ParallelDescriptor::ReduceRealSum(sums, 2);
                sw_total = sums[0];
                lw_total = sums[1];
                ParallelDescriptor::ReduceLongSum(column_count_box);
            }
            constexpr amrex::Real nan = std::numeric_limits<amrex::Real>::quiet_NaN();
            const amrex::Real inv_count = (column_count_box > 0) ? amrex::Real(1.0) / static_cast<amrex::Real>(column_count_box) : nan;
            m_flux_tally[lev] = FluxTally{true, sw_total * inv_count, nan, nan, -lw_total * inv_count, nan, nan};
            m_restore_ground->flag_surface_down_set(lev);
        }

        if (run_column_sweep && qheating_out_mf != nullptr &&
            (qheating_out_mf->contains_nan(0, 2, 0) || qheating_out_mf->contains_inf(0, 2, 0))) {
            amrex::Abort("DualFluxRadiation: non-finite layer_heating_rate rate after the column sweep at level " +
                         std::to_string(lev) + ", step " + std::to_string(nstep));
        }

        if (radiation_options.ebal_diagnostic_enable && !radiation_options.ebal_enable && lev == 0) {
            static bool warned_ebal_misconfig = false;
            if (!warned_ebal_misconfig && ParallelDescriptor::IOProcessor()) {
                Print() << "WARNING: sim.radiativetransfer.ebal_diagnostic_enable=true but "
                           "ebal_enable=false; SEB residual diagnostics will report NaN. "
                           "Set sim.radiativetransfer.ebal_enable=true to enable SEB field "
                           "spectral_group.\n";
                warned_ebal_misconfig = true;
            }
        }
        const bool cover_ebal = ebal_active && has_bldg_cover(lev);
        if (cover_ebal && call_site == "post_dycore") {
            const bool use_sun = shortwave_from_radiation && m_ground_shade[lev] && m_flux_tally[lev].valid &&
                                   m_occluded_step[lev] != m_recalc_step[lev];
            if (use_sun) {
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_shade_step[lev] == m_recalc_step[lev],
                    "DualFluxRadiation: the ground's shadow on level " + std::to_string(lev) + " is of step " +
                    std::to_string(m_shade_step[lev]) + ", its sweep of step " + std::to_string(m_recalc_step[lev]) +
                    "; the immersed_somewhere-boundary balance must give it between the sweep and the update (ATMSIM::Advance())");
            }
            const bool use_wall_flux = use_sun && gets_wall_buffer(lev) && longwave_from_radiation;
            if (use_wall_flux) {
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_facades_step[lev] == m_recalc_step[lev],
                    "DualFluxRadiation: what the walls send to the ground on level " + std::to_string(lev) + " is of step " +
                    std::to_string(m_facades_step[lev]) + ", its sweep of step " + std::to_string(m_recalc_step[lev]) +
                    "; the immersed_somewhere-boundary balance must give it between the sweep and the update (ATMSIM::Advance())");
            }
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
            for (MFIter mfi(*m_restore_ground->shortwave_net_data(lev), TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                const Box plane_box = makeSlab(mfi.tilebox(), 2, 0);
                const auto sw = m_restore_ground->shortwave_net_data(lev)->array(mfi);
                const auto cover_map_arr = m_bldg_footprint[lev]->const_array(mfi);
                const auto shadow = use_sun ? m_ground_shade[lev]->const_array(mfi) : Array4<const Real>{};
                const auto beam = use_sun ? m_sw_beam_surface[lev]->const_array(mfi) : Array4<const Real>{};
                const auto walls = use_wall_flux ? m_ground_facades[lev]->const_array(mfi) : Array4<const Real>{};
                const auto keep = use_wall_flux ? m_ground_retain[lev]->const_array(mfi) : Array4<const Real>{};
                const auto lw = use_wall_flux ? m_restore_ground->longwave_net_data(lev)->array(mfi) : Array4<Real>{};
                ParallelFor(plane_box, [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept {
                    if (cover_map_arr(i, j, 0) > Real(0.5)) {
                        sw(i, j, 0) = 0.0;
                        return;
                    }
                    if (use_wall_flux) {
                        const GroundWallIncrement t = dual_stream_ground_wall_increment(
                            sw(i, j, 0), beam(i, j, 0), walls(i, j, 0, 0), walls(i, j, 0, 1), walls(i, j, 0, 2),
                            keep(i, j, 0, 0), keep(i, j, 0, 1), keep(i, j, 0, 2));
                        sw(i, j, 0) += t.wall_shortwave;
                        lw(i, j, 0) += t.wall_longwave;
                    }
                    if (use_sun && shadow(i, j, 0) > Real(0.5)) {
                        sw(i, j, 0) -= beam(i, j, 0);
                    }
                });
            }
            if (use_sun) { m_occluded_step[lev] = m_recalc_step[lev]; }
        }
        if (ebal_active && call_site == "post_dycore" && m_flux_tally[lev].valid) { m_restore_ground->flag_ebal_updated(lev); }

        if (radiation_options.ebal_diagnostic_enable && ebal_active) {
            const LandEbalModel::Residual r =
                m_restore_ground->residual(lev, cover_ebal ? m_bldg_footprint[lev].get() : nullptr, surface_balance_mask);
            ebal_imbalance_sum = r.sum;
            ebal_residual_max = r.max;
            ebal_column_count = r.columns;
        }

        const bool ebal_radiation_ready = m_flux_tally[lev].valid ||
                                         (!on_child_level && !(shortwave_from_radiation || longwave_from_radiation));
        if (radiation_options.ebal_prognostic_enable && ebal_active &&
            call_site == "post_dycore" && ebal_radiation_ready) {
            const LandEbalModel::StepDiagnostics st =
                m_restore_ground->step(lev, nstep, step_duration, surface_temp_is_external,
                             cover_ebal ? m_bldg_footprint[lev].get() : nullptr, surface_balance_mask);
            surface_temp_mean = st.surface_temp_mean;
            surface_temp_max  = st.surface_temp_max;
            surface_moisture_mean = st.surface_moisture_mean;
            surface_moisture_max  = st.surface_moisture_max;
        }
        if (on_child_level) {
            return;
        }
        if (run_column_sweep) {
            if (column_count_total > 0) {
                const amrex::Real inv_count = 1.0 / static_cast<amrex::Real>(column_count_total);
                SHORTWAVE_surface     = sw_surface_total * inv_count;
                SOLAR_TOP         = sw_toa_total * inv_count;
                SHORTWAVE_reflected_top      = sw_up_toa_total * inv_count;
                LONGWAVE_net_surface = lw_net_total * inv_count;
                LONGWAVE_emitted_top      = lw_up_toa_total * inv_count;
            }
            heating_peak_value = peak_heating_global;
            m_flux_tally[lev] = FluxTally{true, SHORTWAVE_surface, SOLAR_TOP, SHORTWAVE_reflected_top,
                                        LONGWAVE_net_surface, LONGWAVE_emitted_top,
                                        heating_peak_value};
        } else {
            const FluxTally& cached = m_flux_tally[lev];
            if (!cached.valid) {
                return;
            }
            SHORTWAVE_surface       = cached.SHORTWAVE_surface;
            SOLAR_TOP           = cached.SOLAR_TOP;
            SHORTWAVE_reflected_top        = cached.SHORTWAVE_reflected_top;
            LONGWAVE_net_surface   = cached.LONGWAVE_net_surface;
            LONGWAVE_emitted_top        = cached.LONGWAVE_emitted_top;
            heating_peak_value = cached.heating_peak_value;
        }

        if (radiation_options.ebal_diagnostic_enable && ebal_active && ebal_column_count > 0) {
            ebal_residual_mean = ebal_imbalance_sum / static_cast<amrex::Real>(ebal_column_count);
        } else {
            ebal_residual_mean = std::numeric_limits<amrex::Real>::quiet_NaN();
            ebal_residual_max = std::numeric_limits<amrex::Real>::quiet_NaN();
        }

    }

    if (radiation_options.verbosity >= 1 && ParallelDescriptor::IOProcessor()) {
        Print() << "RadiativeTransfer diagnostics at step " << nstep << ":\n"
                << "  SW TOA = " << SOLAR_TOP << " W/m^2\n"
                << "  SW surface = " << SHORTWAVE_surface << " W/m^2\n"
                << "  SW up (TOA) = " << SHORTWAVE_reflected_top << " W/m^2\n"
                << "  LW net (surface) = " << LONGWAVE_net_surface << " W/m^2\n"
                << "  LW up (TOA) = " << LONGWAVE_emitted_top << " W/m^2\n"
                << "  Max layer_heating_rate rate = " << heating_peak_value << " K/s\n";
        if (radiation_options.ebal_diagnostic_enable && std::isfinite(ebal_residual_mean)) {
            Print() << "  SEB residual (mean) = " << ebal_residual_mean << " W/m^2\n"
                    << "  SEB residual (max) = " << ebal_residual_max << " W/m^2\n";
        }
        if (radiation_options.ebal_prognostic_enable && std::isfinite(surface_temp_mean)) {
            Print() << "  Surface temperature (mean) = " << surface_temp_mean << " K\n"
                    << "  Surface temperature (max) = " << surface_temp_max << " K\n"
                    << "  Surface humidity_in (mean) = " << surface_moisture_mean << " m^3/m^3\n"
                    << "  Surface humidity_in (max) = " << surface_moisture_max << " m^3/m^3\n";
        }
    }

    rad_diagnostics.append(nstep, time, call_site, SHORTWAVE_surface, SOLAR_TOP,
                    SHORTWAVE_reflected_top, LONGWAVE_net_surface, LONGWAVE_emitted_top, heating_peak_value,
                    ebal_residual_mean, ebal_residual_max,
                    surface_temp_mean, surface_temp_max, surface_moisture_mean, surface_moisture_max);
}
