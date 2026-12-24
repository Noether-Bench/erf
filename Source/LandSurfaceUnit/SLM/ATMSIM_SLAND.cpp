#include <ATMSIM_SLAND.H>
#include <algorithm>
#include "ATMSIM_SLAND_DefaultParams.H"
#include "ATMSIM_STATE_LAW.H"
#include "ATMSIM_HorizontalTiles.H"
#include "AtmSim_Constants.H"
#include "AtmSim_PlanarBoundary.H"
#include "ATMSIM_SaturationUtils.H"
#include "ATMSIM_SurfaceKindInterp.H"
#include <AMReX_PlotFileUtil.H>
#include "ATMSIM.H"

#include <array>
#include <iomanip>
#include <limits>
#include <optional>
#include <set>
#include <sstream>
#include <utility>
#include <AMReX_Math.H>

using namespace amrex;

namespace {

std::string
layer_dz_text (const std::vector<Real>& dz)
{
    std::string str;
    for (const Real v : dz) { str += (str.empty() ? "" : " ") + std::to_string(v); }
    return str;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr
bool sland_is_meso_lcz (const int v) noexcept { return v >= 51 && v <= 61; }

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr
int sland_class_from_meso (const int v) noexcept { return sland_is_meso_lcz(v) ? 13 : v; }

Long
tally_vegtype_issues (const MultiFab& veg_kind, const int khi, const int lev)
{
    auto const& veg_kind_const_ma = veg_kind.const_arrays();
    const auto r = ParReduce(TypeList<ReduceOpSum, ReduceOpSum, ReduceOpMin, ReduceOpMax>{},
                             TypeList<Long, Long, int, int>{}, veg_kind, IntVect(0),
        [=] AMREX_GPU_DEVICE (int box_no, int i, int j, int k) noexcept
            -> GpuTuple<Long, Long, int, int>
        {
            constexpr int no_lo = std::numeric_limits<int>::max();
            constexpr int no_hi = std::numeric_limits<int>::lowest();
            if (k != khi) { return {0, 0, no_lo, no_hi}; }
            const Real vr = veg_kind_const_ma[box_no](i, j, k);
            if (!amrex::Math::isfinite(vr)) { return {1, 0, no_lo, no_hi}; }
            const int v = static_cast<int>(vr);
            const bool lcz = sland_is_meso_lcz(v);
            const bool bad = !((v >= 0 && v <= 21) || lcz);
            return {bad ? 1 : 0, lcz ? 1 : 0, bad ? v : no_lo, bad ? v : no_hi};
        });
    Long bad_count = amrex::get<0>(r);
    Long n_urban_cats = amrex::get<1>(r);
    int nonfinite_min = amrex::get<2>(r);
    int nonfinite_max = amrex::get<3>(r);
    ParallelDescriptor::ReduceLongSum({bad_count, n_urban_cats});
    ParallelDescriptor::ReduceIntMin(nonfinite_min);
    ParallelDescriptor::ReduceIntMax(nonfinite_max);
    if (bad_count > 0) {
        const std::string range = (nonfinite_min <= nonfinite_max)
            ? "from " + std::to_string(nonfinite_min) + " to " + std::to_string(nonfinite_max)
            : "none of them finite";
        amrex::Abort("SLM: MESO veg_type_map categories must be in [0, 21], where 0 denotes "
                     "water/non-land, or a MESO urban_module local climate zone 51-61; " +
                     std::to_string(bad_count) + " cells of level " + std::to_string(lev) +
                     " hold others, " + range);
    }
    return n_urban_cats;
}

}

void
SLM::Define (SolverSettings& sc)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        sc.moist_physics_kind != MoistureScheme::None,
        "The SLM land surface model requires a humidity_in model: it exchanges water vap_transfer "
        "with the atmospheric state, which has no RhoQ1 component when "
        "sim.humidity_treatment = None.  Set sim.humidity_treatment, "
        "or choose a different sim.land_surface_model.");

    terrain_enabled = sc.terrain_mode != TerrainKind::None;

    m_init_mode = sc.startup_mode;

    if (sc.startup_mode == InitialSource::MESOInput || sc.startup_mode == InitialSource::PreprocFiles) {
        amrex::Print() << " SLM is initializing from "
                       << ((sc.startup_mode == InitialSource::MESOInput) ? "MESOInput" : "preprocfiles")
                       << " data!" << std::endl;
        use_mesoinput = true;
    } else {
        use_mesoinput = false;
    }
}

void
SLM::Init (const int& lev,
           const MultiFab& state_working,
           const MultiFab&  ,
           const MultiFab&  ,
           const Geometry& geom,
           const Geometry& geom0,
           Vector<BCRec>& domain_bc_records,
           IntVect&  ,
           const Real& dt,
           std::unique_ptr<amrex::MultiFab>& z_phys_nd_given,
           Vector<Vector<std::string>>& init_data_paths)
{
    m_lev = lev;
    m_time_step = dt;
    m_geom = geom;
    m_level0_geom = geom0;
    m_domain_bc_records = domain_bc_records;
    z_phys_nd = z_phys_nd_given.get();

    ParmParse pp("slm");

    pp.query("use_parameter_file", load_param_file);
    if (use_mesoinput && !load_param_file) {
        amrex::Abort("SLM: initializing from MESOInput or PreprocFiles requires slm.use_parameter_file = true "
                     "so that land categories above 16 get their parameters from the LSM-MP table");
    }

    const bool have_layer_count = pp.contains("soil_layer_total");
    const bool have_soil_dz    = pp.contains("soil_dz");
    pp.query("soil_layer_total", m_soil_layer_count);
    m_landsurf_soil_dz.clear();
    pp.queryarr("soil_dz", m_landsurf_soil_dz);

    Vector<Real> data_layer_thick;
    std::string source_label;
    amrex::ignore_unused(init_data_paths);

    if (!data_layer_thick.empty()) {
        const int n_data_layers = static_cast<int>(data_layer_thick.size());
        if (!have_soil_dz) {
            if (have_layer_count && m_soil_layer_count != n_data_layers) {
                amrex::Abort("SLM: slm.soil_layer_total = " + std::to_string(m_soil_layer_count) + " but " + source_label
                             + " has " + std::to_string(n_data_layers) + " layers ("
                             + layer_dz_text(data_layer_thick) + " m); leave slm.soil_layer_total and slm.soil_dz unset to use them");
            }
            m_soil_layer_count = n_data_layers;
            m_landsurf_soil_dz = data_layer_thick;
            amrex::Print() << "SLM: " << m_soil_layer_count << " soil layers from " << source_label << ": "
                           << layer_dz_text(m_landsurf_soil_dz) << " m" << std::endl;
        } else {
            bool match = (static_cast<int>(m_landsurf_soil_dz.size()) == n_data_layers);
            for (int k = 0; match && k < n_data_layers; ++k) {
                match = std::abs(m_landsurf_soil_dz[k] - data_layer_thick[k]) <= Real(1.e-6) * data_layer_thick[k];
            }
            if (!match) {
                amrex::Abort("SLM: slm.soil_dz = " + layer_dz_text(m_landsurf_soil_dz) + " differs from "
                             + source_label + ", " + layer_dz_text(data_layer_thick)
                             + " m; set it to those, or leave slm.soil_layer_total and slm.soil_dz unset to use them");
            }
        }
    } else if (!have_soil_dz) {
        amrex::Abort("SLM: slm.soil_dz is required -- the thicknesses in m of the slm.soil_layer_total soil "
                     "layers (" + std::to_string(m_soil_layer_count) + " unless set), from the top down");
    }

    if (m_soil_layer_count < 2) {
        amrex::Abort("SLM: soil_layer_total must be at least 2");
    }
    if (static_cast<int>(m_landsurf_soil_dz.size()) != m_soil_layer_count) {
        amrex::Abort("SLM: slm.soil_dz has " + std::to_string(m_landsurf_soil_dz.size())
                     + " values but slm.soil_layer_total is " + std::to_string(m_soil_layer_count));
    }
    for (int k = 0; k < static_cast<int>(m_landsurf_soil_dz.size()); ++k) {
        if (!std::isfinite(m_landsurf_soil_dz[k]) || m_landsurf_soil_dz[k] <= zero) {
            amrex::Abort("SLM: soil_dz values must be finite and positive");
        }
    }

    Box domain = geom.Domain();
    k_top_lsm    = domain.smallEnd(2) - 1;
    k_bottom_lsm    = k_top_lsm - m_soil_layer_count + 1;

    LsmDataVarIndex.resize(m_data_var_count);
    LsmDataVarIndex = {
      LsmVar_SLAND::sfc_tsurf_slot,         LsmVar_SLAND::ustar,        LsmVar_SLAND::temp_star,       LsmVar_SLAND::moist_star,
      LsmVar_SLAND::tv,            LsmVar_SLAND::mv,           LsmVar_SLAND::soil_temp,       LsmVar_SLAND::soil_moist,
      LsmVar_SLAND::sand_percent,          LsmVar_SLAND::clay_percent,         LsmVar_SLAND::soil_layer_depth,
      LsmVar_SLAND::bottom_flux_u,          LsmVar_SLAND::bottom_flux_v,         LsmVar_SLAND::bottom_flux_q,
      LsmVar_SLAND::bottom_flux_t,          LsmVar_SLAND::precip_rate_surf,        LsmVar_SLAND::ref_rain_rate,
      LsmVar_SLAND::ref_sw_dir_vis,  LsmVar_SLAND::ref_sw_dir_nir, LsmVar_SLAND::ref_sw_dif_vis,
      LsmVar_SLAND::ref_sw_dif_nir, LsmVar_SLAND::ref_lw_down,        LsmVar_SLAND::cos_solar_zenith, LsmVar_SLAND::tref,
      LsmVar_SLAND::wind_ref_x,          LsmVar_SLAND::ref_wind_y,         LsmVar_SLAND::dref,
      LsmVar_SLAND::ref_humidity_id,          LsmVar_SLAND::pref,         LsmVar_SLAND::node_height,
      LsmVar_SLAND::soil_temp_nudge,   LsmVar_SLAND::soil_moist_nudge,  LsmVar_SLAND::lai,
      LsmVar_SLAND::veg_kind,       LsmVar_SLAND::soil_category,     LsmVar_SLAND::cover_fraction, LsmVar_SLAND::veg_fraction_min, LsmVar_SLAND::veg_fraction_max,
      LsmVar_SLAND::surface_emissivity,      LsmVar_SLAND::surface_albedo_nir,  LsmVar_SLAND::surface_albedo_vis,
      LsmVar_SLAND::surface_albedo_nir_diffuse, LsmVar_SLAND::surface_albedo_vis_diffuse,
      LsmVar_SLAND::soil_transpiration_frac};

    LsmDataLabel.resize(m_data_var_count);
    LsmDataLabel = {"sfc_tsurf_slot",         "ustar",          "temp_star",
                  "moist_star",         "tveg",           "mv",
                  "soil_temp_top",         "wsoil",          "sand_percent",
                  "clay_percent",          "layer_width", "surface_u",
                  "surface_v",     "surface_vapor",  "surface_heat",
                  "precip_soil",   "ref_precip",     "SW_dw_dir_vis",
                  "SW_dw_dir_nir", "SW_dw_dif_vis",  "SW_dw_dif_nir",
                  "LW_dw",         "sun_incidence_cos",     "ref_t",          "ref_u",
                  "ref_v",         "ref_d",          "ref_q",
                  "ref_p",         "node_height",         "soil_temp_nudge",
                  "soil_moist_nudge",   "lai",            "veg_kind",
                  "soil_category",      "cover_fraction", "veg_fraction_min", "veg_fraction_max", "surface_emissivity",
                  "surface_albedo_nir",   "surface_albedo_vis", "surface_albedo_nir_diffuse", "surface_albedo_vis_diffuse",
                  "soil_transpiration_frac"};

    AMREX_ALWAYS_ASSERT(LsmDataVarIndex.size() == LsmDataLabel.size());
    AMREX_ALWAYS_ASSERT(static_cast<int>(LsmDataVarIndex.size()) == m_data_var_count);

    LsmFluxVarIndex.resize(m_flux_var_count);
    LsmFluxVarIndex = {LsmFlux_SLAND::t_flux_slot, LsmFlux_SLAND::vapor_sfc_flux, LsmFlux_SLAND::stress13_mf, LsmFlux_SLAND::stress23_mf, LsmFlux_SLAND::mo_len};

    LsmFluxLabel.resize(m_flux_var_count);
    LsmFluxLabel = {"t_flux_slot", "vapor_sfc_flux", "stress13_mf", "stress23_mf", "mo_len"};

    AMREX_ALWAYS_ASSERT(LsmFluxVarIndex.size() == LsmFluxLabel.size());
    AMREX_ALWAYS_ASSERT(static_cast<int>(LsmFluxVarIndex.size()) == m_flux_var_count);

    IntVect ng(1,1,1);
    BoxArray ba = state_working.boxArray();
    DistributionMapping dm = state_working.DistributionMap();
    BoxList surf_boxlist = ba.boxList();
    for (auto& b : surf_boxlist) {
        b.setBig(2, k_top_lsm);
        b.setSmall(2, k_bottom_lsm);
    }
    BoxArray surf_boxarray(std::move(surf_boxlist));

    const RealBox& dom_realbox = m_geom.ProbDomain();
    RealBox surf_realbox = dom_realbox;
    Real surf_z_top = dom_realbox.lo(2);
    Real surf_z_bot = surf_z_top;
    for (int k = 0; k < m_soil_layer_count; k++)
    {
        surf_z_bot -= m_landsurf_soil_dz[k];
    }
    surf_realbox.setHi(2,surf_z_top); surf_realbox.setLo(2,surf_z_bot);

    amrex::Box surf_domain = m_geom.Domain();
    surf_domain.setSmall(2, k_bottom_lsm);
    surf_domain.setBig(2, k_top_lsm);
    m_land_geom.define(surf_domain, surf_realbox, m_geom.Coord(), m_geom.isPeriodic());

    const RealBox& dom_realbox0 = m_level0_geom.ProbDomain();
    RealBox surf_realbox0 = dom_realbox0;
    Real surf_z_top0 = dom_realbox0.lo(2);
    Real surf_z_bot0 = surf_z_top0;
    for (int k = 0; k < m_soil_layer_count; ++k) {
        surf_z_bot0 -= m_landsurf_soil_dz[k];
    }
    surf_realbox0.setHi(2, surf_z_top0);
    surf_realbox0.setLo(2, surf_z_bot0);

    Box surf_domain0 = m_level0_geom.Domain();
    const int top_layer0 = surf_domain0.smallEnd(2) - 1;
    const int bottom_layer0 = top_layer0 - m_soil_layer_count + 1;
    surf_domain0.setSmall(2, bottom_layer0);
    surf_domain0.setBig(2, top_layer0);
    m_lsm_level0_geom.define(surf_domain0, surf_realbox0, m_level0_geom.Coord(), m_level0_geom.isPeriodic());

    BoxList surf_boxlist_2d = surf_boxarray.boxList();
    for (auto& b : surf_boxlist_2d) {
        b.setRange(2, 0, 1);
    }
    lsm_boxes_2d = BoxArray(std::move(surf_boxlist_2d));
    IntVect ng_surf2d(0, 0, 0);

    for (auto ivar = 0; ivar < LsmVar_SLAND::VarCount; ++ivar) {
        lsm_var_fields[ivar] = std::make_shared<MultiFab>(surf_boxarray, dm, 1, ng);
        lsm_var_fields[ivar]->setVal(zero);
    }

    for (auto ivar = 0; ivar < LsmFlux_SLAND::VarCount; ++ivar) {
        lsm_flux_fields[ivar] = std::make_shared<MultiFab>(lsm_boxes_2d, dm, 1, IntVect(1,1,0));
        lsm_flux_fields[ivar]->setVal(landsurf_missing);
    }

    unmapped_field_list.clear();
    for (int i = 0; i < LsmVar_SLAND::VarCount; i++) {
        int found = 0;
        for (int j = 0; j < m_data_var_count; j++) {
            if (LsmDataVarIndex[j] == i) {
                found = 1;
                break;
            }
        }
        if (!found) {
            unmapped_field_list.push_back(i);
        }
    }

    lsm_flux_fields[LsmFlux_SLAND::mo_len]->setVal(1.0E34);

    soil_temp_vars.define(surf_boxarray, dm, SLAND_DST::VarCount, 0);
    soil_moist_vars.define(surf_boxarray, dm, SLAND_DSW::VarCount, 0);
    soil_temp_vars.setVal(zero);
    soil_moist_vars.setVal(zero);

    is_land_field.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    is_land_field.setVal(1);

    land_category.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    root_layers.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    LAI.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    SAI.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    surface_temp_field.define(lsm_boxes_2d, dm, 1, ng_surf2d);

    canop_temp_mf.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    mw.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    mws.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    t_skin_mf.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    ground_skin_temp.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    canopy_air_temp.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    canopy_air_q.define(lsm_boxes_2d, dm, 1, ng_surf2d);

    t_sfc_mf.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    q_topsoil.define(lsm_boxes_2d, dm, 1, ng_surf2d);

    ground_q.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    dew_storage.define(lsm_boxes_2d, dm, 1, ng_surf2d);

    prev_albedo_field.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    snow_age_tau_field.define(lsm_boxes_2d, dm, 1, ng_surf2d);

    veg_category.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    veg_present.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    veg_heat_capacity.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    canopy_biomass.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    leaf_size.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    roughlen_surf.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    mix_length_sfc.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    specific_1.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    specific_2.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    veg_emissivity_lw.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    soil_emissivity_lw.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    ground_emissivity_lw.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    ztop_val.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    displacement_height.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    Rgl.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    min_canopy_resist.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    rc_scale_field.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    precip_extinction.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    water_mass_max.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    water_sat_max.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    SEALED_FRAC.define(lsm_boxes_2d, dm, 1, ng_surf2d);

    veg_heat_capacity.setVal(zero);
    canopy_biomass.setVal(0.02);
    leaf_size.setVal(0.04);
    roughlen_surf.setVal(zero);
    mix_length_sfc.setVal(zero);
    specific_1.setVal(zero);
    specific_2.setVal(zero);
    ztop_val.setVal(zero);
    displacement_height.setVal(zero);
    Rgl.setVal(zero);
    min_canopy_resist.setVal(zero);
    rc_scale_field.setVal(zero);
    precip_extinction.setVal(zero);
    water_mass_max.setVal(zero);
    water_sat_max.setVal(zero);
    SEALED_FRAC.setVal(zero);

    water_mass_inc.define(lsm_boxes_2d, dm, 1, ng_surf2d);

    evap_dry.define(lsm_boxes_2d, dm, 1, ng_surf2d);

    sensible_flux_canopy.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    sensible_flux_soil.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    sensible_flux_air.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    latent_flux_canopy.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    latent_flux_soil.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    latent_flux_air.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    evap_canopy.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    evap_soil.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    evap_air.define(lsm_boxes_2d, dm, 1, ng_surf2d);

    veg_emissivity_lw.setVal(zero);
    soil_emissivity_lw.setVal(0.98);
    ground_emissivity_lw.setVal(zero);
    veg_present.setVal(zero);

    r_a.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    r_b.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    r_c.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    r_d.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    soil_evap_res.define(lsm_boxes_2d, dm, 1, ng_surf2d);

    net_radiation_field.define(lsm_boxes_2d, dm, SLAND_NetRad::VarCount, ng_surf2d);
    canop_wet_frac.define(lsm_boxes_2d, dm, 1, ng_surf2d);

    sland_diag.define(lsm_boxes_2d, dm, SLAND_Diag::VarCount, ng_surf2d);
    sland_diag.setVal(zero);

    ref_height_field.define(lsm_boxes_2d, dm, 1, ng_surf2d);
    ref_height_field.setVal(zero);

    soil_evap_res.setVal(zero);
    latent_flux_air.setVal(zero);
    latent_flux_canopy.setVal(zero);
    sensible_flux_air.setVal(zero);
    sensible_flux_canopy.setVal(zero);
    evap_air.setVal(zero);
    evap_canopy.setVal(zero);
    evap_soil.setVal(zero);

    canop_temp_mf.setVal(zero);
    canopy_air_temp.setVal(zero);
    t_skin_mf.setVal(zero);
    ground_skin_temp.setVal(zero);
    canopy_air_q.setVal(zero);

    t_sfc_mf.setVal(zero);
    q_topsoil.setVal(zero);
    ground_q.setVal(zero);
    dew_storage.setVal(zero);
    canop_wet_frac.setVal(zero);

    mw.setVal(zero);
    mws.setVal(zero);
    water_mass_inc.setVal(zero);
    evap_dry.setVal(zero);

    r_a.setVal(zero);
    r_b.setVal(zero);
    r_c.setVal(zero);
    r_d.setVal(zero);
    soil_evap_res.setVal(zero);
    lsm_var_fields[LsmVar_SLAND::ustar]->setVal(0.1);
    lsm_var_fields[LsmVar_SLAND::temp_star]->setVal(zero);
    lsm_var_fields[LsmVar_SLAND::moist_star]->setVal(zero);

    load_from_inputs();

    if (!use_mesoinput) {
        lsm_var_fields[LsmVar_SLAND::soil_category]->setVal(one);
    }

    land_category.setVal(default_land_category);
    root_layers.setVal(m_soil_layer_count);
    LAI.setVal(LEAF_AREA_INIT);
    SAI.setVal(zero);
    surface_temp_field.setVal(zero);
    water_sat_max.setVal(water_sat_max_init);

    net_radiation_field.setVal(zero);

    prev_albedo_field.setVal(0.65);
    snow_age_tau_field.setVal(zero);

    lsm_var_fields[LsmVar_SLAND::cover_fraction]->setVal(one);

    if (!use_mesoinput) {
        sland_init();
    }

    if (!use_mesoinput) {
        Real dz       = m_geom.CellSize(2);
        const auto z_ground_mf = (terrain_enabled) ? clone_ground_plane(*z_phys_nd, m_geom.Domain().smallEnd(2))
                                            : std::unique_ptr<MultiFab>{};
        for ( MFIter mfi(state_working,TileXYOnly()); mfi.isValid(); ++mfi) {
            const Box& column_region      = mfi.growntilebox(0);
            const Array4<const Real>& z_node_arr = (terrain_enabled) ? z_ground_mf->const_array(mfi) : Array4<Real>{};
            auto top_height_arr = ztop_val.array(mfi);
            auto ref_height_arr = ref_height_field.array(mfi);

            ParallelFor(column_region, [=] AMREX_GPU_DEVICE(int i, int j, int) noexcept {
                amrex::Real znd = (z_node_arr) ? Compute_AGL_AtCellCenter(i, j, 0, z_node_arr, z_node_arr) : half_value*dz;
                ref_height_arr(i,j,0) = top_height_arr(i,j,0) + znd;
            });
        }
    } else {
        ref_height_field.setVal(ref_height);
    }

    sland_to_radiation_vars = {Land_Data_Ptr(LsmVar_SLAND::sfc_tsurf_slot),
                       Land_Data_Ptr(Land_DataIndex("surface_emissivity")),
                       Land_Data_Ptr(Land_DataIndex("surface_albedo_vis")),
                       Land_Data_Ptr(Land_DataIndex("surface_albedo_nir")),
                       Land_Data_Ptr(Land_DataIndex("surface_albedo_vis_diffuse")),
                       Land_Data_Ptr(Land_DataIndex("surface_albedo_nir_diffuse"))};
}
void SLM::load_from_inputs ()
{
    ParmParse pp("slm");
    pp.query("default_land_category", default_land_category);
    pp.query("LEAF_AREA_INIT", LEAF_AREA_INIT);

    auto check_value_range = [](const std::string& name, const amrex::Real value,
                             const std::optional<amrex::Real> lower = std::nullopt,
                             const std::optional<amrex::Real> upper = std::nullopt)
    {
        if (!std::isfinite(value) || (lower && value < *lower) || (upper && value > *upper)) {
            amrex::Abort("SLM: invalid value for '" + name + "'");
        }
    };

    auto const load_layer_prop = [&pp, &check_value_range](
        const std::string& name, const int nz, amrex::Vector<amrex::Real>& layer_vals,
        const std::optional<amrex::Real> lower = std::nullopt,
        const std::optional<amrex::Real> upper = std::nullopt)
    {
        int n_vals = pp.countval(name.c_str());

        if (n_vals == 1)
        {
            amrex::Real tmp;
            pp.query(name.c_str(), tmp);
            layer_vals.resize(nz);
            std::fill(layer_vals.begin(), layer_vals.end(), tmp);
        } else {
            pp.queryarr(name.c_str(), layer_vals);
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(static_cast<int>(layer_vals.size()) == nz, " Expected " + name + " to have " + std::to_string(nz) + " values!");
        }
        for (const amrex::Real value : layer_vals) {
            check_value_range(name, value, lower, upper);
        }
    };

    pp.query("soiltnudging", soil_temp_nudging);
    pp.query("soilwnudging", soil_moist_nudging);
    pp.query("soil_nudge_time", soil_nudge_time);

    if (!use_mesoinput) {
        load_layer_prop("init_clay", m_soil_layer_count, init_clay, 0.0, 100.0);
        load_layer_prop("init_sand", m_soil_layer_count, init_sand, 0.0, 100.0);
        load_layer_prop("sw0", m_soil_layer_count, sw0, 0.0, 1.0);
        load_layer_prop("st0", m_soil_layer_count, st0);
    }
    if (soil_temp_nudging || soil_moist_nudging) {
        load_layer_prop("layer_relax_height", m_soil_layer_count, layer_relax_height, 0.0, 1.0);
    } else {
        layer_relax_height.resize(m_soil_layer_count);
        std::fill(layer_relax_height.begin(), layer_relax_height.end(), 0.0);
    }

    if (!use_mesoinput) {
        for (int i = 0; i < m_soil_layer_count; i++)
        {
            amrex::Print() << " " << i << ": soil_temp = " << st0[i] << " soil_moist = " << sw0[i] << " clay_percent = " << init_clay[i] << " sand_percent = " << init_sand[i] << " relax = " << layer_relax_height[i] << std::endl;
        }
    }

    pp.query("abs_temp_shift", abs_temp_shift);
    pp.query("t00", t00);

    pp.query("soil_roughness_length", soil_roughness_length);
    pp.query("water_sat_max_init", water_sat_max_init);
    pp.query("max_canopy_resist", max_canopy_resist);
    pp.query("optimal_temp", optimal_temp);
    pp.query("ref_height", ref_height);

    check_value_range("soil_nudge_time", soil_nudge_time, 0.0);
    check_value_range("soil_roughness_length", soil_roughness_length, 0.0);
    check_value_range("max_canopy_resist", max_canopy_resist, 0.0);
    check_value_range("ref_height", ref_height, 0.0);
    check_value_range("LEAF_AREA_INIT", LEAF_AREA_INIT, 0.0);
    check_value_range("water_sat_max_init", water_sat_max_init, 0.0);
    check_value_range("optimal_temp", optimal_temp);
    check_value_range("abs_temp_shift", abs_temp_shift);
    check_value_range("t00", t00);

    pp.query("use_parameter_file", load_param_file);
    pp.query("lai_interp_enabled", lai_interp_enabled);
    pp.query("param_file_path", param_file_path);
    pp.query("veg_data_source", veg_data_source);
    pp.query("soil_data_source", soil_data_source);
    pp.query("use_param_tbl", use_meso_lai);

    if (use_mesoinput && amrex::toLower(veg_data_source) == "usgs") {
        amrex::Abort("SLM: slm.veg_data_source = usgs is not supported when initializing from MESOInput or PreprocFiles; "
                     "land-category handling assumes MODIS numbering (water = 17, lake = 21)");
    }
    if (lai_interp_enabled && amrex::toLower(veg_data_source) == "usgs") {
        amrex::Abort("SLM: slm.lai_interp_enabled requires slm.veg_data_source = modis; "
                     "seasonal LAI/SAI handling assumes MODIS land-category numbering");
    }

    if (load_param_file) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(use_meso_lai != load_param_file, "Cannot use parameter file and parameter table, must choose one method");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(param_file_path != "", "Using parameter file, but file path is empty!");
    }

    if (load_param_file && param_file_path != "") {
        full_param_table = LoadParamTable(param_file_path, veg_category_names, soil_category_names);
        check_param_tables();

        std::string soil_block_key, veg_block_key;
        const std::string soil_set_lower = amrex::toLower(soil_data_source);
        const std::string veg_set_lower = amrex::toLower(veg_data_source);
        if (soil_set_lower == "stas_ruc") {
            soil_block_key = "lsmmp_soil_stas_ruc_parameters";
        } else if (soil_set_lower == "stas") {
            soil_block_key = "lsmmp_soil_stas_parameters";
        } else {
            amrex::Abort("Unrecognized soil dataset type, expected 'stas_ruc' or 'stas'");
        }

        if (veg_set_lower == "usgs") {
            veg_block_key = "lsmmp_usgs_parameters";
        } else if (veg_set_lower == "modis") {
            veg_block_key = "lsmmp_modis_parameters";
        } else {
            amrex::Abort("Unrecognized veg_type_map dataset type, expected 'usgs' or 'modis'");
        }

        auto &h_soil_store = full_param_table.at(soil_block_key);
        auto &h_veg_store = full_param_table.at(veg_block_key);

        for (int i = 0; i < static_cast<int>(h_soil_store.size()); ++i) {
            const int entry_size = static_cast<int>(h_soil_store[i].second.size());
            if (entry_size > 1) {
                auto d_buf = std::make_unique<amrex::Gpu::DeviceVector<amrex::Real>>(entry_size);
                auto *d_buf_ptr = d_buf.get();
                d_soil_properties.insert(std::make_pair(h_soil_store[i].first, std::move(d_buf)));
                Gpu::copyAsync(Gpu::hostToDevice, h_soil_store[i].second.data(), h_soil_store[i].second.data()+entry_size, d_buf_ptr->data());
            }
        }

        for (int i = 0; i < static_cast<int>(h_veg_store.size()); ++i) {
            const int entry_size = static_cast<int>(h_veg_store[i].second.size());
            if (h_veg_store[i].first == "root_layers") {
                for (const amrex::Real value : h_veg_store[i].second) {
                    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                        value >= zero && value <= m_soil_layer_count && value == std::floor(value),
                        "SLM: MultiPhys NROOT must be an integer in [0, slm.soil_layer_total]");
                }
            }
            if (entry_size > 1) {
                auto d_buf = std::make_unique<amrex::Gpu::DeviceVector<amrex::Real>>(entry_size);
                auto *d_buf_ptr = d_buf.get();
                d_vegetation_properties.insert(std::make_pair(h_veg_store[i].first, std::move(d_buf)));
                Gpu::copyAsync(Gpu::hostToDevice, h_veg_store[i].second.data(), h_veg_store[i].second.data()+entry_size, d_buf_ptr->data());
            }
        }

        Gpu::streamSynchronize();

        if (full_param_table.count("lsmmp_rad_parameters") > 0) {
            auto &h_rad_store = full_param_table.at("lsmmp_rad_parameters");
            for (int i = 0; i < static_cast<int>(h_rad_store.size()); ++i) {
                std::string pname = h_rad_store[i].first;
                const int entry_size = static_cast<int>(h_rad_store[i].second.size());

                if (entry_size > 1 &&
                    (pname == "sat_soil_vis_refl" || pname == "sat_soil_nir_refl" ||
                     pname == "dry_soil_vis_refl" || pname == "dry_soil_nir_refl" ||
                     pname == "lake_albedo" || pname == "single_scatter")) {
                    auto d_buf = std::make_unique<amrex::Gpu::DeviceVector<amrex::Real>>(entry_size);
                    auto *d_buf_ptr = d_buf.get();
                    d_radiation_properties.insert(std::make_pair(pname, std::move(d_buf)));
                    Gpu::copyAsync(Gpu::hostToDevice, h_rad_store[i].second.data(),
                                   h_rad_store[i].second.data()+entry_size, d_buf_ptr->data());
                } else if (pname == "snow_upscatter_direct" && entry_size == 1) {
                    snow_upscatter_direct_rad = h_rad_store[i].second[0];
                } else if (pname == "snow_upscatter_diffuse" && entry_size == 1) {
                    snow_upscatter_diffuse_rad = h_rad_store[i].second[0];
                }
            }
        }

        if (full_param_table.count("lsmmp_global_parameters") > 0) {
            auto &h_global_table = full_param_table.at("lsmmp_global_parameters");
            const std::pair<const char*, Real*> scalar_rad_fields[] = {
                {"aging_time_scale",   &aging_time_scale_rad},
                {"grain_temp_coef",    &grain_temp_coef_rad},
                {"aging_coef_extra",   &aging_coef_extra_rad},
                {"impurity_aging",     &impurity_aging_rad},
                {"snowalb_cosz",       &snowalb_cosz_rad},
                {"snowalb_vis_fresh",  &snowalb_vis_fresh_rad},
                {"snowalb_nir_fresh",  &snowalb_nir_fresh_rad},
                {"snowalb_vis_aging",  &snowalb_vis_aging_rad},
                {"snowalb_nir_aging",  &snowalb_nir_aging_rad},
                {"snowalb_vis_direct", &snowalb_vis_direct_rad},
                {"snowalb_nir_direct", &snowalb_nir_direct_rad},
                {"snow_swe_max",       &snow_swe_max_rad},
                {"snow_emis",          &snow_emissivity_rad},
                {"soil_resist_exp",    &soil_resist_exp},
            };
            for (int i = 0; i < static_cast<int>(h_global_table.size()); ++i) {
                std::string pname = h_global_table[i].first;
                const int entry_size = static_cast<int>(h_global_table[i].second.size());

                if (entry_size == 1) {
                    for (const auto& field : scalar_rad_fields) {
                        if (pname == field.first) {
                            *field.second = h_global_table[i].second[0];
                            break;
                        }
                    }
                } else if (entry_size == 2) {
                    if (pname == "eg") {
                        soil_emissivity_rad = h_global_table[i].second[0];
                        lake_emissivity_rad = h_global_table[i].second[1];
                    }
                }
            }
        }

        Gpu::streamSynchronize();

        amrex::Print() << " SLM: MULTIPHYS radiativetransfer parameters loaded from " << param_file_path << std::endl;
    } else {
        load_default_rad_params();
    }

    if (lai_interp_enabled) {
        const bool have_input_leaf_area = pp.contains("lai");
        const bool have_input_stem_area = pp.contains("sai");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(have_input_leaf_area == have_input_stem_area,
            "SLM: slm.lai and slm.sai must be supplied together");

        if (have_input_leaf_area) {
            pp.gettable("lai", leaf_area_table);
            pp.gettable("sai", stem_area_table);
        } else if (load_param_file) {
            const auto& veg_block = full_param_table.at("lsmmp_modis_parameters");
            const std::array<const char*, 12> month_labels = {
                "jan", "feb", "mar", "apr", "may", "jun",
                "jul", "aug", "sep", "oct", "nov", "dec"};

            auto load_monthly_lookup = [&veg_block, &month_labels] (
                const char* prefix, std::vector<std::vector<Real>>& table)
            {
                table.clear();
                for (const char* month : month_labels) {
                    const std::string name = std::string(prefix) + "_" + month;
                    const auto parameter = std::find_if(
                        veg_block.begin(), veg_block.end(),
                        [&name] (const auto& entry) { return entry.first == name; });
                    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(parameter != veg_block.end(),
                        "SLM: parameter file is missing '" + name + "' required for "
                        "slm.lai_interp_enabled");
                    table.emplace_back(parameter->second.begin(), parameter->second.end());
                }
            };

            load_monthly_lookup("lai", leaf_area_table);
            load_monthly_lookup("sai", stem_area_table);
            amrex::Print() << " SLM: monthly LAI/SAI loaded from " << param_file_path << std::endl;
        } else {
            pp.gettable("lai", leaf_area_table);
            pp.gettable("sai", stem_area_table);
        }

        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(static_cast<int>(leaf_area_table.size()) == 12, "Invalid LAI table size, expected values for all 12 months");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(static_cast<int>(stem_area_table.size()) == 12, "Invalid SAI table size, expected values for all 12 months");
        if (leaf_area_table[0].empty()) {
            amrex::Abort("SLM: LAI table must contain at least one land_category column");
        }
        num_land_categories = static_cast<int>(leaf_area_table[0].size());
        for (int i = 0; i < static_cast<int>(leaf_area_table.size()); ++i) {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(static_cast<int>(leaf_area_table[i].size()) == num_land_categories, "Invalid LAI table - inconsistent number of land_category entries between months");
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(static_cast<int>(stem_area_table[i].size()) == num_land_categories, "Invalid SAI table - inconsistent number of land_category entries between months");
        }

        d_leaf_area_curr.resize(num_land_categories);
        d_leaf_area_next.resize(num_land_categories);
        d_stem_area_curr.resize(num_land_categories);
        d_stem_area_next.resize(num_land_categories);
    }

    if (use_meso_lai) {
        pp.gettable("vegparam", veg_param_rows);
        if (static_cast<int>(veg_param_rows.size()) < 20) {
            amrex::Abort("SLM: vegparam must contain at least 20 land_category rows");
        }
        if (static_cast<int>(veg_param_rows[0].size()) < 10) {
            amrex::Abort("SLM: vegparam must contain at least 10 columns");
        }
        amrex::Print() << " param table = " << std::endl;

        const int n_param = static_cast<int>(veg_param_rows[0].size());
        for (int t = 0; t < static_cast<int>(veg_param_rows.size()); ++t) {
            amrex::Print() << "     LANDTYPE " << t << ": ";
            for (int i = 0; i < static_cast<int>(veg_param_rows[t].size()); ++i) {
                amrex::Print() << veg_param_rows[t][i] << " ";
            }
            amrex::Print() << std::endl;

            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(static_cast<int>(veg_param_rows[t].size()) == n_param, "Invalid param table, inconsistent number of parameters for land_category");
            if (veg_param_rows[t][0] != t + 1) {
                amrex::Abort("SLM: vegparam land_category IDs must be sequential");
            }
        }

        d_veg_param_rows = TableData<Real, 2>({0, 0}, {static_cast<int>(veg_param_rows.size()), n_param});
#ifdef AMREX_USE_GPU
        TableData<Real, 2> h_param_store({0, 0}, {static_cast<int>(veg_param_rows.size()), n_param}, amrex::The_Pinned_Arena());
        auto const &h_tbl_view = h_param_store.table();
#else
        auto const &h_tbl_view = d_veg_param_rows.table();
#endif
        for (int t = 0; t < static_cast<int>(veg_param_rows.size()); ++t) {
            for (int i = 0; i < static_cast<int>(veg_param_rows[t].size()); ++i) {
                h_tbl_view(t, i) = veg_param_rows[t][i];
            }
        }
#ifdef AMREX_USE_GPU
        d_veg_param_rows.copy(h_param_store);
        Gpu::streamSynchronize();
#endif
    }

    pp.query("radiation_input_file", radiation_input_file);
    if (radiation_input_file != "") {
        amrex::Abort("ATMSIM needs to be compiled with ArrayFile to use the SLM radiation_input_file option!");
    }

    sensible_flux_soil.setVal(zero);
    latent_flux_soil.setVal(zero);

    r_a.setVal(1.0e9);
    r_b.setVal(1.0e4);
    r_c.setVal(1.0e4);
    r_d.setVal(1.0e4);

    mw.setVal(zero);
    mws.setVal(zero);

    water_mass_inc.setVal(zero);
    evap_dry.setVal(zero);
}

void SLM::load_default_rad_params ()
{
    auto load_param_vec = [](auto& params, const char* name, const auto& values)
    {
        auto d_buf = std::make_unique<Gpu::DeviceVector<Real>>(values.size());
        auto* d_buf_ptr = d_buf.get();
        Gpu::copyAsync(Gpu::hostToDevice, values.data(), values.data() + values.size(), d_buf_ptr->data());
        params.emplace(name, std::move(d_buf));
    };

    load_param_vec(d_vegetation_properties, "canopy_water_per_lai", SLandDefaultParams::canopy_water_per_lai);
    load_param_vec(d_vegetation_properties, "den", SLandDefaultParams::den);
    load_param_vec(d_vegetation_properties, "hvb", SLandDefaultParams::hvb);
    load_param_vec(d_vegetation_properties, "rc", SLandDefaultParams::rc);
    load_param_vec(d_vegetation_properties, "leaf_refl_visible", SLandDefaultParams::leaf_refl_visible);
    load_param_vec(d_vegetation_properties, "leaf_refl_near_ir", SLandDefaultParams::leaf_refl_near_ir);
    load_param_vec(d_vegetation_properties, "stem_refl_visible", SLandDefaultParams::stem_refl_visible);
    load_param_vec(d_vegetation_properties, "stem_refl_near_ir", SLandDefaultParams::stem_refl_near_ir);
    load_param_vec(d_vegetation_properties, "leaf_trans_visible", SLandDefaultParams::leaf_trans_visible);
    load_param_vec(d_vegetation_properties, "leaf_trans_near_ir", SLandDefaultParams::leaf_trans_near_ir);
    load_param_vec(d_vegetation_properties, "stem_trans_visible", SLandDefaultParams::stem_trans_visible);
    load_param_vec(d_vegetation_properties, "stem_trans_near_ir", SLandDefaultParams::stem_trans_near_ir);

    load_param_vec(d_radiation_properties, "sat_soil_vis_refl", SLandDefaultParams::sat_soil_vis_refl);
    load_param_vec(d_radiation_properties, "sat_soil_nir_refl", SLandDefaultParams::sat_soil_nir_refl);
    load_param_vec(d_radiation_properties, "dry_soil_vis_refl", SLandDefaultParams::dry_soil_vis_refl);
    load_param_vec(d_radiation_properties, "dry_soil_nir_refl", SLandDefaultParams::dry_soil_nir_refl);
    load_param_vec(d_radiation_properties, "lake_albedo", SLandDefaultParams::lake_albedo);
    load_param_vec(d_radiation_properties, "single_scatter", SLandDefaultParams::single_scatter);

    Gpu::streamSynchronize();
    amrex::Print() << " SLM: Using built-in LSM-MP radiativetransfer parameters" << std::endl;
}

void SLM::sland_init ()
{
    const int land_category_min = land_category.min(0);
    const int land_category_max = land_category.max(0);
    if (land_category_min < 0 || land_category_max > 20)
    {
        amrex::Abort("SLM: land_category values are outside of valid 0-20 range! min = " +
                     std::to_string(land_category_min) + ", max = " + std::to_string(land_category_max));
    }

    const double leaf_area_min = LAI.min(0);
    const double leaf_area_max = LAI.max(0);
    if (leaf_area_min < zero || leaf_area_max > 10.0)
    {
      amrex::Abort("SLM: LAI values are outside of valid [0-10] range! min = " +
                   std::to_string(leaf_area_min) + ", max = " + std::to_string(leaf_area_max));
    }

    if (load_param_file && land_category_max > num_veg_properties)
    {
        amrex::Abort("SLM: veg_type_map category " + std::to_string(land_category_max) +
                     " is outside the selected parameter table range [1, " +
                     std::to_string(num_veg_properties) + "]");
    }
    if (lai_interp_enabled && land_category_max > num_land_categories)
    {
        amrex::Abort("SLM: veg_type_map category " + std::to_string(land_category_max) +
                     " is outside the LAI/SAI table range [1, " +
                     std::to_string(num_land_categories) + "]");
    }
    {
        const int d_top_layer_soil = k_top_lsm;
        ReduceOps<ReduceOpMin, ReduceOpMax, ReduceOpSum> reduce_op;
        ReduceData<int, int, int> reduce_data(reduce_op);
        using ReduceTuple = typename decltype(reduce_data)::Type;

        for (MFIter mfi(land_category, TileXYOnly()); mfi.isValid(); ++mfi) {
            const Box& bx = mfi.tilebox();
            auto land_mask_arr = is_land_field.const_array(mfi);
            auto soil_class_view = lsm_var_fields[LsmVar_SLAND::soil_category]->const_array(mfi);
            reduce_op.eval(bx, reduce_data,
            [=] AMREX_GPU_DEVICE (int i, int j, int) -> ReduceTuple
            {
                if (land_mask_arr(i, j, 0) == 1) {
                    const int stype = static_cast<int>(soil_class_view(i, j, d_top_layer_soil));
                    return {stype, stype, 1};
                }
                return {std::numeric_limits<int>::max(), std::numeric_limits<int>::lowest(), 0};
            });
        }

        auto reduced = reduce_data.value(reduce_op);
        int soil_type_min = amrex::get<0>(reduced);
        int soil_type_max = amrex::get<1>(reduced);
        int n_land_cells = amrex::get<2>(reduced);
        ParallelDescriptor::ReduceIntMin(soil_type_min);
        ParallelDescriptor::ReduceIntMax(soil_type_max);
        ParallelDescriptor::ReduceIntSum(n_land_cells);

        if (n_land_cells > 0) {
            if (soil_type_min < 1 || soil_type_max > 19) {
                amrex::Abort("SLM: soil categories on land cells must be in the supported range [1, 19]! min = " +
                             std::to_string(soil_type_min) + ", max = " +
                             std::to_string(soil_type_max));
            }
            if (load_param_file && soil_type_max > num_soil_properties) {
                amrex::Abort("SLM: soil categories on land cells are outside the selected parameter table range [1, " +
                             std::to_string(num_soil_properties) + "]! min = " +
                             std::to_string(soil_type_min) + ", max = " +
                             std::to_string(soil_type_max));
            }
        }
    }

    setup_landtype();

    veg_present.setVal(one);

    const int d_top_layer = k_top_lsm;
    for ( MFIter mfi(land_category, TileXYOnly()); mfi.isValid(); ++mfi) {
        const auto& box = mfi.tilebox();

        auto veg_flag_arr = veg_present.array(mfi);
        auto veg_kind_arr = veg_category.const_array(mfi);
        auto nroot_arr = root_layers.array(mfi);
        auto land_category_arr = land_category.const_array(mfi);

        auto LW_emissivity_vege_arr = veg_emissivity_lw.array(mfi);
        auto LW_emissivity_soil_arr = soil_emissivity_lw.array(mfi);
        auto LW_emissivity_ground_arr = ground_emissivity_lw.array(mfi);
        auto canopy_coef_a_arr = specific_1.array(mfi);
        auto canopy_coef_b_arr = specific_2.array(mfi);
        auto precip_atten_arr = precip_extinction.array(mfi);
        auto canop_water_max_arr = water_mass_max.array(mfi);
        auto LEAF_AREA_IDX_arr = LAI.array(mfi);
        auto STEM_AREA_IDX_arr = SAI.const_array(mfi);
        auto SEALED_FRAC_arr = SEALED_FRAC.const_array(mfi);
        auto LeafAngleParam_arr = mix_length_sfc.array(mfi);
        auto land_mask_arr = is_land_field.const_array(mfi);

        auto veg_cover_arr = lsm_var_fields[LsmVar_SLAND::cover_fraction]->array(mfi);

        ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int)
        {
            if (land_mask_arr(i, j, 0) == 1) {
                if (veg_kind_arr(i, j, 0) == 0) {
                    veg_flag_arr(i, j, 0) = zero;
                    veg_cover_arr(i, j, 0) = zero;
                    veg_cover_arr(i, j, d_top_layer) = zero;
                    nroot_arr(i, j, 0) = 0;
                } else {
                    LEAF_AREA_IDX_arr(i, j, 0) = std::max(LEAF_AREA_IDX_arr(i, j, 0), amrex::Real(0.001));
                }

                canopy_coef_a_arr(i, j, 0) = half_value - 0.633 * LeafAngleParam_arr(i, j, 0) - 0.33 * amrex::Math::powi<2>(LeafAngleParam_arr(i, j, 0));
                canopy_coef_b_arr(i, j, 0) = 0.877 * (one - two * canopy_coef_a_arr(i, j, 0));
                LW_emissivity_vege_arr(i, j, 0) = 0.97 * (one - std::exp(-(canopy_coef_a_arr(i, j, 0) + canopy_coef_b_arr(i, j, 0)) * LEAF_AREA_IDX_arr(i, j, 0)));
                precip_atten_arr(i, j, 0) = canopy_coef_a_arr(i, j, 0) + canopy_coef_b_arr(i, j, 0);
                canop_water_max_arr(i, j, 0) = 0.1 * (LEAF_AREA_IDX_arr(i, j, 0) + STEM_AREA_IDX_arr(i, j, 0));

                if(land_category_arr(i, j, 0) == 13)
                {
                    LW_emissivity_ground_arr(i, j, 0) = urban_emissivity_lw * SEALED_FRAC_arr(i, j, 0) + LW_emissivity_soil_arr(i, j, 0) * (1.-SEALED_FRAC_arr(i, j, 0));
                }
                else
                {
                    LW_emissivity_ground_arr(i, j, 0) = LW_emissivity_soil_arr(i, j, 0);
                }
            } else {
                veg_flag_arr(i, j, 0) = zero;
                veg_cover_arr(i, j, 0) = zero;
                veg_cover_arr(i, j, d_top_layer) = zero;
            }
        });
    }

    setup_soil_temp_init();

    setup_soil_vars();

    load_from_params();
}

void SLM::setup_mesoinput_vars ()
{
    if (mesoinput_initialized) {
        return;
    }

    const int d_top_layer = k_top_lsm;

    const int lake_type_id   = 21;

    const Long n_urban_cats = tally_vegtype_issues(*lsm_var_fields[LsmVar_SLAND::veg_kind],
                                                   d_top_layer, m_lev);
    if (n_urban_cats > 0) {
        amrex::Print() << "NOTE: SLM: " << n_urban_cats << " cells of level " << m_lev
                       << " hold a MESO urban_module local climate zone (51-61); SLM takes them as"
                          " urban_module and built-up (class 13)\n";
    }

    for (MFIter mfi(land_category, TileXYOnly()); mfi.isValid(); ++mfi) {
        const Box bx2d = mfi.tilebox();

        auto veg_type_arr = lsm_var_fields[LsmVar_SLAND::veg_kind]->array(mfi);
        auto in_leaf_area_arr = lsm_var_fields[LsmVar_SLAND::lai]->const_array(mfi);
        auto in_skin_temp_arr = lsm_var_fields[LsmVar_SLAND::sfc_tsurf_slot]->array(mfi);
        auto in_soil_temp_arr = lsm_var_fields[LsmVar_SLAND::soil_temp]->array(mfi);
        auto in_veg_frac_arr = lsm_var_fields[LsmVar_SLAND::cover_fraction]->array(mfi);
        auto in_plant_cover_min_arr = lsm_var_fields[LsmVar_SLAND::veg_fraction_min]->array(mfi);
        auto in_plant_cover_max_arr = lsm_var_fields[LsmVar_SLAND::veg_fraction_max]->array(mfi);

        auto LW_emissivity_surf_arr = lsm_var_fields[LsmVar_SLAND::surface_emissivity]->array(mfi);
        auto vis_direct_refl_arr = lsm_var_fields[LsmVar_SLAND::surface_albedo_vis]->array(mfi);
        auto nir_direct_refl_arr = lsm_var_fields[LsmVar_SLAND::surface_albedo_nir]->array(mfi);
        auto vis_diffuse_refl_arr = lsm_var_fields[LsmVar_SLAND::surface_albedo_vis_diffuse]->array(mfi);
        auto nir_diffuse_refl_arr = lsm_var_fields[LsmVar_SLAND::surface_albedo_nir_diffuse]->array(mfi);

        auto land_mask_arr = is_land_field.array(mfi);
        auto land_category_arr = land_category.array(mfi);
        auto foliage_arr = LAI.array(mfi);
        auto sst_surf_arr = surface_temp_field.array(mfi);
        auto skin_temp_view_arr = t_skin_mf.array(mfi);
        auto t_gsurf_arr = ground_skin_temp.array(mfi);
        auto veg_kind_arr = veg_category.array(mfi);
        auto veg_flag_arr = veg_present.array(mfi);

        ParallelFor(bx2d, [=] AMREX_GPU_DEVICE(int i, int j, int) noexcept
        {
            land_category_arr(i, j, 0) = sland_class_from_meso(static_cast<int>(veg_type_arr(i, j, d_top_layer)));
            foliage_arr(i, j, 0) = in_leaf_area_arr(i, j, d_top_layer);

            const amrex::Real tsk = in_skin_temp_arr(i, j, d_top_layer);
            sst_surf_arr(i, j, 0) = tsk;
            in_skin_temp_arr(i, j, 0) = tsk;
            skin_temp_view_arr(i, j, 0) = tsk;
            t_gsurf_arr(i, j, 0) = in_soil_temp_arr(i, j, d_top_layer);

            in_veg_frac_arr(i, j, d_top_layer) *= 0.01;
            in_veg_frac_arr(i, j, 0) = in_veg_frac_arr(i, j, d_top_layer);
            in_plant_cover_min_arr(i, j, d_top_layer) *= 0.01;
            in_plant_cover_min_arr(i, j, 0) = in_plant_cover_min_arr(i, j, d_top_layer);
            in_plant_cover_max_arr(i, j, d_top_layer) *= 0.01;
            in_plant_cover_max_arr(i, j, 0) = in_plant_cover_max_arr(i, j, d_top_layer);

            if (land_category_arr(i, j, 0) == 0 ||
                land_category_arr(i, j, 0) == 17 || land_category_arr(i, j, 0) == lake_type_id) {
                land_mask_arr(i, j, 0) = 0;
                land_category_arr(i, j, 0) = 0;
                veg_kind_arr(i, j, 0) = 0;
                veg_flag_arr(i, j, 0) = zero;
                in_soil_temp_arr(i, j, d_top_layer) = 273.16;

                LW_emissivity_surf_arr(i, j, 0) = 0.98;
                LW_emissivity_surf_arr(i, j, d_top_layer) = LW_emissivity_surf_arr(i, j, 0);

                vis_direct_refl_arr(i, j, 0) = 0.06;
                nir_direct_refl_arr(i, j, 0) = 0.06;
                vis_diffuse_refl_arr(i, j, 0) = 0.06;
                nir_diffuse_refl_arr(i, j, 0) = 0.06;

                vis_direct_refl_arr(i, j, d_top_layer) = vis_direct_refl_arr(i, j, 0);
                nir_direct_refl_arr(i, j, d_top_layer) = nir_direct_refl_arr(i, j, 0);
                vis_diffuse_refl_arr(i, j, d_top_layer) = vis_diffuse_refl_arr(i, j, 0);
                nir_diffuse_refl_arr(i, j, d_top_layer) = nir_diffuse_refl_arr(i, j, 0);

            }

            veg_type_arr(i, j, d_top_layer) = land_category_arr(i, j, 0);
            veg_type_arr(i, j, 0) = land_category_arr(i, j, 0);
        });
    }

    sland_init();

    {
        constexpr Real moist_round_tol = 0.01;
        constexpr Real soil_temp_lo = 150.0, soil_temp_hi = 350.0;
        constexpr Real no_lo = std::numeric_limits<Real>::max();
        constexpr Real no_hi = std::numeric_limits<Real>::lowest();
        const MultiFab& soil_moist_mf = *lsm_var_fields[LsmVar_SLAND::soil_moist];
        auto const& soil_moist_ma = soil_moist_mf.const_arrays();
        auto const& soil_temp_ma = lsm_var_fields[LsmVar_SLAND::soil_temp]->const_arrays();
        auto const& land_mask_ma = is_land_field.const_arrays();
        const auto r = ParReduce(TypeList<ReduceOpSum, ReduceOpMin, ReduceOpMax,
                                          ReduceOpSum, ReduceOpMin,
                                          ReduceOpSum, ReduceOpMin, ReduceOpMax>{},
                                 TypeList<Long, Real, Real, Long, Real, Long, Real, Real>{},
                                 soil_moist_mf, IntVect(0),
            [=] AMREX_GPU_DEVICE (int box_no, int i, int j, int k) noexcept
                -> GpuTuple<Long, Real, Real, Long, Real, Long, Real, Real>
            {
                if (land_mask_ma[box_no](i, j, 0) != 1) {
                    return {0, no_lo, no_hi, 0, no_lo, 0, no_lo, no_hi};
                }
                const Real w = soil_moist_ma[box_no](i, j, k);
                const Real t = soil_temp_ma[box_no](i, j, k);
                const bool water_valid = is_valid_land_value(w);
                const bool water_bad = !water_valid || w < -moist_round_tol || w > one;
                const bool water_small = !water_bad && w < zero;
                const bool t_is_valid = is_valid_land_value(t);
                const bool t_invalid = !t_is_valid || t < soil_temp_lo || t > soil_temp_hi;
                return {water_bad ? 1 : 0, (water_bad && water_valid) ? w : no_lo, (water_bad && water_valid) ? w : no_hi,
                        water_small ? 1 : 0, water_small ? w : no_lo,
                        t_invalid ? 1 : 0, (t_invalid && t_is_valid) ? t : no_lo, (t_invalid && t_is_valid) ? t : no_hi};
            });
        Long n_soil_moist_bad = amrex::get<0>(r);
        Real soil_moist_bad_min = amrex::get<1>(r);
        Real soil_moist_bad_max = amrex::get<2>(r);
        Long n_soil_moist_small = amrex::get<3>(r);
        Real soil_moist_small_min = amrex::get<4>(r);
        Long n_soil_temp_bad = amrex::get<5>(r);
        Real soil_temp_bad_min = amrex::get<6>(r);
        Real soil_temp_bad_max = amrex::get<7>(r);
        ParallelDescriptor::ReduceLongSum({n_soil_moist_bad, n_soil_moist_small, n_soil_temp_bad});
        ParallelDescriptor::ReduceRealMin({soil_moist_bad_min, soil_moist_small_min, soil_temp_bad_min});
        ParallelDescriptor::ReduceRealMax({soil_moist_bad_max, soil_temp_bad_max});
        auto range = [] (Real lo, Real hi, const char* unit) {
            std::ostringstream os;
            os << std::setprecision(8);
            if (lo <= hi) { os << "from " << lo << " to " << hi << " " << unit; }
            else          { os << "none of them finite or below the land-model fill value"; }
            return os.str();
        };
        if (n_soil_moist_bad > 0) {
            amrex::Abort("SLM: SOIL_MOIST of the initial file is not a soil humidity_in in "
                         + std::to_string(n_soil_moist_bad) + " land soil cells of level "
                         + std::to_string(m_lev) + " (" + range(soil_moist_bad_min, soil_moist_bad_max, "m3/m3")
                         + "). It must lie in [0, 1] m3/m3; values down to -0.01 are taken as 0.");
        }
        if (n_soil_temp_bad > 0) {
            amrex::Abort("SLM: SOIL_TEMP of the initial file is not a soil temperature in "
                         + std::to_string(n_soil_temp_bad) + " land soil cells of level "
                         + std::to_string(m_lev) + " (" + range(soil_temp_bad_min, soil_temp_bad_max, "K")
                         + "). It must lie in [150, 350] K.");
        }
        if (n_soil_moist_small > 0) {
            amrex::Print() << "NOTE: SLM: SOIL_MOIST of the initial file is slightly negative in "
                           << n_soil_moist_small << " land soil cells of level " << m_lev
                           << " (smallest " << soil_moist_small_min << " m3/m3); those values are"
                              " taken as 0\n";
        }
    }

    for (MFIter mfi(*lsm_var_fields[LsmVar_SLAND::soil_moist], TileXYOnly()); mfi.isValid(); ++mfi) {
        const Box box = mfi.tilebox();
        auto land_mask_arr = is_land_field.const_array(mfi);
        auto porosity_arr = lsm_var_fields[LsmVar_SLAND::soil_porosity]->const_array(mfi);
        auto soil_wet_view_arr = lsm_var_fields[LsmVar_SLAND::soil_moist]->array(mfi);

        ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (land_mask_arr(i, j, 0) == 1) {
                soil_wet_view_arr(i, j, k) = std::max(amrex::Real(zero), soil_wet_view_arr(i, j, k))
                                   / porosity_arr(i, j, k);
            }
        });
    }

    init_sland_vars();
    mesoinput_initialized = true;
}

void
SLM::Land_Regrid_Level (const int& lev,
                       const MultiFab& state_working,
                       const MultiFab& u_wind_in,
                       const MultiFab& v_wind_in,
                       const Geometry& geom,
                       const Geometry& geom0,
                       Vector<BCRec>& domain_bc_records,
                       IntVect& refRatio,
                       const Real& dt,
                       std::unique_ptr<MultiFab>& z_phys_nd_given,
                       Vector<Vector<std::string>>& init_data_paths,
                       const Geometry& donor_geom,
                       const Geometry& donor_land_geom,
                       const IntVect& donor_ref_ratio,
                       const bool has_donor_level)
{
    const Geometry prev_geom = m_geom;
    const Geometry prev_surf_geom = m_land_geom;
    Vector<std::unique_ptr<MultiFab>> snap_data(m_data_var_count);
    Vector<std::unique_ptr<MultiFab>> snap_flux(m_flux_var_count);
    Vector<std::unique_ptr<MultiFab>> snap_unmapped(unmapped_field_list.size());

    for (int ivar = 0; ivar < m_data_var_count; ++ivar) {
        snap_data[ivar] = std::make_unique<MultiFab>(Land_Data_Ptr(ivar)->deepCopy());
    }
    for (int ivar = 0; ivar < m_flux_var_count; ++ivar) {
        snap_flux[ivar] = std::make_unique<MultiFab>(Land_Flux_Ptr(ivar)->deepCopy());
    }
    for (int ivar = 0; ivar < static_cast<int>(unmapped_field_list.size()); ++ivar) {
        snap_unmapped[ivar] = std::make_unique<MultiFab>(
            lsm_var_fields[unmapped_field_list[ivar]]->deepCopy());
    }
    const int num_surface_state = static_cast<int>(surface_field_list().size());
    Vector<std::unique_ptr<MultiFab>> snap_surface_list(num_surface_state);
    for (int n = 0; n < num_surface_state; ++n) {
        snap_surface_list[n] = std::make_unique<MultiFab>(surface_field_list()[n]->deepCopy());
    }

    Init(lev, state_working, u_wind_in, v_wind_in, geom, geom0, domain_bc_records,
         refRatio, dt, z_phys_nd_given, init_data_paths);

    if (has_donor_level) {
        Land_Interpolate_From_Donor(donor_geom, donor_land_geom,
                                    donor_ref_ratio, LandTransferMode::PreparedState);

        for (int ivar = 0; ivar < m_data_var_count; ++ivar) {
            lsm_var_fields[LsmDataVarIndex[ivar]]->ParallelCopy(*snap_data[ivar], 0, 0, 1);
        }
        for (int ivar = 0; ivar < m_flux_var_count; ++ivar) {
            lsm_flux_fields[LsmFluxVarIndex[ivar]]->ParallelCopy(*snap_flux[ivar], 0, 0, 1);
            lsm_flux_fields[LsmFluxVarIndex[ivar]]->FillBoundary(m_geom.periodicity());
        }
    } else {
        source_var_list.resize(m_data_var_count, nullptr);
        source_flux_list.resize(m_flux_var_count, nullptr);
        source_unmapped_list.resize(unmapped_field_list.size(), nullptr);
        for (int ivar = 0; ivar < m_data_var_count; ++ivar) {
            source_var_list[ivar] = snap_data[ivar].get();
        }
        for (int ivar = 0; ivar < m_flux_var_count; ++ivar) {
            source_flux_list[ivar] = snap_flux[ivar].get();
        }
        for (int ivar = 0; ivar < static_cast<int>(unmapped_field_list.size()); ++ivar) {
            source_unmapped_list[ivar] = snap_unmapped[ivar].get();
        }
        source_surface_list.resize(num_surface_state, nullptr);
        for (int n = 0; n < num_surface_state; ++n) {
            source_surface_list[n] = snap_surface_list[n].get();
        }
        source_atmos_present = atmos_data_loaded;

        Land_Interpolate_From_Donor(prev_geom, prev_surf_geom,
                                    IntVect(1), LandTransferMode::PreparedState);
    }

    for (int ivar = 0; ivar < static_cast<int>(unmapped_field_list.size()); ++ivar) {
        lsm_var_fields[unmapped_field_list[ivar]]->ParallelCopy(*snap_unmapped[ivar], 0, 0, 1);
    }
    Vector<MultiFab> surface_snapshot;
    for (int n = 0; n < num_surface_state; ++n) {
        surface_field_list()[n]->ParallelCopy(*snap_surface_list[n], 0, 0, 1);
        surface_snapshot.push_back(surface_field_list()[n]->deepCopy());
    }
    prepare_processed_state(true);
    init_reference_heights();
    for (int n = 0; n < num_surface_state; ++n) {
        MultiFab::Copy(*surface_field_list()[n], surface_snapshot[n], 0, 0, 1,
                       surface_snapshot[n].nGrowVect());
    }

    source_var_list.clear();
    source_flux_list.clear();
    source_unmapped_list.clear();
    source_surface_list.clear();
}

namespace {
namespace SLandInterpType {
    constexpr Real land            = 0.0;
    constexpr Real water           = 1.0;
    constexpr Real land_unset  = 2.0;
    constexpr Real water_unknown = 3.0;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real sland_surf_class (Real veg_kind) noexcept
{
    const int t = static_cast<int>(veg_kind);
    return (t <= 0 || t == 17 || t == 21) ? SLandInterpType::water : SLandInterpType::land;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real sland_flux_class (Real surface_kind, Real flux) noexcept
{
    if (surface_kind != surface_kind || is_valid_land_value(flux)) { return surface_kind; }
    return (surface_kind == SLandInterpType::water) ? SLandInterpType::water_unknown
                                                  : SLandInterpType::land_unset;
}
}

void
SLM::Land_Interpolate_From_Donor (const Geometry& donor_geom,
                                  const Geometry& donor_land_geom,
                                  const IntVect& ref_ratio,
                                  const LandTransferMode mode)
{
    AMREX_ALWAYS_ASSERT(static_cast<int>(source_var_list.size()) == m_data_var_count);
    AMREX_ALWAYS_ASSERT(static_cast<int>(source_flux_list.size()) == m_flux_var_count);
    AMREX_ALWAYS_ASSERT(source_unmapped_list.size() == unmapped_field_list.size());

    const IntVect ratio_2d(ref_ratio[0], ref_ratio[1], 1);

    struct Transfer { MultiFab* dst; const MultiFab* src; };

    auto pack_source = [] (const Vector<Transfer>& t, int ncomp, const Geometry& geom)
    {
        const MultiFab& s0 = *t[0].src;
        MultiFab p(s0.boxArray(), s0.DistributionMap(), ncomp, s0.nGrowVect());
        for (int n = 0; n < static_cast<int>(t.size()); ++n) {
            AMREX_ALWAYS_ASSERT(t[n].src->boxArray() == s0.boxArray() &&
                                t[n].src->DistributionMap() == s0.DistributionMap() &&
                                t[n].src->nGrowVect() == s0.nGrowVect());
            MultiFab::Copy(p, *t[n].src, 0, n, 1, s0.nGrowVect());
        }
        p.FillBoundary(0, static_cast<int>(t.size()), geom.periodicity());
        return p;
    };
    auto pack_dest = [] (const Vector<Transfer>& t, int ncomp)
    {
        const MultiFab& d0 = *t[0].dst;
        MultiFab p(d0.boxArray(), d0.DistributionMap(), ncomp, d0.nGrowVect());
        for (int n = 0; n < static_cast<int>(t.size()); ++n) {
            AMREX_ALWAYS_ASSERT(t[n].dst->boxArray() == d0.boxArray() &&
                                t[n].dst->DistributionMap() == d0.DistributionMap() &&
                                t[n].dst->nGrowVect() == d0.nGrowVect());
            MultiFab::Copy(p, *t[n].dst, 0, n, 1, d0.nGrowVect());
        }
        return p;
    };
    auto unpack = [] (const Vector<Transfer>& t, const MultiFab& p)
    {
        for (int n = 0; n < static_cast<int>(t.size()); ++n) {
            MultiFab::Copy(*t[n].dst, p, n, 0, 1, t[n].dst->nGrowVect());
        }
    };
    const BCRec& bc = m_domain_bc_records[BoundaryFieldIds::state_bc];

    auto is_cat_var = [] (int var)
    {
        return var == LsmVar_SLAND::veg_kind || var == LsmVar_SLAND::soil_category;
    };

    Vector<Transfer> cat, state;
    int veg_index = -1;
    auto append_state_var = [&] (int var, const MultiFab* src)
    {
        AMREX_ALWAYS_ASSERT(src != nullptr);
        if (is_cat_var(var)) {
            if (var == LsmVar_SLAND::veg_kind) { veg_index = static_cast<int>(cat.size()); }
            cat.push_back({lsm_var_fields[var].get(), src});
        } else {
            state.push_back({lsm_var_fields[var].get(), src});
        }
    };
    for (int ivar = 0; ivar < m_data_var_count; ++ivar) {
        append_state_var(LsmDataVarIndex[ivar], source_var_list[ivar]);
    }
    for (int ivar = 0; ivar < static_cast<int>(unmapped_field_list.size()); ++ivar) {
        append_state_var(unmapped_field_list[ivar], source_unmapped_list[ivar]);
    }
    AMREX_ALWAYS_ASSERT(veg_index >= 0 && !state.empty());
    const int n_cat_vars   = static_cast<int>(cat.size());
    const int nstate = static_cast<int>(state.size());

    MultiFab cat_source = pack_source(cat, n_cat_vars, donor_land_geom);
    {
        MultiFab cat_dest = pack_dest(cat, n_cat_vars);
        const Vector<BCRec> cat_boundary_conds(n_cat_vars, bc);
        InterpFromCoarseLevel(cat_dest, cat_dest.nGrowVect(), IntVect(0,0,0), cat_source, 0, 0, n_cat_vars,
                              donor_land_geom, m_land_geom, ratio_2d, &pc_interp, cat_boundary_conds, 0);
        unpack(cat, cat_dest);
    }

    const int top_src_layer = donor_land_geom.Domain().bigEnd(2);
    MultiFab state_source = pack_source(state, nstate+1, donor_land_geom);
    AMREX_ALWAYS_ASSERT(state_source.boxArray() == cat_source.boxArray() &&
                        state_source.nGrowVect() == cat_source.nGrowVect());
    BoxList boxlist_2d = cat_source.boxArray().boxList();
    for (auto& b : boxlist_2d) { b.setRange(2, 0, 1); }
    MultiFab surface_kind_2d(BoxArray(std::move(boxlist_2d)), cat_source.DistributionMap(), 1,
                             IntVect(cat_source.nGrowVect()[0], cat_source.nGrowVect()[1], 0));
    for (MFIter mfi(cat_source); mfi.isValid(); ++mfi) {
        const auto veg     = cat_source.const_array(mfi, veg_index);
        const auto kind_3d_view = state_source.array(mfi, nstate);
        const auto kind_2d_view = surface_kind_2d.array(mfi);
        ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            kind_3d_view(i,j,k) = sland_surf_class(veg(i,j,top_src_layer));
        });
        ParallelFor(surface_kind_2d[mfi].box(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            kind_2d_view(i,j,k) = sland_surf_class(veg(i,j,top_src_layer));
        });
    }
    {
        MultiFab state_dest = pack_dest(state, nstate+1);
        interp_by_kind_packed(state_dest, state_source, 1, donor_land_geom, m_land_geom, ratio_2d, bc);
        unpack(state, state_dest);
    }

    Vector<Transfer> flux;
    for (int ivar = 0; ivar < m_flux_var_count; ++ivar) {
        AMREX_ALWAYS_ASSERT(source_flux_list[ivar] != nullptr);
        flux.push_back({lsm_flux_fields[LsmFluxVarIndex[ivar]].get(), source_flux_list[ivar]});
    }
    const int flux_count = m_flux_var_count;
    MultiFab flux_source = pack_source(flux, 2*flux_count, donor_geom);
    MultiFab surface_kind_flux(flux_source.boxArray(), flux_source.DistributionMap(), 1,
                               flux_source.nGrowVect());
    surface_kind_flux.setVal(std::numeric_limits<Real>::quiet_NaN());
    surface_kind_flux.ParallelCopy(surface_kind_2d, 0, 0, 1, surface_kind_2d.nGrowVect(),
                                   surface_kind_flux.nGrowVect(), donor_geom.periodicity());
    for (MFIter mfi(flux_source); mfi.isValid(); ++mfi) {
        const auto p  = flux_source.array(mfi);
        const auto st = surface_kind_flux.const_array(mfi);
        ParallelFor(mfi.fabbox(), flux_count, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            p(i,j,k,flux_count+n) = sland_flux_class(st(i,j,k), p(i,j,k,n));
        });
    }
    {
        MultiFab flux_dest = pack_dest(flux, 2*flux_count);
        interp_by_kind_packed(flux_dest, flux_source, flux_count, donor_geom, m_geom, ratio_2d, bc);
        unpack(flux, flux_dest);
    }

    const auto surface = surface_field_list();
    const int num_surface_state = static_cast<int>(surface.size());
    const bool copy_surface_flag = static_cast<int>(source_surface_list.size()) == num_surface_state &&
        std::all_of(source_surface_list.begin(), source_surface_list.end(),
                    [] (const MultiFab* p) { return p != nullptr; });
    Vector<MultiFab> copied_surface;
    if (copy_surface_flag) {
        Vector<Transfer> surf;
        for (int n = 0; n < num_surface_state; ++n) {
            surf.push_back({surface[n], source_surface_list[n]});
        }
        const MultiFab& s0 = *source_surface_list[0];
        MultiFab surf_source(s0.boxArray(), s0.DistributionMap(), num_surface_state+1, IntVect(1,1,0));
        surf_source.setVal(std::numeric_limits<Real>::quiet_NaN());
        for (int n = 0; n < num_surface_state; ++n) {
            surf_source.ParallelCopy(*source_surface_list[n], 0, n, 1, IntVect(0),
                                  surf_source.nGrowVect(), donor_geom.periodicity());
        }
        surf_source.ParallelCopy(surface_kind_2d, 0, num_surface_state, 1, surface_kind_2d.nGrowVect(),
                              surf_source.nGrowVect(), donor_geom.periodicity());
        {
            MultiFab surf_dest = pack_dest(surf, num_surface_state+1);
            interp_by_kind_packed(surf_dest, surf_source, 1, donor_geom, m_geom, ratio_2d, bc);
            unpack(surf, surf_dest);
        }
        for (int n = 0; n < num_surface_state; ++n) {
            copied_surface.push_back(surface[n]->deepCopy());
        }
    }

    atmos_data_loaded = source_atmos_present;

    if (mode == LandTransferMode::UntouchedInput) {
        is_first_step = true;
        mesoinput_initialized = false;
    } else {
        prepare_processed_state();
        init_reference_heights();
        is_first_step = false;
        mesoinput_initialized = use_mesoinput;
        atmos_init_pending = !atmos_data_loaded;

        if (copy_surface_flag && atmos_data_loaded) {
            for (int n = 0; n < num_surface_state; ++n) {
                MultiFab::Copy(*surface[n], copied_surface[n], 0, 0, 1,
                               surface[n]->nGrowVect());
            }
        }
    }
}

void
SLM::init_reference_heights ()
{
    const Real dz = m_geom.CellSize(2);
    const auto z_ground_mf = terrain_enabled ? clone_ground_plane(*z_phys_nd, m_geom.Domain().smallEnd(2))
                                      : std::unique_ptr<MultiFab>{};
    for (MFIter mfi(land_category, TileXYOnly()); mfi.isValid(); ++mfi) {
        const Box& column_region = mfi.growntilebox(0);
        const Array4<const Real>& z_node_arr = terrain_enabled
            ? z_ground_mf->const_array(mfi) : Array4<Real>{};
        auto top_height_arr = ztop_val.array(mfi);
        auto ref_height_arr = ref_height_field.array(mfi);
        auto land_mask_arr = is_land_field.const_array(mfi);

        ParallelFor(column_region, [=] AMREX_GPU_DEVICE(int i, int j, int) noexcept {
            if (land_mask_arr(i, j, 0) == 1) {
                const Real znd = z_node_arr ? Compute_AGL_AtCellCenter(i, j, 0, z_node_arr, z_node_arr)
                                           : half_value * dz;
                ref_height_arr(i, j, 0) = top_height_arr(i, j, 0) + znd;
            }
        });
    }
}

void
SLM::prepare_processed_state (const bool keep_checkpoint_fields)
{
    const int d_top_layer = k_top_lsm;
    const int lake_type_id = 21;

    for (const int var : {LsmVar_SLAND::tref, LsmVar_SLAND::ref_humidity_id, LsmVar_SLAND::pref, LsmVar_SLAND::dref,
                          LsmVar_SLAND::wind_ref_x, LsmVar_SLAND::ref_wind_y, LsmVar_SLAND::ref_rain_rate,
                          LsmVar_SLAND::ref_sw_dir_vis, LsmVar_SLAND::ref_sw_dir_nir,
                          LsmVar_SLAND::ref_sw_dif_vis, LsmVar_SLAND::ref_sw_dif_nir,
                          LsmVar_SLAND::ref_lw_down, LsmVar_SLAND::cos_solar_zenith,
                          LsmVar_SLAND::cover_fraction, LsmVar_SLAND::veg_fraction_min,
                          LsmVar_SLAND::veg_fraction_max})
    {
        for (MFIter mfi(*lsm_var_fields[var], TileXYOnly()); mfi.isValid(); ++mfi) {
            const Box box = mfi.tilebox().makeSlab(2, 0);
            auto ref_layer_arr = lsm_var_fields[var]->array(mfi);
            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept {
                ref_layer_arr(i, j, 0) = ref_layer_arr(i, j, d_top_layer);
            });
        }
    }

    MultiFab snap_tsurf = lsm_var_fields[LsmVar_SLAND::sfc_tsurf_slot]->deepCopy();
    MultiFab snap_soilt = lsm_var_fields[LsmVar_SLAND::soil_temp]->deepCopy();
    MultiFab snap_soilw = lsm_var_fields[LsmVar_SLAND::soil_moist]->deepCopy();
    Vector<std::unique_ptr<MultiFab>> snap_data;
    Vector<std::unique_ptr<MultiFab>> snap_unmapped;
    if (keep_checkpoint_fields) {
        snap_data.resize(m_data_var_count);
        for (int ivar = 0; ivar < m_data_var_count; ++ivar) {
            snap_data[ivar] = std::make_unique<MultiFab>(
                lsm_var_fields[LsmDataVarIndex[ivar]]->deepCopy());
        }
        snap_unmapped.resize(unmapped_field_list.size());
        for (int ivar = 0; ivar < static_cast<int>(unmapped_field_list.size()); ++ivar) {
            snap_unmapped[ivar] = std::make_unique<MultiFab>(
                lsm_var_fields[unmapped_field_list[ivar]]->deepCopy());
        }
    }

    tally_vegtype_issues(*lsm_var_fields[LsmVar_SLAND::veg_kind], d_top_layer, m_lev);

    for (MFIter mfi(land_category, TileXYOnly()); mfi.isValid(); ++mfi) {
        const Box box = mfi.tilebox();
        auto veg_type_arr = lsm_var_fields[LsmVar_SLAND::veg_kind]->array(mfi);
        auto leaf_area_in_arr = lsm_var_fields[LsmVar_SLAND::lai]->const_array(mfi);
        auto surface_temp_arr = lsm_var_fields[LsmVar_SLAND::sfc_tsurf_slot]->const_array(mfi);

        auto land_mask_arr = is_land_field.array(mfi);
        auto land_category_arr = land_category.array(mfi);
        auto foliage_arr = LAI.array(mfi);
        auto sst_surf_arr = surface_temp_field.array(mfi);
        auto skin_temp_view_arr = t_skin_mf.array(mfi);
        auto veg_kind_arr = veg_category.array(mfi);
        auto veg_flag_view_arr = veg_present.array(mfi);

        ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept {
            const int raw_landtype = sland_class_from_meso(static_cast<int>(veg_type_arr(i, j, d_top_layer)));
            veg_type_arr(i, j, d_top_layer) = raw_landtype;
            const bool water = raw_landtype <= 0 || raw_landtype == 17 || raw_landtype == lake_type_id;

            land_mask_arr(i, j, 0) = water ? 0 : 1;
            land_category_arr(i, j, 0) = water ? 0 : raw_landtype;
            foliage_arr(i, j, 0) = leaf_area_in_arr(i, j, d_top_layer);
            sst_surf_arr(i, j, 0) = surface_temp_arr(i, j, d_top_layer);
            skin_temp_view_arr(i, j, 0) = surface_temp_arr(i, j, d_top_layer);
            veg_kind_arr(i, j, 0) = water ? 0 : 1;
            veg_flag_view_arr(i, j, 0) = water ? 0.0 : 1.0;
        });
    }

    sland_init();

    const IntVect state_nghost = lsm_var_fields[LsmVar_SLAND::sfc_tsurf_slot]->nGrowVect();
    MultiFab::Copy(*lsm_var_fields[LsmVar_SLAND::sfc_tsurf_slot], snap_tsurf, 0, 0, 1, state_nghost);
    MultiFab::Copy(*lsm_var_fields[LsmVar_SLAND::soil_temp], snap_soilt, 0, 0, 1, state_nghost);
    MultiFab::Copy(*lsm_var_fields[LsmVar_SLAND::soil_moist], snap_soilw, 0, 0, 1, state_nghost);

    for (MFIter mfi(*lsm_var_fields[LsmVar_SLAND::sfc_tsurf_slot], TileXYOnly()); mfi.isValid(); ++mfi) {
        const Box box = mfi.tilebox().makeSlab(2, 0);
        auto surface_temp_arr = lsm_var_fields[LsmVar_SLAND::sfc_tsurf_slot]->array(mfi);
        ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept {
            surface_temp_arr(i, j, 0) = surface_temp_arr(i, j, d_top_layer);
        });
    }

    init_sland_vars(!atmos_data_loaded);

    if (keep_checkpoint_fields) {
        for (int ivar = 0; ivar < m_data_var_count; ++ivar) {
            const IntVect ng = lsm_var_fields[LsmDataVarIndex[ivar]]->nGrowVect();
            MultiFab::Copy(*lsm_var_fields[LsmDataVarIndex[ivar]], *snap_data[ivar],
                           0, 0, 1, ng);
        }
        for (int ivar = 0; ivar < static_cast<int>(unmapped_field_list.size()); ++ivar) {
            const IntVect ng = lsm_var_fields[unmapped_field_list[ivar]]->nGrowVect();
            MultiFab::Copy(*lsm_var_fields[unmapped_field_list[ivar]], *snap_unmapped[ivar],
                           0, 0, 1, ng);
        }
    }
}

void SLM::setup_landtype ()
{
    const Real d_roughlen_soil = soil_roughness_length;

    for ( MFIter mfi(land_category, TileXYOnly()); mfi.isValid(); ++mfi) {
        const auto& box = mfi.tilebox();

        auto land_category_arr = land_category.const_array(mfi);
        auto land_mask_arr = is_land_field.array(mfi);
#ifndef AMREX_USE_GPU
        auto LEAF_AREA_IDX_arr = LAI.const_array(mfi);
#endif
        auto top_height_arr = ztop_val.array(mfi);
        auto displace_hgt_arr = displacement_height.array(mfi);
        auto roughlen_surf_arr = roughlen_surf.array(mfi);
        auto LeafAngleParam_arr = mix_length_sfc.array(mfi);
        auto MinStomatalRes_arr = min_canopy_resist.array(mfi);
        auto LightStomRes_arr = Rgl.array(mfi);
        auto vpd_sens_arr = rc_scale_field.array(mfi);
        auto SEALED_FRAC_arr = SEALED_FRAC.array(mfi);
        auto veg_kind_arr = veg_category.array(mfi);

        ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int)
        {
            switch (land_category_arr(i, j, 0))
            {
                case 0:
                    land_mask_arr(i, j, 0) = 0;
                    veg_kind_arr(i, j, 0) = 0;
                    break;
                case 1:
                    top_height_arr(i, j, 0) = 20.0;
                    displace_hgt_arr(i, j, 0) = 0.65 * top_height_arr(i, j, 0);
                    roughlen_surf_arr(i, j, 0) = 1.09;
                    LeafAngleParam_arr(i, j, 0) = 0.01;
                    MinStomatalRes_arr(i, j, 0) = 125.0;
                    LightStomRes_arr(i, j, 0) = 30.0;
                    vpd_sens_arr(i, j, 0) = 47.35;
                    SEALED_FRAC_arr(i, j, 0) = zero;
                    veg_kind_arr(i, j, 0) = 1;
                    break;
                case 2:
                    top_height_arr(i, j, 0) = 20.0;
                    displace_hgt_arr(i, j, 0) = 0.65 * top_height_arr(i, j, 0);
                    roughlen_surf_arr(i, j, 0) = 1.1;
                    LeafAngleParam_arr(i, j, 0) = 0.01;
                    MinStomatalRes_arr(i, j, 0) = 150.0;
                    LightStomRes_arr(i, j, 0) = 30.0;
                    vpd_sens_arr(i, j, 0) = 41.69;
                    SEALED_FRAC_arr(i, j, 0) = zero;
                    veg_kind_arr(i, j, 0) = 1;
                    break;
                case 3:
                    top_height_arr(i, j, 0) = 18.0;
                    displace_hgt_arr(i, j, 0) = 0.65 * top_height_arr(i, j, 0);
                    roughlen_surf_arr(i, j, 0) = 0.85;
                    LeafAngleParam_arr(i, j, 0) = 0.01;
                    MinStomatalRes_arr(i, j, 0) = 150.0;
                    LightStomRes_arr(i, j, 0) = 30.0;
                    vpd_sens_arr(i, j, 0) = 47.35;
                    SEALED_FRAC_arr(i, j, 0) = zero;
                    veg_kind_arr(i, j, 0) = 1;
                    break;
                case 4:
                    top_height_arr(i, j, 0) = 16.0;
                    displace_hgt_arr(i, j, 0) = 0.65 * top_height_arr(i, j, 0);
                    roughlen_surf_arr(i, j, 0) = 0.8;
                    LeafAngleParam_arr(i, j, 0) = 0.25;
                    MinStomatalRes_arr(i, j, 0) = 100.0;
                    LightStomRes_arr(i, j, 0) = 30.0;
                    vpd_sens_arr(i, j, 0) = 54.53;
                    SEALED_FRAC_arr(i, j, 0) = zero;
                    veg_kind_arr(i, j, 0) = 1;
                    break;
                case 5:
                    top_height_arr(i, j, 0) = 16.0;
                    displace_hgt_arr(i, j, 0) = 0.65 * top_height_arr(i, j, 0);
                    roughlen_surf_arr(i, j, 0) = 0.8;
                    LeafAngleParam_arr(i, j, 0) = 0.25;
                    MinStomatalRes_arr(i, j, 0) = 125.0;
                    LightStomRes_arr(i, j, 0) = 30.0;
                    vpd_sens_arr(i, j, 0) = 51.93;
                    SEALED_FRAC_arr(i, j, 0) = zero;
                    veg_kind_arr(i, j, 0) = 1;
                    break;
                case 6:
                    top_height_arr(i, j, 0) = 1.1;
                    displace_hgt_arr(i, j, 0) = 0.65 * top_height_arr(i, j, 0);
                    roughlen_surf_arr(i, j, 0) = 0.2;
                    LeafAngleParam_arr(i, j, 0) = 0.01;
                    MinStomatalRes_arr(i, j, 0) = 300.0;
                    LightStomRes_arr(i, j, 0) = 100.0;
                    vpd_sens_arr(i, j, 0) = 42.0;
                    SEALED_FRAC_arr(i, j, 0) = zero;
                    veg_kind_arr(i, j, 0) = 1;
                    break;
                case 7:
                    top_height_arr(i, j, 0) = 1.1;
                    displace_hgt_arr(i, j, 0) = 0.65 * top_height_arr(i, j, 0);
                    roughlen_surf_arr(i, j, 0) = 0.06;
                    LeafAngleParam_arr(i, j, 0) = 0.01;
                    MinStomatalRes_arr(i, j, 0) = 170.0;
                    LightStomRes_arr(i, j, 0) = 100.0;
                    vpd_sens_arr(i, j, 0) = 39.18;
                    SEALED_FRAC_arr(i, j, 0) = zero;
                    veg_kind_arr(i, j, 0) = 1;
                    break;
                case 8:
                    top_height_arr(i, j, 0) = 13.0;
                    displace_hgt_arr(i, j, 0) = 0.65 * top_height_arr(i, j, 0);
                    roughlen_surf_arr(i, j, 0) = 0.6;
                    LeafAngleParam_arr(i, j, 0) = 0.01;
                    MinStomatalRes_arr(i, j, 0) = 300.0;
                    LightStomRes_arr(i, j, 0) = 100.0;
                    vpd_sens_arr(i, j, 0) = 42.0;
                    SEALED_FRAC_arr(i, j, 0) = zero;
                    veg_kind_arr(i, j, 0) = 1;
                    break;
                case 9:
                    top_height_arr(i, j, 0) = 10.0;
                    displace_hgt_arr(i, j, 0) = 0.65 * top_height_arr(i, j, 0);
                    roughlen_surf_arr(i, j, 0) = 0.5;
                    LeafAngleParam_arr(i, j, 0) = 0.01;
                    MinStomatalRes_arr(i, j, 0) = 70.0;
                    LightStomRes_arr(i, j, 0) = 65.0;
                    vpd_sens_arr(i, j, 0) = 54.53;
                    SEALED_FRAC_arr(i, j, 0) = zero;
                    veg_kind_arr(i, j, 0) = 1;
                    break;
                case 10:
                    top_height_arr(i, j, 0) = 1.0;
                    displace_hgt_arr(i, j, 0) = 0.65 * top_height_arr(i, j, 0);
                    roughlen_surf_arr(i, j, 0) = 0.12;
                    LeafAngleParam_arr(i, j, 0) = -0.3;
                    MinStomatalRes_arr(i, j, 0) = 40.0;
                    LightStomRes_arr(i, j, 0) = 100.0;
                    vpd_sens_arr(i, j, 0) = 36.35;
                    SEALED_FRAC_arr(i, j, 0) = zero;
                    veg_kind_arr(i, j, 0) = 1;
                    break;
                case 11:
                    top_height_arr(i, j, 0) = 5.0;
                    displace_hgt_arr(i, j, 0) = 0.65 * top_height_arr(i, j, 0);
                    roughlen_surf_arr(i, j, 0) = 0.3;
                    LeafAngleParam_arr(i, j, 0) = -0.025;
                    MinStomatalRes_arr(i, j, 0) = 70.0;
                    LightStomRes_arr(i, j, 0) = 65.0;
                    vpd_sens_arr(i, j, 0) = 55.97;
                    SEALED_FRAC_arr(i, j, 0) = zero;
                    veg_kind_arr(i, j, 0) = 1;
                    break;
                case 12:
                    top_height_arr(i, j, 0) = 2.0;
                    displace_hgt_arr(i, j, 0) = 0.65 * top_height_arr(i, j, 0);
                    roughlen_surf_arr(i, j, 0) = 0.15;
                    LeafAngleParam_arr(i, j, 0) = -0.3;
                    MinStomatalRes_arr(i, j, 0) = 40.0;
                    LightStomRes_arr(i, j, 0) = 100.0;
                    vpd_sens_arr(i, j, 0) = 36.25;
                    SEALED_FRAC_arr(i, j, 0) = zero;
                    veg_kind_arr(i, j, 0) = 1;
                    break;
                case 13:
                    top_height_arr(i, j, 0) = 10.;
                    displace_hgt_arr(i, j, 0) = 0.65 * top_height_arr(i, j, 0);
                    roughlen_surf_arr(i, j, 0) = one;
                    LeafAngleParam_arr(i, j, 0) = -0.3;
                    MinStomatalRes_arr(i, j, 0) = zero;
                    LightStomRes_arr(i, j, 0) = zero;
                    vpd_sens_arr(i, j, 0) = zero;
                    SEALED_FRAC_arr(i, j, 0) = 0.75;
                    veg_kind_arr(i, j, 0) = 0;
                    break;
                case 14:
                    top_height_arr(i, j, 0) = 1.5;
                    displace_hgt_arr(i, j, 0) = 0.65 * top_height_arr(i, j, 0);
                    roughlen_surf_arr(i, j, 0) = 0.14;
                    LeafAngleParam_arr(i, j, 0) = -0.3;
                    MinStomatalRes_arr(i, j, 0) = 40.0;
                    LightStomRes_arr(i, j, 0) = 100.0;
                    vpd_sens_arr(i, j, 0) = 36.25;
                    SEALED_FRAC_arr(i, j, 0) = zero;
                    veg_kind_arr(i, j, 0) = 1;
                    break;
                case 15:
                    top_height_arr(i, j, 0) = zero;
                    displace_hgt_arr(i, j, 0) = zero;
                    roughlen_surf_arr(i, j, 0) = 0.001;
                    LeafAngleParam_arr(i, j, 0) = zero;
                    MinStomatalRes_arr(i, j, 0) = zero;
                    LightStomRes_arr(i, j, 0) = zero;
                    vpd_sens_arr(i, j, 0) = zero;
                    SEALED_FRAC_arr(i, j, 0) = zero;
                    veg_kind_arr(i, j, 0) = 0;
                    break;
                case 16:
                    top_height_arr(i, j, 0) = zero;
                    displace_hgt_arr(i, j, 0) = zero;
                    roughlen_surf_arr(i, j, 0) = d_roughlen_soil;
                    LeafAngleParam_arr(i, j, 0) = zero;
                    MinStomatalRes_arr(i, j, 0) = zero;
                    LightStomRes_arr(i, j, 0) = zero;
                    vpd_sens_arr(i, j, 0) = zero;
                    SEALED_FRAC_arr(i, j, 0) = zero;
                    veg_kind_arr(i, j, 0) = 0;
                    break;
                case 18:
                    top_height_arr(i, j, 0) = 4.0;
                    displace_hgt_arr(i, j, 0) = 0.65 * top_height_arr(i, j, 0);
                    roughlen_surf_arr(i, j, 0) = 0.3;
                    LeafAngleParam_arr(i, j, 0) = 0.25;
                    MinStomatalRes_arr(i, j, 0) = 150.0;
                    LightStomRes_arr(i, j, 0) = 100.0;
                    vpd_sens_arr(i, j, 0) = 42.0;
                    SEALED_FRAC_arr(i, j, 0) = zero;
                    veg_kind_arr(i, j, 0) = 1;
                    break;
                case 19:
                    top_height_arr(i, j, 0) = 2.0;
                    displace_hgt_arr(i, j, 0) = 0.65 * top_height_arr(i, j, 0);
                    roughlen_surf_arr(i, j, 0) = 0.2;
                    LeafAngleParam_arr(i, j, 0) = 0.25;
                    MinStomatalRes_arr(i, j, 0) = 150.0;
                    LightStomRes_arr(i, j, 0) = 100.0;
                    vpd_sens_arr(i, j, 0) = 42.0;
                    SEALED_FRAC_arr(i, j, 0) = zero;
                    veg_kind_arr(i, j, 0) = 1;
                    break;
                case 20:
                    top_height_arr(i, j, 0) = 0.5;
                    displace_hgt_arr(i, j, 0) = 0.65 * top_height_arr(i, j, 0);
                    roughlen_surf_arr(i, j, 0) = 0.03;
                    LeafAngleParam_arr(i, j, 0) = 0.25;
                    MinStomatalRes_arr(i, j, 0) = 200.0;
                    LightStomRes_arr(i, j, 0) = 100.0;
                    vpd_sens_arr(i, j, 0) = 42.0;
                    SEALED_FRAC_arr(i, j, 0) = zero;
                    veg_kind_arr(i, j, 0) = 1;
                    break;
                default:
                    break;
            }
#ifndef AMREX_USE_GPU
            if (veg_kind_arr(i, j, 0) == 1 && LEAF_AREA_IDX_arr(i, j, 0) == zero)
            {
                amrex::Abort("LAI is not set for canopy_present land point at i = " + std::to_string(i) + " j = " + std::to_string(j));
            }
#endif
        });
  }
}

void SLM::setup_soil_temp_init ()
{
    const Real d_temp_surf_ref = abs_temp_shift;
    const Real d_temp_ref = t00;

    const int d_top_layer = k_top_lsm;

    const bool mesoinput = use_mesoinput;

    amrex::Gpu::DeviceVector<Real> d_layer_thick_vec(m_landsurf_soil_dz.size());
    amrex::Gpu::DeviceVector<Real> d_clay_frac_vec(m_landsurf_soil_dz.size());
    amrex::Gpu::DeviceVector<Real> d_sand_frac_vec(m_landsurf_soil_dz.size());
    amrex::Gpu::DeviceVector<Real> d_soil_temp_vec(m_landsurf_soil_dz.size());
    amrex::Gpu::DeviceVector<Real> d_soil_wetness_vec(m_landsurf_soil_dz.size());
    amrex::Gpu::DeviceVector<Real> d_relax_wt_vec(m_landsurf_soil_dz.size());

    if (!m_landsurf_soil_dz.empty()) {
        amrex::Gpu::copy(Gpu::hostToDevice, m_landsurf_soil_dz.begin(), m_landsurf_soil_dz.end(), d_layer_thick_vec.begin());
        amrex::Gpu::copy(Gpu::hostToDevice, init_clay.begin(), init_clay.end(), d_clay_frac_vec.begin());
        amrex::Gpu::copy(Gpu::hostToDevice, init_sand.begin(), init_sand.end(), d_sand_frac_vec.begin());
        amrex::Gpu::copy(Gpu::hostToDevice, st0.begin(), st0.end(), d_soil_temp_vec.begin());
        amrex::Gpu::copy(Gpu::hostToDevice, sw0.begin(), sw0.end(), d_soil_wetness_vec.begin());
        amrex::Gpu::copy(Gpu::hostToDevice, layer_relax_height.begin(), layer_relax_height.end(), d_relax_wt_vec.begin());
    }
    Real *d_layer_thick = d_layer_thick_vec.data();
    Real *d_clay_frac = d_clay_frac_vec.data();
    Real *d_sand_frac = d_sand_frac_vec.data();
    Real *d_soil_temp = d_soil_temp_vec.data();
    Real *d_soil_wetness = d_soil_wetness_vec.data();
    Real *d_relax_wt = d_relax_wt_vec.data();

    auto sfc_tsurf_slot = lsm_var_fields[LsmVar_SLAND::sfc_tsurf_slot];
    for ( MFIter mfi(*sfc_tsurf_slot, TileXYOnly()); mfi.isValid(); ++mfi) {
        const auto& bx_tile = mfi.tilebox();

        auto land_mask_arr = is_land_field.const_array(mfi);

        auto soil_temp_arr = lsm_var_fields[LsmVar_SLAND::soil_temp]->array(mfi);
        auto soil_wet_arr = lsm_var_fields[LsmVar_SLAND::soil_moist]->array(mfi);

        auto surface_temp_arr   = lsm_var_fields[LsmVar_SLAND::sfc_tsurf_slot]->array(mfi);
        auto foliage_arr     = lsm_var_fields[LsmVar_SLAND::lai]->array(mfi);
        auto veg_type_arr = lsm_var_fields[LsmVar_SLAND::veg_kind]->array(mfi);

        auto sand_frac_arr = lsm_var_fields[LsmVar_SLAND::sand_percent]->array(mfi);
        auto clay_frac_arr = lsm_var_fields[LsmVar_SLAND::clay_percent]->array(mfi);

        auto soil_depth_view = lsm_var_fields[LsmVar_SLAND::soil_layer_depth]->array(mfi);
        auto soil_relax_depth_arr = lsm_var_fields[LsmVar_SLAND::soil_relax_height]->array(mfi);

        auto sst_surf_arr = surface_temp_field.array(mfi);

        auto soil_class_view = lsm_var_fields[LsmVar_SLAND::soil_category]->array(mfi);
        auto land_category_arr = land_category.const_array(mfi);
        auto LEAF_AREA_IDX_LOCAL_arr = LAI.const_array(mfi);

        ParallelFor(bx_tile, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            if (land_mask_arr(i, j, 0) == 1)
            {
                if (!mesoinput) {
                    soil_depth_view(i, j, k) = d_layer_thick[(k*-1)+d_top_layer];
                    clay_frac_arr(i, j, k) = d_clay_frac[(k*-1)+d_top_layer];
                    sand_frac_arr(i, j, k) = d_sand_frac[(k*-1)+d_top_layer];
                    soil_temp_arr(i, j, k) = d_soil_temp[(k*-1)+d_top_layer];
                    soil_wet_arr(i, j, k) = d_soil_wetness[(k*-1)+d_top_layer];
                } else {
                    switch (static_cast<int>(soil_class_view(i, j, d_top_layer)))
                    {
                        case 1:
                            sand_frac_arr(i,j,k) = 0.92;
                            clay_frac_arr(i,j,k) = 0.03;
                            break;
                        case 2:
                            sand_frac_arr(i,j,k) = 0.82;
                            clay_frac_arr(i,j,k) = 0.06;
                            break;
                        case 3:
                            sand_frac_arr(i,j,k) = 0.65;
                            clay_frac_arr(i,j,k) = 0.10;
                            break;
                        case 4:
                            sand_frac_arr(i,j,k) = 0.20;
                            clay_frac_arr(i,j,k) = 0.15;
                            break;
                        case 5:
                            sand_frac_arr(i,j,k) = 0.08;
                            clay_frac_arr(i,j,k) = 0.12;
                            break;
                        case 6:
                            sand_frac_arr(i,j,k) = 0.40;
                            clay_frac_arr(i,j,k) = 0.20;
                            break;
                        case 7:
                            sand_frac_arr(i,j,k) = 0.60;
                            clay_frac_arr(i,j,k) = 0.30;
                            break;
                        case 8:
                            sand_frac_arr(i,j,k) = 0.20;
                            clay_frac_arr(i,j,k) = 0.40;
                            break;
                        case 9:
                            sand_frac_arr(i,j,k) = 0.32;
                            clay_frac_arr(i,j,k) = 0.34;
                            break;
                        case 10:
                            sand_frac_arr(i,j,k) = 0.52;
                            clay_frac_arr(i,j,k) = 0.42;
                            break;
                        case 11:
                            sand_frac_arr(i,j,k) = 0.06;
                            clay_frac_arr(i,j,k) = 0.47;
                            break;
                        case 12:
                            sand_frac_arr(i,j,k) = 0.20;
                            clay_frac_arr(i,j,k) = 0.60;
                            break;
                        case 13:
                            sand_frac_arr(i,j,k) = 0.001;
                            clay_frac_arr(i,j,k) = 0.001;
                            break;
                        case 14:
                            sand_frac_arr(i,j,k) = 0.001;
                            clay_frac_arr(i,j,k) = 0.001;
                            break;
                        case 15:
                            sand_frac_arr(i,j,k) = 0.001;
                            clay_frac_arr(i,j,k) = 0.001;
                            break;
                        case 16:
                            sand_frac_arr(i,j,k) = 0.001;
                            clay_frac_arr(i,j,k) = 0.001;
                            break;
                        case 17:
                            sand_frac_arr(i,j,k) = 0.20;
                            clay_frac_arr(i,j,k) = 0.60;
                            break;
                        case 18:
                            sand_frac_arr(i,j,k) = 0.001;
                            clay_frac_arr(i,j,k) = 0.001;
                            break;
                        case 19:
                            sand_frac_arr(i,j,k) = 0.92;
                            clay_frac_arr(i,j,k) = 0.03;
                            break;
                        default:
                            break;
                    }

                    sand_frac_arr(i,j,k) *= 100.0;
                    clay_frac_arr(i,j,k) *= 100.0;
                }

                soil_relax_depth_arr(i, j, k) = d_relax_wt[(k*-1)+d_top_layer];

                if (!mesoinput && k == d_top_layer) {
                    surface_temp_arr(i, j, d_top_layer) = d_soil_temp[0];
                    surface_temp_arr(i, j, 0) = d_soil_temp[0];
                    foliage_arr(i, j, d_top_layer) = LEAF_AREA_IDX_LOCAL_arr(i, j, 0);
                    foliage_arr(i, j, 0) = LEAF_AREA_IDX_LOCAL_arr(i, j, 0);
                    veg_type_arr(i, j, d_top_layer) = land_category_arr(i, j, 0);
                    veg_type_arr(i, j, 0) = land_category_arr(i, j, 0);
                }

                sst_surf_arr(i, j, 0) = soil_temp_arr(i, j, d_top_layer) - d_temp_ref;
            } else {
                sst_surf_arr(i, j, 0) = d_temp_surf_ref - d_temp_ref;
            }
        });
    }

    setup_layer_depths();
}

void SLM::setup_layer_depths ()
{
    const int d_top_layer = k_top_lsm;
    const int d_bottom_layer = k_bottom_lsm;

    const bool mesoinput = use_mesoinput;

    for ( MFIter mfi(land_category, TileXYOnly()); mfi.isValid(); ++mfi) {
        const auto& box = mfi.tilebox();

        auto soil_depth_view = lsm_var_fields[LsmVar_SLAND::soil_layer_depth]->const_array(mfi);

        auto node_height_arr = lsm_var_fields[LsmVar_SLAND::node_height]->array(mfi);
        auto iface_z_arr = lsm_var_fields[LsmVar_SLAND::iface_z]->array(mfi);

        ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int)
        {

            if (!mesoinput) {
                node_height_arr(i, j, d_top_layer) = half_value * soil_depth_view(i, j, d_top_layer);
                for (int k = d_top_layer - 1; k >= d_bottom_layer; k--)
                {
                    node_height_arr(i, j, k) = half_value * soil_depth_view(i, j, k);

                    for (int kk = d_top_layer; kk >= k + 1; kk--)
                    {
                        node_height_arr(i, j, k) = node_height_arr(i, j, k) + soil_depth_view(i, j, kk);
                    }
                }
            }

            for (int k = d_top_layer; k >= d_bottom_layer; k--)
            {
                iface_z_arr(i, j, k) = node_height_arr(i, j, k) + half_value*soil_depth_view(i, j, k);
            }
        });
    }
}

void SLM::setup_soil_vars ()
{
    const bool local_params_loaded = params_loaded;

    auto sfc_tsurf_slot = lsm_var_fields[LsmVar_SLAND::sfc_tsurf_slot];
    for ( MFIter mfi(*sfc_tsurf_slot, TileXYOnly()); mfi.isValid(); ++mfi) {
        const auto& bx_tile = mfi.tilebox();

        auto land_mask_arr = is_land_field.const_array(mfi);

        auto sand_frac_arr = lsm_var_fields[LsmVar_SLAND::sand_percent]->const_array(mfi);
        auto clay_frac_arr = lsm_var_fields[LsmVar_SLAND::clay_percent]->const_array(mfi);

        auto field_cap_sat_arr = lsm_var_fields[LsmVar_SLAND::wet_field_cap]->array(mfi);
        auto wilt_sat_arr = lsm_var_fields[LsmVar_SLAND::wet_wilt_point]->array(mfi);
        auto sst_heat_cap_arr = lsm_var_fields[LsmVar_SLAND::soil_heat_capacity]->array(mfi);
        auto sst_conduct_arr = lsm_var_fields[LsmVar_SLAND::soil_thermal_cond]->array(mfi);
        auto porosity_arr = lsm_var_fields[LsmVar_SLAND::soil_porosity]->array(mfi);
        auto field_cap_arr = lsm_var_fields[LsmVar_SLAND::theta_fc_mf]->array(mfi);
        auto wilt_pt_arr = lsm_var_fields[LsmVar_SLAND::theta_wp_mf]->array(mfi);
        auto sat_potential_arr = lsm_var_fields[LsmVar_SLAND::sat_potential]->array(mfi);
        auto PoreIndex_arr = lsm_var_fields[LsmVar_SLAND::soil_clapp_b]->array(mfi);
        auto sat_hydr_cond_arr = lsm_var_fields[LsmVar_SLAND::ks]->array(mfi);

        ParallelFor(bx_tile, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            if (land_mask_arr(i, j, 0) == 1)
            {
                if (!local_params_loaded) {
                    const amrex::Real sand_pct = sand_frac_arr(i, j, k);

                    const amrex::Real mineral_thermal_cond = sand_pct > 20.0 ? two : three;
                    sst_conduct_arr(i, j, k) = std::pow(amrex::Real(7.7), sand_pct * amrex::Real(0.01)) * std::pow(mineral_thermal_cond, one - sand_pct * amrex::Real(0.01));

                    sat_hydr_cond_arr(i, j, k) = std::pow(amrex::Real(10.0), amrex::Real(0.0153)*sand_pct - amrex::Real(0.884)) * (amrex::Real(25.4) / amrex::Real(3600.0));

                    PoreIndex_arr(i, j, k) = 0.159 * clay_frac_arr(i, j, k) + 2.91;

                    porosity_arr(i, j, k) = -0.00126 * sand_pct + 0.489;

                    sat_potential_arr(i, j, k) = std::min(amrex::Real(-150.0), -amrex::Real(10.0) * std::pow(amrex::Real(10.0), amrex::Real(1.88) - amrex::Real(0.0131)*sand_pct));

                    sst_heat_cap_arr(i, j, k) = 1.0e6 * (2.128*sand_pct + 2.385*clay_frac_arr(i, j, k)) / (sand_pct + clay_frac_arr(i, j, k));

                    field_cap_arr(i, j, k) = porosity_arr(i, j, k) * std::pow((amrex::Real(0.1) / amrex::Real(86400.0) / sat_hydr_cond_arr(i, j, k)), one / (two * PoreIndex_arr(i, j, k) + three));

                    wilt_pt_arr(i, j, k) = porosity_arr(i, j, k) * std::pow((amrex::Real(-150000.0) / sat_potential_arr(i, j, k)), -one / PoreIndex_arr(i, j, k));
                }

                field_cap_sat_arr(i, j, k) = field_cap_arr(i, j, k) / porosity_arr(i, j, k);

                wilt_sat_arr(i, j, k) = wilt_pt_arr(i, j, k) / porosity_arr(i, j, k);
            }
        });
    }
}

void SLM::init_sland_vars (bool reset_soil_obs)
{
    const int d_top_layer = k_top_lsm;

    for ( MFIter mfi(land_category, TileXYOnly()); mfi.isValid(); ++mfi) {
        auto box = mfi.tilebox();

        auto land_mask_arr = is_land_field.const_array(mfi);

        auto t_canopy_air_arr = canopy_air_temp.array(mfi);
        auto q_canopy_air_arr = canopy_air_q.array(mfi);
        auto q_ground_arr = ground_q.array(mfi);

        auto t_canopy_arr = canop_temp_mf.array(mfi);
        auto t_gsurf_arr = ground_skin_temp.array(mfi);

        auto soil_temp_arr = lsm_var_fields[LsmVar_SLAND::soil_temp]->const_array(mfi);
        auto soil_wet_arr = lsm_var_fields[LsmVar_SLAND::soil_moist]->const_array(mfi);
        auto air_ref_temp_arr  = lsm_var_fields[LsmVar_SLAND::tref]->const_array(mfi);
        auto surface_temp_arr  = lsm_var_fields[LsmVar_SLAND::sfc_tsurf_slot]->const_array(mfi);
        auto q_ref_arr  = lsm_var_fields[LsmVar_SLAND::ref_humidity_id]->const_array(mfi);
        auto p_ref_arr  = lsm_var_fields[LsmVar_SLAND::pref]->const_array(mfi);

        const SaturationFormula saturation_formula = SolverSettings::saturation_scheme;
        ParallelFor( box, [=] AMREX_GPU_DEVICE (int i, int j, int)
        {
            if (land_mask_arr(i, j, 0) == 1)
            {
                amrex::Real q_soil_surf;

                if (surface_temp_arr(i, j, 0) > frz_point_k)
                {
                    atmsim_satq_water(surface_temp_arr(i, j, 0), p_ref_arr(i, j, 0), q_soil_surf, saturation_formula);
                }
                else
                {
                    atmsim_satq_ice(surface_temp_arr(i, j, 0), p_ref_arr(i, j, 0), q_soil_surf, saturation_formula);
                }
                q_soil_surf *= soil_wet_arr(i, j, d_top_layer);
                q_ground_arr(i, j, 0) = q_soil_surf;

                t_canopy_arr(i, j, 0) = air_ref_temp_arr(i, j, 0);
                t_canopy_air_arr(i, j, 0) = air_ref_temp_arr(i, j, 0);
                t_gsurf_arr(i, j, 0) = soil_temp_arr(i, j, d_top_layer);

                q_canopy_air_arr(i, j, 0) = half_value*(q_ref_arr(i, j, 0) + q_soil_surf);

            }
        });
    }

    if (reset_soil_obs) {
        MultiFab::Copy(*lsm_var_fields[LsmVar_SLAND::soil_temp_obs], *lsm_var_fields[LsmVar_SLAND::soil_temp], 0, 0, 1, 0);
        MultiFab::Copy(*lsm_var_fields[LsmVar_SLAND::soil_moist_obs], *lsm_var_fields[LsmVar_SLAND::soil_moist], 0, 0, 1, 0);
    }

    setup_surface_outputs();
}

void SLM::setup_surface_outputs ()
{
    const int d_top_layer = k_top_lsm;
    const amrex::Real default_reflect = 0.2;

    for (MFIter mfi(land_category, TileXYOnly()); mfi.isValid(); ++mfi) {
        const auto& box = mfi.tilebox();

        auto land_mask_arr = is_land_field.const_array(mfi);
        auto veg_kind_arr = veg_category.const_array(mfi);
        auto LW_emissivity_vege_arr = veg_emissivity_lw.const_array(mfi);
        auto LW_emissivity_soil_arr = soil_emissivity_lw.const_array(mfi);
        auto veg_cover_arr = lsm_var_fields[LsmVar_SLAND::cover_fraction]->array(mfi);
        auto t_canopy_arr = canop_temp_mf.const_array(mfi);
        auto canop_water_arr = mw.const_array(mfi);
        auto t_canopy_air_arr = canopy_air_temp.const_array(mfi);
        auto q_canopy_air_arr = canopy_air_q.const_array(mfi);
        auto q_ground_arr = ground_q.const_array(mfi);
        auto t_gsurf_arr = ground_skin_temp.const_array(mfi);
        auto surface_temp_arr = lsm_var_fields[LsmVar_SLAND::sfc_tsurf_slot]->array(mfi);
        auto skin_t_arr = t_skin_mf.array(mfi);
        auto t_sfc_view = t_sfc_mf.array(mfi);
        auto qsfc_view = q_topsoil.array(mfi);
        auto veg_temp_arr = lsm_var_fields[LsmVar_SLAND::tv]->array(mfi);
        auto veg_water_arr = lsm_var_fields[LsmVar_SLAND::mv]->array(mfi);
        auto LW_emissivity_surf_arr = lsm_var_fields[LsmVar_SLAND::surface_emissivity]->array(mfi);
        auto nir_direct_refl_arr = lsm_var_fields[LsmVar_SLAND::surface_albedo_nir]->array(mfi);
        auto vis_direct_refl_arr = lsm_var_fields[LsmVar_SLAND::surface_albedo_vis]->array(mfi);
        auto nir_diffuse_albedo_arr = lsm_var_fields[LsmVar_SLAND::surface_albedo_nir_diffuse]->array(mfi);
        auto vis_diffuse_albedo_arr = lsm_var_fields[LsmVar_SLAND::surface_albedo_vis_diffuse]->array(mfi);

        ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int)
        {
            const amrex::Real cover_fraction = std::min(std::max(veg_cover_arr(i, j, 0), amrex::Real(zero)), amrex::Real(one));

            skin_t_arr(i, j, 0) = surface_temp_arr(i, j, 0);
            surface_temp_arr(i, j, d_top_layer) = surface_temp_arr(i, j, 0);
            veg_cover_arr(i, j, d_top_layer) = cover_fraction;
            veg_temp_arr(i, j, 0) = t_canopy_arr(i, j, 0);
            veg_temp_arr(i, j, d_top_layer) = t_canopy_arr(i, j, 0);
            veg_water_arr(i, j, 0) = canop_water_arr(i, j, 0);
            veg_water_arr(i, j, d_top_layer) = canop_water_arr(i, j, 0);

            if (land_mask_arr(i, j, 0) == 1 && veg_kind_arr(i, j, 0) == 1) {
                t_sfc_view(i, j, 0) = t_canopy_air_arr(i, j, 0);
                qsfc_view(i, j, 0) = q_canopy_air_arr(i, j, 0);
            } else {
                t_sfc_view(i, j, 0) = t_gsurf_arr(i, j, 0);
                qsfc_view(i, j, 0) = q_ground_arr(i, j, 0);
            }

            LW_emissivity_surf_arr(i, j, 0) = LW_emissivity_vege_arr(i, j, 0) * cover_fraction + LW_emissivity_soil_arr(i, j, 0) * (1.0 - cover_fraction);
            nir_direct_refl_arr(i, j, 0) = default_reflect;
            vis_direct_refl_arr(i, j, 0) = default_reflect;
            nir_diffuse_albedo_arr(i, j, 0) = default_reflect;
            vis_diffuse_albedo_arr(i, j, 0) = default_reflect;

            LW_emissivity_surf_arr(i, j, d_top_layer) = LW_emissivity_surf_arr(i, j, 0);
            nir_direct_refl_arr(i, j, d_top_layer) = nir_direct_refl_arr(i, j, 0);
            vis_direct_refl_arr(i, j, d_top_layer) = vis_direct_refl_arr(i, j, 0);
            nir_diffuse_albedo_arr(i, j, d_top_layer) = nir_diffuse_albedo_arr(i, j, 0);
            vis_diffuse_albedo_arr(i, j, d_top_layer) = vis_diffuse_albedo_arr(i, j, 0);
        });
    }
}

void SLM::rebuild_restart_state ()
{
    const int d_top_layer = k_top_lsm;

    root_layers.setVal(m_soil_layer_count);
    for (MFIter mfi(land_category, TileXYOnly()); mfi.isValid(); ++mfi) {
        const Box box = mfi.tilebox();

        auto land_mask_arr = is_land_field.const_array(mfi);
        auto land_category_arr = land_category.const_array(mfi);
        auto veg_kind_arr = veg_category.const_array(mfi);
        auto nroot_arr = root_layers.array(mfi);
        auto LW_emissivity_soil_arr = soil_emissivity_lw.const_array(mfi);
        auto LW_emissivity_ground_arr = ground_emissivity_lw.array(mfi);
        auto SEALED_FRAC_arr = SEALED_FRAC.array(mfi);

        ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept
        {
            if (land_mask_arr(i, j, 0) == 1) {
                SEALED_FRAC_arr(i, j, 0) = land_category_arr(i, j, 0) == 13 ? 0.75 : 0.0;
                LW_emissivity_ground_arr(i, j, 0) = land_category_arr(i, j, 0) == 13
                    ? urban_emissivity_lw * SEALED_FRAC_arr(i, j, 0)
                      + LW_emissivity_soil_arr(i, j, 0) * (1.0 - SEALED_FRAC_arr(i, j, 0))
                    : LW_emissivity_soil_arr(i, j, 0);
                if (veg_kind_arr(i, j, 0) == 0) {
                    nroot_arr(i, j, 0) = 0;
                }
            } else {
                SEALED_FRAC_arr(i, j, 0) = zero;
                LW_emissivity_ground_arr(i, j, 0) = zero;
            }
        });
    }

    load_from_params();

    for (MFIter mfi(land_category, TileXYOnly()); mfi.isValid(); ++mfi) {
        const Box box = mfi.tilebox();

        auto land_mask_arr = is_land_field.const_array(mfi);
        auto veg_kind_arr = veg_category.const_array(mfi);
        auto t_gsurf_arr = ground_skin_temp.const_array(mfi);
        auto pond_water_arr = mws.const_array(mfi);
        auto sat_potential_arr = lsm_var_fields[LsmVar_SLAND::sat_potential]->const_array(mfi);
        auto soil_wet_arr = lsm_var_fields[LsmVar_SLAND::soil_moist]->const_array(mfi);
        auto PoreIndex_arr = lsm_var_fields[LsmVar_SLAND::soil_clapp_b]->const_array(mfi);
        auto p_ref_arr = lsm_var_fields[LsmVar_SLAND::pref]->const_array(mfi);
        auto q_ground_arr = ground_q.array(mfi);
        auto dew_arr = dew_storage.array(mfi);
        auto t_sfc_view = t_sfc_mf.array(mfi);
        auto qsfc_view = q_topsoil.array(mfi);
        auto t_canopy_air_arr = canopy_air_temp.const_array(mfi);
        auto q_canopy_air_arr = canopy_air_q.const_array(mfi);

        const SaturationFormula saturation_formula = SolverSettings::saturation_scheme;
        ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept
        {
            if (land_mask_arr(i, j, 0) != 1) {
                q_ground_arr(i, j, 0) = zero;
                dew_arr(i, j, 0) = zero;
                t_sfc_view(i, j, 0) = zero;
                qsfc_view(i, j, 0) = zero;
                return;
            }

            amrex::Real q_soil_surf;
            amrex::Real dew_scale = one;
            if (t_gsurf_arr(i, j, 0) >= frz_point_k) {
                atmsim_satq_water(t_gsurf_arr(i, j, 0), p_ref_arr(i, j, 0), q_soil_surf, saturation_formula);
                if (pond_water_arr(i, j, 0) == zero) {
                    const amrex::Real soil_humid_fac = soil_humidity_factor(
                        t_gsurf_arr(i, j, 0),
                        sat_potential_arr(i, j, d_top_layer),
                        soil_wet_arr(i, j, d_top_layer),
                        PoreIndex_arr(i, j, d_top_layer));
                    dew_scale = soil_humid_fac > 0.99 ? one : zero;
                    q_soil_surf *= soil_humid_fac;
                }
            } else {
                atmsim_satq_ice(t_gsurf_arr(i, j, 0), p_ref_arr(i, j, 0), q_soil_surf, saturation_formula);
            }

            q_ground_arr(i, j, 0) = q_soil_surf;
            dew_arr(i, j, 0) = dew_scale;
            if (veg_kind_arr(i, j, 0) == 1) {
                t_sfc_view(i, j, 0) = t_canopy_air_arr(i, j, 0);
                qsfc_view(i, j, 0) = q_canopy_air_arr(i, j, 0);
            } else {
                t_sfc_view(i, j, 0) = t_gsurf_arr(i, j, 0);
                qsfc_view(i, j, 0) = q_soil_surf;
            }
        });
    }
}

SLandParameterTable SLM::LoadParamTable (const std::string &filename, amrex::Vector<std::string> &veg_category_list, amrex::Vector<std::string> &soil_category_list)
{
    amrex::Print() << " SLM: Reading parameter file '" << filename << "'..." << std::endl;

    Vector<char> fileCharPtr;
    ParallelDescriptor::ReadAndBcastFile(filename, fileCharPtr);
    std::string fileCharPtrString(fileCharPtr.dataPtr());
    std::istringstream is(fileCharPtrString, std::istringstream::in);

    std::string line;

    std::unordered_map<std::string,
                       amrex::Vector<std::pair<std::string, amrex::Vector<amrex::Real>>>> table;

    const auto trim = [](std::string value) {
        const auto first = value.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) { return std::string{}; }
        const auto last = value.find_last_not_of(" \t\r\n");
        return value.substr(first, last - first + 1);
    };

    std::string namelist_section;
    while (std::getline(is, line)) {
        const auto comment_index = line.find('!');
        if (comment_index != std::string::npos) { line.erase(comment_index); }
        line = trim(line);
        if (line.empty()) { continue; }

        if (line[0] == '&') {
            namelist_section = amrex::toLower(trim(line.substr(1)));
            table.try_emplace(namelist_section);
            continue;
        }
        if (line[0] == '/') {
            namelist_section.clear();
            continue;
        }
        if (namelist_section.empty()) { continue; }

        const auto equal_idx = line.find('=');
        if (equal_idx == std::string::npos) { continue; }

        const std::string varname = amrex::toLower(trim(line.substr(0, equal_idx)));
        std::string values = trim(line.substr(equal_idx + 1));
        if (varname == "veg_dataset_description") {
            veg_category_list.push_back(values);
            continue;
        }
        if (varname == "sltype") {
            soil_category_list.push_back(values);
            continue;
        }

        std::replace(values.begin(), values.end(), ',', ' ');
        std::replace(values.begin(), values.end(), 'D', 'E');
        std::replace(values.begin(), values.end(), 'd', 'e');
        std::istringstream token_stream(values);
        std::string token;
        amrex::Vector<amrex::Real> parsed_values;
        while (token_stream >> token) {
            try {
                std::size_t parsed = 0;
                const amrex::Real value = std::stod(token, &parsed);
                if (parsed != token.size()) {
                    amrex::Abort("SLM: invalid value '" + token + "' for parameter '" +
                                 varname + "' in block '" + namelist_section + "'");
                }
                parsed_values.push_back(value);
            } catch (const std::exception&) {
                amrex::Abort("SLM: invalid value '" + token + "' for parameter '" +
                             varname + "' in block '" + namelist_section + "'");
            }
        }
        if (!parsed_values.empty()) {
            table[namelist_section].push_back(std::make_pair(varname, parsed_values));
        }
    }

    static std::set<std::string> seen_param_files;
    if (!seen_param_files.insert(filename).second) {
        return table;
    }
    amrex::Print() << "---------------------------------------------------" << std::endl;
    amrex::Print() << " SLM Parameter File '" << filename << "':" << std::endl;
    amrex::Print() << "---------------------------------------------------" << std::endl;
    for (auto &block : table) {
        amrex::Print() << "  '" << block.first << "':" << std::endl;
        for (auto &var : block.second) {
            amrex::Print() << "      - '" << var.first << "': [";
            for (int i = 0; i < static_cast<int>(var.second.size()); ++i) {
                amrex::Print() << " " << var.second[i];
                if (i + 1 < static_cast<int>(var.second.size())) {
                    amrex::Print() << ",";
                }
            }
            amrex::Print() << " ]" << std::endl;
        }
    }
    amrex::Print() << "---------------------------------------------------" << std::endl;

    return table;
}

void SLM::check_param_tables ()
{
    using ParamGroup = SLandParameterTable::mapped_type;

    const std::string soil_set_lower = amrex::toLower(soil_data_source);
    const std::string veg_set_lower = amrex::toLower(veg_data_source);

    std::string soil_block_key;
    if (soil_set_lower == "stas_ruc") {
        soil_block_key = "lsmmp_soil_stas_ruc_parameters";
    } else if (soil_set_lower == "stas") {
        soil_block_key = "lsmmp_soil_stas_parameters";
    } else {
        amrex::Abort("SLM: unrecognized soil dataset type '" + soil_data_source + "'");
    }

    std::string veg_block_key;
    std::string veg_cat_block_key;
    if (veg_set_lower == "usgs") {
        veg_block_key = "lsmmp_usgs_parameters";
        veg_cat_block_key = "lsmmp_usgs_veg_categories";
    } else if (veg_set_lower == "modis") {
        veg_block_key = "lsmmp_modis_parameters";
        veg_cat_block_key = "lsmmp_modis_veg_categories";
    } else {
        amrex::Abort("SLM: unrecognized veg_type_map dataset type '" + veg_data_source + "'");
    }

    auto need_param_block = [this](const std::string& namelist_section) -> const ParamGroup& {
        auto block = full_param_table.find(namelist_section);
        if (block == full_param_table.end()) {
            amrex::Abort("SLM: parameter file is missing block '" + namelist_section + "'");
        }
        return block->second;
    };

    auto lookup_param = [](const ParamGroup& block, const std::string& namelist_section,
                             const std::string& option_key) -> const Vector<Real>*
    {
        const Vector<Real>* values = nullptr;
        for (const auto& parameter : block) {
            if (parameter.first == option_key) {
                if (values != nullptr) {
                    amrex::Abort("SLM: parameter '" + option_key + "' is duplicated in block '" + namelist_section + "'");
                }
                values = &parameter.second;
            }
        }
        return values;
    };

    auto get_param = [&lookup_param](const ParamGroup& block, const std::string& namelist_section,
                                               const std::string& option_key, int expect_count) -> const Vector<Real>& {
        const Vector<Real>* values = lookup_param(block, namelist_section, option_key);
        if (values == nullptr || values->empty()) {
            amrex::Abort("SLM: parameter file is missing nonempty parameter '" + option_key +
                         "' in block '" + namelist_section + "'");
        }
        if (expect_count >= 0 && static_cast<int>(values->size()) != expect_count) {
            amrex::Abort("SLM: parameter '" + option_key + "' in block '" + namelist_section +
                         "' has " + std::to_string(values->size()) +
                         " values; expected " + std::to_string(expect_count));
        }
        return *values;
    };

    auto check_param_value = [](const std::string& namelist_section,
                                       const std::string& option_key,
                                       const Real value,
                                       const std::optional<Real> lower = std::nullopt,
                                       const std::optional<Real> upper = std::nullopt,
                                       const bool lower_exclusive = false)
    {
        if (!std::isfinite(value) ||
            (lower && (lower_exclusive ? value <= *lower : value < *lower)) ||
            (upper && value > *upper)) {
            amrex::Abort("SLM: invalid value for parameter '" + option_key +
                         "' in block '" + namelist_section + "'");
        }
    };

    const ParamGroup& veg_category_list = need_param_block(veg_cat_block_key);
    const Vector<Real>& n_veg_vals = get_param(veg_category_list, veg_cat_block_key, "nveg", 1);
    if (n_veg_vals[0] < one || n_veg_vals[0] != std::floor(n_veg_vals[0])) {
        amrex::Abort("SLM: parameter 'nveg' in block '" + veg_cat_block_key + "' must be a positive integer");
    }
    num_veg_properties = static_cast<int>(n_veg_vals[0]);

    const ParamGroup& veg_block = need_param_block(veg_block_key);
    for (const auto& parameter : veg_block) {
        if (parameter.second.empty()) {
            amrex::Abort("SLM: parameter '" + parameter.first + "' in block '" + veg_block_key + "' is empty");
        }
        if (parameter.first != "nveg" && static_cast<int>(parameter.second.size()) > 1 &&
            static_cast<int>(parameter.second.size()) != num_veg_properties) {
            amrex::Abort("SLM: parameter '" + parameter.first + "' in block '" + veg_block_key +
                         "' has " + std::to_string(parameter.second.size()) +
                         " values; expected " + std::to_string(num_veg_properties) +
                         " veg_type_map-category values");
        }
        std::optional<Real> lower;
        std::optional<Real> upper;
        if (parameter.first == "leaf_refl_visible" || parameter.first == "leaf_refl_near_ir" ||
            parameter.first == "stem_refl_visible" || parameter.first == "stem_refl_near_ir" ||
            parameter.first == "leaf_trans_visible" || parameter.first == "leaf_trans_near_ir" ||
            parameter.first == "stem_trans_visible" || parameter.first == "stem_trans_near_ir") {
            lower = zero;
            upper = one;
        } else if (parameter.first == "rs" || parameter.first == "rgl" ||
                   parameter.first == "root_layers" || parameter.first == "hvt" ||
                   parameter.first == "hvb" || parameter.first == "z0mvt" ||
                   parameter.first == "canopy_biomass" || parameter.first == "leaf_size" ||
                   parameter.first == "rc" || parameter.first == "den" ||
                   parameter.first == "canopy_water_per_lai") {
            lower = zero;
        }
        for (const Real value : parameter.second) {
            check_param_value(veg_block_key, parameter.first, value, lower, upper);
        }
    }

    const Vector<Real>* canopy_top_values = lookup_param(veg_block, veg_block_key, "hvt");
    if (canopy_top_values != nullptr && static_cast<int>(canopy_top_values->size()) == num_veg_properties) {
        const Vector<Real>* canopy_base_values = lookup_param(veg_block, veg_block_key, "hvb");
        if (canopy_base_values != nullptr && static_cast<int>(canopy_base_values->size()) == num_veg_properties) {
            for (int i = 0; i < num_veg_properties; ++i) {
                if ((*canopy_top_values)[i] > zero && (*canopy_top_values)[i] <= (*canopy_base_values)[i]) {
                    amrex::Abort("SLM: HVT must be greater than HVB for canopy_params categories in block '" +
                                 veg_block_key + "'");
                }
            }
        }
        const Vector<std::string> veg_param_names = {
            "rgl", "z0mvt", "canopy_water_per_lai", "leaf_size", "rc", "den"
        };
        for (const std::string& option_key : veg_param_names) {
            const Vector<Real>* values = lookup_param(veg_block, veg_block_key, option_key);
            if (values == nullptr || static_cast<int>(values->size()) != num_veg_properties) {
                continue;
            }
            for (int i = 0; i < num_veg_properties; ++i) {
                if ((*canopy_top_values)[i] > zero) {
                    check_param_value(veg_block_key, option_key, (*values)[i], 0.0,
                                             std::nullopt, true);
                }
            }
        }
    }

    const ParamGroup& soil_category_list = need_param_block("lsmmp_stas_soil_categories");
    const Vector<Real>& soil_cat_vals = get_param(
        soil_category_list, "lsmmp_stas_soil_categories", "slcats", 1);
    if (soil_cat_vals[0] < one || soil_cat_vals[0] != std::floor(soil_cat_vals[0])) {
        amrex::Abort("SLM: parameter 'slcats' in block 'lsmmp_stas_soil_categories' must be a positive integer");
    }
    num_soil_properties = static_cast<int>(soil_cat_vals[0]);

    const ParamGroup& soil_block = need_param_block(soil_block_key);
    get_param(soil_block, soil_block_key, "maxsmc", num_soil_properties);

    const Vector<std::string> req_soil_params = {
        "maxsmc", "refsmc", "wltsmc", "satpsi", "bb", "satdk"
    };
    for (const std::string& option_key : req_soil_params) {
        get_param(soil_block, soil_block_key, option_key, num_soil_properties);
    }
    for (const auto& parameter : soil_block) {
        if (parameter.second.empty()) {
            amrex::Abort("SLM: parameter '" + parameter.first + "' in block '" + soil_block_key + "' is empty");
        }
        if (static_cast<int>(parameter.second.size()) > 1 && static_cast<int>(parameter.second.size()) != num_soil_properties) {
            amrex::Abort("SLM: parameter '" + parameter.first + "' in block '" + soil_block_key +
                         "' has " + std::to_string(parameter.second.size()) +
                         " values; expected " + std::to_string(num_soil_properties) +
                         " soil-category values");
        }
        for (const Real value : parameter.second) {
            check_param_value(soil_block_key, parameter.first, value, 0.0);
        }
    }

    const ParamGroup& rad_block = need_param_block("lsmmp_rad_parameters");
    const Vector<std::pair<std::string, int>> req_rad_params = {
        {"sat_soil_vis_refl", 8}, {"sat_soil_nir_refl", 8},
        {"dry_soil_vis_refl", 8}, {"dry_soil_nir_refl", 8},
        {"lake_albedo", 2}, {"single_scatter", 2},
        {"snow_upscatter_direct", 1}, {"snow_upscatter_diffuse", 1}
    };
    for (const auto& parameter : req_rad_params) {
        get_param(rad_block, "lsmmp_rad_parameters", parameter.first, parameter.second);
    }
    for (const auto& parameter : rad_block) {
        if (parameter.second.empty()) {
            amrex::Abort("SLM: parameter '" + parameter.first + "' in block 'lsmmp_rad_parameters' is empty");
        }
        for (const Real value : parameter.second) {
            check_param_value("lsmmp_rad_parameters", parameter.first, value, 0.0, 1.0);
        }
    }

    const Vector<std::string> req_veg_params = {
        "leaf_refl_visible", "leaf_refl_near_ir", "stem_refl_visible", "stem_refl_near_ir",
        "leaf_trans_visible", "leaf_trans_near_ir", "stem_trans_visible", "stem_trans_near_ir",
        "rc", "hvb", "den"
    };
    for (const std::string& option_key : req_veg_params) {
        get_param(veg_block, veg_block_key, option_key, num_veg_properties);
    }
}

void SLM::load_from_params ()
{
    if (!load_param_file) {
        return;
    }

    const int d_top_layer = k_top_lsm;
    const int d_bottom_layer = k_bottom_lsm;

    const amrex::Real *d_param_porosity = d_soil_properties.at("maxsmc")->data();
    const amrex::Real *d_param_field_cap = d_soil_properties.at("refsmc")->data();
    const amrex::Real *d_param_wilt_pt = d_soil_properties.at("wltsmc")->data();
    const amrex::Real *d_param_sat_potential = d_soil_properties.at("satpsi")->data();
    const amrex::Real *d_param_pore_index = d_soil_properties.at("bb")->data();
    const amrex::Real *d_param_sat_conduct = d_soil_properties.at("satdk")->data();

    const amrex::Real *d_param_min_stom_res = nullptr;
    const amrex::Real *d_param_light_res = nullptr;
    const amrex::Real *d_param_leaf_angle = nullptr;
    const amrex::Real *d_param_vpd_sens = nullptr;
    const amrex::Real *d_param_nroot = nullptr;
    const amrex::Real *d_param_canopy_top = nullptr;
    const amrex::Real *d_param_z0mvt = nullptr;
    const amrex::Real *d_param_cbiom = nullptr;
    const amrex::Real *d_param_dleaf = nullptr;

    bool has_min_stom = false, has_light_res = false, has_leaf_angle = false, has_vpd_sens = false;
    bool has_nroot = false, has_canopy_top = false, has_z0mvt = false;
    bool has_cbiom = false, has_dleaf = false;
    if (d_vegetation_properties.find("rs") != d_vegetation_properties.end()) {
        d_param_min_stom_res = d_vegetation_properties.at("rs")->data();
        has_min_stom = true;
        amrex::Print() << " SLM: Using RS (minimum stomatal resistance) from MultiPhys parameter file" << std::endl;
    }
    if (d_vegetation_properties.find("rgl") != d_vegetation_properties.end()) {
        d_param_light_res = d_vegetation_properties.at("rgl")->data();
        has_light_res = true;
        amrex::Print() << " SLM: Using RGL (radiativetransfer stress parameter) from MultiPhys parameter file" << std::endl;
    }
    if (d_vegetation_properties.find("xl") != d_vegetation_properties.end()) {
        d_param_leaf_angle = d_vegetation_properties.at("xl")->data();
        has_leaf_angle = true;
        amrex::Print() << " SLM: Using XL (leaf/stem orientation index) from MultiPhys parameter file" << std::endl;
    }
    if (d_vegetation_properties.find("hs") != d_vegetation_properties.end()) {
        d_param_vpd_sens = d_vegetation_properties.at("hs")->data();
        has_vpd_sens = true;
        amrex::Print() << " SLM: Using HS (VPD sensitivity parameter) from MultiPhys parameter file" << std::endl;
        amrex::Print() << " SLM: Note - VPD formula changed to match MultiPhys: 1/(1+HS*VPD)" << std::endl;
    }
    if (d_vegetation_properties.find("root_layers") != d_vegetation_properties.end()) {
        d_param_nroot = d_vegetation_properties.at("root_layers")->data();
        has_nroot = true;
        amrex::Print() << " SLM: Using NROOT from MultiPhys parameter file for the BTR=1 soil-water stress factor" << std::endl;
    }
    if (d_vegetation_properties.find("hvt") != d_vegetation_properties.end()) {
        d_param_canopy_top = d_vegetation_properties.at("hvt")->data();
        has_canopy_top = true;
        amrex::Print() << " SLM: Using HVT (canopy_params top height) from MultiPhys parameter file" << std::endl;
    }
    if (d_vegetation_properties.find("z0mvt") != d_vegetation_properties.end()) {
        d_param_z0mvt = d_vegetation_properties.at("z0mvt")->data();
        has_z0mvt = true;
        amrex::Print() << " SLM: Using Z0MVT (veg_type_map momentum rough_len) from MultiPhys parameter file" << std::endl;
    }
    if (d_vegetation_properties.find("canopy_biomass") != d_vegetation_properties.end()) {
        d_param_cbiom = d_vegetation_properties.at("canopy_biomass")->data();
        has_cbiom = true;
        amrex::Print() << " SLM: Using CBIOM (canopy_params biomass heat capacity parameter) from MultiPhys parameter file" << std::endl;
    }
    if (d_vegetation_properties.find("leaf_size") != d_vegetation_properties.end()) {
        d_param_dleaf = d_vegetation_properties.at("leaf_size")->data();
        has_dleaf = true;
        amrex::Print() << " SLM: Using DLEAF (characteristic leaf dimension) from MultiPhys parameter file" << std::endl;
    }

    for ( amrex::MFIter mfi(land_category, TileXYOnly()); mfi.isValid(); ++mfi) {
        amrex::Box bx2d = mfi.tilebox();

        auto land_mask_arr = is_land_field.const_array(mfi);
        auto land_category_arr = land_category.const_array(mfi);
        auto veg_kind_arr = veg_category.const_array(mfi);
        auto soil_class_view = lsm_var_fields[LsmVar_SLAND::soil_category]->const_array(mfi);

        auto porosity_arr = lsm_var_fields[LsmVar_SLAND::soil_porosity]->array(mfi);
        auto field_cap_arr = lsm_var_fields[LsmVar_SLAND::theta_fc_mf]->array(mfi);
        auto wilt_pt_arr = lsm_var_fields[LsmVar_SLAND::theta_wp_mf]->array(mfi);
        auto sat_potential_arr = lsm_var_fields[LsmVar_SLAND::sat_potential]->array(mfi);
        auto PoreIndex_arr = lsm_var_fields[LsmVar_SLAND::soil_clapp_b]->array(mfi);
        auto sat_hydr_cond_arr = lsm_var_fields[LsmVar_SLAND::ks]->array(mfi);

        auto MinStomatalRes_arr = min_canopy_resist.array(mfi);
        auto LightStomRes_arr = Rgl.array(mfi);
        auto LeafAngleParam_arr = mix_length_sfc.array(mfi);
        auto vpd_sens_arr = rc_scale_field.array(mfi);
        auto nroot_arr = root_layers.array(mfi);
        auto top_height_arr = ztop_val.array(mfi);
        auto displace_hgt_arr = displacement_height.array(mfi);
        auto roughlen_surf_arr = roughlen_surf.array(mfi);
        auto cbiom_arr = canopy_biomass.array(mfi);
        auto dleaf_arr = leaf_size.array(mfi);

        amrex::ParallelFor(bx2d, [=] AMREX_GPU_DEVICE(int i, int j, int) noexcept {
            if (land_mask_arr(i, j, 0) != 1) { return; }

            const int cat_idx = land_category_arr(i,j,0) - 1;
            const int stype = static_cast<int>(soil_class_view(i,j,d_top_layer)) - 1;

            for (int k = d_top_layer; k >= d_bottom_layer; k--) {
                porosity_arr(i, j, k) = d_param_porosity[stype];
                field_cap_arr(i, j, k) = d_param_field_cap[stype];
                wilt_pt_arr(i, j, k) = d_param_wilt_pt[stype];
                sat_potential_arr(i, j, k) = -1000.0 * d_param_sat_potential[stype];
                PoreIndex_arr(i, j, k) = d_param_pore_index[stype];
                sat_hydr_cond_arr(i, j, k) = 1000.0 * d_param_sat_conduct[stype];
            }

            if (veg_kind_arr(i,j,0) != 1) { return; }

            if (has_min_stom && d_param_min_stom_res != nullptr) {
                MinStomatalRes_arr(i, j, 0) = d_param_min_stom_res[cat_idx];
            }
            if (has_light_res && d_param_light_res != nullptr) {
                LightStomRes_arr(i, j, 0) = d_param_light_res[cat_idx];
            }
            if (has_leaf_angle && d_param_leaf_angle != nullptr) {
                LeafAngleParam_arr(i, j, 0) = d_param_leaf_angle[cat_idx];
            }
            if (has_vpd_sens && d_param_vpd_sens != nullptr) {
                vpd_sens_arr(i, j, 0) = d_param_vpd_sens[cat_idx];
            }
            if (has_nroot && d_param_nroot != nullptr) {
                nroot_arr(i, j, 0) = static_cast<int>(d_param_nroot[cat_idx]);
            }
            if (has_canopy_top && d_param_canopy_top != nullptr) {
                top_height_arr(i, j, 0) = d_param_canopy_top[cat_idx];
                displace_hgt_arr(i, j, 0) = 0.65 * top_height_arr(i, j, 0);
            }
            if (has_z0mvt && d_param_z0mvt != nullptr) {
                roughlen_surf_arr(i, j, 0) = d_param_z0mvt[cat_idx];
            }
            if (has_cbiom && d_param_cbiom != nullptr) {
                cbiom_arr(i, j, 0) = d_param_cbiom[cat_idx];
            }
            if (has_dleaf && d_param_dleaf != nullptr) {
                dleaf_arr(i, j, 0) = d_param_dleaf[cat_idx];
            }
        });
    }

    params_loaded = true;

    setup_soil_vars();

    for (amrex::MFIter mfi(land_category, TileXYOnly()); mfi.isValid(); ++mfi) {
        UpdateLeafAreaParams(mfi);
    }
}

void SLM::UpdateLeafArea (const amrex::MFIter &mfi)
{
    const int d_top_layer = k_top_lsm;
    if (lai_interp_enabled) {
        Box box = mfi.tilebox();
        box.makeSlab(2, 0);

        auto land_mask_arr = is_land_field.const_array(mfi);
        auto land_category_arr = land_category.const_array(mfi);
        auto LEAF_AREA_IDX_arr = LAI.array(mfi);
        auto STEM_AREA_IDX_arr = SAI.array(mfi);

        time_t timestamp = time_t(time + start_time);
        struct tm *broken_down_time = gmtime(&timestamp);

        m_orbit_year = broken_down_time->tm_year + 1900;
        m_orbit_month  = broken_down_time->tm_mon  + 1;
        m_orbit_day  = broken_down_time->tm_mday;
        m_orbit_second  = broken_down_time->tm_hour*3600 + broken_down_time->tm_min*60 + broken_down_time->tm_sec;

        static constexpr double dpy[] = {0.0  ,  31.0,  59.0,  90.0, 120.0, 151.0,
                                        181.0, 212.0, 243.0, 273.0, 304.0, 334.0};
        bool is_leap_year = (m_orbit_year % 4 == 0 && (!(m_orbit_year % 100 == 0) || (m_orbit_year % 400 == 0))) ? true : false;
        const Real leap_extra = (is_leap_year) ? one : zero;
        auto month_begin = [&] (const int m) { return dpy[m] + ((m >= 2) ? leap_extra : zero); };

        int current_month_idx = m_orbit_month - 1;
        int next_month_idx = current_month_idx + 1;
        m_calendar_day = month_begin(current_month_idx) + (m_orbit_day-1.0) + m_orbit_second/86400.0;

        Real t0 = month_begin(current_month_idx);
        Real t1;
        if (next_month_idx > 11) {
            next_month_idx = 0;
            t1 = 365.0 + leap_extra;
        } else {
            t1 = month_begin(next_month_idx);
        }

        const Real d_calendar_day = m_calendar_day;

        Real *d_leaf_area_current_ptr = d_leaf_area_curr.data();
        Real *d_leaf_area_next_ptr = d_leaf_area_next.data();
        Real *d_stem_area_current_ptr = d_stem_area_curr.data();
        Real *d_stem_area_next_ptr = d_stem_area_next.data();
        Gpu::copyAsync(Gpu::hostToDevice, leaf_area_table[current_month_idx].data(), leaf_area_table[current_month_idx].data()+num_land_categories, d_leaf_area_current_ptr);
        Gpu::copyAsync(Gpu::hostToDevice, leaf_area_table[next_month_idx].data(), leaf_area_table[next_month_idx].data()+num_land_categories, d_leaf_area_next_ptr);
        Gpu::copyAsync(Gpu::hostToDevice, stem_area_table[current_month_idx].data(), stem_area_table[current_month_idx].data()+num_land_categories, d_stem_area_current_ptr);
        Gpu::copyAsync(Gpu::hostToDevice, stem_area_table[next_month_idx].data(), stem_area_table[next_month_idx].data()+num_land_categories, d_stem_area_next_ptr);
        Gpu::streamSynchronize();

        ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int)
        {
            if (land_mask_arr(i, j, 0) == 1) {
                if (land_category_arr(i,j,0) == 16) {
                    LEAF_AREA_IDX_arr(i,j,0) = zero;
                    STEM_AREA_IDX_arr(i,j,0) = zero;
                } else {
                    const int cat_idx = land_category_arr(i,j,0) - 1;

                    const Real leaf_area_x = d_leaf_area_current_ptr[cat_idx];
                    const Real leaf_area_y = d_leaf_area_next_ptr[cat_idx];

                    const Real stem_area_x = d_stem_area_current_ptr[cat_idx];
                    const Real stem_area_y = d_stem_area_next_ptr[cat_idx];

                    LEAF_AREA_IDX_arr(i,j,0) = lerp_value(t0, t1, d_calendar_day, leaf_area_x, leaf_area_y);
                    STEM_AREA_IDX_arr(i,j,0) = lerp_value(t0, t1, d_calendar_day, stem_area_x, stem_area_y);
                }
            }
        });

        UpdateLeafAreaParams(mfi);
    } else if (use_meso_lai) {

        Box box = mfi.tilebox();
        box.makeSlab(2, 0);

        auto land_mask_arr = is_land_field.const_array(mfi);
        auto land_category_arr = land_category.const_array(mfi);
        auto veg_cover_arr = lsm_var_fields[LsmVar_SLAND::cover_fraction]->array(mfi);
        auto veg_cover_min_arr = lsm_var_fields[LsmVar_SLAND::veg_fraction_min]->const_array(mfi);
        auto veg_cover_max_arr = lsm_var_fields[LsmVar_SLAND::veg_fraction_max]->const_array(mfi);

        auto LEAF_AREA_IDX_arr = LAI.array(mfi);

        auto const& d_param_view = d_veg_param_rows.const_table();

        ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int)
        {
            if (land_mask_arr(i, j, 0) == 1) {

                const int cat_idx = land_category_arr(i,j,0) - 1;

                if (cat_idx + 1 == 13) {
                    veg_cover_arr(i,j,0) = d_param_view(cat_idx,1);
                    veg_cover_arr(i,j,d_top_layer) = veg_cover_arr(i,j,0);
                }

                if (veg_cover_arr(i,j,0) >= veg_cover_max_arr(i,j,0)) {
                    LEAF_AREA_IDX_arr(i,j,0) = d_param_view(cat_idx, 9);
                } else if (veg_cover_arr(i,j,0) <= veg_cover_min_arr(i,j,0)) {
                    LEAF_AREA_IDX_arr(i,j,0) = d_param_view(cat_idx, 8);
                } else {
                    if (veg_cover_max_arr(i,j,0) > veg_cover_min_arr(i,j,0)) {

                        Real interp_weight = (veg_cover_arr(i,j,0) - veg_cover_min_arr(i,j,0)) / (veg_cover_max_arr(i,j,0) - veg_cover_min_arr(i,j,0));
                        interp_weight = std::min(std::max(interp_weight, amrex::Real(zero)), amrex::Real(one));

                        LEAF_AREA_IDX_arr(i,j,0) = ( (1.0 - interp_weight) * d_param_view(cat_idx, 8)) + interp_weight * d_param_view(cat_idx, 9);
                    } else {
                        LEAF_AREA_IDX_arr(i,j,0) = half_value * d_param_view(cat_idx, 8) + half_value * d_param_view(cat_idx, 9);
                    }
                }

            }
        });

        UpdateLeafAreaParams(mfi);
    }

    if (lai_interp_enabled || use_meso_lai) {
        Box box = mfi.tilebox();
        box.makeSlab(2, 0);
        auto leaf_area_input_arr = lsm_var_fields[LsmVar_SLAND::lai]->array(mfi);
        auto LEAF_AREA_IDX_arr = LAI.const_array(mfi);
        auto land_mask_arr = is_land_field.const_array(mfi);
        ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept
        {
            if (land_mask_arr(i, j, 0) == 1) {
                leaf_area_input_arr(i, j, d_top_layer) = LEAF_AREA_IDX_arr(i, j, 0);
                leaf_area_input_arr(i, j, 0) = LEAF_AREA_IDX_arr(i, j, 0);
            }
        });
    }
}

void SLM::UpdateLeafAreaParams (const amrex::MFIter &mfi)
{
    Box box = mfi.tilebox();
    box.makeSlab(2, 0);

    auto LW_emissivity_vege_arr = veg_emissivity_lw.array(mfi);
    auto canopy_coef_a_arr = specific_1.array(mfi);
    auto canopy_coef_b_arr = specific_2.array(mfi);
    auto precip_atten_arr = precip_extinction.array(mfi);
    auto canop_water_max_arr = water_mass_max.array(mfi);
    auto LEAF_AREA_IDX_arr = LAI.array(mfi);
    auto STEM_AREA_IDX_arr = SAI.const_array(mfi);
    auto LeafAngleParam_arr = mix_length_sfc.array(mfi);
    auto land_mask_arr = is_land_field.const_array(mfi);
    auto veg_kind_arr = veg_category.const_array(mfi);

    ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int)
    {
        if (land_mask_arr(i, j, 0) == 1) {
            if (veg_kind_arr(i, j, 0) == 1) {
                LEAF_AREA_IDX_arr(i, j, 0) = std::max(LEAF_AREA_IDX_arr(i, j, 0), amrex::Real(0.001));
            }

            canopy_coef_a_arr(i, j, 0) = half_value - 0.633 * LeafAngleParam_arr(i, j, 0) - 0.33 * amrex::Math::powi<2>(LeafAngleParam_arr(i, j, 0));
            canopy_coef_b_arr(i, j, 0) = 0.877 * (one - two * canopy_coef_a_arr(i, j, 0));
            LW_emissivity_vege_arr(i, j, 0) = 0.97 * (one - std::exp(-(canopy_coef_a_arr(i, j, 0) + canopy_coef_b_arr(i, j, 0)) * LEAF_AREA_IDX_arr(i, j, 0)));
            precip_atten_arr(i, j, 0) = canopy_coef_a_arr(i, j, 0) + canopy_coef_b_arr(i, j, 0);
            canop_water_max_arr(i, j, 0) = 0.1 * (LEAF_AREA_IDX_arr(i, j, 0) + STEM_AREA_IDX_arr(i, j, 0));
        }
    });
}

void
SLM::Advance (const double& dt)
{
    Advance(static_cast<amrex::Real>(dt), time + static_cast<amrex::Real>(dt), start_time);
}

void
SLM::Advance (const amrex::Real& dt,
              const amrex::Real& t_new,
              const amrex::Real& t_start_val)
{
    m_state_updated = false;
    m_time_step = dt;
    time = t_new;
    start_time = t_start_val;

    if (is_first_step)
    {
        is_first_step = false;

        if (use_mesoinput && !mesoinput_initialized) {
            this->setup_mesoinput_vars();
        }

        init_reference_heights();
    }

    this->AdvanceSLand();
    m_state_updated = true;
}

void
SLM::AdvanceSLand ()
{
    Real dt = m_time_step;
    const int d_top_layer = k_top_lsm;

    if (!m_canopy_init_checked) {
        verify_canopy_not_frozen("at the start of the run");
        m_canopy_init_checked = true;
    }

    net_radiation_field.setVal(0.0, SLAND_NetRad::net_sw_canopy, 1, 0);
    net_radiation_field.setVal(0.0, SLAND_NetRad::net_sw_ground, 1, 0);
    net_radiation_field.setVal(0.0, SLAND_NetRad::net_rad_canopy, 1, 0);
    net_radiation_field.setVal(0.0, SLAND_NetRad::net_rad_ground, 1, 0);
    water_mass_inc.setVal(zero);

    Gpu::DeviceScalar<SLandCellFailure> d_tally(SLandCellFailure{});
    SLandCellFailure* fail = d_tally.dataPtr();

    verify_soil_values_finite(fail);
    halt_on_cell_failure(d_tally.dataValue());

    for ( MFIter mfi(*lsm_var_fields[LsmVar_SLAND::sfc_tsurf_slot], TileXYOnly()); mfi.isValid(); ++mfi) {
        nudge_soil(mfi);
    }

    for ( MFIter mfi(land_category, TileXYOnly()); mfi.isValid(); ++mfi) {
        auto box = mfi.tilebox();

        auto land_mask_arr = is_land_field.const_array(mfi);

        auto LEAF_AREA_IDX_arr = LAI.const_array(mfi);
        auto precip_atten_arr = precip_extinction.const_array(mfi);

        auto canop_water_arr = mw.array(mfi);
        auto pond_water_arr = mws.const_array(mfi);
        auto canop_water_max_arr = water_mass_max.const_array(mfi);

        auto canop_water_inc_arr = water_mass_inc.array(mfi);

        auto t_canopy_air_arr = canopy_air_temp.array(mfi);
        auto q_canopy_air_arr = canopy_air_q.array(mfi);

        auto t_sfc_view = t_sfc_mf.array(mfi);
        auto qsfc_view = q_topsoil.array(mfi);

        auto q_ground_arr = ground_q.array(mfi);

        auto t_canopy_arr = canop_temp_mf.array(mfi);
        auto skin_t_arr = t_skin_mf.const_array(mfi);
        auto t_gsurf_arr = ground_skin_temp.const_array(mfi);

        auto soil_temp_arr = lsm_var_fields[LsmVar_SLAND::soil_temp]->const_array(mfi);
        auto soil_wet_arr = lsm_var_fields[LsmVar_SLAND::soil_moist]->const_array(mfi);

        auto sat_potential_arr = lsm_var_fields[LsmVar_SLAND::sat_potential]->const_array(mfi);
        auto PoreIndex_arr = lsm_var_fields[LsmVar_SLAND::soil_clapp_b]->const_array(mfi);

        auto ustar_cell_view = lsm_var_fields[LsmVar_SLAND::ustar]->const_array(mfi);
        auto qscale_view = lsm_var_fields[LsmVar_SLAND::moist_star]->array(mfi);

        auto STEM_AREA_IDX_arr = SAI.const_array(mfi);
        auto cbiom_arr = canopy_biomass.const_array(mfi);

        auto sens_air_arr = sensible_flux_air.array(mfi);

        auto evap_air_arr = evap_air.array(mfi);

        auto veg_kind_arr = veg_category.const_array(mfi);
        auto veg_flag_arr = veg_present.const_array(mfi);

        auto canopy_heat_cap_arr = veg_heat_capacity.array(mfi);

        auto dew_arr = dew_storage.array(mfi);

        auto air_ref_temp_arr  = lsm_var_fields[LsmVar_SLAND::tref]->const_array(mfi);
        auto reference_density_arr  = lsm_var_fields[LsmVar_SLAND::dref]->const_array(mfi);
        auto q_ref_arr  = lsm_var_fields[LsmVar_SLAND::ref_humidity_id]->const_array(mfi);
        auto p_ref_arr  = lsm_var_fields[LsmVar_SLAND::pref]->const_array(mfi);
        auto precip_forcing_arr  = lsm_var_fields[LsmVar_SLAND::ref_rain_rate]->const_array(mfi);

        auto surface_temp_arr = lsm_var_fields[LsmVar_SLAND::sfc_tsurf_slot]->array(mfi);
        auto veg_temp_arr = lsm_var_fields[LsmVar_SLAND::tv]->array(mfi);
        auto veg_water_arr = lsm_var_fields[LsmVar_SLAND::mv]->array(mfi);

        auto res_a_arr = r_a.const_array(mfi);
        auto res_b_arr = r_b.const_array(mfi);
        auto res_c_arr = r_c.const_array(mfi);
        auto res_d_arr = r_d.const_array(mfi);
        auto res_soil_arr = soil_evap_res.const_array(mfi);

        auto bnd_flux_u_arr  = lsm_var_fields[LsmVar_SLAND::bottom_flux_u]->array(mfi);
        auto bnd_flux_v_arr  = lsm_var_fields[LsmVar_SLAND::bottom_flux_v]->array(mfi);
        auto bnd_flux_q_arr  = lsm_var_fields[LsmVar_SLAND::bottom_flux_q]->array(mfi);
        auto bnd_flux_t_arr  = lsm_var_fields[LsmVar_SLAND::bottom_flux_t]->array(mfi);
        auto precip_sfc_arr  = lsm_var_fields[LsmVar_SLAND::precip_rate_surf]->array(mfi);

        auto canop_wet_arr = canop_wet_frac.const_array(mfi);

        auto wflux_moist_arr = lsm_flux_fields[LsmFlux_SLAND::vapor_sfc_flux]->array(mfi);
        auto temp_flux_arr = lsm_flux_fields[LsmFlux_SLAND::t_flux_slot]->array(mfi);
        auto stress13_arr = lsm_flux_fields[LsmFlux_SLAND::stress13_mf]->array(mfi);
        auto stress23_arr = lsm_flux_fields[LsmFlux_SLAND::stress23_mf]->array(mfi);
        auto obukhov_mo_len_arr  = lsm_flux_fields[LsmFlux_SLAND::mo_len]->array(mfi);

        auto sland_diag_view = sland_diag.array(mfi);

        UpdateLeafArea(mfi);

        radiation_step(mfi);

        const SaturationFormula saturation_formula = SolverSettings::saturation_scheme;
        ParallelFor( box, [=] AMREX_GPU_DEVICE (int i, int j, int)
        {
            if (land_mask_arr(i, j, 0) != 1) {
                return;
            }

            amrex::Real surface_precip_mf = zero;
            amrex::Real drain = zero;
            amrex::Real canopy_heat_cap_tot, fh;
            surface_precip_mf = precip_forcing_arr(i, j, 0) * (one - std::exp(-precip_atten_arr(i, j, 0) * LEAF_AREA_IDX_arr(i, j, 0)));

            if (canop_water_arr(i, j, 0) < canop_water_max_arr(i, j, 0))
            {
                drain = zero;
            }
            else if(canop_water_arr(i, j, 0) > canop_water_max_arr(i, j, 0))
            {
                drain = surface_precip_mf;

                drain += std::max(canop_water_arr(i, j, 0) - canop_water_max_arr(i, j, 0), amrex::Real(zero)) / dt;
            }

            precip_sfc_arr(i, j, 0) = precip_forcing_arr(i, j, 0) - surface_precip_mf + drain;

            sland_diag_view(i, j, 0, SLAND_Diag::surface_precip_mf) = surface_precip_mf;

            const amrex::Real vai = std::min(amrex::Real(6.0), LEAF_AREA_IDX_arr(i, j, 0) + STEM_AREA_IDX_arr(i, j, 0));
            canopy_heat_cap_arr(i, j, 0) = cbiom_arr(i, j, 0) * vai * water_heat_capacity * veg_flag_arr(i, j, 0);
            canopy_heat_cap_tot = canopy_heat_cap_arr(i, j, 0) + canop_water_arr(i, j, 0) * 1.e-3 * water_heat_capacity;

            canop_water_inc_arr(i, j, 0) += dt * (surface_precip_mf - drain);

            canop_water_arr(i, j, 0) += canop_water_inc_arr(i, j, 0);

            if (veg_kind_arr(i, j, 0) == 1)
            {
                t_canopy_arr(i, j, 0) = (canopy_heat_cap_tot * t_canopy_arr(i, j, 0) + air_ref_temp_arr(i, j, 0) * surface_precip_mf * dt * 1.e-3 * water_heat_capacity) / (canopy_heat_cap_tot + surface_precip_mf * dt * 1.e-3 * water_heat_capacity);
            }

            if (veg_kind_arr(i, j, 0) == 1)
            {
                t_sfc_view(i, j, 0) = t_canopy_air_arr(i, j, 0);
                qsfc_view(i, j, 0) = q_canopy_air_arr(i, j, 0);
            }
            else
            {
                t_sfc_view(i, j, 0) = soil_temp_arr(i, j, d_top_layer);
                if (soil_temp_arr(i, j, d_top_layer) > frz_point_k)
                {
                    atmsim_satq_water(soil_temp_arr(i, j, d_top_layer), p_ref_arr(i, j, 0), q_ground_arr(i, j, 0), saturation_formula);
                    dew_arr(i, j, 0) = one;
                    if (pond_water_arr(i, j, 0) == zero)
                    {
                        fh = soil_humidity_factor(soil_temp_arr(i, j, d_top_layer), sat_potential_arr(i, j, d_top_layer), soil_wet_arr(i, j, d_top_layer), PoreIndex_arr(i, j, d_top_layer));
                        if ( fh > 0.99)
                        {
                            dew_arr(i, j, 0) = one;
                        }
                        else
                        {
                            dew_arr(i, j, 0) = zero;
                        }
                        q_ground_arr(i, j, 0) *= fh;
                    }
                }
                else
                {
                    atmsim_satq_ice(soil_temp_arr(i, j, d_top_layer), p_ref_arr(i, j, 0), q_ground_arr(i, j, 0), saturation_formula);
                    dew_arr(i, j, 0) = one;
                }
                qsfc_view(i, j, 0) = q_ground_arr(i, j, 0);
            }
        });

        exchange_coeffs(mfi, fail);

        compute_resistances(mfi);

        compute_canopy_fluxes(mfi);

        solve_ground_skin_temp(mfi, fail);

        update_soil_water(mfi);

        update_soil_temp(mfi);

        ParallelFor( box, [=] AMREX_GPU_DEVICE (int i, int j, int)
        {
            if (land_mask_arr(i, j, 0) != 1) {
                return;
            }

            amrex::Real q_ground_local;

            amrex::Real fluid_density = reference_density_arr(i, j, 0);
            amrex::Real heat_conduct_total, heat_cond_ref, heat_cond_canopy, heat_cond_under;
            amrex::Real vapor_conduct_total, vapor_cond_ref, vapor_cond_canopy, vapor_cond_under;
            amrex::Real cvh = 2 * LEAF_AREA_IDX_arr(i, j, 0) / res_b_arr(i, j, 0);
            if (veg_kind_arr(i, j, 0) == 1) {
                heat_conduct_total = 1.0 / res_a_arr(i, j, 0) + cvh + 1.0 / res_d_arr(i, j, 0);
                heat_cond_ref = 1.0 / res_a_arr(i, j, 0) / heat_conduct_total;
                heat_cond_canopy = cvh / heat_conduct_total;
                heat_cond_under = 1.0 / res_d_arr(i, j, 0) / heat_conduct_total;

                vapor_conduct_total = 1.0 / res_a_arr(i, j, 0) + canop_wet_arr(i, j, 0) * LEAF_AREA_IDX_arr(i, j, 0) / res_b_arr(i, j, 0) + (1.0 - canop_wet_arr(i, j, 0)) * LEAF_AREA_IDX_arr(i, j, 0) /(res_b_arr(i, j, 0) + res_c_arr(i, j, 0)) + 1.0 / (res_d_arr(i, j, 0) + res_soil_arr(i, j, 0) + litter_resist);
                vapor_cond_ref = 1.0 / res_a_arr(i, j, 0) / vapor_conduct_total;
                vapor_cond_canopy = (canop_wet_arr(i, j, 0) * LEAF_AREA_IDX_arr(i, j, 0) / res_b_arr(i, j, 0) / vapor_conduct_total + (1.0 - canop_wet_arr(i, j, 0)) * LEAF_AREA_IDX_arr(i, j, 0) / (res_b_arr(i, j, 0) + res_c_arr(i, j, 0)) / vapor_conduct_total);
                vapor_cond_under = 1.0 / (res_d_arr(i, j, 0) + res_soil_arr(i, j, 0) + litter_resist) / vapor_conduct_total;
            }
            else
            {
                heat_conduct_total = 1./res_a_arr(i, j, 0);
                heat_cond_ref = one;
                heat_cond_canopy = zero;
                heat_cond_under = zero;

                vapor_conduct_total = 1./(res_a_arr(i, j, 0) + res_soil_arr(i, j, 0));
                vapor_cond_ref = one;
                vapor_cond_canopy = zero;
                vapor_cond_under = zero;
            }

            t_canopy_air_arr(i, j, 0) = air_ref_temp_arr(i, j, 0)*heat_cond_ref + t_canopy_arr(i, j, 0)*heat_cond_canopy + t_gsurf_arr(i, j, 0)*heat_cond_under;

            amrex::Real q_sat_canopy;
            if (t_canopy_arr(i, j, 0) >= frz_point_k)
            {
                atmsim_satq_water(t_canopy_arr(i, j, 0), p_ref_arr(i, j, 0), q_sat_canopy, saturation_formula);
            }
            else
            {
                atmsim_satq_ice(t_canopy_arr(i, j, 0), p_ref_arr(i, j, 0), q_sat_canopy, saturation_formula);
            }

            q_ground_local = q_ground_arr(i, j, 0);
            q_canopy_air_arr(i, j, 0) = q_ref_arr(i, j, 0) * vapor_cond_ref + q_sat_canopy*vapor_cond_canopy + q_ground_local*vapor_cond_under;

            veg_temp_arr(i, j, 0) = t_canopy_arr(i, j, 0);
            veg_temp_arr(i, j, d_top_layer) = t_canopy_arr(i, j, 0);
            veg_water_arr(i, j, 0) = canop_water_arr(i, j, 0);
            veg_water_arr(i, j, d_top_layer) = canop_water_arr(i, j, 0);
            surface_temp_arr(i, j, d_top_layer) = skin_t_arr(i, j, 0);
            surface_temp_arr(i, j, 0) = surface_temp_arr(i, j, d_top_layer);
            bnd_flux_q_arr(i, j, d_top_layer) = evap_air_arr(i, j, 0) / fluid_density;
            bnd_flux_t_arr(i, j, d_top_layer) = sens_air_arr(i, j, 0) / (dry_spheat*fluid_density);

            qscale_view(i, j, 0) = -1.0 * bnd_flux_q_arr(i, j, d_top_layer) / ustar_cell_view(i, j, 0);
            qscale_view(i, j, d_top_layer) = qscale_view(i, j, 0);

            wflux_moist_arr(i,j,0) = bnd_flux_q_arr(i, j, d_top_layer);
            temp_flux_arr(i,j,0) = bnd_flux_t_arr(i, j, d_top_layer);
            stress13_arr(i,j,0) = bnd_flux_u_arr(i, j, d_top_layer) / fluid_density;
            stress23_arr(i,j,0) = bnd_flux_v_arr(i, j, d_top_layer) / fluid_density;

            amrex::Real tvm = getThetaFromRhoTemp(fluid_density, air_ref_temp_arr(i,j,0), R_d / dry_spheat, q_ref_arr(i,j,0)) * (1.0 + 0.61 * q_ref_arr(i,j,0));
            obukhov_mo_len_arr(i,j,0) = -ustar_cell_view(i,j,0) * ustar_cell_view(i,j,0) * ustar_cell_view(i,j,0) * tvm / (VON_KARMAN * GRAVITY_ACCEL * bnd_flux_t_arr(i,j,d_top_layer));

        });
    }

    halt_on_cell_failure(d_tally.dataValue());

    lsm_var_fields[LsmVar_SLAND::sfc_tsurf_slot]->FillBoundary(m_geom.periodicity());
    lsm_var_fields[LsmVar_SLAND::ustar]->FillBoundary(m_geom.periodicity());
    lsm_var_fields[LsmVar_SLAND::temp_star]->FillBoundary(m_geom.periodicity());
    lsm_var_fields[LsmVar_SLAND::moist_star]->FillBoundary(m_geom.periodicity());
    lsm_var_fields[LsmVar_SLAND::bottom_flux_u]->FillBoundary(m_geom.periodicity());
    lsm_var_fields[LsmVar_SLAND::bottom_flux_v]->FillBoundary(m_geom.periodicity());

    lsm_flux_fields[LsmFlux_SLAND::vapor_sfc_flux]->FillBoundary(m_geom.periodicity());
    lsm_flux_fields[LsmFlux_SLAND::t_flux_slot]->FillBoundary(m_geom.periodicity());
    lsm_flux_fields[LsmFlux_SLAND::stress13_mf]->FillBoundary(m_geom.periodicity());
    lsm_flux_fields[LsmFlux_SLAND::stress23_mf]->FillBoundary(m_geom.periodicity());
    lsm_flux_fields[LsmFlux_SLAND::mo_len]->FillBoundary(m_geom.periodicity());

    verify_canopy_not_frozen("after an SLM step");
}

void SLM::halt_on_cell_failure (const SLandCellFailure& fail) const
{
    if (fail.code == SLandCellFailure::none) { return; }
    std::ostringstream msg;
    msg << std::setprecision(8) << "SLM: ";
    std::ostringstream where;
    where << "level " << m_lev << ", cell (i, j";
    if (fail.code == SLandCellFailure::soil_state_nonfinite) { where << ", k"; }
    where << ") = (" << fail.i << ", " << fail.j;
    if (fail.code == SLandCellFailure::soil_state_nonfinite) { where << ", " << fail.k; }
    where << ") on rank " << ParallelDescriptor::MyProc();
    if (fail.code == SLandCellFailure::soil_state_nonfinite) {
        msg << "the soil state is not finite at " << where.str() << " (soil temperature "
            << fail.fail_value_first << " K, soil sat_wetness " << fail.first_num << ") at the start of a step.";
    } else if (fail.code == SLandCellFailure::ground_energy_nonfinite) {
        msg << "the ground energy balance is not finite at " << where.str()
            << " (ground skin_surf temperature " << fail.fail_value_first << " K, top soil temperature "
            << fail.first_num << " K). The soil state was finite at the start of the step, so look"
            << " at the air above the column (reference-level temperature, humidity and"
            << " pressure) and at the radiativetransfer it receives.";
    } else {
        msg << "the reference height " << fail.fail_value_first << " m is not above the displacement"
            << " height " << fail.first_num << " m at " << where.str() << ". With a mesoinput file"
            << " the reference height is slm.ref_height, which must lie above the canopy_params.";
    }
    amrex::Abort(msg.str());
}

void SLM::verify_soil_values_finite (SLandCellFailure* fail) const
{
    for (MFIter mfi(*lsm_var_fields[LsmVar_SLAND::soil_temp], TileXYOnly()); mfi.isValid(); ++mfi) {
        auto land_mask_arr = is_land_field.const_array(mfi);
        auto soil_temp_arr = lsm_var_fields[LsmVar_SLAND::soil_temp]->const_array(mfi);
        auto soil_wet_arr = lsm_var_fields[LsmVar_SLAND::soil_moist]->const_array(mfi);
        ParallelFor(mfi.tilebox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (land_mask_arr(i, j, 0) != 1) { return; }
            const amrex::Real t = soil_temp_arr(i, j, k);
            const amrex::Real w = soil_wet_arr(i, j, k);
            if (!(amrex::Math::isfinite(t) && amrex::Math::isfinite(w))) {
                sland_record_failure(fail, SLandCellFailure::soil_state_nonfinite, i, j, t, w, k);
            }
        });
    }
}

void SLM::verify_canopy_not_frozen (const char* when) const
{
    auto const& t_canopy_ma   = canop_temp_mf.const_arrays();
    auto const& land_mask_ma  = is_land_field.const_arrays();
    auto const& veg_kind_ma  = veg_category.const_arrays();
    Real t_canopy_min = ParReduce(TypeList<ReduceOpMin>{}, TypeList<Real>{}, canop_temp_mf, IntVect(0),
        [=] AMREX_GPU_DEVICE (int box_no, int i, int j, int k) noexcept -> GpuTuple<Real>
        {
            const bool canopy_present = land_mask_ma[box_no](i, j, k) == 1 && veg_kind_ma[box_no](i, j, k) == 1;
            return { canopy_present ? t_canopy_ma[box_no](i, j, k) : std::numeric_limits<Real>::max() };
        });
    ParallelDescriptor::ReduceRealMin(t_canopy_min);

    if (t_canopy_min <= frz_point_k) {
        amrex::Abort("SLM: the canopy_params temperature of a canopy_present land cell is "
                     + std::to_string(t_canopy_min) + " K " + when
                     + ", at or below freezing (273.15 K). SLM does not treat a solid_precip canopy_params;"
                     + " see the limitations in the SLM documentation.");
    }
}

void SLM::solve_ground_skin_temp (const amrex::MFIter &mfi, SLandCellFailure* fail)
{
    const int d_top_layer = k_top_lsm;
    const Real dt = m_time_step;

    auto box = mfi.tilebox();

    auto land_mask_arr = is_land_field.const_array(mfi);
    auto land_category_arr = land_category.const_array(mfi);

    auto SEALED_FRAC_arr = SEALED_FRAC.const_array(mfi);

    auto q_canopy_air_arr = canopy_air_q.const_array(mfi);
    auto t_canopy_air_arr = canopy_air_temp.const_array(mfi);
    auto t_gsurf_arr = ground_skin_temp.array(mfi);

    auto soil_temp_arr = lsm_var_fields[LsmVar_SLAND::soil_temp]->const_array(mfi);
    auto soil_wet_arr = lsm_var_fields[LsmVar_SLAND::soil_moist]->const_array(mfi);
    auto p_ref_arr  = lsm_var_fields[LsmVar_SLAND::pref]->const_array(mfi);
    auto soil_depth_view = lsm_var_fields[LsmVar_SLAND::soil_layer_depth]->const_array(mfi);
    auto sst_conduct_arr = lsm_var_fields[LsmVar_SLAND::soil_thermal_cond]->const_array(mfi);
    auto porosity_arr = lsm_var_fields[LsmVar_SLAND::soil_porosity]->const_array(mfi);

    auto latent_canop_arr = latent_flux_canopy.array(mfi);
    auto latent_soil_arr = latent_flux_soil.array(mfi);
    auto latent_air_arr = latent_flux_air.array(mfi);

    auto evap_canop_arr = evap_canopy.array(mfi);
    auto evap_soil_arr = evap_soil.array(mfi);
    auto evap_air_arr = evap_air.array(mfi);

    auto sens_soil_arr = sensible_flux_soil.array(mfi);
    auto sens_canop_arr = sensible_flux_canopy.array(mfi);
    auto sens_air_arr = sensible_flux_air.array(mfi);

    auto t_sfc_view = t_sfc_mf.array(mfi);
    auto qsfc_view = q_topsoil.array(mfi);

    auto q_ground_arr = ground_q.array(mfi);
    auto dew_arr = dew_storage.array(mfi);

    auto veg_kind_arr = veg_category.const_array(mfi);
    auto pond_water_arr = mws.const_array(mfi);

    auto reference_density_arr = lsm_var_fields[LsmVar_SLAND::dref]->const_array(mfi);
    auto mix_ratio_arr = lsm_var_fields[LsmVar_SLAND::ref_humidity_id]->const_array(mfi);
    auto air_ref_temp_const_arr = lsm_var_fields[LsmVar_SLAND::tref]->const_array(mfi);
    auto sat_potential_arr = lsm_var_fields[LsmVar_SLAND::sat_potential]->const_array(mfi);
    auto PoreIndex_arr = lsm_var_fields[LsmVar_SLAND::soil_clapp_b]->const_array(mfi);
    auto wilt_sat_arr = lsm_var_fields[LsmVar_SLAND::wet_wilt_point]->const_array(mfi);
    auto soil_transp_share_arr = lsm_var_fields[LsmVar_SLAND::soil_transpiration_frac]->const_array(mfi);
    auto t_canopy_arr = canop_temp_mf.const_array(mfi);

    auto res_a_arr = r_a.const_array(mfi);
    auto res_d_arr = r_d.const_array(mfi);
    auto res_soil_arr = soil_evap_res.array(mfi);
    auto evap_dry_arr = evap_dry.array(mfi);

    auto sland_diag_view = sland_diag.array(mfi);
    auto rad_budget_arr = net_radiation_field.array(mfi);
    auto skin_t_arr = t_skin_mf.array(mfi);
    auto lw_ref_arr = lsm_var_fields[LsmVar_SLAND::ref_lw_down]->const_array(mfi);
    auto LEAF_AREA_IDX_arr = LAI.const_array(mfi);
    auto STEM_AREA_IDX_arr = SAI.const_array(mfi);

    const amrex::Real d_soil_emissivity = soil_emissivity_rad;
    constexpr int max_iterations = 5;
    constexpr amrex::Real fd_step = 0.1;
    constexpr amrex::Real step_clamp = 5.0;
    constexpr amrex::Real iter_tolerance = 0.01;
    const amrex::Real d_dry_exponent = soil_resist_exp;

    const SaturationFormula saturation_formula = SolverSettings::saturation_scheme;
    ParallelFor( box, [=] AMREX_GPU_DEVICE (int i, int j, int)
    {
        if (land_mask_arr(i, j, 0) != 1) {
            return;
        }

        const amrex::Real fluid_density = reference_density_arr(i, j, 0);
        const bool canopy_present = veg_kind_arr(i, j, 0) == 1;
        const amrex::Real air_mixr = canopy_present ? q_canopy_air_arr(i, j, 0) : mix_ratio_arr(i, j, 0);
        const amrex::Real top_layer_water =
            std::max(amrex::Real(zero), soil_wet_arr(i, j, d_top_layer)) *
            porosity_arr(i, j, d_top_layer) *
            soil_depth_view(i, j, d_top_layer) * 1.0e3;
        const amrex::Real top_transp_flux =
            std::max(amrex::Real(zero), soil_transp_share_arr(i, j, d_top_layer)) *
            std::max(amrex::Real(zero), evap_dry_arr(i, j, 0)) * dt;
        const amrex::Real usable_ground_water =
            std::max(amrex::Real(zero), pond_water_arr(i, j, 0)) +
            std::max(amrex::Real(zero), top_layer_water - top_transp_flux);
        const amrex::Real max_ground_evap = usable_ground_water / dt;

        const amrex::Real soil_wet_val = std::min(amrex::Real(one),
            std::max(amrex::Real(zero), soil_wet_arr(i, j, d_top_layer)));
        const amrex::Real dry_layer_depth = soil_depth_view(i, j, d_top_layer)
            * (std::exp(std::pow(one - soil_wet_val, d_dry_exponent)) - one)
            / (std::exp(one) - one);
        const amrex::Real soil_pore_index = PoreIndex_arr(i, j, d_top_layer);
            const amrex::Real vapor_diff_coef = soil_pore_index > zero
            ? 2.2e-5 * porosity_arr(i, j, d_top_layer)
              * porosity_arr(i, j, d_top_layer)
              * std::pow(one - wilt_sat_arr(i, j, d_top_layer),
                         two + three / soil_pore_index)
            : 0.0;
        amrex::Real soil_res = dry_layer_depth
            / std::max(vapor_diff_coef, amrex::Real(1.0e-12));
        const amrex::Real liquid_water_frac = soil_wet_arr(i, j, d_top_layer)
            * porosity_arr(i, j, d_top_layer);
        if (liquid_water_frac < 0.01 || land_category_arr(i, j, 0) == 13 || soil_pore_index <= zero) {
            soil_res = 1.0e6;
        }
        res_soil_arr(i, j, 0) = soil_res;

        const amrex::Real airflow_resistance = canopy_present
            ? res_d_arr(i, j, 0) : res_a_arr(i, j, 0);
        const amrex::Real total_soil_resist = airflow_resistance + soil_res
            + (canopy_present ? litter_resist : 0.0);

        amrex::Real dry_conduct, sat_conduct, conductivity;
        if (land_category_arr(i, j, 0) == 15) {
            conductivity = 1.6;
        } else {
            const amrex::Real dry_air_rho = (1.0 - porosity_arr(i, j, d_top_layer)) * 2700.0;
            dry_conduct = (0.135 * dry_air_rho + 64.7) / (2700.0 - 0.947 * dry_air_rho);
            sat_conduct = std::pow(sst_conduct_arr(i, j, d_top_layer), one - porosity_arr(i, j, d_top_layer));
            sat_conduct *= std::pow(soil_temp_arr(i, j, d_top_layer) > frz_point_k ? amrex::Real(0.57) : amrex::Real(1.60),
                              porosity_arr(i, j, d_top_layer));
            const amrex::Real ke = std::log10(std::max(amrex::Real(0.1), soil_wet_arr(i, j, d_top_layer))) + one;
            conductivity = ke * (sat_conduct - dry_conduct) + dry_conduct;
        }
        const amrex::Real soil_heat_coef = two * conductivity / soil_depth_view(i, j, d_top_layer);
        const amrex::Real emv = one - std::exp(-(LEAF_AREA_IDX_arr(i, j, 0) + STEM_AREA_IDX_arr(i, j, 0)));
        const amrex::Real emg = d_soil_emissivity;
        const amrex::Real net_shortwave = rad_budget_arr(i, j, 0, SLAND_NetRad::net_sw_ground);
        const amrex::Real thermal_ir_down = lw_ref_arr(i, j, 0);
        const amrex::Real tv = t_canopy_arr(i, j, 0);
        const amrex::Real soil_temp_top = soil_temp_arr(i, j, d_top_layer);
        const amrex::Real pot_factor = std::pow(amrex::Real(1000.0) / p_ref_arr(i, j, 0), R_d / dry_spheat);

        auto residual = [=] AMREX_GPU_DEVICE (amrex::Real tg) noexcept {
            amrex::Real q_soil_surf;
            amrex::Real dew_scale = one;
            if (tg >= frz_point_k) {
                atmsim_satq_water(tg, p_ref_arr(i, j, 0), q_soil_surf, saturation_formula);
                if (pond_water_arr(i, j, 0) == zero) {
                    const amrex::Real soil_humid_fac = soil_humidity_factor(tg,
                        sat_potential_arr(i, j, d_top_layer), soil_wet_arr(i, j, d_top_layer),
                        PoreIndex_arr(i, j, d_top_layer));
                    dew_scale = soil_humid_fac > 0.99 ? one : zero;
                    q_soil_surf *= soil_humid_fac;
                }
            } else {
                atmsim_satq_ice(tg, p_ref_arr(i, j, 0), q_soil_surf, saturation_formula);
            }
            const amrex::Real sensible = canopy_present
                ? (tg - t_canopy_air_arr(i, j, 0)) * fluid_density * cp / res_d_arr(i, j, 0)
                : (tg - air_ref_temp_const_arr(i, j, 0)) * pot_factor * fluid_density * cp / res_a_arr(i, j, 0);
            amrex::Real evap_total = (q_soil_surf - air_mixr) * fluid_density / total_soil_resist
                                    * (1.0 - SEALED_FRAC_arr(i, j, 0));
            if (evap_total > zero) {
                evap_total = std::min(evap_total, max_ground_evap);
            }
            if (evap_total < zero) evap_total *= dew_scale;
            const amrex::Real irg = emg * sigma * amrex::Math::powi<4>(tg)
                                  - emg * (1.0 - emv) * thermal_ir_down
                                  - emg * emv * sigma * amrex::Math::powi<4>(tv);
            return net_shortwave - irg - sensible - latent_cond * evap_total
                   - soil_heat_coef * (tg - soil_temp_top);
        };

        amrex::Real tg = t_gsurf_arr(i, j, 0);
        for (int iter = 0; iter < max_iterations; ++iter) {
            const amrex::Real f = residual(tg);
            const amrex::Real residual_slope = (residual(tg + fd_step)
                                      - residual(tg - fd_step)) / (two * fd_step);
            if (!(amrex::Math::isfinite(f) && amrex::Math::isfinite(residual_slope))) {
                sland_record_failure(fail, SLandCellFailure::ground_energy_nonfinite, i, j,
                                   t_gsurf_arr(i, j, 0), soil_temp_top);
                return;
            }
            if (std::abs(residual_slope) < 1.0e-12) break;
            const amrex::Real delta = std::max(-step_clamp,
                std::min(step_clamp, -f / residual_slope));
            tg += delta;
            if (std::abs(delta) < iter_tolerance) {
                break;
            }
        }

        amrex::Real q_soil_surf;
        amrex::Real dew_scale = one;
        if (tg >= frz_point_k) {
            atmsim_satq_water(tg, p_ref_arr(i, j, 0), q_soil_surf, saturation_formula);
            if (pond_water_arr(i, j, 0) == zero) {
                const amrex::Real soil_humid_fac = soil_humidity_factor(tg,
                    sat_potential_arr(i, j, d_top_layer), soil_wet_arr(i, j, d_top_layer),
                    PoreIndex_arr(i, j, d_top_layer));
                dew_scale = soil_humid_fac > 0.99 ? one : zero;
                q_soil_surf *= soil_humid_fac;
            }
        } else {
            atmsim_satq_ice(tg, p_ref_arr(i, j, 0), q_soil_surf, saturation_formula);
        }
        const amrex::Real sensible = canopy_present
            ? (tg - t_canopy_air_arr(i, j, 0)) * fluid_density * cp / res_d_arr(i, j, 0)
            : (tg - air_ref_temp_const_arr(i, j, 0)) * pot_factor * fluid_density * cp / res_a_arr(i, j, 0);
        amrex::Real evap_total = (q_soil_surf - air_mixr) * fluid_density / total_soil_resist
                                * (1.0 - SEALED_FRAC_arr(i, j, 0));
        if (evap_total > zero) {
            evap_total = std::min(evap_total, max_ground_evap);
        }
        if (evap_total < zero) evap_total *= dew_scale;
        const amrex::Real irg = emg * sigma * amrex::Math::powi<4>(tg)
                              - emg * (1.0 - emv) * thermal_ir_down
                              - emg * emv * sigma * amrex::Math::powi<4>(tv);
        const amrex::Real ground_conduct_flux = soil_heat_coef * (tg - soil_temp_top);

        t_gsurf_arr(i, j, 0) = tg;
        q_ground_arr(i, j, 0) = q_soil_surf;
        dew_arr(i, j, 0) = dew_scale;
        sens_soil_arr(i, j, 0) = sensible;
        evap_soil_arr(i, j, 0) = evap_total;
        latent_soil_arr(i, j, 0) = latent_cond * evap_total;
        t_sfc_view(i, j, 0) = canopy_present ? t_canopy_air_arr(i, j, 0) : tg;
        qsfc_view(i, j, 0) = canopy_present ? q_canopy_air_arr(i, j, 0) : q_soil_surf;
        sens_air_arr(i, j, 0) = canopy_present ? sens_canop_arr(i, j, 0) + sensible : sensible;
        evap_air_arr(i, j, 0) = canopy_present ? evap_canop_arr(i, j, 0) + evap_total : evap_total;
        latent_air_arr(i, j, 0) = canopy_present ? latent_canop_arr(i, j, 0) + latent_cond * evap_total
                                          : latent_cond * evap_total;

        const amrex::Real canopy_lw_emit = emv * sigma * amrex::Math::powi<4>(tv);
        const amrex::Real ground_lw_emit = emg * sigma * amrex::Math::powi<4>(tg);
        const amrex::Real lw_down2 = (1.0 - emv) * thermal_ir_down + canopy_lw_emit;
        const amrex::Real lw_up2 = ground_lw_emit + (1.0 - emg) * lw_down2;
        const amrex::Real irc = -emv * (1.0 + (1.0 - emv) * (1.0 - emg)) * thermal_ir_down
                              - emv * emg * sigma * amrex::Math::powi<4>(tg)
                              + (two - emv * (one - emg)) * emv * sigma * amrex::Math::powi<4>(tv);
        const amrex::Real lw_up1 = thermal_ir_down + irc + irg;
        rad_budget_arr(i, j, 0, SLAND_NetRad::ground_lw_emit) = ground_lw_emit;
        rad_budget_arr(i, j, 0, SLAND_NetRad::net_lwup_ground) = lw_up2;
        rad_budget_arr(i, j, 0, SLAND_NetRad::net_lwdn_ground) = lw_down2;
        rad_budget_arr(i, j, 0, SLAND_NetRad::net_lw_ground) = -irg;
        rad_budget_arr(i, j, 0, SLAND_NetRad::net_rad_ground) = net_shortwave - irg;
        rad_budget_arr(i, j, 0, SLAND_NetRad::net_lwup_canopy) = lw_up1;
        const amrex::Real emissivity_surf = emv + emg * (1.0 - emv)
                                    + emv * (1.0 - emv) * (1.0 - emg);
        skin_t_arr(i, j, 0) = std::pow(std::max(amrex::Real(1.0e-6),
            (lw_up1 - (one - emissivity_surf) * thermal_ir_down) / (emissivity_surf * sigma)), fourth);

        sland_diag_view(i, j, 0, SLAND_Diag::ground_heat_flux) = -ground_conduct_flux;
    });
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real SLM::soil_humidity_factor (const amrex::Real &t, const amrex::Real &mps, const amrex::Real &sw, const amrex::Real &B)
{
    amrex::Real moist_potential = std::max(amrex::Real(-100000.0), mps / (std::pow(std::max(amrex::Real(0.0001), sw), B)) / amrex::Real(1000.0));
    return std::min(amrex::Real(one), std::exp(moist_potential*GRAVITY_ACCEL/amrex::Real(461.0)/t));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
SLM::lerp_value (const amrex::Real t0, const amrex::Real t1, const amrex::Real t,
                    const amrex::Real x, const amrex::Real y)
{
  if (t0 == t1 || t > t1) {
    return y;
  }
  const amrex::Real dt = (t - t0) / (t1 - t0);
  return x + (y - x) * dt;
}

void SLM::Import_Cons_To_Surface (const MultiFab& state_working, const MultiFab& u_wind_in, const MultiFab& v_wind_in)
{
    int khi = k_top_lsm;

    auto sfc_tsurf_slot = lsm_var_fields[LsmVar_SLAND::sfc_tsurf_slot];

    for ( MFIter mfi(*sfc_tsurf_slot, TileXYOnly()); mfi.isValid(); ++mfi) {
        const auto& bx_tile = mfi.tilebox();

        amrex::Box b2d = bx_tile;
        b2d.setRange(2, 0);

        auto states_view = state_working.array(mfi);
        auto u_wind_array = u_wind_in.array(mfi);
        auto v_wind_array = v_wind_in.array(mfi);

        auto air_ref_temp_array  = lsm_var_fields[LsmVar_SLAND::tref]->array(mfi);
        auto density_array   = lsm_var_fields[LsmVar_SLAND::dref]->array(mfi);
        auto ref_pressure_view  = lsm_var_fields[LsmVar_SLAND::pref]->array(mfi);
        auto q_ref_array  = lsm_var_fields[LsmVar_SLAND::ref_humidity_id]->array(mfi);
        auto sland_u_view       = lsm_var_fields[LsmVar_SLAND::wind_ref_x]->array(mfi);
        auto sland_v_view       = lsm_var_fields[LsmVar_SLAND::ref_wind_y]->array(mfi);

        auto sland_dir_vis_view  = lsm_var_fields[LsmVar_SLAND::ref_sw_dir_vis]->array(mfi);
        auto sland_dir_nir_view  = lsm_var_fields[LsmVar_SLAND::ref_sw_dir_nir]->array(mfi);
        auto sland_dif_vis_view = lsm_var_fields[LsmVar_SLAND::ref_sw_dif_vis]->array(mfi);
        auto sland_dif_nir_view = lsm_var_fields[LsmVar_SLAND::ref_sw_dif_nir]->array(mfi);
        auto sland_lw_view          = lsm_var_fields[LsmVar_SLAND::ref_lw_down]->array(mfi);
        auto sland_zen_view      = lsm_var_fields[LsmVar_SLAND::cos_solar_zenith]->array(mfi);

        ParallelFor(b2d, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            const Real qv = states_view(i,j,k,RhoMoist1_comp)/states_view(i,j,k,ConsDensity_comp);
            density_array(i,j,k)   = states_view(i,j,k,ConsDensity_comp);
            ref_pressure_view(i,j,k)  = getPressureFromRhoTheta(states_view(i,j,k,RhoPotTemp_comp), qv)/100.;
            air_ref_temp_array(i,j,k)  = getTempFromRhoRhoTheta(states_view(i,j,k,ConsDensity_comp),
                                                  states_view(i,j,k,RhoPotTemp_comp),
                                                  qv);

            q_ref_array(i,j,k) = qv;

            amrex::Real x_vel_cc = half_value * (u_wind_array(i, j, k) + u_wind_array(i + 1, j, k));
            amrex::Real y_vel_cc = half_value * (v_wind_array(i, j, k) + v_wind_array(i, j + 1, k));
            sland_u_view(i, j, k) = x_vel_cc;
            sland_v_view(i, j, k) = y_vel_cc;

            density_array(i, j, khi) = density_array(i, j, 0);
            ref_pressure_view(i, j, khi) = ref_pressure_view(i, j, 0);
            air_ref_temp_array(i, j, khi) = air_ref_temp_array(i, j, 0);
            q_ref_array(i, j, khi) = q_ref_array(i, j, 0);
            sland_u_view(i, j, khi) = sland_u_view(i, j, 0);
            sland_v_view(i, j, khi) = sland_v_view(i, j, 0);

            sland_dir_vis_view(i, j, khi) = sland_dir_vis_view(i, j, 0);
            sland_dir_nir_view(i, j, khi) = sland_dir_nir_view(i, j, 0);
            sland_dif_vis_view(i, j, khi) = sland_dif_vis_view(i, j, 0);
            sland_dif_nir_view(i, j, khi) = sland_dif_nir_view(i, j, 0);
            sland_lw_view(i, j, khi) = sland_lw_view(i, j, 0);
            sland_zen_view(i, j, khi) = sland_zen_view(i, j, 0);
        });
    }
    atmos_data_loaded = true;

}

void
SLM::load_precip_input (const amrex::MultiFab* precip_rate_in)
{
    int khi = k_top_lsm;

    auto sfc_tsurf_slot = lsm_var_fields[LsmVar_SLAND::sfc_tsurf_slot];

    for ( MFIter mfi(*sfc_tsurf_slot, TileXYOnly()); mfi.isValid(); ++mfi) {
        const auto& bx_tile = mfi.tilebox();

        amrex::Box b2d = bx_tile;
        b2d.setRange(2, 0);

        auto precip_forcing_arr = precip_rate_in->const_array(mfi);

        auto sland_precip_view   = lsm_var_fields[LsmVar_SLAND::ref_rain_rate]->array(mfi);

        ParallelFor(b2d, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            sland_precip_view(i, j, k) = precip_forcing_arr(i, j, k, 0);

            sland_precip_view(i, j, khi) = sland_precip_view(i, j, 0);
        });
    }
}

void
SLM::load_terrain_inputs (const amrex::Vector<std::unique_ptr<amrex::MultiFab>>& surface_temp_in,
                         const amrex::Vector<std::unique_ptr<amrex::iMultiFab>>& land_mask_in)
{
    if (!is_first_step)
    {
        return;
    }
    auto sfc_tsurf_slot = lsm_var_fields[LsmVar_SLAND::sfc_tsurf_slot];
    const int d_top_layer = k_top_lsm;

    if (land_mask_in[0]) {
        for ( MFIter mfi(*sfc_tsurf_slot, TileXYOnly()); mfi.isValid(); ++mfi) {
            const auto& bx_tile = mfi.tilebox();

            amrex::Box b2d = bx_tile;
            b2d.setRange(2, 0);

            auto land_flag_array = land_mask_in[0]->array(mfi);
            auto sland_mask_view = is_land_field.array(mfi);
            ParallelFor(b2d, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                sland_mask_view(i, j, k) = land_flag_array(i, j, k, 0);
            });
        }
    } else {
        is_land_field.setVal(1);
    }

    if (!use_mesoinput) {
        sland_init();
    }

    if (surface_temp_in[0]) {
        for ( MFIter mfi(*sfc_tsurf_slot, TileXYOnly()); mfi.isValid(); ++mfi) {
            const auto& bx_tile = mfi.tilebox();

            amrex::Box b2d = bx_tile;
            b2d.setRange(2, 0);

            auto sst_view = surface_temp_in[0]->array(mfi);
            auto sland_sst_view = surface_temp_field.array(mfi);
            auto sland_tsk_view = lsm_var_fields[LsmVar_SLAND::sfc_tsurf_slot]->array(mfi);
            auto sland_tskin_view = t_skin_mf.array(mfi);
            const bool d_use_mesoinput = use_mesoinput;
            ParallelFor(b2d, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                const amrex::Real tsk = d_use_mesoinput
                    ? sland_tsk_view(i, j, d_top_layer)
                    : sst_view(i, j, k, 0);
                sland_sst_view(i, j, k) = tsk;
                sland_tsk_view(i, j, k) = tsk;
                sland_tskin_view(i, j, k) = tsk;
            });
        }
    } else if (!use_mesoinput) {
        lsm_var_fields[LsmVar_SLAND::sfc_tsurf_slot]->setVal(st0[0]);
    }
}

void SLM::Export_Surface_To_Cons (MultiFab& state_working)
{
    for ( amrex::MFIter mfi(state_working,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const auto& bx_tile = mfi.tilebox();

        ParallelFor( bx_tile, [=] AMREX_GPU_DEVICE (int  , int  , int  )
        {
        });
    }

    state_working.FillBoundary(m_geom.periodicity());
}

void SLM::writeSLand_Data (const OutputFormat plotfile_type, const amrex::Real cur_time, const std::string plotfile_stem, const int level_step, const int lev, const int  , amrex::MultiFab &fab, amrex::Geometry &geom, amrex::Vector<std::string> &varnames)
{
    amrex::ignore_unused(cur_time, plotfile_stem, level_step, lev);
    geom.define(amrex::makeSlab(m_land_geom.Domain(), 2, 0), m_land_geom.ProbDomain(), m_land_geom.Coord(), m_land_geom.isPeriodic());

    amrex::Vector<amrex::MultiFab*> plot_fields;

    plot_fields.push_back(&net_radiation_field);

    plot_fields.push_back(&mw);
    plot_fields.push_back(&mws);
    plot_fields.push_back(&canop_temp_mf);
    plot_fields.push_back(&t_skin_mf);
    plot_fields.push_back(&ground_skin_temp);
    plot_fields.push_back(&canopy_air_temp);
    plot_fields.push_back(&canopy_air_q);
    plot_fields.push_back(&water_mass_inc);

    plot_fields.push_back(&evap_dry);
    plot_fields.push_back(&sensible_flux_air);
    plot_fields.push_back(&sensible_flux_canopy);
    plot_fields.push_back(&sensible_flux_soil);
    plot_fields.push_back(&latent_flux_air);
    plot_fields.push_back(&latent_flux_canopy);
    plot_fields.push_back(&latent_flux_soil);

    plot_fields.push_back(&r_a);
    plot_fields.push_back(&r_b);
    plot_fields.push_back(&r_c);
    plot_fields.push_back(&r_d);
    plot_fields.push_back(&soil_evap_res);

    plot_fields.push_back(&canop_wet_frac);

    plot_fields.push_back(&veg_emissivity_lw);
    plot_fields.push_back(&soil_emissivity_lw);
    plot_fields.push_back(&ref_height_field);
    plot_fields.push_back(&veg_present);

    plot_fields.push_back(&LAI);
    plot_fields.push_back(&SAI);

    MultiFab land_category_copy = amrex::ToMultiFab(land_category);
    MultiFab land_mask_copy = amrex::ToMultiFab(is_land_field);

    plot_fields.push_back(&land_category_copy);
    plot_fields.push_back(&land_mask_copy);

    IntVect ng(0, 0, 0);

    const int out_fields_count = SLAND_NetRad::VarCount + static_cast<int>(plot_fields.size()) - 1 + SLAND_Diag::VarCount + 1;
    fab.define(lsm_boxes_2d, net_radiation_field.DistributionMap(), out_fields_count, ng);
    MultiFab::Copy(fab, *(plot_fields[0]), 0, 0, SLAND_NetRad::VarCount, 0);
    for (int i = 1; i < static_cast<int>(plot_fields.size()); ++i)
    {
        MultiFab::Copy(fab, *(plot_fields[i]), 0, i + SLAND_NetRad::VarCount - 1, 1, 0);
    }
    MultiFab::Copy(fab, sland_diag, 0, out_fields_count - SLAND_Diag::VarCount - 1, SLAND_Diag::VarCount, 0);
    MultiFab::Copy(fab, *(lsm_flux_fields[LsmFlux_SLAND::mo_len]), 0, out_fields_count - 1, 1, 0);

    varnames = amrex::Vector<std::string>();
    varnames.push_back("net_swup_canopy");
    varnames.push_back("net_swup_ground");
    varnames.push_back("net_swdn_canopy");
    varnames.push_back("net_swdn_ground");
    varnames.push_back("net_sw_canopy");
    varnames.push_back("net_sw_ground");
    varnames.push_back("canopy_lw_emit");
    varnames.push_back("ground_lw_emit");
    varnames.push_back("net_lwup_canopy");
    varnames.push_back("net_lwup_ground");
    varnames.push_back("net_lwdn_canopy");
    varnames.push_back("net_lwdn_ground");
    varnames.push_back("net_lw_canopy");
    varnames.push_back("net_lw_ground");
    varnames.push_back("net_rad_canopy");
    varnames.push_back("net_rad_ground");

    varnames.push_back("mw");
    varnames.push_back("mws");
    varnames.push_back("canop_temp_mf");
    varnames.push_back("t_skin_mf");
    varnames.push_back("ground_skin_temp");
    varnames.push_back("canopy_air_temp");
    varnames.push_back("canopy_air_q");
    varnames.push_back("water_mass_inc");

    varnames.push_back("evap_dry");
    varnames.push_back("sensible_flux_air");
    varnames.push_back("sensible_flux_canopy");
    varnames.push_back("sensible_flux_soil");
    varnames.push_back("latent_flux_air");
    varnames.push_back("latent_flux_canopy");
    varnames.push_back("latent_flux_soil");

    varnames.push_back("r_a");
    varnames.push_back("r_b");
    varnames.push_back("r_c");
    varnames.push_back("r_d");
    varnames.push_back("soil_evap_res");

    varnames.push_back("canop_wet_frac");

    varnames.push_back("IR_emis_veg");
    varnames.push_back("soil_emissivity_lw");
    varnames.push_back("ref_height_field");
    varnames.push_back("veg_flag");

    varnames.push_back("LAI");
    varnames.push_back("SAI");

    varnames.push_back("veg_kind");
    varnames.push_back("is_land_field");

    for (int i = 0; i < static_cast<int>(diagnostic_labels.size()); ++i)
    {
        varnames.push_back(diagnostic_labels[i]);
    }

    varnames.push_back("mo_len");

    AMREX_ALWAYS_ASSERT(static_cast<int>(varnames.size()) == out_fields_count);

    if (plotfile_type == OutputFormat::Amrex) {
    } else {
        Abort("Dont know this plot_filetype");
    }
}

SLM::~SLM () = default;
