#include "AtmSim_Plotfile2DCatalog.H"

#include <deque>
#include <string>

namespace plotfile_slab
{


namespace
{

const amrex::Vector<DiagnosticSpec>& static_descriptor_table ()
{
    static const amrex::Vector<DiagnosticSpec> catalog{
        {DiagnosticKey::SurfaceElevation,         "z_surf_val",       "Surface elevation",                               "m",         DiagnosticGroup::Geometry,       AbsentFieldPolicy::NeverMissing},
        {DiagnosticKey::ObstacleHeights, "building_heights", "Resolved immersed_somewhere-building height above local ground", "m", DiagnosticGroup::Geometry, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::SurfaceTypeMask,       "is_land_field",     "Land-sea mask",                                   "1",         DiagnosticGroup::Geometry,       AbsentFieldPolicy::NeverMissing},
        {DiagnosticKey::MapScaleFactor,         "mapfac",       "Map factor at mass points",                       "1",         DiagnosticGroup::Geometry,       AbsentFieldPolicy::NeverMissing},
        {DiagnosticKey::CellLatitude,           "north_mf",        "LatCoord at unstaggered mass points",             "deg",       DiagnosticGroup::Geometry,       AbsentFieldPolicy::ZeroFillIfAbsent},
        {DiagnosticKey::CellLongitude,           "lon_fields",        "LonCoord at unstaggered mass points",            "deg",       DiagnosticGroup::Geometry,       AbsentFieldPolicy::ZeroFillIfAbsent},
        {DiagnosticKey::FrictionVelocity,          "u_scale",       "Friction velocity from the surface layer",        "m/s",       DiagnosticGroup::SurfaceBoundary,    AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::ConvectiveVelocity,          "w_scale",       "Convective velocity scale from the surface layer","m/s",       DiagnosticGroup::SurfaceBoundary,    AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::TemperatureScale,          "tstar_mf",       "Temperature scale from the surface layer",        "K",         DiagnosticGroup::SurfaceBoundary,    AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::HumidityScale,          "moisture_scale",       "Humidity scale from the surface layer",           "kg/kg",     DiagnosticGroup::SurfaceBoundary,    AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::MoLen,           "MoLen",         "Obukhov length from the surface layer",          "m",         DiagnosticGroup::SurfaceBoundary,    AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::BoundaryLayerHeight,           "bl_height",         "Planetary boundary layer height from the active PBL diagnostic provider", "m",         DiagnosticGroup::SurfaceBoundary,    AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::SurfaceTheta,          "temp_surf",       "Surface potential temperature from the surface layer", "K",         DiagnosticGroup::SurfaceBoundary,    AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::SurfaceHumidity,          "surface_moisture",       "Surface humidity from the surface layer",         "kg/kg",     DiagnosticGroup::SurfaceBoundary,    AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::Z0,             "z0",           "Roughness height from the surface layer",         "m",         DiagnosticGroup::SurfaceBoundary,    AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::GridWindX10m,           "u_10m",        "Grid-relative x wind 10 m above the local surface, from the surface-layer profile", "m/s", DiagnosticGroup::SurfaceBoundary, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::GridWindY10m,           "v_10m",        "Grid-relative y wind 10 m above the local surface, from the surface-layer profile", "m/s", DiagnosticGroup::SurfaceBoundary, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EastWind10m,       "u_east_10m",   "Eastward wind 10 m above the local surface, from the surface-layer profile", "m/s", DiagnosticGroup::SurfaceBoundary, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::NorthWind10m,      "v_north_10m",  "Northward wind 10 m above the local surface, from the surface-layer profile", "m/s", DiagnosticGroup::SurfaceBoundary, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::OLR,            "OLR",          "Outgoing thermal_ir_flux radiativetransfer at the model top",    "W/m^2",     DiagnosticGroup::RadiativeTransfer,       AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::TerrainShadow, "topographic_shadow", "Direct sunlight blocked by terrain or by a midpoint sun below the cutoff when averaged cosine exceeds it (1 blocked, 0 otherwise)", "1", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::ImmersedBlocked, "bldg_shadow", "Direct sunlight blocked by resolved immersed_somewhere building_mask or by a midpoint sun below the cutoff when averaged cosine exceeds it (1 blocked, 0 otherwise)", "1", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::ReliefDirectFactor, "terrain_direct_factor", "Terrain-shadow and slope correction factor for direct sw_flux", "1", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::ImmersedDirectFactor, "building_direct_factor", "Immersed-building correction factor for direct sw_flux", "1", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::GroundDirectFactor, "surface_direct_factor", "Combined terrain/slope and immersed_somewhere-building correction factor for direct sw_flux delivered to the land model", "1", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::TerrainCosIncidence, "terrain_incidence", "Nonnegative cosine of sunlight tilted_solar_cosine on terrain", "1", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::PreShadingShortwaveDown, "unshaded_sw_flux_dn", "Surface downwelling sw_flux before terrain/slope or immersed_somewhere-building correction", "W/m^2", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::TerrainShadedShortwaveDown, "terrain_sw_flux_dn", "Surface downwelling sw_flux after terrain-shadow and slope correction only", "W/m^2", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::BuildingShadedShortwaveDown, "building_sw_flux_dn", "Surface downwelling sw_flux after immersed_somewhere-building correction only", "W/m^2", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::CombinedShadedShortwaveDown, "surface_sw_flux_dn", "Surface downwelling sw_flux after combined terrain/slope and immersed_somewhere-building correction, delivered to the land model", "W/m^2", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalSurfaceTemperature,        "ebal_t_sfc",    "Prognostic surface temperature from the two-stream simplified surface energy balance", "K",         DiagnosticGroup::RadiativeTransfer,       AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalSurfaceMoisture,        "ebal_q_sfc",    "Surface humidity_in of the two-stream surface energy balance: the soil water content (m3/m3) with ebal_prognostic_enable, a land model's 2 m mixing ratio (kg/kg) with one", "1",     DiagnosticGroup::RadiativeTransfer,       AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalSensibleHeatFlux,         "ebal_hfx",      "TempFlux heat flux in the two-stream simplified surface energy balance", "W/m^2",     DiagnosticGroup::RadiativeTransfer,       AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalLatentHeatFlux,          "ebal_lh",       "VaporFlux heat flux in the two-stream simplified surface energy balance", "W/m^2",     DiagnosticGroup::RadiativeTransfer,       AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalGroundHeatFlux, "seb_ground_heat_flux", "Heat the surface energy balance passed to the ground at its last update, positive into the ground: the heat the force-restore update conducted into the deep soil, C_s (2 pi / tau) (T_s - T_deep) (with sim.radiativetransfer.ebal_heat_capacity_from_soil_water, C_s is the column's from its soil water, ebal_surface_heat_capacity of the plotfile one step earlier; with sim.radiativetransfer.ebal_snow_ageing_enable, the heat capacity of the surface with its snowfall_src), added to the balance's ground heat flux term", "W/m^2", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalSurfaceHeatCapacity, "ebal_surface_heat_capacity", "Surface heat capacity the two-stream force-restore balance takes in its next step, per column: with sim.radiativetransfer.ebal_heat_capacity_from_soil_water that of each column's soil at its current deep water q_subsoil, otherwise the one value sim.radiativetransfer.ebal_surface_heat_capacity (without the snowfall_src layer's heat capacity); -999 on water columns and building footprints, where the balance does not run", "J/m^2/K", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalSoilWaterCoefficient, "seb_moisture_c1", "Coefficient C1 of the surface soil-water equation of the two-stream force-restore balance at each column's current surface water q_s: with sim.radiativetransfer.ebal_moisture_c1_from_soil that of the column's soil (Noilhan and Planton 1989, Eq. 19; the balance integrates it over each step), otherwise 1; -999 on water columns and building footprints, where the balance does not run", "1", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalBareSoilEvaporationShare, "ebal_ground_evap_share", "Bare-soil share of the latent heat in the surface layer's last two-source flux, the part C1 of sim.radiativetransfer.ebal_moisture_c1_from_soil takes from the surface layer (the canopy_params's transpiration does not enter it): 1 without a canopy_params; may lie outside [0, 1] (below 0 where the soil takes up vap_transfer while the canopy_params transpires, above 1 where it takes up more than the net dew); -999 on water columns and building footprints, before the level's first step (it is not part of the checkpoint), and unless both sim.radiativetransfer.ebal_moisture_c1_from_soil and sim.radiativetransfer.ebal_surface_layer_uses_moisture are set", "1", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalLeafAreaIndex, "ebal_leaf_area_index", "Leaf area index the two-stream force-restore balance takes, per column: sim.radiativetransfer.ebal_leaf_area_index (with sim.radiativetransfer.ebal_leaf_area_index_follows_date its table value at the level's current time, the value its next step takes) on canopy_present land columns, 0 on columns without veg_type_map, -999 on water columns and building footprints; -999 everywhere without sim.radiativetransfer.ebal_vegetation_type", "m^2/m^2", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalShortwaveNet,       "ebal_sw_net",   "Net sw_flux absorbed by the two-stream simplified surface energy balance at its last update after the dycore", "W/m^2",     DiagnosticGroup::RadiativeTransfer,       AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::IbEbalGroundShadow, "ibseb_ground_shadow", "ReliefBlocked of the immersed_somewhere-boundary building_mask on the ground for the two-stream surface energy balance on the sweep's sw_flux: 1 shaded, 0 sunlit", "1", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalLongwaveNet,       "ebal_lw_net",   "Net thermal_ir_flux absorbed by the two-stream simplified surface energy balance at its last update after the dycore", "W/m^2",     DiagnosticGroup::RadiativeTransfer,       AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::IbEbalGroundWallView, "ibseb_ground_wall_view", "Share of the ground's view of the sky taken by the walls of the immersed_somewhere-boundary building_mask (sim.ibebal.ground_sees_sky)", "1", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalDeepSoilTemperature, "ebal_t_subsoil", "Deep soil temperature of the two-stream force-restore balance (evolves with sim.radiativetransfer.ebal_deep_prognostic_enable; per column with sim.radiativetransfer.ebal_init_t_deep_from_file)", "K", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalDeepWaterContent, "ebal_q_subsoil", "Mean water content of the soil column of the two-stream force-restore balance (evolves with sim.radiativetransfer.ebal_deep_prognostic_enable; per column with sim.radiativetransfer.ebal_init_soil_moisture_from_file)", "1", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalGroundAlbedo, "ebal_albedo", "SwFlux shortwave_refl of the ground as the two-stream surface energy balance holds it: sim.radiativetransfer.surface_albedo_shortwave, or the mesoinput map with sim.radiativetransfer.ebal_albedo_from_file; after the first sweep with the snowfall_src of sim.radiativetransfer.ebal_snow_enable", "1", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalGroundEmissivity, "ebal_emissivity", "LwFlux emit_factor of the ground as the two-stream surface energy balance holds it: sim.radiativetransfer.surface_emissivity_longwave, or the mesoinput map with sim.radiativetransfer.ebal_emissivity_from_file", "1", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalRainRate, "seb_rain_rate", "Hydrometeor rate at the two-stream force-restore soil over the last step (sim.radiativetransfer.ebal_precipitation_source; not checkpointed, so zero at a restart step)", "kg/m^2/s", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalRainTotal, "seb_rain_total", "Hydrometeor the two-stream force-restore water_budget_enabled has taken in since the start", "kg/m^2", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalRunoffTotal, "seb_runoff_total", "Water above the pore_capped that has run off the two-stream force-restore soil since the start", "kg/m^2", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalDrainageTotal, "seb_drainage_total", "Gravitational percolation out of the bottom of the two-stream force-restore soil column since the start (sim.radiativetransfer.ebal_drainage_enable)", "kg/m^2", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalEvaporationTotal, "seb_deficit_total", "Evaporation the two-stream force-restore soil column could not supply since the start", "kg/m^2", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalSnowWaterEquivalent, "seb_snow_swe", "Flake water equivalent on the two-stream force-restore surface (sim.radiativetransfer.ebal_snow_enable)", "kg/m^2", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalSnowfallTotal, "seb_snowfall_total", "IcePrecip precipitation the two-stream force-restore snowfall_src layer has taken in since the start", "kg/m^2", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalSnowSublimationTotal, "seb_snow_sublimation_total", "Flake sublimated from the two-stream force-restore snowfall_src layer since the start", "kg/m^2", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalSnowMeltTotal, "seb_snow_melt_total", "Flake melted on the two-stream force-restore surface since the start (the thaw_mass water goes to the soil as rainfall_src)", "kg/m^2", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalSnowDensity, "seb_snow_density", "Density of the snowfall_src on the two-stream force-restore surface (sim.radiativetransfer.ebal_snow_ageing_enable); that of new snowfall_src in a column without snowfall_src, on a building footprint and on water", "kg/m^3", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalSnowAlbedo, "ebal_snow_albedo", "Shortwave_refl of the snowfall_src on the two-stream force-restore surface (sim.radiativetransfer.ebal_snow_ageing_enable); that of new snowfall_src in a column without snowfall_src, on a building footprint and on water. The shortwave_refl of the column with its snowfall_src cover is ebal_albedo", "1", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalSurfaceLayerIceContent, "seb_soil_ice_sfc", "Ice content of the surface layer of the two-stream force-restore soil, as liquid_distribution water equivalent (sim.radiativetransfer.ebal_soil_freezing_enable)", "1", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalDeepLayerIceContent, "seb_soil_ice_deep", "Ice content of the layer below the surface layer of the two-stream force-restore soil, as liquid_distribution water equivalent (sim.radiativetransfer.ebal_soil_freezing_enable)", "1", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalSurfaceLayerFreezeTotal, "seb_soil_freeze_sfc_total", "Water solid_precip in the surface layer of the two-stream force-restore soil since the start", "kg/m^2", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalSurfaceLayerMeltTotal, "seb_soil_melt_sfc_total", "Ice melted in the surface layer of the two-stream force-restore soil since the start", "kg/m^2", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalDeepLayerFreezeTotal, "seb_soil_freeze_deep_total", "Water solid_precip in the layer below the surface layer of the two-stream force-restore soil since the start", "kg/m^2", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalDeepLayerMeltTotal, "seb_soil_melt_deep_total", "Ice melted in the layer below the surface layer of the two-stream force-restore soil since the start", "kg/m^2", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalSoilWaterFactor, "seb_soil_factor", "Soil-water factor of the two-stream surface energy balance's surface humidity_in, clamp((q_s - wilting point) / (field capacity - wilting point), 0, 1), as last handed to the surface layer (sim.radiativetransfer.ebal_surface_layer_uses_moisture; the soil of sim.radiativetransfer.ebal_soil_type, or of each column with sim.radiativetransfer.ebal_soil_type_from_file)", "1", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalVegetatedFraction, "seb_veg_fraction", "Vegetated fraction of the two-stream surface energy balance's surface humidity_in: sim.radiativetransfer.ebal_vegetation_fraction, 0 without sim.radiativetransfer.ebal_vegetation_type and on the columns whose land use has no veg_type_map with sim.radiativetransfer.ebal_vegetation_type_from_file", "1", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalCanopyResistance, "seb_canopy_resistance", "Canopy resistance to transpiration of the two-stream surface energy balance without its vap_transfer-water_shortfall factor, as last handed to the surface layer (1e6 without veg_type_map)", "s/m", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalSoilResistance, "seb_soil_resistance", "Bare-soil resistance to evap_total of the two-stream surface energy balance (LSM-MP's Sakaguchi-Zeng form), as last handed to the surface layer (1e6 without sim.radiativetransfer.ebal_soil_type)", "s/m", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalSoilPoreHumidity, "seb_ground_rh", "Relative humidity of the bare soil's pore air in the two-stream surface energy balance, as last handed to the surface layer (1 without sim.radiativetransfer.ebal_soil_type)", "1", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalCanopyVaporDeficitParam, "seb_canopy_hs", "WaterVapor-water_shortfall parameter HS of the canopy_params resistance of the two-stream surface energy balance, as last handed to the surface layer (0 without veg_type_map)", "1/(kg/kg)", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalShortwaveDown, "seb_sw_down", "SwFlux reaching the ground at the last CORRELATED_K call, which the force-restore ground holds between calls (sim.radiation_model = CORRELATED_K with sim.radiativetransfer.ebal_enable)", "W/m^2", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::EbalLongwaveDown, "seb_lw_down", "LwFlux reaching the ground at the last CORRELATED_K call, which the force-restore ground holds between calls (sim.radiation_model = CORRELATED_K with sim.radiativetransfer.ebal_enable)", "W/m^2", DiagnosticGroup::RadiativeTransfer, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::SurfaceHeatFluxLegacy,       "sens_flux_out",    "Surface sensible heat flux",                      "kg K m^-2 s^-1", DiagnosticGroup::SurfaceExchange, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::SurfaceMoistureFluxLegacy,      "evap_flux_ptr",   "Surface humidity_in flux (legacy output name)",      "kg m^-2 s^-1", DiagnosticGroup::SurfaceExchange,    AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::GroundPressure,       "surf_pres",    "Surface pressure, at the ground",                 "Pa",        DiagnosticGroup::SurfaceConditions,   AbsentFieldPolicy::NeverMissing},
        {DiagnosticKey::ReducedSeaPressure, "sea_level_pressure", "Sea-level pressure from the NMC/NGM reduction with Shuell correction", "Pa", DiagnosticGroup::SurfaceConditions, AbsentFieldPolicy::NeverMissing},
        {DiagnosticKey::FalloutTotalAccumulated,   "precip_total_accum",   "Accumulated surface precipitation, liquid_distribution-water equivalent", "kg/m^2", DiagnosticGroup::SurfaceFallout, AbsentFieldPolicy::ZeroFillIfAbsent},
        {DiagnosticKey::FalloutRainAccumulated,    "precip_rain_accum",    "Accumulated surface rainfall_src precipitation, liquid_distribution-water equivalent", "kg/m^2", DiagnosticGroup::SurfaceFallout, AbsentFieldPolicy::ZeroFillIfAbsent},
        {DiagnosticKey::FalloutSnowAccumulated,    "precip_snow_accum",    "Accumulated surface snowfall_src precipitation, liquid_distribution-water equivalent", "kg/m^2", DiagnosticGroup::SurfaceFallout, AbsentFieldPolicy::ZeroFillIfAbsent},
        {DiagnosticKey::FalloutGraupelAccumulated, "precip_graupel_accum", "Accumulated surface soft_ice precipitation, liquid_distribution-water equivalent", "kg/m^2", DiagnosticGroup::SurfaceFallout, AbsentFieldPolicy::ZeroFillIfAbsent},
        {DiagnosticKey::FalloutHailAccumulated,    "precip_hail_accum",    "Accumulated surface hard_ice precipitation, liquid_distribution-water equivalent", "kg/m^2", DiagnosticGroup::SurfaceFallout, AbsentFieldPolicy::ZeroFillIfAbsent},
        {DiagnosticKey::FalloutFrozenAccumulated,  "precip_frozen_accum",  "Accumulated solid_precip surface precipitation, liquid_distribution-water equivalent", "kg/m^2", DiagnosticGroup::SurfaceFallout, AbsentFieldPolicy::ZeroFillIfAbsent},
        {DiagnosticKey::ColumnVaporMass,   "integrated_qv","Column-integrated water vap_transfer",                   "kg/m^2",    DiagnosticGroup::ColumnTotals, AbsentFieldPolicy::ZeroFillIfAbsent},
        {DiagnosticKey::ColumnCloudLiquidMass,   "integrated_qc","Column-integrated condensevapor liquid_distribution water",            "kg/m^2",    DiagnosticGroup::ColumnTotals, AbsentFieldPolicy::ZeroFillIfAbsent},
        {DiagnosticKey::ColumnCloudIceMass,   "integrated_qi","Column-integrated condensevapor ice",                     "kg/m^2",    DiagnosticGroup::ColumnTotals, AbsentFieldPolicy::ZeroFillIfAbsent},
        {DiagnosticKey::ColumnRainMass,   "integrated_qr","Column-integrated rainfall_src water",                    "kg/m^2",    DiagnosticGroup::ColumnTotals, AbsentFieldPolicy::ZeroFillIfAbsent},
        {DiagnosticKey::ColumnSnowMass,   "integrated_qs","Column-integrated snowfall_src",                          "kg/m^2",    DiagnosticGroup::ColumnTotals, AbsentFieldPolicy::ZeroFillIfAbsent},
        {DiagnosticKey::ColumnGraupelMass,   "integrated_qg","Column-integrated soft_ice",                       "kg/m^2",    DiagnosticGroup::ColumnTotals, AbsentFieldPolicy::ZeroFillIfAbsent},
        {DiagnosticKey::CloudShortwaveOpticalDepth, "cloud_optical_depth_sw",
         "Estimated per-level sw_flux hydrometeor extinction optical depth (including rainfall_src, snowfall_src, and soft_ice; may be partial-column)",
         "1", DiagnosticGroup::RadiativeTransfer,
         AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::CloudReflectanceProxy, "cloud_albedo_est",
         "Per-level hydrometeor-only reflectance proxy (including rainfall_src, snowfall_src, and soft_ice; excludes surface, gas, and aerosol contributions; may be partial-column)",
         "1", DiagnosticGroup::RadiativeTransfer,
         AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::SurfaceOrigin,
                                         "near_surf_source",
                                                        "Surface diagnostic source code",
                                                        "1",         DiagnosticGroup::SurfaceBoundary,    AbsentFieldPolicy::NeverMissing},
        {DiagnosticKey::SensibleEnergyFlux,"sensible_heat_flux","Surface sensible heat flux",                  "W m^-2",    DiagnosticGroup::SurfaceExchange,     AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::LatentEnergyFlux,  "latent_heat_flux","Surface latent heat flux",                    "W m^-2",    DiagnosticGroup::SurfaceExchange,     AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::NativeFrictionVelocity,      "shoc_u_star",  "Native LEGACY_CLOSURE_PBL friction velocity diagnostic",        "m/s",       DiagnosticGroup::PBL,             AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::NativeMoLen,       "shoc_Olen",    "Native LEGACY_CLOSURE_PBL Obukhov length diagnostic",            "m",         DiagnosticGroup::PBL,             AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::NativeSurfaceVirtualThetaFlux,    "shoc_wthv_sfc","Native LEGACY_CLOSURE_PBL surface virtual potential temperature flux", "K m s^-1", DiagnosticGroup::PBL,             AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::InversionHeightByGradient,     "z_inv_thetal", "Inversion height AGL from maximum vertical gradient of liquid_distribution-ice potential temperature", "m", DiagnosticGroup::PBL, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::BoundaryLayerHeightFromTke,        "pbl_tke_top",     "Boundary-layer height AGL where turbulent kinetic energy drops below threshold", "m", DiagnosticGroup::PBL, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::CloudTopAltitude, "cloud_top_height", "Highest cell-center height AGL where condensevapor cond_amount mixing ratio meets threshold", "m", DiagnosticGroup::PBL, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::CloudBaseAltitude,"cloud_base_height", "Lowest cell-center height AGL where condensevapor cond_amount mixing ratio meets threshold", "m", DiagnosticGroup::PBL, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::LandSurfaceRadiativeTemperature, "t_sfc_mf", "LSM-MP radiative surface temperature", "K", DiagnosticGroup::LandModelHost, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::LandSurfaceBulkEmissivity, "sfc_emis", "Surface bulk emit_factor", "1", DiagnosticGroup::LandModelHost, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::LandSurfaceDirectVisAlbedo, "sfc_alb_dir_vis", "Direct visible surface shortwave_refl", "1", DiagnosticGroup::LandModelHost, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::LandSurfaceDirectNirAlbedo, "sfc_alb_dir_nir", "Direct near-infrared surface shortwave_refl", "1", DiagnosticGroup::LandModelHost, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::LandSurfaceDiffuseVisAlbedo, "sfc_alb_dif_vis", "Diffuse visible surface shortwave_refl", "1", DiagnosticGroup::LandModelHost, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::LandSurfaceDiffuseNirAlbedo, "sfc_alb_dif_nir", "Diffuse near-infrared surface shortwave_refl", "1", DiagnosticGroup::LandModelHost, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::LandSurfaceZenithCosine, "zenith_cosine_dst", "Cosine of the solar zenith_angle angle supplied to LSM-MP", "1", DiagnosticGroup::LandModelHost, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::LandSurfaceShortwaveDown, "sw_flux_down", "Downwelling sw_flux flux supplied to LSM-MP", "W m^-2", DiagnosticGroup::LandModelHost, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::LandSurfaceShortwaveDirectVisDown, "sw_flux_dn_dir_vis", "Direct visible downwelling sw_flux flux", "W m^-2", DiagnosticGroup::LandModelHost, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::LandSurfaceShortwaveDirectNirDown, "sw_flux_dn_dir_nir", "Direct near-infrared downwelling sw_flux flux", "W m^-2", DiagnosticGroup::LandModelHost, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::LandSurfaceShortwaveDiffuseVisDown, "sw_flux_dn_dif_vis", "Diffuse visible downwelling sw_flux flux", "W m^-2", DiagnosticGroup::LandModelHost, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::LandSurfaceShortwaveDiffuseNirDown, "sw_flux_dn_dif_nir", "Diffuse near-infrared downwelling sw_flux flux", "W m^-2", DiagnosticGroup::LandModelHost, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::LandSurfaceLongwaveDown, "lw_flux_down", "Downwelling thermal_ir_flux flux supplied to LSM-MP", "W m^-2", DiagnosticGroup::LandModelHost, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::LandSurfaceGroundOrSnowFlux, "soil_heat_flux", "Ground or snowfall_src heat flux", "W m^-2", DiagnosticGroup::LandModelHost, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::LandSurfaceNetLongwaveUp, "fira", "Total net thermal_ir_flux flux, positive toward the atmosphere", "W m^-2", DiagnosticGroup::LandModelHost, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::LandSurfaceCanopyAbsorbedSolar, "sav", "Solar radiativetransfer absorbed by veg_type_map", "W m^-2", DiagnosticGroup::LandModelHost, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::LandSurfaceGroundAbsorbedSolar, "sag", "Solar radiativetransfer absorbed by the ground", "W m^-2", DiagnosticGroup::LandModelHost, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::LandSurfaceBroadbandAlbedo, "shortwave_refl", "Broadband surface shortwave_refl", "1", DiagnosticGroup::LandModelHost, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::LandSurfaceSurfaceRunoff, "sfcrunoff", "Accumulated surface overland_flow", "m", DiagnosticGroup::LandModelHost, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::LandSurfaceSubsurfaceRunoff, "udrunoff", "Accumulated subsurface overland_flow", "m", DiagnosticGroup::LandModelHost, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::LandSurfaceSnowWaterEquivalent, "snowfall_src", "LSM-MP snowfall_src water equivalent", "kg m^-2", DiagnosticGroup::LandModelHost, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::LandSurfaceSnowDepth, "snow_height", "LSM-MP physical snowfall_src depth", "m", DiagnosticGroup::LandModelHost, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::LandSurfaceVegetatedTemperature2m, "lsmmp_temperature_2m_vegetated", "LSM-MP 2-m temperature over the canopy_present fraction", "K", DiagnosticGroup::LandModelHost, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::LandSurfaceBareTemperature2m, "lsmmp_temperature_2m_bare", "LSM-MP 2-m temperature over the bare fraction", "K", DiagnosticGroup::LandModelHost, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::LandSurfaceVegetatedVaporMixingRatio2m, "lsmmp_water_vapor_mixing_ratio_2m_vegetated", "LSM-MP 2-m water-vap_transfer mixing ratio over the canopy_present fraction", "kg kg^-1 dry air", DiagnosticGroup::LandModelHost, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::LandSurfaceBareVaporMixingRatio2m, "lsmmp_water_vapor_mixing_ratio_2m_bare", "LSM-MP 2-m water-vap_transfer mixing ratio over the bare fraction", "kg kg^-1 dry air", DiagnosticGroup::LandModelHost, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::LandSurfaceVegetationFraction, "lsmmp_vegetation_fraction", "LSM-MP veg_type_map fraction", "1", DiagnosticGroup::LandModelHost, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::ScreenAirTemp, "temperature_2m", "Physical air temperature 2 m above the local surface", "K", DiagnosticGroup::LowLevel, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::ScreenVaporMixRatio, "water_vapor_mixing_ratio_2m", "Water-vap_transfer mixing ratio 2 m above the local surface per unit dry-air mass", "kg kg^-1 dry air", DiagnosticGroup::LowLevel, AbsentFieldPolicy::SentinelFillIfAbsent},
        {DiagnosticKey::NearSurfaceOriginCode, "near_surface_diagnostic_source", "Source code for the unified near-surface diagnostic bundle", "1", DiagnosticGroup::LowLevel, AbsentFieldPolicy::NeverMissing},
    };

    return catalog;
}

struct SoilLayerDescriptorStore
{
    std::string name;
    std::string verbose_name;
    std::string units;
    DiagnosticSpec descriptor;
};

std::deque<SoilLayerDescriptorStore>& soil_layer_store ()
{
    static std::deque<SoilLayerDescriptorStore> storage;
    return storage;
}

const DiagnosticSpec* ensure_soil_layer_descriptor (const std::string& name)
{
    for (const auto& item : soil_layer_store()) {
        if (item.name == name) {
            return &item.descriptor;
        }
    }

    const auto underscore = name.find('_');
    if (underscore == std::string::npos) {
        return nullptr;
    }

    const std::string group = name.substr(0, underscore);
    const int layer = std::stoi(name.substr(underscore + 1));
    const char* units = (group == "tslb") ? "K" : "m^3 m^-3";
    const char* meaning = (group == "soil_moist_mf") ? "Volumetric total soil humidity_in"
                         : (group == "sh2o") ? "Volumetric liquid_distribution soil water"
                                             : "Soil temperature";
    soil_layer_store().emplace_back();
    auto& item = soil_layer_store().back();
    item.name = name;
    item.verbose_name = std::string(meaning) + " in layer " + std::to_string(layer);
    item.units = units;
    const int soil_group_index = (group == "soil_moist_mf") ? 0 : (group == "sh2o") ? 1 : 2;
    const int soil_layer_id = static_cast<int>(DiagnosticKey::SoilLayerBase) +
                           soil_group_index * 10000 + layer;
    item.descriptor = {static_cast<DiagnosticKey>(soil_layer_id), item.name.c_str(),
                       item.verbose_name.c_str(), item.units.c_str(),
                       DiagnosticGroup::LandModelHost,
                       AbsentFieldPolicy::SentinelFillIfAbsent};
    return &item.descriptor;
}

}

const amrex::Vector<DiagnosticSpec>&
registered_diagnostics ()
{
    return static_descriptor_table();
}

amrex::Vector<std::string>
registered_diagnostic_names ()
{
    amrex::Vector<std::string> names;
    names.reserve(registered_diagnostics().size());

    for (const auto& descriptor : registered_diagnostics()) {
        names.push_back(descriptor.name);
    }

    return names;
}

const DiagnosticSpec*
lookup_diagnostic (const std::string& name)
{
    for (const auto& descriptor : registered_diagnostics()) {
        if (name == descriptor.name) {
            return &descriptor;
        }
    }

    return nullptr;
}

amrex::Vector<std::string>
soil_layer_diagnostic_names (int soil_layer_total)
{
    amrex::Vector<std::string> names;
    if (soil_layer_total < 1) {
        return names;
    }
    names.reserve(3*soil_layer_total);
    for (const char* group : {"soil_moist_mf", "sh2o", "tslb"}) {
        for (int layer = 1; layer <= soil_layer_total; ++layer) {
            const std::string name = std::string(group) + "_" + std::to_string(layer);
            ensure_soil_layer_descriptor(name);
            names.push_back(name);
        }
    }
    return names;
}

amrex::Vector<std::string>
soil_layer_diagnostic_names (const amrex::Vector<std::string>& lsm_active_field_names)
{
    amrex::Vector<std::string> names;
    for (const auto& name : lsm_active_field_names) {
        if (is_soil_layer_diagnostic_name(name)) {
            ensure_soil_layer_descriptor(name);
            names.push_back(name);
        }
    }
    return names;
}

const DiagnosticSpec*
lookup_dynamic_soil_diagnostic (const std::string& name)
{
    if (!is_soil_layer_diagnostic_name(name)) {
        return nullptr;
    }
    return ensure_soil_layer_descriptor(name);
}

bool
is_soil_layer_diagnostic_name (const std::string& name)
{
    const auto underscore = name.find('_');
    if (underscore == std::string::npos) {
        return false;
    }
    const std::string group = name.substr(0, underscore);
    if (group != "soil_moist_mf" && group != "sh2o" && group != "tslb") {
        return false;
    }
    try {
        std::size_t parsed = 0;
        const int layer = std::stoi(name.substr(underscore + 1), &parsed);
        return parsed == name.size() - underscore - 1 && layer > 0;
    } catch (...) {
        return false;
    }
}

}
