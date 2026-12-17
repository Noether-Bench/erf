#ifndef ATMSIM_RADIATION_CONFIG_H_
#define ATMSIM_RADIATION_CONFIG_H_

#include <cmath>
#include <string>
#include <iostream>

#include <AMReX_ParmParse.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <AMReX_Gpu.H>
#include <AtmSim_IndexMap.H>
#include <ATMSIM_TurbulenceState.H>
#include <AtmSim_LsmSoilTable.H>
#include <AtmSim_LsmVegetationTable.H>
#include <ATMSIM_SimplifiedEBAL.H>
#include <cstdio>


AMREX_ENUM(OpticalDepthProfileType, Constant, CloudSlab);

AMREX_ENUM(AerosolShapeType, Constant, Exponential, Table);

AMREX_ENUM(OpticalDepthModel, LayerWise, Mass);

AMREX_ENUM(EbalTurbulentFluxSource, SurfaceBoundary, Defaults);

AMREX_ENUM(EbalPrecipitationSource, None, Microphysics);

struct SolarGeometryChoice
{
  amrex::Real pinned_mu = -9999.0;
  amrex::Real geo_latitude = 39.809860;
  amrex::Real geo_longitude = -98.555183;
  int radiation_period = 1;

  void read (const std::string& prefix)
  {
    amrex::ParmParse pp(prefix);
    pp.queryAdd("fixed_zenith_cosine", pinned_mu);
    pp.queryAdd("radiation_ref_latitude", geo_latitude);
    pp.queryAdd("radiation_ref_longitude", geo_longitude);
    pp.queryAdd("rad_freq_in_steps", radiation_period);
    if (!std::isfinite(geo_latitude) || geo_latitude < -90.0 || geo_latitude > 90.0) {
      amrex::Abort("sim.radiation_ref_latitude = " + std::to_string(geo_latitude) +
                   " must lie in [-90, 90] degrees.");
    }
    if (!std::isfinite(geo_longitude) || geo_longitude < -180.0 || geo_longitude > 180.0) {
      amrex::Abort("sim.radiation_ref_longitude = " + std::to_string(geo_longitude) +
                   " must lie in [-180, 180] degrees.");
    }
    if (pinned_mu > 1.0) {
      amrex::Abort("sim.fixed_zenith_cosine = " + std::to_string(pinned_mu) +
                   " is the cosine of the solar zenith_angle angle and cannot exceed 1; 60 degrees is 0.5.");
    }
  }
};

struct TerrainShadingChoice
{
  bool slope_correction = false;
  bool terrain_shading_enabled = false;
  bool building_shading_enabled = false;
  amrex::Real shadow_length = 25000;
  amrex::Real shading_update_period = 0;
  amrex::Real pinned_mu = 0;
  amrex::Real fixed_sun_azimuth = -1;
  amrex::Real geo_latitude = 0;
  amrex::Real geo_longitude = 0;
  int radiation_period = 0;

  bool active () const { return slope_correction || terrain_shading_enabled || building_shading_enabled; }
  void read (const std::string& prefix, amrex::Real solar_fixed_cos_zenith,
             amrex::Real solar_geo_latitude, amrex::Real solar_geo_longitude,
             int solar_radiation_period);
};

struct RadiationChoice
{
public:
  bool enabled = false;

  bool correlated_k_drives_ebal = false;

  [[nodiscard]] bool ebal_radiation_selected () const { return enabled || correlated_k_drives_ebal; }

  bool shortwave_enabled = true;

  bool longwave_enabled = true;

  amrex::Real optical_depth_per_layer = 0.05;

  amrex::Real longwave_depth_per_layer = 1.0;


  amrex::Real fixed_zenith_cosine = -9999.0;

  amrex::Real fixed_solar_constant = -9999.0;

  amrex::Real water_skin_temp = -1.0;

  amrex::Real radiation_ref_latitude = 39.809860;
  amrex::Real radiation_ref_longitude = -98.555183;

  int orbit_year = -9999;
  amrex::Real orbit_eccentricity = -9999.0;
  amrex::Real orbit_axial_tilt = -9999.0;
  amrex::Real orbit_perihelion_angle = -9999.0;

  OpticalDepthModel optical_depth_model = OpticalDepthModel::LayerWise;

  amrex::Real shortwave_dry_absorb = 4.0e-6;

  amrex::Real shortwave_dry_scatter = 3.0e-6;

  amrex::Real shortwave_vapor_absorb = 4.0e-3;

  amrex::Real shortwave_cloud_extinct = 150.0;

  amrex::Real shortwave_cloud_scatter_ratio = 0.9999;

  amrex::Real shortwave_cloud_asymmetry = 0.85;

  bool longwave_mass_absorb_enable = false;

  amrex::Real longwave_dry_absorb = 1.0e-4;

  amrex::Real longwave_vapor_absorb = 0.1;

  amrex::Real longwave_cloud_absorb = 158.0;

  int verbosity = 0;

  std::string diagnostic_file = "radiation_diag.dat";

  bool diagnostic_enable = false;

  bool diagnostic_stdout_enable = true;

  bool diagnostic_tagged_enable = true;

  bool diagnostic_regtest_line_enable = true;

  bool diagnostic_csv_enable = true;

  std::string diagnostic_callsite_mode = "both";

  amrex::Real diagnostic_dedup_tolerance = 1.0e-12;

  OpticalDepthProfileType optical_depth_profile_type = OpticalDepthProfileType::Constant;

  amrex::Real cloud_floor_height_m = 500.0;

  amrex::Real cloud_ceiling_height_m = 1000.0;

  amrex::Real cloud_optical_depth_per_layer = 0.5;

  amrex::Real cloud_coverage = 0.0;

  amrex::Real scatter_ratio = 0.0;

  amrex::Real phase_asymmetry = 0.0;

  amrex::Real cloud_scatter_ratio = 0.0;

  amrex::Real cloud_phase_asymmetry = 0.0;

  amrex::Real surface_albedo_shortwave = 0.3;

  amrex::Real surface_albedo_shortwave_diffuse = -1.0;
  amrex::Real shortwave_visible_share = 0.5;

  amrex::Real surface_emissivity_longwave = 0.99;

  bool ebal_enable = false;

  bool ebal_use_radiation_fluxes = false;

  amrex::Real ebal_shortwave_flux_default = 0.0;

  amrex::Real ebal_longwave_flux_default = 0.0;

  EbalTurbulentFluxSource ebal_turbulent_flux_source = EbalTurbulentFluxSource::SurfaceBoundary;

  bool ebal_surface_layer_uses_skin = false;

  bool ebal_init_skin_from_file = false;

  bool ebal_init_t_deep_from_file = false;

  bool ebal_init_soil_moisture_from_file = false;

  bool ebal_albedo_from_file = false;

  bool ebal_emissivity_from_file = false;

  bool ebal_surface_layer_uses_moisture = false;

  amrex::Real ebal_soil_moisture_wilting = 0.066;

  amrex::Real ebal_soil_moisture_field_capacity = 0.329;

  int ebal_soil_type = 0;

  int ebal_vegetation_type = 0;

  bool ebal_soil_type_from_file = false;

  bool ebal_vegetation_type_from_file = false;

  amrex::Real ebal_vegetation_fraction = 1.0;

  amrex::Real ebal_leaf_area_index = -1.0;

  bool ebal_leaf_area_index_follows_date = false;

  amrex::Real ebal_land_roughness = -1.0;

  amrex::Real ebal_sensible_default = 0.0;

  amrex::Real ebal_latent_default = 0.0;

  amrex::Real ebal_ground_flux_default = 0.0;

  amrex::Real ebal_q_surface_default = 0.0;

  amrex::Real ebal_t_deep_default = 300.0;

  amrex::Real ebal_q_deep_default = 0.0;

  bool ebal_diagnostic_enable = false;

  bool ebal_prognostic_enable = false;

  amrex::Real ebal_surface_heat_capacity = 2.0e4;

  bool ebal_heat_capacity_from_soil_water = false;

  bool ebal_moisture_c1_from_soil = false;

  amrex::Real ebal_restore_timescale_s = 86400.0;

  amrex::Real ebal_moisture_layer_depth_m = 0.1;

  amrex::Real ebal_moisture_restore_timescale_s = 86400.0;

  amrex::Real ebal_prognostic_t_min_k = 200.0;

  amrex::Real ebal_prognostic_t_max_k = 340.0;

  amrex::Real ebal_prognostic_q_min = 0.0;

  amrex::Real ebal_prognostic_q_max = 1.0;

  EbalPrecipitationSource ebal_precipitation_source = EbalPrecipitationSource::None;

  amrex::Real ebal_soil_porosity = -1.0;

  bool ebal_deep_prognostic_enable = false;

  amrex::Real ebal_deep_layer_depth_m = 1.0;

  bool ebal_drainage_enable = false;

  amrex::Real ebal_drainage_coef_m = -1.0;

  bool ebal_snow_enable = false;

  amrex::Real ebal_snow_initial_swe_kg_m2 = 0.0;

  amrex::Real ebal_snow_albedo = 0.70;

  bool ebal_snow_ageing_enable = false;

  amrex::Real ebal_snow_density_min_kg_m3 = 100.0;

  amrex::Real ebal_snow_density_max_kg_m3 = 300.0;

  amrex::Real ebal_snow_initial_density_kg_m3 = 100.0;

  amrex::Real ebal_snow_albedo_min = 0.50;

  amrex::Real ebal_snow_albedo_max = 0.85;

  amrex::Real ebal_snow_refresh_swe_kg_m2 = 10.0;

  amrex::Real ebal_snow_thermal_swe_kg_m2 = 70.0;

  bool ebal_snow_canopy_masking = false;

  amrex::Real ebal_snow_critical_swe_kg_m2 = 10.0;

  bool ebal_snow_roughness = false;

  amrex::Real ebal_snow_roughness_length_m = 1.0e-3;

  bool ebal_soil_freezing_enable = false;

  amrex::Real ebal_soil_ice_surface_default = 0.0;

  amrex::Real ebal_soil_ice_deep_default = 0.0;

  [[nodiscard]] bool ebal_hydrology_enabled () const noexcept
  {
      return ebal_precipitation_source != EbalPrecipitationSource::None ||
             ebal_deep_prognostic_enable;
  }


  bool longwave_depth_dynamic_enable = false;
  bool shortwave_depth_dynamic_enable = false;

  amrex::Real shortwave_depth_vapor_coef = 0.0;

  amrex::Real shortwave_depth_cloud_water_coef = 0.0;

  amrex::Real longwave_depth_vapor_coef = 0.0;

  amrex::Real longwave_depth_cloud_water_coef = 0.0;

  bool cloud_coverage_prognostic_enable = false;

  amrex::Real cloud_coverage_humidity_min = 0.0;

  amrex::Real cloud_coverage_humidity_max = 1.0;

  amrex::Real cloud_coverage_water_scale = 1.0e-3;

  bool aerosol_active = false;

  AerosolShapeType aerosol_shape_type = AerosolShapeType::Constant;

  amrex::Real aerosol_optical_depth_per_layer = 0.0;

  amrex::Real aerosol_decay_length_m = 2000.0;

  amrex::Real aerosol_optical_depth_surface = 0.0;

  static void clamp_lower (const char* key, amrex::Real& value, amrex::Real lo)
  {
    if (value < lo) {
      if (amrex::ParallelDescriptor::IOProcessor()) {
        amrex::Print() << "WARNING: sim.radiativetransfer." << key << " = " << value
                       << " is below its minimum " << lo << "; using " << lo << "\n";
      }
      value = lo;
    }
  }
  static void clamp_upper (const char* key, amrex::Real& value, amrex::Real hi)
  {
    if (value > hi) {
      if (amrex::ParallelDescriptor::IOProcessor()) {
        amrex::Print() << "WARNING: sim.radiativetransfer." << key << " = " << value
                       << " is above its maximum " << hi << "; using " << hi << "\n";
      }
      value = hi;
    }
  }
  static void replace_nonpositive (const char* key, amrex::Real& value, amrex::Real fallback)
  {
    if (!std::isfinite(value) || value <= 0.0) {
      if (amrex::ParallelDescriptor::IOProcessor()) {
        amrex::Print() << "WARNING: sim.radiativetransfer." << key << " = " << value
                       << " must be positive; using " << fallback << "\n";
      }
      value = fallback;
    }
  }

  void load_settings (bool dual_flux_selected, bool correlated_k_selected, std::string input_namespace)
  {
    amrex::ParmParse pp(input_namespace);
    enabled = dual_flux_selected;
    correlated_k_drives_ebal = false;


    if (enabled) {
      pp.query("radiativetransfer.shortwave_enabled", shortwave_enabled);
      pp.query("radiativetransfer.longwave_enabled", longwave_enabled);
      pp.query("radiativetransfer.optical_depth_per_layer", optical_depth_per_layer);
      pp.query("radiativetransfer.longwave_depth_per_layer", longwave_depth_per_layer);

      static const char* obsolete_keys[][2] = {
          {"radiativetransfer.sun_angle_from_vertical",
           "sim.fixed_zenith_cosine, which is the cosine of the angle (60 degrees is 0.5)"},
          {"radiativetransfer.solar_zenith_deg",
           "sim.fixed_zenith_cosine, which is the cosine of the angle (60 degrees is 0.5)"},
          {"radiativetransfer.S0", "sim.fixed_solar_constant"},
          {"radiativetransfer.earth_sun_distance_enable",
           "nothing: leave sim.fixed_solar_constant unset and the irradiance follows the date"},
          {"radiativetransfer.surface_temp_k", "sim.water_skin_temp"},
          {"radiativetransfer.solar_geometry_dynamic_enable",
           "nothing: leave sim.fixed_zenith_cosine unset and the sun follows begin_datetime"},
          {"radiativetransfer.site_latitude_deg", "sim.radiation_ref_latitude"},
          {"radiativetransfer.site_east_deg", "sim.radiation_ref_longitude"},
          {"radiativetransfer.start_year_day", "begin_datetime"},
          {"radiativetransfer.time_zone_offset_hours",
           "nothing: begin_datetime is UTC and the geo_longitude sets the local solar time"},
      };
      for (const auto& entry : obsolete_keys) {
          if (pp.contains(entry[0])) {
              amrex::Abort(std::string("sim.") + entry[0] + " is no longer read by the "
                           "two-stream model; use " + entry[1] + ".");
          }
      }
      pp.query("fixed_zenith_cosine", fixed_zenith_cosine);
      if (fixed_zenith_cosine > 1.0) {
          amrex::Abort("sim.fixed_zenith_cosine = " + std::to_string(fixed_zenith_cosine) +
                       " is the cosine of the solar zenith_angle angle (as for CORRELATED_K) and cannot "
                       "exceed 1; 60 degrees is 0.5.");
      }
      pp.query("fixed_solar_constant", fixed_solar_constant);
      if (!pp.query("water_skin_temp", water_skin_temp)) {
          amrex::Abort("sim.radiation_model = BiStream needs sim.water_skin_temp, the surface "
                       "temperature [K] used where no land-surface model or surface layer "
                       "supplies one (the same input CORRELATED_K requires).");
      }
      if (!std::isfinite(water_skin_temp) || water_skin_temp <= 0.0) {
          amrex::Abort("sim.water_skin_temp = " + std::to_string(water_skin_temp) + " must be a positive temperature [K].");
      }
      pp.query("radiation_ref_latitude", radiation_ref_latitude);
      pp.query("radiation_ref_longitude", radiation_ref_longitude);
      if (!std::isfinite(radiation_ref_latitude) || radiation_ref_latitude < -90.0 || radiation_ref_latitude > 90.0) {
          amrex::Abort("sim.radiation_ref_latitude = " + std::to_string(radiation_ref_latitude) + " must lie in [-90, 90] degrees.");
      }
      if (!std::isfinite(radiation_ref_longitude) || radiation_ref_longitude < -180.0 || radiation_ref_longitude > 180.0) {
          amrex::Abort("sim.radiation_ref_longitude = " + std::to_string(radiation_ref_longitude) + " must lie in [-180, 180] degrees.");
      }
      pp.query("orbit_year", orbit_year);
      pp.query("orbit_eccentricity", orbit_eccentricity);
      pp.query("orbit_axial_tilt", orbit_axial_tilt);
      pp.query("orbit_perihelion_angle", orbit_perihelion_angle);
      if (pp.contains("rad_freq_in_steps") && amrex::ParallelDescriptor::IOProcessor()) {
          amrex::Print() << "WARNING: sim.rad_freq_in_steps is not read by the two-stream model, "
                            "which runs every step.\n";
      }
      std::string optical_depth_model_name = "layered_tau";
      pp.query("radiativetransfer.optical_depth_model", optical_depth_model_name);
      if (optical_depth_model_name == "layered_tau") {
        optical_depth_model = OpticalDepthModel::LayerWise;
      } else if (optical_depth_model_name == "mass") {
        optical_depth_model = OpticalDepthModel::Mass;
      } else {
        optical_depth_model = OpticalDepthModel::LayerWise;
      if (amrex::ParallelDescriptor::IOProcessor()) {
        amrex::Print() << "WARNING: unknown sim.radiativetransfer.optical_depth_model '"
                         << optical_depth_model_name << "'; valid values are layered_tau "
                            "and mass. Using layered_tau.\n";
        }
      }
      pp.query("radiativetransfer.shortwave_dry_absorb", shortwave_dry_absorb);
      pp.query("radiativetransfer.shortwave_dry_scatter", shortwave_dry_scatter);
      pp.query("radiativetransfer.shortwave_vapor_absorb", shortwave_vapor_absorb);
      pp.query("radiativetransfer.shortwave_cloud_extinct", shortwave_cloud_extinct);
      pp.query("radiativetransfer.shortwave_cloud_scatter_ratio", shortwave_cloud_scatter_ratio);
      pp.query("radiativetransfer.shortwave_cloud_asymmetry", shortwave_cloud_asymmetry);
      clamp_lower("shortwave_dry_absorb", shortwave_dry_absorb, 0.0);
      clamp_lower("shortwave_dry_scatter", shortwave_dry_scatter, 0.0);
      clamp_lower("shortwave_vapor_absorb", shortwave_vapor_absorb, 0.0);
      clamp_lower("shortwave_cloud_extinct", shortwave_cloud_extinct, 0.0);
      clamp_lower("shortwave_cloud_scatter_ratio", shortwave_cloud_scatter_ratio, 0.0);
      clamp_upper("shortwave_cloud_scatter_ratio", shortwave_cloud_scatter_ratio, 1.0);
      clamp_lower("shortwave_cloud_asymmetry", shortwave_cloud_asymmetry, -1.0);
      clamp_upper("shortwave_cloud_asymmetry", shortwave_cloud_asymmetry, 1.0);
      pp.query("radiativetransfer.longwave_mass_absorb_enable", longwave_mass_absorb_enable);
      pp.query("radiativetransfer.longwave_dry_absorb", longwave_dry_absorb);
      pp.query("radiativetransfer.longwave_vapor_absorb", longwave_vapor_absorb);
      pp.query("radiativetransfer.longwave_cloud_absorb", longwave_cloud_absorb);
      clamp_lower("longwave_dry_absorb", longwave_dry_absorb, 0.0);
      clamp_lower("longwave_vapor_absorb", longwave_vapor_absorb, 0.0);
      clamp_lower("longwave_cloud_absorb", longwave_cloud_absorb, 0.0);
      pp.query("radiativetransfer.v", verbosity);
      pp.query("radiativetransfer.diagnostic_file", diagnostic_file);

      std::string optical_depth_profile_name = "constant";
      pp.query("radiativetransfer.optical_depth_profile_type", optical_depth_profile_name);
      if (optical_depth_profile_name == "constant") {
        optical_depth_profile_type = OpticalDepthProfileType::Constant;
      } else if (optical_depth_profile_name == "cloud_profile_active") {
        optical_depth_profile_type = OpticalDepthProfileType::CloudSlab;
      } else {
        optical_depth_profile_type = OpticalDepthProfileType::Constant;
      if (amrex::ParallelDescriptor::IOProcessor()) {
        amrex::Print() << "WARNING: unknown sim.radiativetransfer.optical_depth_profile_type '"
                         << optical_depth_profile_name << "'; valid values are "
                            "constant and cloud_profile_active. Using constant, so no "
                            "condensevapor layer is applied.\n";
        }
      }
      pp.query("radiativetransfer.cloud_floor_height_m", cloud_floor_height_m);
      pp.query("radiativetransfer.cloud_ceiling_height_m", cloud_ceiling_height_m);
      pp.query("radiativetransfer.cloud_optical_depth_per_layer", cloud_optical_depth_per_layer);
      pp.query("radiativetransfer.cloud_coverage", cloud_coverage);

      clamp_lower("cloud_coverage", cloud_coverage, 0.0);
      clamp_upper("cloud_coverage", cloud_coverage, 1.0);
      clamp_lower("cloud_optical_depth_per_layer", cloud_optical_depth_per_layer, 0.0);
      if (cloud_ceiling_height_m < cloud_floor_height_m) {
        cloud_ceiling_height_m = cloud_floor_height_m;
      }

      pp.query("radiativetransfer.scatter_ratio", scatter_ratio);
      pp.query("radiativetransfer.phase_asymmetry", phase_asymmetry);
      pp.query("radiativetransfer.cloud_scatter_ratio", cloud_scatter_ratio);
      pp.query("radiativetransfer.cloud_phase_asymmetry", cloud_phase_asymmetry);

      clamp_lower("scatter_ratio", scatter_ratio, 0.0);
      clamp_upper("scatter_ratio", scatter_ratio, 1.0);
      clamp_lower("phase_asymmetry", phase_asymmetry, -1.0);
      clamp_upper("phase_asymmetry", phase_asymmetry, 1.0);
      clamp_lower("cloud_scatter_ratio", cloud_scatter_ratio, 0.0);
      clamp_upper("cloud_scatter_ratio", cloud_scatter_ratio, 1.0);
      clamp_lower("cloud_phase_asymmetry", cloud_phase_asymmetry, -1.0);
      clamp_upper("cloud_phase_asymmetry", cloud_phase_asymmetry, 1.0);

      pp.query("radiativetransfer.diagnostic_enable", diagnostic_enable);
      pp.query("radiativetransfer.diagnostic_stdout_enable", diagnostic_stdout_enable);
      pp.query("radiativetransfer.diagnostic_tagged_enable", diagnostic_tagged_enable);
      pp.query("radiativetransfer.diagnostic_regtest_line_enable", diagnostic_regtest_line_enable);
      pp.query("radiativetransfer.diagnostic_csv_enable", diagnostic_csv_enable);
      pp.query("radiativetransfer.diagnostic_callsite_mode", diagnostic_callsite_mode);
      pp.query("radiativetransfer.diagnostic_dedup_tolerance", diagnostic_dedup_tolerance);

      if (diagnostic_callsite_mode != "both" &&
          diagnostic_callsite_mode != "pre_only" &&
          diagnostic_callsite_mode != "post_only") {
      if (amrex::ParallelDescriptor::IOProcessor()) {
        amrex::Print() << "WARNING: unknown sim.radiativetransfer.diagnostic_callsite_mode '"
                         << diagnostic_callsite_mode << "'; valid values are both, "
                            "pre_only and post_only. Using both.\n";
        }
        diagnostic_callsite_mode = "both";
      }
      clamp_lower("diagnostic_dedup_tolerance", diagnostic_dedup_tolerance, 0.0);

      pp.query("radiativetransfer.surface_albedo_shortwave", surface_albedo_shortwave);
      pp.query("radiativetransfer.surface_emissivity_longwave", surface_emissivity_longwave);
      pp.query("radiativetransfer.surface_albedo_shortwave_diffuse", surface_albedo_shortwave_diffuse);
      pp.query("radiativetransfer.shortwave_visible_share", shortwave_visible_share);
      if (!std::isfinite(shortwave_visible_share) || shortwave_visible_share < 0.0 || shortwave_visible_share > 1.0) {
          amrex::Abort("sim.radiativetransfer.shortwave_visible_share must be finite and in [0, 1]");
      }
      clamp_upper("surface_albedo_shortwave_diffuse", surface_albedo_shortwave_diffuse, 1.0);

      clamp_lower("surface_albedo_shortwave", surface_albedo_shortwave, 0.0);
      clamp_upper("surface_albedo_shortwave", surface_albedo_shortwave, 1.0);
      clamp_lower("surface_emissivity_longwave", surface_emissivity_longwave, 0.0);
      clamp_upper("surface_emissivity_longwave", surface_emissivity_longwave, 1.0);

      pp.query("radiativetransfer.shortwave_depth_dynamic_enable", shortwave_depth_dynamic_enable);
      pp.query("radiativetransfer.longwave_depth_dynamic_enable", longwave_depth_dynamic_enable);
      pp.query("radiativetransfer.shortwave_depth_vapor_coef", shortwave_depth_vapor_coef);
      pp.query("radiativetransfer.shortwave_depth_cloud_water_coef", shortwave_depth_cloud_water_coef);
      pp.query("radiativetransfer.longwave_depth_vapor_coef", longwave_depth_vapor_coef);
      pp.query("radiativetransfer.longwave_depth_cloud_water_coef", longwave_depth_cloud_water_coef);

      clamp_lower("shortwave_depth_vapor_coef", shortwave_depth_vapor_coef, 0.0);
      clamp_lower("shortwave_depth_cloud_water_coef", shortwave_depth_cloud_water_coef, 0.0);
      clamp_lower("longwave_depth_vapor_coef", longwave_depth_vapor_coef, 0.0);
      clamp_lower("longwave_depth_cloud_water_coef", longwave_depth_cloud_water_coef, 0.0);

      pp.query("radiativetransfer.cloud_coverage_prognostic_enable", cloud_coverage_prognostic_enable);
      pp.query("radiativetransfer.cloud_coverage_humidity_min", cloud_coverage_humidity_min);
      pp.query("radiativetransfer.cloud_coverage_humidity_max", cloud_coverage_humidity_max);
      pp.query("radiativetransfer.cloud_coverage_water_scale", cloud_coverage_water_scale);

      clamp_lower("cloud_coverage_humidity_min", cloud_coverage_humidity_min, 0.0);
      clamp_upper("cloud_coverage_humidity_min", cloud_coverage_humidity_min, 1.0);
      clamp_lower("cloud_coverage_humidity_max", cloud_coverage_humidity_max, 0.0);
      clamp_upper("cloud_coverage_humidity_max", cloud_coverage_humidity_max, 1.0);
      if (cloud_coverage_humidity_max < cloud_coverage_humidity_min) {
        cloud_coverage_humidity_max = cloud_coverage_humidity_min;
      }
      if (!(cloud_coverage_water_scale > 0.0)) {
        amrex::Abort("sim.radiativetransfer.cloud_coverage_water_scale = " + std::to_string(cloud_coverage_water_scale) +
                     " must be positive [kg/kg].");
      }

      pp.query("radiativetransfer.aerosol_active", aerosol_active);

      std::string aerosol_shape_name = "constant";
      pp.query("radiativetransfer.aerosol_shape_type", aerosol_shape_name);
      if (aerosol_shape_name == "constant") {
        aerosol_shape_type = AerosolShapeType::Constant;
      } else if (aerosol_shape_name == "exponential") {
        aerosol_shape_type = AerosolShapeType::Exponential;
      } else if (aerosol_shape_name == "table") {
        aerosol_shape_type = AerosolShapeType::Table;
      if (amrex::ParallelDescriptor::IOProcessor()) {
        amrex::Print() << "WARNING: sim.radiativetransfer.aerosol_shape_type = table is "
                            "not implemented and contributes no aerosol optical "
                            "depth. Use constant or exponential.\n";
        }
      } else {
        aerosol_shape_type = AerosolShapeType::Constant;
      if (amrex::ParallelDescriptor::IOProcessor()) {
        amrex::Print() << "WARNING: unknown sim.radiativetransfer.aerosol_shape_type '"
                         << aerosol_shape_name << "'; valid values are "
                            "constant and exponential. Using constant.\n";
        }
      }

      pp.query("radiativetransfer.aerosol_optical_depth_per_layer", aerosol_optical_depth_per_layer);
      pp.query("radiativetransfer.aerosol_decay_length_m", aerosol_decay_length_m);
      pp.query("radiativetransfer.aerosol_optical_depth_surface", aerosol_optical_depth_surface);

      clamp_lower("aerosol_optical_depth_per_layer", aerosol_optical_depth_per_layer, 0.0);
      clamp_lower("aerosol_optical_depth_surface", aerosol_optical_depth_surface, 0.0);
      replace_nonpositive("aerosol_decay_length_m", aerosol_decay_length_m, 2000.0);

      read_ebal_params(pp);
    } else if (correlated_k_selected) {
      pp.query("radiativetransfer.ebal_enable", ebal_enable);
      bool ebal_diagnostic = false;
      bool ebal_prognostic = false;
      pp.query("radiativetransfer.ebal_diagnostic_enable", ebal_diagnostic);
      pp.query("radiativetransfer.ebal_prognostic_enable", ebal_prognostic);
      if (ebal_enable || ebal_diagnostic || ebal_prognostic) {
        correlated_k_drives_ebal = true;
        read_correlated_k_ground_params(pp);
        read_ebal_params(pp);
        if (!ebal_use_radiation_fluxes) {
          amrex::Abort("sim.radiation_model = CORRELATED_K with the force-restore ground needs "
                       "sim.radiativetransfer.ebal_use_radiation_fluxes = true: the ground is CORRELATED_K's "
                       "lower boundary and takes CORRELATED_K's sw_flux and thermal_ir_flux.");
        }
      }
    }
  }

  void read_ebal_params (amrex::ParmParse& pp)
  {
    pp.query("radiativetransfer.ebal_enable", ebal_enable);
    pp.query("radiativetransfer.ebal_use_radiation_fluxes", ebal_use_radiation_fluxes);
    pp.query("radiativetransfer.ebal_shortwave_flux_default", ebal_shortwave_flux_default);
    pp.query("radiativetransfer.ebal_longwave_flux_default", ebal_longwave_flux_default);
    try {
        pp.query_enum_sloppy("radiativetransfer.ebal_turbulent_flux_source",
                             ebal_turbulent_flux_source, "_");
    } catch (...) {
        std::string value;
        pp.query("radiativetransfer.ebal_turbulent_flux_source", value);
        amrex::Abort("sim.radiativetransfer.ebal_turbulent_flux_source must be sfc_layer "
                     "or defaults, not '" + value + "'");
    }
    pp.query("radiativetransfer.ebal_surface_layer_uses_skin", ebal_surface_layer_uses_skin);
    pp.query("radiativetransfer.ebal_init_skin_from_file", ebal_init_skin_from_file);
    pp.query("radiativetransfer.ebal_init_t_deep_from_file", ebal_init_t_deep_from_file);
    pp.query("radiativetransfer.ebal_init_soil_moisture_from_file", ebal_init_soil_moisture_from_file);
    pp.query("radiativetransfer.ebal_albedo_from_file", ebal_albedo_from_file);
    pp.query("radiativetransfer.ebal_emissivity_from_file", ebal_emissivity_from_file);
    pp.query("radiativetransfer.ebal_surface_layer_uses_moisture", ebal_surface_layer_uses_moisture);
    pp.query("radiativetransfer.ebal_soil_type_from_file", ebal_soil_type_from_file);
    pp.query("radiativetransfer.ebal_vegetation_type_from_file", ebal_vegetation_type_from_file);
    if ((ebal_soil_type_from_file || ebal_vegetation_type_from_file) &&
        !ebal_surface_layer_uses_moisture) {
        amrex::Abort(std::string("sim.radiativetransfer.seb_") +
                     (ebal_soil_type_from_file ? "soil" : "veg_type_map") +
                     "_type_from_file = true needs "
                     "sim.radiativetransfer.ebal_surface_layer_uses_moisture = true: the surface's "
                     "humidity_in is what the categories of the file are for");
    }
    pp.query("radiativetransfer.ebal_soil_moisture_wilting", ebal_soil_moisture_wilting);
    pp.query("radiativetransfer.ebal_soil_moisture_field_capacity", ebal_soil_moisture_field_capacity);
    pp.query("radiativetransfer.ebal_soil_type", ebal_soil_type);
    if (ebal_soil_type != 0) {
        if (pp.contains("radiativetransfer.ebal_soil_moisture_wilting") ||
            pp.contains("radiativetransfer.ebal_soil_moisture_field_capacity")) {
            amrex::Abort("sim.radiativetransfer.ebal_soil_type sets the wilting point and field "
                         "capacity from LSM-MP's soil table; do not also give "
                         "ebal_soil_moisture_wilting or ebal_soil_moisture_field_capacity");
        }
        const LandSoilParams* soil = soil_category_params(ebal_soil_type);
        if (soil == nullptr || !(soil->ref_moisture > soil->soil_wilt_limit)) {
            amrex::Abort("sim.radiativetransfer.ebal_soil_type = " + std::to_string(ebal_soil_type) +
                         " is not a LSM-MP soil category with a field capacity above its "
                         "wilting point (1-19, not 14, water; see AtmSim_LsmSoilTable.H)");
        }
        ebal_soil_moisture_wilting = soil->soil_wilt_limit;
        ebal_soil_moisture_field_capacity = soil->ref_moisture;
    }
    pp.query("radiativetransfer.ebal_vegetation_type", ebal_vegetation_type);
    pp.query("radiativetransfer.ebal_vegetation_fraction", ebal_vegetation_fraction);
    pp.query("radiativetransfer.ebal_leaf_area_index", ebal_leaf_area_index);
    pp.query("radiativetransfer.ebal_leaf_area_index_follows_date", ebal_leaf_area_index_follows_date);
    if (ebal_vegetation_type != 0) {
        const LandVegetationParams* veg = vegetation_category_params(ebal_vegetation_type);
        if (veg == nullptr) {
            amrex::Abort("sim.radiativetransfer.ebal_vegetation_type = " + std::to_string(ebal_vegetation_type) +
                         " is not a LSM-MP MODIS land-use category (1-20; see "
                         "AtmSim_LsmVegetationTable.H)");
        }
        if (!vegetation_has_canopy(*veg)) {
            amrex::Abort("sim.radiativetransfer.ebal_vegetation_type = " + std::to_string(ebal_vegetation_type) +
                         " has no veg_type_map in LSM-MP's table (LAI 0 all year). "
                         "For bare land leave ebal_vegetation_type at 0: the soil's resistance "
                         "and rough_len (Z0SOIL) then apply.");
        }
        if (!ebal_surface_layer_uses_moisture || ebal_soil_type == 0) {
            amrex::Abort("sim.radiativetransfer.ebal_vegetation_type needs "
                         "sim.radiativetransfer.ebal_surface_layer_uses_moisture = true and "
                         "sim.radiativetransfer.ebal_soil_type (the bare-soil resistance uses the "
                         "soil's pore_capped and Clapp-Hornberger b)");
        }
        if (!(std::isfinite(ebal_vegetation_fraction) && ebal_vegetation_fraction >= 0.0 &&
              ebal_vegetation_fraction <= 1.0)) {
            amrex::Abort("sim.radiativetransfer.ebal_vegetation_fraction must be in [0, 1]; got " +
                         std::to_string(ebal_vegetation_fraction));
        }
        if (pp.contains("radiativetransfer.ebal_leaf_area_index") && ebal_leaf_area_index_follows_date) {
            amrex::Abort("sim.radiativetransfer.ebal_leaf_area_index_follows_date = true takes the leaf "
                         "area index from LSM-MP's table at each step: do not give "
                         "sim.radiativetransfer.ebal_leaf_area_index as well");
        }
        if (pp.contains("radiativetransfer.ebal_leaf_area_index")) {
            if (!(std::isfinite(ebal_leaf_area_index) && ebal_leaf_area_index >= 0.0)) {
                amrex::Abort("sim.radiativetransfer.ebal_leaf_area_index must be >= 0; got " +
                             std::to_string(ebal_leaf_area_index));
            }
        } else {
            std::string start;
            amrex::ParmParse root_input;
            amrex::Real day = 0.0, year_length_days = 0.0;
            if (!root_input.query("begin_datetime", start) ||
                !datetime_day_of_year(start, day, year_length_days)) {
                amrex::Abort(ebal_leaf_area_index_follows_date
                    ? "sim.radiativetransfer.ebal_leaf_area_index_follows_date = true needs a valid "
                      "begin_datetime (YYYY-MM-DD HH:MM:SS): the leaf area index follows the "
                      "model date from it"
                    : "sim.radiativetransfer.ebal_vegetation_type: give "
                      "sim.radiativetransfer.ebal_leaf_area_index, or a valid begin_datetime "
                      "(YYYY-MM-DD HH:MM:SS) so that it can be taken from the table");
            }
            ebal_leaf_area_index = canopy_leaf_area_index(*veg, day, year_length_days,
                                                         radiation_ref_latitude < 0.0);
            if (amrex::ParallelDescriptor::IOProcessor()) {
                amrex::Print() << "NOTE: sim.radiativetransfer.ebal_leaf_area_index = "
                               << ebal_leaf_area_index << ", LSM-MP's table value for land-use "
                                  "category " << ebal_vegetation_type << " at " << start
                               << (ebal_leaf_area_index_follows_date
                                   ? "; it follows the model date at every step "
                                     "(sim.radiativetransfer.ebal_leaf_area_index_follows_date).\n"
                                   : ", fixed for the run.\n");
            }
        }
    }
    if (ebal_soil_type_from_file && ebal_soil_type == 0) {
        amrex::Abort("sim.radiativetransfer.ebal_soil_type_from_file = true needs "
                     "sim.radiativetransfer.ebal_soil_type: it sets the soil of the water columns, "
                     "the water_budget_enabled and the rough_len, which the file's categories do not, "
                     "and the heat capacity unless "
                     "sim.radiativetransfer.ebal_heat_capacity_from_soil_water");
    }
    if (ebal_vegetation_type_from_file && ebal_vegetation_type == 0) {
        amrex::Abort("sim.radiativetransfer.ebal_vegetation_type_from_file = true needs "
                     "sim.radiativetransfer.ebal_vegetation_type: it sets the canopy_present fraction, "
                     "the leaf area index and the rough_len, which the file's categories "
                     "do not");
    }
    pp.query("radiativetransfer.ebal_sensible_default", ebal_sensible_default);
    pp.query("radiativetransfer.ebal_latent_default", ebal_latent_default);
    pp.query("radiativetransfer.ebal_ground_flux_default", ebal_ground_flux_default);
    pp.query("radiativetransfer.ebal_q_surface_default", ebal_q_surface_default);
    pp.query("radiativetransfer.ebal_t_deep_default", ebal_t_deep_default);
    pp.query("radiativetransfer.ebal_q_deep_default", ebal_q_deep_default);

    pp.query("radiativetransfer.ebal_diagnostic_enable", ebal_diagnostic_enable);

    if (ebal_diagnostic_enable && !ebal_enable) {
        ebal_enable = true;
    }

    pp.query("radiativetransfer.ebal_prognostic_enable", ebal_prognostic_enable);
    pp.query("radiativetransfer.ebal_surface_heat_capacity", ebal_surface_heat_capacity);
    pp.query("radiativetransfer.ebal_heat_capacity_from_soil_water", ebal_heat_capacity_from_soil_water);
    pp.query("radiativetransfer.ebal_moisture_c1_from_soil", ebal_moisture_c1_from_soil);
    pp.query("radiativetransfer.ebal_restore_timescale_s", ebal_restore_timescale_s);
    pp.query("radiativetransfer.ebal_moisture_layer_depth_m", ebal_moisture_layer_depth_m);
    pp.query("radiativetransfer.ebal_moisture_restore_timescale_s", ebal_moisture_restore_timescale_s);
    pp.query("radiativetransfer.ebal_prognostic_t_min_k", ebal_prognostic_t_min_k);
    pp.query("radiativetransfer.ebal_prognostic_t_max_k", ebal_prognostic_t_max_k);
    pp.query("radiativetransfer.ebal_prognostic_q_min", ebal_prognostic_q_min);
    pp.query("radiativetransfer.ebal_prognostic_q_max", ebal_prognostic_q_max);
    try {
        pp.query_enum_sloppy("radiativetransfer.ebal_precipitation_source",
                             ebal_precipitation_source, "_");
    } catch (...) {
        std::string value;
        pp.query("radiativetransfer.ebal_precipitation_source", value);
        amrex::Abort("sim.radiativetransfer.ebal_precipitation_source must be none or microphysics, "
                     "not '" + value + "'");
    }
    pp.query("radiativetransfer.ebal_soil_porosity", ebal_soil_porosity);
    pp.query("radiativetransfer.ebal_deep_prognostic_enable", ebal_deep_prognostic_enable);
    pp.query("radiativetransfer.ebal_deep_layer_depth_m", ebal_deep_layer_depth_m);
    pp.query("radiativetransfer.ebal_drainage_enable", ebal_drainage_enable);
    pp.query("radiativetransfer.ebal_drainage_coef_m", ebal_drainage_coef_m);
    pp.query("radiativetransfer.ebal_snow_enable", ebal_snow_enable);
    pp.query("radiativetransfer.ebal_snow_initial_swe_kg_m2", ebal_snow_initial_swe_kg_m2);
    pp.query("radiativetransfer.ebal_snow_albedo", ebal_snow_albedo);
    pp.query("radiativetransfer.ebal_snow_critical_swe_kg_m2", ebal_snow_critical_swe_kg_m2);
    pp.query("radiativetransfer.ebal_snow_roughness", ebal_snow_roughness);
    pp.query("radiativetransfer.ebal_snow_roughness_length_m", ebal_snow_roughness_length_m);
    pp.query("radiativetransfer.ebal_snow_ageing_enable", ebal_snow_ageing_enable);
    pp.query("radiativetransfer.ebal_snow_density_min_kg_m3", ebal_snow_density_min_kg_m3);
    pp.query("radiativetransfer.ebal_snow_density_max_kg_m3", ebal_snow_density_max_kg_m3);
    ebal_snow_initial_density_kg_m3 = ebal_snow_density_min_kg_m3;
    pp.query("radiativetransfer.ebal_snow_initial_density_kg_m3", ebal_snow_initial_density_kg_m3);
    pp.query("radiativetransfer.ebal_snow_albedo_min", ebal_snow_albedo_min);
    pp.query("radiativetransfer.ebal_snow_albedo_max", ebal_snow_albedo_max);
    pp.query("radiativetransfer.ebal_snow_refresh_swe_kg_m2", ebal_snow_refresh_swe_kg_m2);
    pp.query("radiativetransfer.ebal_snow_thermal_swe_kg_m2", ebal_snow_thermal_swe_kg_m2);
    pp.query("radiativetransfer.ebal_snow_canopy_masking", ebal_snow_canopy_masking);
    pp.query("radiativetransfer.ebal_soil_freezing_enable", ebal_soil_freezing_enable);
    if (ebal_soil_freezing_enable && ebal_soil_type_from_file) {
        amrex::Abort("sim.radiativetransfer.ebal_soil_freezing_enable = true cannot be used with "
                     "sim.radiativetransfer.ebal_soil_type_from_file = true: the soil ice uses one "
                     "pore_capped for the run (sim.radiativetransfer.ebal_soil_porosity or that of "
                     "sim.radiativetransfer.ebal_soil_type), not that of each column's soil type");
    }
    pp.query("radiativetransfer.ebal_soil_ice_surface_default", ebal_soil_ice_surface_default);
    pp.query("radiativetransfer.ebal_soil_ice_deep_default", ebal_soil_ice_deep_default);

    if (ebal_prognostic_enable && (!ebal_enable || !ebal_diagnostic_enable)) {
        if (amrex::ParallelDescriptor::IOProcessor()) {
            amrex::Print() << "NOTE: sim.radiativetransfer.ebal_prognostic_enable = true "
                              "also enables ebal_enable and "
                              "ebal_diagnostic_enable, which it depends on.\n";
        }
        ebal_enable = true;
        ebal_diagnostic_enable = true;
    }

    if (!std::isfinite(ebal_shortwave_flux_default)) ebal_shortwave_flux_default = 0.0;
    if (!std::isfinite(ebal_longwave_flux_default)) ebal_longwave_flux_default = 0.0;
    if (!std::isfinite(ebal_sensible_default)) ebal_sensible_default = 0.0;
    if (!std::isfinite(ebal_latent_default)) ebal_latent_default = 0.0;
    if (!std::isfinite(ebal_ground_flux_default)) ebal_ground_flux_default = 0.0;
    if (!std::isfinite(ebal_q_surface_default)) ebal_q_surface_default = 0.0;
    replace_nonpositive("ebal_t_deep_default", ebal_t_deep_default, 300.0);
    if (!std::isfinite(ebal_q_deep_default)) ebal_q_deep_default = 0.0;

    ebal_shortwave_flux_default = amrex::max(amrex::Real(-2000.0), amrex::min(amrex::Real(2000.0), ebal_shortwave_flux_default));
    ebal_longwave_flux_default = amrex::max(amrex::Real(-2000.0), amrex::min(amrex::Real(2000.0), ebal_longwave_flux_default));
    ebal_sensible_default = amrex::max(amrex::Real(-2000.0), amrex::min(amrex::Real(2000.0), ebal_sensible_default));
    ebal_latent_default = amrex::max(amrex::Real(-2000.0), amrex::min(amrex::Real(2000.0), ebal_latent_default));
    ebal_ground_flux_default = amrex::max(amrex::Real(-2000.0), amrex::min(amrex::Real(2000.0), ebal_ground_flux_default));
    ebal_q_surface_default = amrex::max(amrex::Real(0.0), amrex::min(amrex::Real(1.0), ebal_q_surface_default));
    ebal_q_deep_default = amrex::max(amrex::Real(0.0), amrex::min(amrex::Real(1.0), ebal_q_deep_default));

    if (ebal_surface_layer_uses_skin) {
        if (!ebal_prognostic_enable) {
            amrex::Abort("sim.radiativetransfer.ebal_surface_layer_uses_skin = true needs "
                         "sim.radiativetransfer.ebal_prognostic_enable = true: without it the "
                         "skin_surf temperature does not evolve");
        }
        if (ebal_turbulent_flux_source != EbalTurbulentFluxSource::SurfaceBoundary) {
            amrex::Abort("sim.radiativetransfer.ebal_surface_layer_uses_skin = true needs "
                         "sim.radiativetransfer.ebal_turbulent_flux_source = sfc_layer: the "
                         "balance must remove the heat flux the surface layer computes "
                         "from the skin_surf");
        }
    }

    if (ebal_init_skin_from_file && !ebal_prognostic_enable) {
        amrex::Abort("sim.radiativetransfer.ebal_init_skin_from_file = true needs "
                     "sim.radiativetransfer.ebal_prognostic_enable = true: without it the skin_surf "
                     "temperature is sim.water_skin_temp at every radiativetransfer step");
    }

    if (ebal_init_t_deep_from_file && !ebal_prognostic_enable) {
        amrex::Abort("sim.radiativetransfer.ebal_init_t_deep_from_file = true needs "
                     "sim.radiativetransfer.ebal_prognostic_enable = true: only the evolve_temp "
                     "skin_surf temperature restores toward the deep temperature");
    }

    if (ebal_init_soil_moisture_from_file && !ebal_prognostic_enable) {
        amrex::Abort("sim.radiativetransfer.ebal_init_soil_moisture_from_file = true needs "
                     "sim.radiativetransfer.ebal_prognostic_enable = true: without it the soil "
                     "water is sim.radiativetransfer.ebal_q_surface_default at every radiativetransfer step");
    }

    if (ebal_albedo_from_file && !ebal_prognostic_enable) {
        amrex::Abort("sim.radiativetransfer.ebal_albedo_from_file = true needs "
                     "sim.radiativetransfer.ebal_prognostic_enable = true: the mesoinput reader "
                     "keeps the file's shortwave_refl only for the evolve_temp balance");
    }
    if (ebal_emissivity_from_file && !ebal_prognostic_enable) {
        amrex::Abort("sim.radiativetransfer.ebal_emissivity_from_file = true needs "
                     "sim.radiativetransfer.ebal_prognostic_enable = true: the mesoinput reader "
                     "keeps the file's emit_factor only for the evolve_temp balance");
    }
    if (ebal_albedo_from_file && surface_albedo_shortwave_diffuse >= 0.0) {
        amrex::Abort("sim.radiativetransfer.surface_albedo_shortwave_diffuse cannot be given with "
                     "sim.radiativetransfer.ebal_albedo_from_file = true: the file holds one "
                     "broadband shortwave_refl for the direct and the face_diffuse_flux beam");
    }

    if (ebal_surface_layer_uses_moisture ||
        pp.contains("radiativetransfer.ebal_soil_moisture_wilting") ||
        (pp.contains("radiativetransfer.ebal_soil_moisture_field_capacity") && !ebal_drainage_enable)) {
        if (!(std::isfinite(ebal_soil_moisture_wilting) && std::isfinite(ebal_soil_moisture_field_capacity) &&
              ebal_soil_moisture_wilting >= 0.0 && ebal_soil_moisture_wilting < ebal_soil_moisture_field_capacity &&
              ebal_soil_moisture_field_capacity <= 1.0)) {
            amrex::Abort("sim.radiativetransfer.ebal_soil_moisture_wilting and ebal_soil_moisture_field_capacity must "
                         "satisfy 0 <= wilt_mois_ref < fc <= 1 (volumetric water contents); got wilt_mois_ref = " +
                         std::to_string(ebal_soil_moisture_wilting) + ", fc = " +
                         std::to_string(ebal_soil_moisture_field_capacity));
        }
    } else if (ebal_drainage_enable) {
        if (!(std::isfinite(ebal_soil_moisture_field_capacity) && ebal_soil_moisture_field_capacity > 0.0 &&
              ebal_soil_moisture_field_capacity <= 1.0)) {
            amrex::Abort("sim.radiativetransfer.ebal_soil_moisture_field_capacity must be in (0, 1] with "
                         "ebal_drainage_enable (a volumetric water content); got " +
                         std::to_string(ebal_soil_moisture_field_capacity));
        }
    }
    if (!ebal_surface_layer_uses_moisture &&
        pp.contains("radiativetransfer.ebal_soil_moisture_wilting")) {
        amrex::Abort("sim.radiativetransfer.ebal_soil_moisture_wilting is used only with "
                     "sim.radiativetransfer.ebal_surface_layer_uses_moisture = true");
    }
    if (!ebal_surface_layer_uses_moisture && !ebal_drainage_enable &&
        pp.contains("radiativetransfer.ebal_soil_moisture_field_capacity")) {
        amrex::Abort("sim.radiativetransfer.ebal_soil_moisture_field_capacity is used only with "
                     "sim.radiativetransfer.ebal_surface_layer_uses_moisture = true or "
                     "sim.radiativetransfer.ebal_drainage_enable = true");
    }
    if (ebal_vegetation_type == 0 &&
        (pp.contains("radiativetransfer.ebal_vegetation_fraction") ||
         pp.contains("radiativetransfer.ebal_leaf_area_index"))) {
        amrex::Abort("sim.radiativetransfer.ebal_vegetation_fraction and ebal_leaf_area_index are used "
                     "only with sim.radiativetransfer.ebal_vegetation_type");
    }
    if (ebal_leaf_area_index_follows_date) {
        const std::string key = "sim.radiativetransfer.ebal_leaf_area_index_follows_date = true";
        if (ebal_vegetation_type == 0) {
            amrex::Abort(key + " needs sim.radiativetransfer.ebal_vegetation_type (the leaf area index "
                         "comes from its LSM-MP category)");
        }
    }

    if (ebal_surface_layer_uses_moisture) {
        if (!ebal_surface_layer_uses_skin) {
            amrex::Abort("sim.radiativetransfer.ebal_surface_layer_uses_moisture = true needs "
                         "sim.radiativetransfer.ebal_surface_layer_uses_skin = true: the surface "
                         "mixing ratio is the saturation value at the balance's skin_surf "
                         "temperature");
        }
        if (!ebal_init_soil_moisture_from_file &&
            ebal_q_surface_default <= ebal_soil_moisture_wilting &&
            amrex::ParallelDescriptor::IOProcessor()) {
            amrex::Print() << "NOTE: sim.radiativetransfer.ebal_surface_layer_uses_moisture: the soil "
                              "starts at or below the wilting point (ebal_q_surface_default = "
                           << ebal_q_surface_default << ", ebal_soil_moisture_wilting = "
                           << ebal_soil_moisture_wilting << "), so its soil-water factor is zero: "
                           << (ebal_soil_type != 0
                               ? "no transpiration, and the bare soil's pore air is nearly "
                                 "dry (LSM-MP's relative humidity exp(psi g / (R_v T))), so it "
                                 "hardly evaporates and may take up vap_transfer."
                               : "no evap_total at all.")
                           << " Set ebal_q_surface_default (and ebal_q_deep_default, which q_s "
                              "restores to) to the soil's water content if that is not meant.\n";
        }
        if (!ebal_init_soil_moisture_from_file &&
            ebal_q_deep_default < ebal_soil_moisture_wilting &&
            amrex::ParallelDescriptor::IOProcessor()) {
            amrex::Print() << "NOTE: sim.radiativetransfer.ebal_surface_layer_uses_moisture: "
                              "ebal_q_deep_default = " << ebal_q_deep_default
                           << " is below the wilting point (" << ebal_soil_moisture_wilting
                           << "), and q_s restores toward it over ebal_moisture_restore_timescale_s"
                              " (" << ebal_moisture_restore_timescale_s << " s), drying the soil."
                              " Set ebal_q_deep_default to the deep soil's water content if that "
                              "is not meant.\n";
        }
    }

    if (ebal_prognostic_enable && ebal_ground_flux_default != 0.0 &&
        amrex::ParallelDescriptor::IOProcessor()) {
        amrex::Print() << "WARNING: sim.radiativetransfer.ebal_ground_flux_default = " << ebal_ground_flux_default
                       << " with ebal_prognostic_enable: the force-restore term already "
                          "carries the ground heat flux, so this counts it twice.\n";
    }


    auto demand_positive = [] (const char* name, amrex::Real value) {
        if (!(std::isfinite(value) && value > 0.0)) {
            amrex::Abort(std::string("sim.radiativetransfer.") + name + " must be > 0; got " +
                         std::to_string(value));
        }
    };
    demand_positive("ebal_surface_heat_capacity", ebal_surface_heat_capacity);
    demand_positive("ebal_restore_timescale_s", ebal_restore_timescale_s);
    demand_positive("ebal_moisture_layer_depth_m", ebal_moisture_layer_depth_m);
    demand_positive("ebal_moisture_restore_timescale_s", ebal_moisture_restore_timescale_s);

    if (ebal_surface_layer_uses_skin && ebal_soil_type != 0) {
        const LandVegetationParams* veg = (ebal_vegetation_type != 0)
                                          ? vegetation_category_params(ebal_vegetation_type) : nullptr;
        const amrex::Real vegetated_area_fraction = veg ? ebal_vegetation_fraction : amrex::Real(0.0);
        ebal_land_roughness = vegetated_area_fraction * (veg ? veg->z0 : amrex::Real(0.0)) +
                             (amrex::Real(1.0) - vegetated_area_fraction) * land_soil_roughness;
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ebal_land_roughness > 0.0,
            "sim.radiativetransfer.seb_*: the land rough_len from LSM-MP's tables is not positive");
    }

    if (ebal_moisture_c1_from_soil) {
        const std::string key = "sim.radiativetransfer.ebal_moisture_c1_from_soil = true";
        if (!ebal_prognostic_enable) {
            amrex::Abort(key + " needs sim.radiativetransfer.ebal_prognostic_enable = true");
        }
        if (ebal_soil_type == 0) {
            amrex::Abort(key + " needs sim.radiativetransfer.ebal_soil_type (C1sat, the pore_capped, wilting "
                         "point and b come from its category)");
        }
        if (!(ebal_soil_class_curve_sat(ebal_soil_type) > 0.0)) {
            amrex::Abort(key + ": sim.radiativetransfer.ebal_soil_type = " + std::to_string(ebal_soil_type) +
                         " has no texture in Noilhan and Planton (1989), Table 2; use 1-4 or "
                         "6-12");
        }
        if (ebal_soil_freezing_enable) {
            amrex::Abort(key + " cannot be used with sim.radiativetransfer.ebal_soil_freezing_enable = "
                         "true: Eq. (19) of Noilhan and Planton (1989) covers liquid_distribution soil "
                         "water only");
        }
        const LandSoilParams* soil = soil_category_params(ebal_soil_type);
        if (amrex::ParallelDescriptor::IOProcessor()) {
            amrex::Print() << "NOTE: " << key << ": the bare-soil evap_total and the rainfall_src "
                           << "enter each land column's surface water through C1 of its soil "
                           << "(LSM-MP soil category " << ebal_soil_type << "), integrated over "
                           << "each step";
            if (!ebal_init_soil_moisture_from_file) {
                amrex::Print() << "; at ebal_q_surface_default = " << ebal_q_surface_default << " C1 = "
                               << ebal_surface_moisture_curve(ebal_q_surface_default, soil->max_soil_water,
                                                          soil->soil_wilt_limit, soil->bb,
                                                          ebal_soil_class_curve_sat(ebal_soil_type),
                                                          ebal_moisture_layer_depth_m);
            }
            amrex::Print() << " (C1 = 1 without the option)"
                           << (ebal_soil_type_from_file
                               ? "; land columns of a category without a Table 2 texture "
                                 "keep C1 = 1.\n"
                               : ".\n");
        }
    }

    if (ebal_heat_capacity_from_soil_water) {
        const std::string key = "sim.radiativetransfer.ebal_heat_capacity_from_soil_water = true";
        if (!ebal_prognostic_enable) {
            amrex::Abort(key + " needs sim.radiativetransfer.ebal_prognostic_enable = true");
        }
        if (ebal_soil_type == 0) {
            amrex::Abort(key + " needs sim.radiativetransfer.ebal_soil_type (the soil's heat capacity and "
                         "conductivity come from its LSM-MP category)");
        }
        if (!ebal_deep_prognostic_enable) {
            amrex::Abort(key + " needs sim.radiativetransfer.ebal_deep_prognostic_enable = true (the heat "
                         "capacity follows the deep water q_subsoil, which is constant without it)");
        }
        if (pp.contains("radiativetransfer.ebal_surface_heat_capacity")) {
            amrex::Abort(key + " forms the surface heat capacity of each column: do not give "
                         "sim.radiativetransfer.ebal_surface_heat_capacity as well");
        }
        if (ebal_snow_enable) {
            amrex::Abort(key + " cannot be used with sim.radiativetransfer.ebal_snow_enable = true: the "
                         "snowfall_src layer takes one surface heat capacity for the run");
        }
        if (ebal_soil_freezing_enable) {
            amrex::Abort(key + " cannot be used with sim.radiativetransfer.ebal_soil_freezing_enable = "
                         "true: the soil ice takes one surface heat capacity for the run");
        }
    }

    if (ebal_prognostic_enable && ebal_soil_type != 0 && ebal_heat_capacity_from_soil_water) {
        const LandSoilParams* soil = soil_category_params(ebal_soil_type);
        if (amrex::ParallelDescriptor::IOProcessor()) {
            amrex::Print() << "NOTE: sim.radiativetransfer.ebal_heat_capacity_from_soil_water = "
                           << "true: each land column takes its surface heat capacity at every "
                           << "step from its soil and its deep water; LSM-MP soil category "
                           << ebal_soil_type << " at ebal_q_deep_default = " << ebal_q_deep_default
                           << " gives "
                           << ebal_soil_surface_heat_capacity(ebal_q_deep_default, soil->max_soil_water,
                                                             soil->quartz_frac, land_soil_heat_capacity,
                                                             ebal_restore_timescale_s)
                           << " J/m^2/K over " << ebal_restore_timescale_s << " s"
                           << (ebal_init_soil_moisture_from_file
                               ? " (land columns that start from the file's soil water differ).\n"
                               : ".\n");
        }
    } else if (ebal_prognostic_enable && ebal_soil_type != 0) {
        const LandSoilParams* soil = soil_category_params(ebal_soil_type);
        const amrex::Real pottemp = amrex::min(ebal_q_surface_default, soil->max_soil_water);
        const amrex::Real c = ebal_soil_heat_capacity(pottemp, soil->max_soil_water, land_soil_heat_capacity);
        const amrex::Real lambda = ebal_soil_thermal_conductivity(pottemp, soil->max_soil_water, soil->quartz_frac);
        const amrex::Real derived = ebal_relax_heat_capacity(lambda, c, ebal_restore_timescale_s);
        const bool given = pp.contains("radiativetransfer.ebal_surface_heat_capacity");
        if (!given) { ebal_surface_heat_capacity = derived; }
        if (amrex::ParallelDescriptor::IOProcessor()) {
            amrex::Print() << "NOTE: sim.radiativetransfer.ebal_surface_heat_capacity = "
                           << ebal_surface_heat_capacity << " J/m^2/K"
                           << (given ? " as given; LSM-MP soil category " :
                                       ", from LSM-MP soil category ")
                           << ebal_soil_type << " at a water content of " << pottemp
                           << " (heat capacity " << c << " J/m^3/K, conductivity " << lambda
                           << " W/m/K) over " << ebal_restore_timescale_s << " s"
                           << (given ? " gives " + std::to_string(derived) : std::string())
                           << ".\n";
        }
    }

    if (ebal_prognostic_enable) {
        if (!(std::isfinite(ebal_prognostic_t_min_k) && std::isfinite(ebal_prognostic_t_max_k) &&
              ebal_prognostic_t_min_k > amrex::Real(0.0) &&
              ebal_prognostic_t_min_k < ebal_prognostic_t_max_k)) {
            amrex::Abort("sim.radiativetransfer.ebal_prognostic_t_min_k and ebal_prognostic_t_max_k "
                         "must satisfy 0 < t_min_k < t_max_k [K]; got t_min_k = " +
                         std::to_string(ebal_prognostic_t_min_k) + ", t_max_k = " +
                         std::to_string(ebal_prognostic_t_max_k));
        }
    } else {
        if (!std::isfinite(ebal_prognostic_t_min_k)) ebal_prognostic_t_min_k = 200.0;
        if (!std::isfinite(ebal_prognostic_t_max_k)) ebal_prognostic_t_max_k = 340.0;
        if (ebal_prognostic_t_min_k > ebal_prognostic_t_max_k) {
            amrex::Real tmp = ebal_prognostic_t_min_k;
            ebal_prognostic_t_min_k = ebal_prognostic_t_max_k;
            ebal_prognostic_t_max_k = tmp;
        }
    }

    if (!std::isfinite(ebal_prognostic_q_min)) ebal_prognostic_q_min = 0.0;
    if (!std::isfinite(ebal_prognostic_q_max)) ebal_prognostic_q_max = 1.0;
    ebal_prognostic_q_min = amrex::max(amrex::Real(0.0), amrex::min(amrex::Real(1.0), ebal_prognostic_q_min));
    ebal_prognostic_q_max = amrex::max(amrex::Real(0.0), amrex::min(amrex::Real(1.0), ebal_prognostic_q_max));
    if (ebal_prognostic_q_min > ebal_prognostic_q_max) {
        amrex::Real tmp = ebal_prognostic_q_min;
        ebal_prognostic_q_min = ebal_prognostic_q_max;
        ebal_prognostic_q_max = tmp;
    }

    check_ebal_hydrology(pp);
    check_ebal_snow(pp);
    check_ebal_soil_freezing(pp);
  }

  void read_correlated_k_ground_params (amrex::ParmParse& pp)
  {
    if (!pp.query("water_skin_temp", water_skin_temp)) {
      amrex::Abort("sim.radiation_model = CORRELATED_K with the force-restore ground "
                   "(sim.radiativetransfer.seb_*) needs sim.water_skin_temp, the ground's starting skin_surf "
                   "temperature [K].");
    }
    pp.query("radiation_ref_latitude", radiation_ref_latitude);
    if (!std::isfinite(radiation_ref_latitude) || radiation_ref_latitude < -90.0 || radiation_ref_latitude > 90.0) {
      amrex::Abort("sim.radiation_ref_latitude = " + std::to_string(radiation_ref_latitude) + " must lie in [-90, 90] degrees.");
    }
    pp.query("radiativetransfer.diagnostic_stdout_enable", diagnostic_stdout_enable);
    if (!std::isfinite(water_skin_temp) || water_skin_temp <= 0.0) {
      amrex::Abort("sim.water_skin_temp = " + std::to_string(water_skin_temp) + " must be a positive temperature [K].");
    }
    pp.query("radiativetransfer.surface_albedo_shortwave", surface_albedo_shortwave);
    if (!std::isfinite(surface_albedo_shortwave) || surface_albedo_shortwave < 0.0 || surface_albedo_shortwave > 1.0) {
      amrex::Abort("sim.radiativetransfer.surface_albedo_shortwave = " + std::to_string(surface_albedo_shortwave) +
                   " must lie in [0, 1].");
    }
    pp.query("radiativetransfer.surface_emissivity_longwave", surface_emissivity_longwave);
    if (!std::isfinite(surface_emissivity_longwave) || surface_emissivity_longwave < 0.0 || surface_emissivity_longwave > 1.0) {
      amrex::Abort("sim.radiativetransfer.surface_emissivity_longwave = " + std::to_string(surface_emissivity_longwave) +
                   " must lie in [0, 1].");
    }
    if (pp.contains("radiativetransfer.surface_albedo_shortwave_diffuse")) {
      amrex::Abort("sim.radiativetransfer.surface_albedo_shortwave_diffuse cannot be used with sim.radiation_model "
                   "= CORRELATED_K: the ground takes sim.radiativetransfer.surface_albedo_shortwave for the direct and "
                   "the face_diffuse_flux sw_flux.");
    }
  }

  void check_ebal_hydrology (amrex::ParmParse& pp)
  {
      const bool rainfall_src = ebal_precipitation_source != EbalPrecipitationSource::None;
      const bool water_budget_enabled = rainfall_src || ebal_deep_prognostic_enable;
      if ((water_budget_enabled || ebal_drainage_enable) && !ebal_prognostic_enable) {
          amrex::Abort("sim.radiativetransfer.ebal_precipitation_source, ebal_deep_prognostic_enable and "
                       "ebal_drainage_enable need sim.radiativetransfer.ebal_prognostic_enable = true: "
                       "they act on the force-restore state");
      }
      if (ebal_drainage_enable && !ebal_deep_prognostic_enable) {
          amrex::Abort("sim.radiativetransfer.ebal_drainage_enable needs "
                       "sim.radiativetransfer.ebal_deep_prognostic_enable = true: the percolation leaves "
                       "the bottom of the deep soil column (Mahfouf and Noilhan 1996, Eq. 4)");
      }
      if (pp.contains("radiativetransfer.ebal_deep_layer_depth_m") && !ebal_deep_prognostic_enable &&
          !ebal_init_soil_moisture_from_file) {
          amrex::Abort("sim.radiativetransfer.ebal_deep_layer_depth_m is used only with "
                       "sim.radiativetransfer.ebal_deep_prognostic_enable = true or "
                       "sim.radiativetransfer.ebal_init_soil_moisture_from_file = true");
      }
      if ((ebal_deep_prognostic_enable || ebal_init_soil_moisture_from_file) &&
          !(std::isfinite(ebal_deep_layer_depth_m) &&
            ebal_deep_layer_depth_m > ebal_moisture_layer_depth_m)) {
          amrex::Abort("sim.radiativetransfer.ebal_deep_layer_depth_m must be deeper than "
                       "ebal_moisture_layer_depth_m (" + std::to_string(ebal_moisture_layer_depth_m) +
                       " m): the column contains the surface layer; got " +
                       std::to_string(ebal_deep_layer_depth_m));
      }
      if (pp.contains("radiativetransfer.ebal_drainage_coef_m") && !ebal_drainage_enable) {
          amrex::Abort("sim.radiativetransfer.ebal_drainage_coef_m is used only with "
                       "sim.radiativetransfer.ebal_drainage_enable = true");
      }
      if (pp.contains("radiativetransfer.ebal_soil_porosity") && !water_budget_enabled) {
          amrex::Abort("sim.radiativetransfer.ebal_soil_porosity is used only with "
                       "sim.radiativetransfer.ebal_precipitation_source = microphysics or "
                       "sim.radiativetransfer.ebal_deep_prognostic_enable = true");
      }
      if (!water_budget_enabled) { return; }

      if (ebal_drainage_enable && ebal_soil_type == 0 &&
          !pp.contains("radiativetransfer.ebal_soil_moisture_field_capacity")) {
          amrex::Abort("sim.radiativetransfer.ebal_drainage_enable needs a field capacity: give "
                       "sim.radiativetransfer.ebal_soil_moisture_field_capacity or sim.radiativetransfer.ebal_soil_type");
      }
      if (ebal_drainage_enable &&
          !(std::isfinite(ebal_drainage_coef_m) && ebal_drainage_coef_m > 0.0)) {
          amrex::Abort("sim.radiativetransfer.ebal_drainage_coef_m must be given and > 0 with "
                       "ebal_drainage_enable (Mahfouf and Noilhan 1996, Table 1: 0.098 m for "
                       "silty clay_percent loam to 1.705 m for sand_percent); got " +
                       std::to_string(ebal_drainage_coef_m));
      }

      if (ebal_soil_type != 0) {
          if (pp.contains("radiativetransfer.ebal_soil_porosity")) {
              amrex::Abort("sim.radiativetransfer.ebal_soil_type sets the pore_capped (LSM-MP's MAXSMC); "
                           "do not also give sim.radiativetransfer.ebal_soil_porosity");
          }
          ebal_soil_porosity = soil_category_params(ebal_soil_type)->max_soil_water;
      } else if (!pp.contains("radiativetransfer.ebal_soil_porosity")) {
          amrex::Abort("sim.radiativetransfer.ebal_precipitation_source = microphysics and "
                       "ebal_deep_prognostic_enable need a pore_capped: give "
                       "sim.radiativetransfer.ebal_soil_porosity or sim.radiativetransfer.ebal_soil_type");
      }
      if (!(std::isfinite(ebal_soil_porosity) && ebal_soil_porosity > 0.0 &&
            ebal_soil_porosity <= 1.0)) {
          amrex::Abort("sim.radiativetransfer.ebal_soil_porosity must be in (0, 1]; got " +
                       std::to_string(ebal_soil_porosity));
      }
      if (ebal_drainage_enable && !(ebal_soil_moisture_field_capacity < ebal_soil_porosity)) {
          amrex::Abort("sim.radiativetransfer.ebal_soil_moisture_field_capacity (" + std::to_string(ebal_soil_moisture_field_capacity) +
                       ") must be below sim.radiativetransfer.ebal_soil_porosity (" +
                       std::to_string(ebal_soil_porosity) + ")");
      }
      if (ebal_q_surface_default > ebal_soil_porosity ||
          (ebal_deep_prognostic_enable && ebal_q_deep_default > ebal_soil_porosity)) {
          amrex::Abort("sim.radiativetransfer.ebal_q_surface_default (" + std::to_string(ebal_q_surface_default) +
                       ") and, with ebal_deep_prognostic_enable, ebal_q_deep_default (" +
                       std::to_string(ebal_q_deep_default) + ") must not exceed "
                       "sim.radiativetransfer.ebal_soil_porosity (" + std::to_string(ebal_soil_porosity) +
                       "): water above it runs off");
      }
      if (ebal_precipitation_source == EbalPrecipitationSource::Microphysics &&
          ebal_prognostic_q_max < ebal_soil_porosity) {
          amrex::Abort("sim.radiativetransfer.ebal_prognostic_q_max (" + std::to_string(ebal_prognostic_q_max) +
                       ") must be at or above sim.radiativetransfer.ebal_soil_porosity (" +
                       std::to_string(ebal_soil_porosity) + ") with ebal_precipitation_source = "
                       "microphysics: a lower cap would remove rainfall_src without counting it as overland_flow");
      }
  }

  void check_ebal_snow (amrex::ParmParse& pp)
  {
      if (!ebal_snow_enable) {
          for (const char* name : {"ebal_snow_initial_swe_kg_m2", "ebal_snow_albedo",
                                   "ebal_snow_critical_swe_kg_m2", "ebal_snow_roughness",
                                   "ebal_snow_roughness_length_m", "ebal_snow_ageing_enable",
                                   "ebal_snow_density_min_kg_m3", "ebal_snow_density_max_kg_m3",
                                   "ebal_snow_initial_density_kg_m3", "ebal_snow_albedo_min",
                                   "ebal_snow_albedo_max", "ebal_snow_refresh_swe_kg_m2",
                                   "ebal_snow_thermal_swe_kg_m2", "ebal_snow_canopy_masking"}) {
              if (pp.contains((std::string("radiativetransfer.") + name).c_str())) {
                  amrex::Abort(std::string("sim.radiativetransfer.") + name + " is used only with "
                               "sim.radiativetransfer.ebal_snow_enable = true");
              }
          }
          return;
      }
      if (!ebal_snow_roughness && pp.contains("radiativetransfer.ebal_snow_roughness_length_m")) {
          amrex::Abort("sim.radiativetransfer.ebal_snow_roughness_length_m is used only with "
                       "sim.radiativetransfer.ebal_snow_roughness = true");
      }
      if (!(std::isfinite(ebal_snow_roughness_length_m) && ebal_snow_roughness_length_m > 0.0)) {
          amrex::Abort("sim.radiativetransfer.ebal_snow_roughness_length_m must be finite and > 0; got " +
                       std::to_string(ebal_snow_roughness_length_m));
      }
      if (!ebal_prognostic_enable) {
          amrex::Abort("sim.radiativetransfer.ebal_snow_enable needs "
                       "sim.radiativetransfer.ebal_prognostic_enable = true: the snowfall_src acts on the "
                       "force-restore surface temperature");
      }
      if (ebal_precipitation_source != EbalPrecipitationSource::Microphysics) {
          amrex::Abort("sim.radiativetransfer.ebal_snow_enable needs "
                       "sim.radiativetransfer.ebal_precipitation_source = microphysics: the snow_input "
                       "comes from the microphysics and the thaw_mass water goes to the soil as rainfall_src");
      }
      if (!ebal_use_radiation_fluxes) {
          amrex::Abort("sim.radiativetransfer.ebal_snow_enable needs "
                       "sim.radiativetransfer.ebal_use_radiation_fluxes = true: the snowfall_src acts on the "
                       "balance through the surface shortwave_refl of the radiativetransfer");
      }
      if (surface_albedo_shortwave_diffuse >= 0.0) {
          amrex::Abort("sim.radiativetransfer.surface_albedo_shortwave_diffuse cannot be given with "
                       "sim.radiativetransfer.ebal_snow_enable = true: the snowfall_src sets one broadband "
                       "shortwave_refl for the direct and the face_diffuse_flux beam");
      }
      if (ebal_prognostic_t_min_k > amrex::Real(273.16)) {
          amrex::Abort("sim.radiativetransfer.ebal_prognostic_t_min_k (" +
                       std::to_string(ebal_prognostic_t_min_k) + ") must be at or below 273.16 "
                       "with sim.radiativetransfer.ebal_snow_enable = true: the is_melting snowfall_src holds the "
                       "surface at 273.16 K");
      }
      if (!(std::isfinite(ebal_snow_initial_swe_kg_m2) && ebal_snow_initial_swe_kg_m2 >= 0.0)) {
          amrex::Abort("sim.radiativetransfer.ebal_snow_initial_swe_kg_m2 must be finite and >= 0; got " +
                       std::to_string(ebal_snow_initial_swe_kg_m2));
      }
      if (!(ebal_snow_albedo >= 0.0 && ebal_snow_albedo <= 1.0)) {
          amrex::Abort("sim.radiativetransfer.ebal_snow_albedo must be in [0, 1]; got " +
                       std::to_string(ebal_snow_albedo));
      }
      if (!(std::isfinite(ebal_snow_critical_swe_kg_m2) && ebal_snow_critical_swe_kg_m2 > 0.0)) {
          amrex::Abort("sim.radiativetransfer.ebal_snow_critical_swe_kg_m2 must be finite and > 0; got " +
                       std::to_string(ebal_snow_critical_swe_kg_m2));
      }
      check_ebal_snow_ageing(pp);
  }

  void check_ebal_snow_ageing (amrex::ParmParse& pp)
  {
      if (!ebal_snow_ageing_enable) {
          for (const char* name : {"ebal_snow_density_min_kg_m3", "ebal_snow_density_max_kg_m3",
                                   "ebal_snow_initial_density_kg_m3", "ebal_snow_albedo_min",
                                   "ebal_snow_albedo_max", "ebal_snow_refresh_swe_kg_m2",
                                   "ebal_snow_thermal_swe_kg_m2", "ebal_snow_canopy_masking"}) {
              if (pp.contains((std::string("radiativetransfer.") + name).c_str())) {
                  amrex::Abort(std::string("sim.radiativetransfer.") + name + " is used only with "
                               "sim.radiativetransfer.ebal_snow_ageing_enable = true");
              }
          }
          return;
      }
      if (!(std::isfinite(ebal_snow_density_min_kg_m3) && ebal_snow_density_min_kg_m3 > 0.0)) {
          amrex::Abort("sim.radiativetransfer.ebal_snow_density_min_kg_m3 must be finite and > 0; got " +
                       std::to_string(ebal_snow_density_min_kg_m3));
      }
      if (!(ebal_snow_density_max_kg_m3 > ebal_snow_density_min_kg_m3 &&
            ebal_snow_density_max_kg_m3 <= 900.0)) {
          amrex::Abort("sim.radiativetransfer.ebal_snow_density_max_kg_m3 must be above "
                       "sim.radiativetransfer.ebal_snow_density_min_kg_m3 (" +
                       std::to_string(ebal_snow_density_min_kg_m3) + ") and at most 900; got " +
                       std::to_string(ebal_snow_density_max_kg_m3));
      }
      if (!(ebal_snow_initial_density_kg_m3 >= ebal_snow_density_min_kg_m3 &&
            ebal_snow_initial_density_kg_m3 <= ebal_snow_density_max_kg_m3)) {
          amrex::Abort("sim.radiativetransfer.ebal_snow_initial_density_kg_m3 must be in "
                       "[ebal_snow_density_min_kg_m3, ebal_snow_density_max_kg_m3] = [" +
                       std::to_string(ebal_snow_density_min_kg_m3) + ", " +
                       std::to_string(ebal_snow_density_max_kg_m3) + "]; got " +
                       std::to_string(ebal_snow_initial_density_kg_m3));
      }
      std::string restart_atmsim, restart_mesh_path;
      pp.query("restart", restart_atmsim);
      amrex::ParmParse("amr").query("restart", restart_mesh_path);
      const bool restart_requested = !restart_atmsim.empty() || !restart_mesh_path.empty();
      if (pp.contains("radiativetransfer.ebal_snow_initial_density_kg_m3") &&
          !(ebal_snow_initial_swe_kg_m2 > 0.0) && !restart_requested) {
          amrex::Abort("sim.radiativetransfer.ebal_snow_initial_density_kg_m3 is used only with "
                       "sim.radiativetransfer.ebal_snow_initial_swe_kg_m2 > 0 or on a restart: a run that starts without "
                       "snowfall_src has no snowfall_src to give a density to");
      }
      if (!(ebal_snow_albedo_min >= 0.0 && ebal_snow_albedo_min < 1.0)) {
          amrex::Abort("sim.radiativetransfer.ebal_snow_albedo_min must be in [0, 1); got " +
                       std::to_string(ebal_snow_albedo_min));
      }
      if (!(ebal_snow_albedo_max > ebal_snow_albedo_min && ebal_snow_albedo_max <= 1.0)) {
          amrex::Abort("sim.radiativetransfer.ebal_snow_albedo_max must be in "
                       "(ebal_snow_albedo_min, 1] with sim.radiativetransfer.ebal_snow_albedo_min = " +
                       std::to_string(ebal_snow_albedo_min) + "; got " +
                       std::to_string(ebal_snow_albedo_max));
      }
      if (!(ebal_snow_albedo >= ebal_snow_albedo_min && ebal_snow_albedo <= ebal_snow_albedo_max)) {
          amrex::Abort("sim.radiativetransfer.ebal_snow_albedo, the snowfall_src shortwave_refl at the start with "
                       "sim.radiativetransfer.ebal_snow_ageing_enable = true, must be in "
                       "[ebal_snow_albedo_min, ebal_snow_albedo_max] = [" +
                       std::to_string(ebal_snow_albedo_min) + ", " +
                       std::to_string(ebal_snow_albedo_max) + "]; got " +
                       std::to_string(ebal_snow_albedo));
      }
      if (!(std::isfinite(ebal_snow_refresh_swe_kg_m2) &&
            ebal_snow_refresh_swe_kg_m2 > 0.0)) {
          amrex::Abort("sim.radiativetransfer.ebal_snow_refresh_swe_kg_m2 must be finite and > 0; got " +
                       std::to_string(ebal_snow_refresh_swe_kg_m2));
      }
      if (!(std::isfinite(ebal_snow_thermal_swe_kg_m2) && ebal_snow_thermal_swe_kg_m2 > 0.0)) {
          amrex::Abort("sim.radiativetransfer.ebal_snow_thermal_swe_kg_m2 must be finite and > 0; got " +
                       std::to_string(ebal_snow_thermal_swe_kg_m2));
      }
      if (ebal_snow_canopy_masking && !ebal_deep_prognostic_enable) {
          amrex::Abort("sim.radiativetransfer.ebal_snow_canopy_masking = true needs "
                       "sim.radiativetransfer.ebal_deep_prognostic_enable = true: the snowfall_src under the "
                       "canopy_params thawing at the deep temperature (Douville et al. 1995, Eq. 23), "
                       "which is held at ebal_t_deep_default without the deep reservoir");
      }
      if (ebal_snow_canopy_masking && ebal_vegetation_type == 0) {
          amrex::Abort("sim.radiativetransfer.ebal_snow_canopy_masking = true needs "
                       "sim.radiativetransfer.ebal_vegetation_type: without it the surface has no "
                       "canopy_params to mask the snowfall_src");
      }
  }

  void check_ebal_soil_freezing (amrex::ParmParse& pp)
  {
      if (!ebal_soil_freezing_enable) {
          for (const char* name : {"ebal_soil_ice_surface_default", "ebal_soil_ice_deep_default"}) {
              if (pp.contains((std::string("radiativetransfer.") + name).c_str())) {
                  amrex::Abort(std::string("sim.radiativetransfer.") + name + " is used only with "
                               "sim.radiativetransfer.ebal_soil_freezing_enable = true");
              }
          }
          return;
      }
      const amrex::Real min_water_fraction = amrex::Real(0.01);
      const amrex::Real t_f = amrex::Real(273.16);
      if (!ebal_deep_prognostic_enable) {
          amrex::Abort("sim.radiativetransfer.ebal_soil_freezing_enable needs "
                       "sim.radiativetransfer.ebal_deep_prognostic_enable = true: the deep ice takes "
                       "its water from the deep reservoir and its latent heat changes the "
                       "deep temperature (Boone et al. 2000, Eqs. 2, 5 and 7)");
      }
      if (!(ebal_soil_porosity > min_water_fraction)) {
          amrex::Abort("sim.radiativetransfer.ebal_soil_porosity (" + std::to_string(ebal_soil_porosity) +
                       ") must be above 0.01 with sim.radiativetransfer.ebal_soil_freezing_enable = "
                       "true: 0.01 is the liquid_distribution water that never freezes");
      }
      if (ebal_prognostic_t_min_k > t_f) {
          amrex::Abort("sim.radiativetransfer.ebal_prognostic_t_min_k (" +
                       std::to_string(ebal_prognostic_t_min_k) + ") must be at or below 273.16 "
                       "with sim.radiativetransfer.ebal_soil_freezing_enable = true: is_melting soil ice "
                       "cools the surface toward 273.16 K");
      }
      if (ebal_prognostic_t_max_k < t_f) {
          amrex::Abort("sim.radiativetransfer.ebal_prognostic_t_max_k (" +
                       std::to_string(ebal_prognostic_t_max_k) + ") must be at or above 273.16 "
                       "with sim.radiativetransfer.ebal_soil_freezing_enable = true: freezing soil "
                       "water warms the surface toward 273.16 K");
      }
      if (ebal_prognostic_q_min > min_water_fraction) {
          amrex::Abort("sim.radiativetransfer.ebal_prognostic_q_min (" +
                       std::to_string(ebal_prognostic_q_min) + ") must be at or below 0.01 "
                       "with sim.radiativetransfer.ebal_soil_freezing_enable = true: freezing takes "
                       "the liquid_distribution water down to 0.01");
      }
      if (ebal_prognostic_q_max < ebal_soil_porosity) {
          amrex::Abort("sim.radiativetransfer.ebal_prognostic_q_max (" +
                       std::to_string(ebal_prognostic_q_max) + ") must be at or above "
                       "sim.radiativetransfer.ebal_soil_porosity (" + std::to_string(ebal_soil_porosity) +
                       ") with sim.radiativetransfer.ebal_soil_freezing_enable = true: thaw_mass water "
                       "fills the pores");
      }
      const amrex::Real max_ice_content = ebal_soil_porosity - min_water_fraction;
      if (!(std::isfinite(ebal_soil_ice_surface_default) && ebal_soil_ice_surface_default >= 0.0 &&
            ebal_soil_ice_surface_default <= max_ice_content)) {
          amrex::Abort("sim.radiativetransfer.ebal_soil_ice_surface_default must be in [0, " +
                       std::to_string(max_ice_content) + "] (the pore_capped less 0.01); got " +
                       std::to_string(ebal_soil_ice_surface_default));
      }
      if (!(std::isfinite(ebal_soil_ice_deep_default) && ebal_soil_ice_deep_default >= 0.0 &&
            ebal_soil_ice_deep_default <= max_ice_content)) {
          amrex::Abort("sim.radiativetransfer.ebal_soil_ice_deep_default must be in [0, " +
                       std::to_string(max_ice_content) + "] (the pore_capped less 0.01); got " +
                       std::to_string(ebal_soil_ice_deep_default));
      }
      if (ebal_init_soil_moisture_from_file) { return; }
      if (ebal_q_surface_default + ebal_soil_ice_surface_default > ebal_soil_porosity) {
          amrex::Abort("sim.radiativetransfer.ebal_soil_ice_surface_default (" +
                       std::to_string(ebal_soil_ice_surface_default) + ") plus ebal_q_surface_default (" +
                       std::to_string(ebal_q_surface_default) + ") must not exceed "
                       "sim.radiativetransfer.ebal_soil_porosity (" + std::to_string(ebal_soil_porosity) +
                       "): ice and liquid_distribution water share the pores");
      }
      if (ebal_q_deep_default + ebal_soil_ice_deep_default > ebal_soil_porosity) {
          amrex::Abort("sim.radiativetransfer.ebal_soil_ice_deep_default (" +
                       std::to_string(ebal_soil_ice_deep_default) + ") plus ebal_q_deep_default (" +
                       std::to_string(ebal_q_deep_default) + ") must not exceed "
                       "sim.radiativetransfer.ebal_soil_porosity (" + std::to_string(ebal_soil_porosity) +
                       "): ice and liquid_distribution water share the pores");
      }
  }

  [[nodiscard]] bool uses_dual_flux_radiation () const noexcept
  {
    return enabled;
  }
};

#endif
