#ifndef ATMSIM_TURB_STRUCT_H_
#define ATMSIM_TURB_STRUCT_H_

#include <AMReX_ParallelDescriptor.H>
#include <AtmSim_PblClosureStruct.H>
#include <AtmSim_RANSClosure.H>

#include <iomanip>
#include <sstream>
#include <utility>

AMREX_ENUM(SubgridType, None, StrainEddy, PlanarSmagorinsky, SubgridTke);

AMREX_ENUM(ClosureType, None, tkeTransport);

AMREX_ENUM(ReynoldsShearStencil,
    central, log_profile
);

AMREX_ENUM(LayerScheme, None, MYJ, TWOHALF, TWOHALF_EDMF, YSU, YSURevised, MRF, LEGACY_CLOSURE_PBL, HOSTED_CLOSURE_PBL, NATIVE_CLOSURE_PBL);

AMREX_ENUM(BuoyancyTempKind, pottemp, virt_pot_temp, liq_pot_temp);

template <typename T>
int
query_single_or_levels (
  const amrex::ParmParse& pp,
  const char* query_string,
  T& query_target,
  const int lev,
  const int top_level)
{
  int count = pp.countval(query_string);
  if (count == 0) {
    return 0;
  } else if (count == 1) {
    return pp.query(query_string, query_target);
  } else if (count >= top_level + 1) {
    return pp.query(query_string, query_target, lev);
  } else {
    amrex::Error(
      "For parmparse variable " + pp.prefixedName(query_string) +
      ": if specified, specify once total or at least once for each level");
    return 0;
  }
}

template <typename T>
int
query_enum_per_level_nocase (
  const amrex::ParmParse& pp,
  const char* query_string,
  T& query_target,
  const int lev,
  const int top_level)
{
  int count = pp.countval(query_string);
  if (count == 0) {
    return 0;
  } else if (count == 1) {
    return pp.query_enum_case_insensitive(query_string, query_target);
  } else if (count >= top_level + 1) {
    return pp.query_enum_case_insensitive(query_string, query_target, lev);
  } else {
    amrex::Error(
      "For parmparse variable " + pp.prefixedName(query_string) +
      ": if specified, specify once total or at least once for each level");
    return 0;
  }
}

struct TurbulenceConfig
{
public:
  void load_settings (int lev, int max_level, std::string input_namespace)
  {
    amrex::ParmParse pp(input_namespace);

    query_single_or_levels(pp, "large_eddy_model", large_eddy_model, lev, max_level);
    query_single_or_levels(pp, "pbl_immersed_aware", pbl_immersed_aware, lev, max_level);
    query_single_or_levels(pp, "pbl_immersed_z0",    pbl_immersed_z0,    lev, max_level);

    if (large_eddy_model == SubgridType::PlanarSmagorinsky) {
        large_eddy_model = SubgridType::StrainEddy;
        planar_smag = true;
    }

    query_single_or_levels(pp, "rans_model", rans_model, lev, max_level);

    if ((rans_model != ClosureType::None) && (large_eddy_model != SubgridType::None)) {
        amrex::Error("Hybrid RANS-LES not implemented");
    }

    query_enum_per_level_nocase(pp, "pbl_scheme", pbl_scheme, lev, max_level);
    if (pbl_scheme == LayerScheme::LEGACY_CLOSURE_PBL) {
      static bool warned_legacy_closure = false;
      if (!warned_legacy_closure && amrex::ParallelDescriptor::IOProcessor()) {
        amrex::Warning("sim.pbl_scheme = LEGACY_CLOSURE_PBL now selects the native LEGACY_CLOSURE_PBL (sim.pbl_scheme = NATIVE_CLOSURE_PBL); "
                       "it used to select the EAMxx LEGACY_CLOSURE_PBL, which has been removed");
      }
      warned_legacy_closure = true;
      pbl_scheme = LayerScheme::NATIVE_CLOSURE_PBL;
    }
    if (pbl_scheme == LayerScheme::HOSTED_CLOSURE_PBL) {
      amrex::Abort("sim.pbl_scheme = HOSTED_CLOSURE_PBL is no longer available: the EAMxx LEGACY_CLOSURE_PBL has been "
                   "removed; use sim.pbl_scheme = NATIVE_CLOSURE_PBL");
    }
    if (pbl_scheme == LayerScheme::YSURevised) {
      static bool warned_ysu_alias = false;
      if (!warned_ysu_alias && amrex::ParallelDescriptor::IOProcessor()) {
        amrex::Warning("sim.pbl_scheme = YSURevised is deprecated; it is now sim.pbl_scheme = YSU");
      }
      warned_ysu_alias = true;
      pbl_scheme = LayerScheme::YSU;
    }

    if (pbl_scheme != LayerScheme::None) {
      if (large_eddy_model != SubgridType::None) {
        amrex::Print() << "Selected a PBL model and an LES model: "
                       << "Using PBL for vertical transport, LES for horizontal"
                       << std::endl;
      }
      if (large_eddy_model == SubgridType::StrainEddy) {
        if (!planar_smag)
          amrex::Error("If using StrainEddy with a PBL model, the 2-D "
                       "formulation should be used");
      } else if (large_eddy_model == SubgridType::SubgridTke) {
        amrex::Error(
          "It is not recommended to use SubgridTke LES and a PBL model");
      }
      if ((rans_model == ClosureType::tkeTransport) &&
          ((pbl_scheme == LayerScheme::MYJ) || (pbl_scheme == LayerScheme::TWOHALF) ||
           (pbl_scheme == LayerScheme::TWOHALF_EDMF) || uses_tke_family())) {
        amrex::Error("sim.rans_model = tkeTransport cannot be combined with sim.pbl_scheme = " +
                     std::string(amrex::getEnumNameString(pbl_scheme)) +
                     ": both transport the turbulent kinetic energy");
      }

      if (pbl_scheme == LayerScheme::TWOHALF || pbl_scheme == LayerScheme::TWOHALF_EDMF) {
        query_enum_per_level_nocase(
          pp, "pbl_mynn_config", pbl_mynn_prognostic.config, lev, max_level);
        pbl_mynn_prognostic.turb_len_coef = (pbl_mynn_prognostic.config == MYNNLengthConfig::ReducedLengthScale)
                              ? amrex::Real(0.1) : amrex::Real(0.23);
        query_single_or_levels(
          pp, "pbl_mynn_Lt_alpha", pbl_mynn_prognostic.turb_len_coef, lev, max_level);
        query_single_or_levels(pp, "pbl_mynn_A1", pbl_mynn_prognostic.A1, lev, max_level);
        query_single_or_levels(pp, "pbl_mynn_A2", pbl_mynn_prognostic.A2, lev, max_level);
        query_single_or_levels(pp, "pbl_mynn_B1", pbl_mynn_prognostic.B1, lev, max_level);
        query_single_or_levels(pp, "pbl_mynn_B2", pbl_mynn_prognostic.B2, lev, max_level);
        query_single_or_levels(pp, "pbl_mynn_C1", pbl_mynn_prognostic.C1, lev, max_level);
        query_single_or_levels(pp, "pbl_mynn_C2", pbl_mynn_prognostic.C2, lev, max_level);
        query_single_or_levels(pp, "pbl_mynn_C3", pbl_mynn_prognostic.C3, lev, max_level);
        query_single_or_levels(pp, "pbl_mynn_C4", pbl_mynn_prognostic.C4, lev, max_level);
        query_single_or_levels(pp, "pbl_mynn_C5", pbl_mynn_prognostic.C5, lev, max_level);
        pbl_mynn_diagnostic.compute_closure_coeffs(
          pbl_mynn_prognostic.A1, pbl_mynn_prognostic.A2, pbl_mynn_prognostic.B1, pbl_mynn_prognostic.B2, pbl_mynn_prognostic.C1,
          pbl_mynn_prognostic.C2, pbl_mynn_prognostic.C3, pbl_mynn_prognostic.C4, pbl_mynn_prognostic.C5);
        if (pp.contains("pbl_mynn_diffuse_moistvars")) {
            amrex::Abort("sim.pbl_mynn_diffuse_moistvars has been removed. "
                         "MYNN always diffuses the humidity_in variables now, as "
                         "MYJ, YSU, MRF and LEGACY_CLOSURE_PBL always have; there is no "
                         "longer a way to turn it off.");
        }
        query_single_or_levels(
          pp, "pbl_mynn_SMmin", pbl_mynn_prognostic.stab_mom_min, lev, max_level);
        query_single_or_levels(
          pp, "pbl_mynn_SMmax", pbl_mynn_prognostic.stab_mom_max, lev, max_level);
        query_single_or_levels(
          pp, "pbl_mynn_SHmin", pbl_mynn_prognostic.stab_heat_min, lev, max_level);
        query_single_or_levels(
          pp, "pbl_mynn_SHmax", pbl_mynn_prognostic.stab_heat_max, lev, max_level);
        query_single_or_levels(
          pp, "pbl_mynn_SQfactor", pbl_mynn_prognostic.stab_moist_factor, lev, max_level);

        pbl_mynn_prognostic.stab_moist_max = pbl_mynn_prognostic.stab_moist_factor * pbl_mynn_prognostic.stab_heat_max;

        query_single_or_levels(
          pp, "pbl_mynn_surface_lm", pbl_mynn_prognostic.use_surface_mixlen, lev, max_level);
        if (pbl_mynn_prognostic.use_surface_mixlen && pbl_scheme != LayerScheme::TWOHALF) {
            amrex::Abort("sim.pbl_mynn_surface_lm is only implemented for sim.pbl_scheme = TWOHALF");
        }

      } else if (pbl_scheme == LayerScheme::YSU) {
        query_single_or_levels(
          pp, "pbl_ysu_inertial_freq", pbl_ysu_inertial_freq, lev, max_level);
        query_single_or_levels(
          pp, "pbl_ysu_use_consistent_inertial",
          pbl_ysu_use_consistent_inertial, lev, max_level);
        query_single_or_levels(
          pp, "pbl_ysu_land_critical_richardson", pbl_ysu_land_critical_richardson, lev, max_level);
        for (const char* removed : {"pbl_ysu_force_over_water", "pbl_ysu_unst_Ribcr"}) {
            if (pp.contains(removed)) {
                amrex::Abort(std::string("sim.") + removed + " has been removed along with "
                             "the original YSU scheme; sim.pbl_scheme = YSU (formerly YSURevised) "
                             "does not use it.");
            }
        }
        if (pp.contains("enable_ysu_liquid_theta")) {
            amrex::Abort("sim.enable_ysu_liquid_theta has been removed. YSU uses "
                         "theta_virtual (all cond_amount loading) for the bulk Richardson "
                         "number and clear-sky entrainment, and theta_l (condensevapor "
                         "liquid_distribution and ice) for the condensevapor-top extension scan and "
                         "condensate_present entrainment, as MESO does with thvx and thlix.");
        }
        query_single_or_levels(
          pp, "enable_ysu_nonlocal_flux", enable_ysu_nonlocal_flux, lev, max_level);
        if (pp.contains("enable_ysu_terrain_pblh_floor")) {
            amrex::Abort("sim.enable_ysu_terrain_pblh_floor has been removed. The floor "
                         "of the YSU PBL height is the top face of the first cell (at "
                         "least 10 m) on every mesh type.");
        }
        query_single_or_levels(
          pp, "enable_ysu_saturation_clamp", enable_ysu_saturation_clamp, lev, max_level);
        query_single_or_levels(
          pp, "enable_ysu_downward_mix", enable_ysu_downward_mix, lev, max_level);
        query_single_or_levels(
          pp, "enable_ysu_inversion_mix", enable_ysu_inversion_mix, lev, max_level);
        query_single_or_levels(
          pp, "enable_ysu_cloud_pbl_depth", enable_ysu_cloud_pbl_depth, lev, max_level);
        query_single_or_levels(
          pp, "enable_mrf_unclamped_perturb", enable_mrf_unclamped_perturb, lev, max_level);
        query_single_or_levels(
          pp, "ysu_cloud_water_thresh", ysu_cloud_water_thresh, lev, max_level);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ysu_cloud_water_thresh >= amrex::Real(0.0),
            "sim.ysu_cloud_water_thresh must not be negative");
        query_single_or_levels(
          pp, "ysu_moist_mixing", ysu_moist_mixing, lev, max_level);
        query_single_or_levels(
          pp, "pbl_ysurevised_fine_bounds", pbl_ysurevised_fine_bounds, lev, max_level);
        query_single_or_levels(
          pp, "enable_ysu_scale_aware", enable_ysu_scale_aware, lev, max_level);
        query_single_or_levels(
          pp, "enable_ysu_scale_inversion_mix", enable_ysu_scale_inversion_mix, lev, max_level);
        query_single_or_levels(
          pp, "pbl_blend_scale", pbl_blend_scale, lev, max_level);
        query_single_or_levels(
          pp, "pbl_blend_coeff_cap", pbl_blend_coeff_cap, lev, max_level);
        if (enable_ysu_scale_aware && (pbl_blend_scale > zero)) {
          amrex::Abort("sim.enable_ysu_scale_aware and sim.pbl_blend_scale > 0 cannot both be "
                       "enabled: both attenuate gray-zone PBL mixing");
        }
        query_single_or_levels(
          pp, "enable_ysu_rad_tend_clamp", enable_ysu_rad_tend_clamp, lev, max_level);
        query_single_or_levels(
          pp, "ysu_rad_tend_bound", ysu_rad_tend_bound, lev, max_level);
        if (!(ysu_rad_tend_bound > 0.0)) {
            if (amrex::ParallelDescriptor::IOProcessor()) {
                amrex::Print() << "WARNING: sim.ysu_rad_tend_bound = "
                               << ysu_rad_tend_bound
                               << " is not positive; using the default of 1.0 K/s\n";
            }
            ysu_rad_tend_bound = amrex::Real(1.0);
        }
        query_single_or_levels(
          pp, "enable_bulk_shear_correction", enable_bulk_shear_correction, lev, max_level);
        query_single_or_levels(
          pp, "bulk_shear_coeff", bulk_shear_coeff, lev, max_level);
        query_single_or_levels(
          pp, "enable_pblh_filter", enable_pblh_filter, lev, max_level);
        query_single_or_levels(
          pp, "pblh_filter_passes", pblh_filter_passes, lev, max_level);
        query_single_or_levels(
          pp, "pblh_filter_weight", pblh_filter_weight, lev, max_level);
        if (enable_pblh_filter && (pblh_filter_weight < 0 || pblh_filter_weight > 1)) {
          amrex::Error("pblh_filter_weight must be in [0, 1]");
        }
        query_single_or_levels(
          pp, "enable_qnse_stability_fns", enable_qnse_stability_fns, lev, max_level);
        query_single_or_levels(
          pp, "qnse_stab_a_mom", qnse_stab_a_mom, lev, max_level);
        query_single_or_levels(
          pp, "qnse_stab_b_mom", qnse_stab_b_mom, lev, max_level);
        query_single_or_levels(
          pp, "qnse_stab_a_heat", qnse_stab_a_heat, lev, max_level);
        query_single_or_levels(
          pp, "qnse_stab_b_heat", qnse_stab_b_heat, lev, max_level);
      } else if (pbl_scheme == LayerScheme::MRF) {
        query_single_or_levels(
          pp, "pbl_mrf_inertial_freq", pbl_mrf_inertial_freq, lev, max_level);
        query_single_or_levels(
          pp, "pbl_mrf_critical_richardson", pbl_mrf_critical_richardson, lev, max_level);
        query_single_or_levels(
          pp, "pbl_mrf_stab_const", pbl_mrf_stab_const, lev, max_level);
        query_single_or_levels(pp, "pbl_mrf_scale_factor", pbl_mrf_scale_factor, lev, max_level);
        query_single_or_levels(
          pp, "enable_mrf_nonlocal_flux", enable_mrf_nonlocal_flux, lev, max_level);
        query_single_or_levels(
          pp, "enable_mrf_cloud_correction", enable_mrf_cloud_correction, lev, max_level);
        query_single_or_levels(
          pp, "pbl_mrf_fine_bounds", pbl_mrf_fine_bounds, lev, max_level);
        query_single_or_levels(pp, "pbl_mrf_turb_schmidt_num", pbl_mrf_turb_schmidt_num, lev, max_level);
        if (pbl_mrf_turb_schmidt_num < amrex::Real(0)) {
          amrex::Abort("sim.pbl_mrf_turb_schmidt_num must be >= 0 (0: the passive scalars mix as heat does)");
        }
        query_single_or_levels(
          pp, "enable_mrf_unclamped_perturb", enable_mrf_unclamped_perturb, lev, max_level);
        query_single_or_levels(
          pp, "pbl_mrf_alt_extent_index", pbl_mrf_alt_extent_index, lev, max_level);
        query_single_or_levels(
          pp, "pbl_mrf_fire_thermal_excess", mrf_fire_heating_on, lev, max_level);
        query_single_or_levels(
          pp, "mrf_fire_flux_threshold", mrf_fire_flux_threshold, lev, max_level);
        if (mrf_fire_flux_threshold < amrex::Real(0)) {
          amrex::Abort("sim.mrf_fire_flux_threshold must be >= 0");
        }
        if (mrf_fire_heating_on) {
          amrex::Abort("sim.pbl_mrf_fire_thermal_excess = true needs the fire coupling"
                       "; rebuild with it (CMake ATMSIM_ENABLE_FIRE=ON, GNU make USE_FIRE=TRUE)");
        }
        query_single_or_levels(
          pp, "enable_qnse_stability_fns", enable_qnse_stability_fns, lev, max_level);
        query_single_or_levels(
          pp, "qnse_stab_a_mom", qnse_stab_a_mom, lev, max_level);
        query_single_or_levels(
          pp, "qnse_stab_b_mom", qnse_stab_b_mom, lev, max_level);
        query_single_or_levels(
          pp, "qnse_stab_a_heat", qnse_stab_a_heat, lev, max_level);
        query_single_or_levels(
          pp, "qnse_stab_b_heat", qnse_stab_b_heat, lev, max_level);
        query_single_or_levels(
          pp, "pbl_blend_scale", pbl_blend_scale, lev, max_level);
        query_single_or_levels(
          pp, "pbl_blend_smag_const", pbl_blend_smag_const, lev, max_level);
        query_single_or_levels(
          pp, "pbl_blend_coeff_cap", pbl_blend_coeff_cap, lev, max_level);
        query_single_or_levels(
          pp, "pbl_blend_with_smag", pbl_blend_with_smag, lev, max_level);
        query_single_or_levels(
          pp, "enable_bulk_shear_correction", enable_bulk_shear_correction, lev, max_level);
        query_single_or_levels(
          pp, "bulk_shear_coeff", bulk_shear_coeff, lev, max_level);
        query_single_or_levels(
          pp, "enable_pblh_filter", enable_pblh_filter, lev, max_level);
        query_single_or_levels(
          pp, "pblh_filter_passes", pblh_filter_passes, lev, max_level);
        query_single_or_levels(
          pp, "pblh_filter_weight", pblh_filter_weight, lev, max_level);
        if (enable_pblh_filter && (pblh_filter_weight < 0 || pblh_filter_weight > 1)) {
          amrex::Error("pblh_filter_weight must be in [0, 1]");
        }
      }
      if (pbl_needs_surface_layer()) {
          std::string zlo_bc = "none";
          amrex::ParmParse zlo_bc_parms("zlo");
          zlo_bc_parms.get("type",zlo_bc);
          if (amrex::toLower(zlo_bc) != "sfc_layer") {
               amrex::Abort("You must use the sfc_layer BC at zlo with the selected PBL.");
          }
      }
    }

    if (pbl_scheme == LayerScheme::TWOHALF_EDMF) {
        std::string coupling = "soil_vapor_diffusivity";
        amrex::ParmParse mynnedmf_parms("sim.twohalf_edmf");
        mynnedmf_parms.query("coupling", coupling);
        coupling = amrex::toLower(coupling);
        if (coupling == "update_field") {
            mynnedmf_as_tendency = true;
        } else if (coupling != "soil_vapor_diffusivity") {
            amrex::Abort("sim.twohalf_edmf.coupling must be soil_vapor_diffusivity or update_field");
        }
    }

    if (pbl_scheme == LayerScheme::MYJ || pbl_scheme == LayerScheme::TWOHALF || pbl_scheme == LayerScheme::TWOHALF_EDMF) {
        if (pbl_scheme == LayerScheme::TWOHALF || (pbl_scheme == LayerScheme::TWOHALF_EDMF && !mynnedmf_as_tendency)) {
            use_pbl_turb_energy = true;
        }
        query_single_or_levels(pp, "tke_transport_active"    , tke_transport_active    , lev, max_level);
        if (query_single_or_levels(pp, "tke_mixing_3d_enabled", tke_mixing_3d_enabled, lev, max_level) && lev == 0) {
            amrex::Warning("sim.tke_mixing_3d_enabled is ignored: the 6th-order numerical diffusion is currently deactivated");
        }
    }

    pp.queryAdd("tke_init_value",tke_init_value);

    query_single_or_levels(pp, "Cs", Cs, lev, max_level);

    query_single_or_levels(pp, "turb_prandtl_num", turb_prandtl_num, lev, max_level);
    query_single_or_levels(pp, "turb_schmidt_num", turb_schmidt_num, lev, max_level);

    turb_prandtl_num_inv = one / turb_prandtl_num;
    turb_schmidt_num_inv = one / turb_schmidt_num;

    if (large_eddy_model == SubgridType::SubgridTke) {
        query_single_or_levels(pp, "Ck", Ck, lev, max_level);
        query_single_or_levels(pp, "Ce", Ce, lev, max_level);
        query_single_or_levels(pp, "wall_dissipation_coeff", wall_dissipation_coeff, lev, max_level);
    }

    const bool buoyancy_temp_kind_set = (pp.countval("thermal_stratification") > 0);
    query_single_or_levels(pp, "thermal_stratification", buoyancy_temp_kind, lev, max_level);
    pbl_buoyancy_temp_kind = buoyancy_temp_kind_set ? buoyancy_temp_kind : BuoyancyTempKind::virt_pot_temp;
    amrex::Print() << "PBL thermal strat_param variable: "
                   << amrex::getEnumNameString(pbl_buoyancy_temp_kind) << std::endl;
    if (buoyancy_temp_kind == BuoyancyTempKind::pottemp) {
        amrex::Print() << "Thermal strat_param based on gradient of potential temperature" << std::endl;
    } else if (buoyancy_temp_kind == BuoyancyTempKind::virt_pot_temp) {
        amrex::Print() << "Thermal strat_param based on gradient of virtual potential temperature" << std::endl;
    } else if (buoyancy_temp_kind == BuoyancyTempKind::liq_pot_temp) {
        amrex::Print() << "Thermal strat_param based on gradient of linearized liquid_distribution-water potential temperature" << std::endl;
    }

    query_single_or_levels(pp, "turb_visc_coeff_base", turb_visc_coeff_base, lev, max_level);
    query_single_or_levels(pp, "Cb", Cb, lev, max_level);
    query_single_or_levels(pp, "turb_reynolds_crit", turb_reynolds_crit, lev, max_level);
    query_single_or_levels(pp, "turb_reynolds_min", turb_reynolds_min, lev, max_level);
    query_single_or_levels(pp, "max_geom_lscale", rans_length_max, lev, max_level);
    query_single_or_levels(pp, "k_fixed_value_bc", k_fixed_value_bc, lev, max_level);
    query_single_or_levels(pp, "tke_lower_bound", tke_lower_bound, lev, max_level);
    query_single_or_levels(pp, "implicit_tke_sink", implicit_tke_sink, lev, max_level);
    query_single_or_levels(pp, "rans_matched_diffusivity", rans_matched_diffusivity, lev, max_level);
    query_single_or_levels(pp, "rans_length_from_pblh", rans_length_from_pblh, lev, max_level);
    query_single_or_levels(pp, "rans_length_min", rans_length_min, lev, max_level);
    query_single_or_levels(pp, "rans_realize_limit", rans_realize_limit, lev, max_level);
    if (rans_realize_limit != zero) {
        if (!(rans_realize_limit >= amrex::Real(0.01) && rans_realize_limit <= amrex::Real(10))) {
            amrex::Error("sim.rans_realize_limit must be 0 (off) or in [0.01, 10]; turb_visc_coeff_base^2 = 0.309 is the neutral equilibrium value");
        }
        if (rans_model != ClosureType::tkeTransport) {
            amrex::Vector<amrex::Real> per_level_values;
            pp.getarr("rans_realize_limit", per_level_values);
            bool uniform = true;
            for (auto v : per_level_values) { uniform = uniform && (v == per_level_values[0]); }
            if (uniform) {
                amrex::Print() << "sim.rans_realize_limit reset to 0 on level " << lev
                               << " (no k-eqn closure there)" << std::endl;
                rans_realize_limit = zero;
            } else {
                amrex::Error("sim.rans_realize_limit needs sim.rans_model = tkeTransport (it caps the k-eqn eddy viscosity; level "
                             + std::to_string(lev) + ")");
            }
        }
    }
    if ((rans_realize_limit != zero) && (pbl_scheme != LayerScheme::None)) {
        amrex::Error("sim.rans_realize_limit needs sim.pbl_scheme = None: a PBL scheme overwrites the vertical "
                     "tail_mix_coeffs the cap acts on (level " + std::to_string(lev) + ")");
    }
    query_single_or_levels(pp, "rans_tail_length", rans_tail_length, lev, max_level);
    if (!(rans_tail_length >= zero) || !std::isfinite(rans_tail_length)) {
        amrex::Error("sim.rans_tail_length must be finite and >= 0 (m; 0 = off)");
    }
    if (rans_tail_length != zero && rans_model != ClosureType::tkeTransport) {
        amrex::Vector<amrex::Real> per_level_values;
        pp.getarr("rans_tail_length", per_level_values);
        bool uniform = true;
        for (auto v : per_level_values) { uniform = uniform && (v == per_level_values[0]); }
        if (uniform) {
            amrex::Print() << "sim.rans_tail_length reset to 0 on level " << lev
                           << " (no k-eqn closure there)" << std::endl;
            rans_tail_length = zero;
        } else {
            amrex::Error("sim.rans_tail_length needs sim.rans_model = tkeTransport (it raises the k-eqn eddy "
                         "viscosity; level " + std::to_string(lev) + ")");
        }
    }
    if ((rans_tail_length != zero) && (pbl_scheme != LayerScheme::None)) {
        amrex::Error("sim.rans_tail_length needs sim.pbl_scheme = None: a PBL scheme overwrites the vertical "
                     "tail_mix_coeffs it raises (level " + std::to_string(lev) + ")");
    }
    if ((rans_tail_length != zero) && !rans_matched_diffusivity) {
        amrex::Error("sim.rans_tail_length needs sim.rans_matched_diffusivity = true: otherwise the "
                     "scalar and humidity_in tail_mix_coeffs follow nu_t / turb_schmidt_num and not the raised heat "
                     "soil_vapor_diffusivity (level " + std::to_string(lev) + ")");
    }
    if (rans_length_from_pblh && !(rans_length_min > 0)) {
        amrex::Error("sim.rans_length_min must be > 0 with sim.rans_length_from_pblh");
    }
    query_single_or_levels(pp, "rans_buoyancy_with_moisture", rans_buoyancy_with_moisture, lev, max_level);
    if (rans_buoyancy_with_moisture && rans_model != ClosureType::tkeTransport) {
        if (pp.countval("rans_buoyancy_with_moisture") == 1) {
            amrex::Print() << "sim.rans_buoyancy_with_moisture reset to false on level " << lev
                           << " (no k-eqn closure there)" << std::endl;
            rans_buoyancy_with_moisture = false;
        } else {
            amrex::Error("sim.rans_buoyancy_with_moisture needs sim.rans_model = tkeTransport (it is the k-eqn TKE buoy_force; level "
                         + std::to_string(lev) + ")");
        }
    }

    query_enum_per_level_nocase(pp, "rans_shear_scheme", rans_shear_scheme, lev, max_level);
    if (rans_shear_scheme != ReynoldsShearStencil::central && rans_model != ClosureType::tkeTransport) {
        if (pp.countval("rans_shear_scheme") == 1) {
            amrex::Print() << "sim.rans_shear_scheme reset to central on level " << lev
                           << " (no k-eqn closure there)" << std::endl;
            rans_shear_scheme = ReynoldsShearStencil::central;
        } else {
            amrex::Error("sim.rans_shear_scheme = log_profile needs sim.rans_model = tkeTransport (it is the shear of the k-eqn "
                         "production; level " + std::to_string(lev) + ")");
        }
    }

    if (rans_model == ClosureType::tkeTransport) {
        if (!(turb_visc_coeff_base > 0)) { amrex::Error("sim.turb_visc_coeff_base must be > 0 for the k-eqn RANS"); }
        if (!(Cb > 0)) { amrex::Error("sim.Cb must be > 0 for the k-eqn RANS"); }
        if (!(rans_length_max > 0)) { amrex::Error("sim.max_geom_lscale must be > 0 for the k-eqn RANS"); }
        if (!(turb_reynolds_crit <= 0)) { amrex::Error("sim.turb_reynolds_crit must be <= 0 for the k-eqn RANS"); }
        if (!(turb_reynolds_min < turb_reynolds_crit)) { amrex::Error("sim.turb_reynolds_min must be < sim.turb_reynolds_crit for the k-eqn RANS"); }
        if (!(turb_reynolds_min > RANS_LENGTH_SCALE::turb_richardson_floor)) {
            std::ostringstream msg;
            msg << std::setprecision(8) << "sim.turb_reynolds_min must be > " << RANS_LENGTH_SCALE::turb_richardson_floor
                << " for the k-eqn RANS: the momentum stability function cmu has a pole at Rt = -3.5986889850,"
                << " and just below it cmu and the eddy viscosity are negative (level " << lev << ")";
            amrex::Error(msg.str());
        }
        if (!(turb_reynolds_min > RANS_LENGTH_SCALE::cmu_zero_crossing(turb_visc_coeff_base))) {
            std::ostringstream msg;
            msg << std::setprecision(8) << "sim.turb_reynolds_min must be > -sim.turb_visc_coeff_base/0.108 = " << RANS_LENGTH_SCALE::cmu_zero_crossing(turb_visc_coeff_base)
                << " for the k-eqn RANS: below it the numerator turb_visc_coeff_base + 0.108 Rt of cmu is negative;"
                << " raise sim.turb_visc_coeff_base or sim.turb_reynolds_min (level " << lev << ")";
            amrex::Error(msg.str());
        }
    }
    if (tke_lower_bound < 0) { amrex::Error("sim.tke_lower_bound must be >= 0"); }

    if (!query_single_or_levels(pp, "tke_schmidt_num", tke_schmidt_num, lev, max_level) && rans_model == ClosureType::tkeTransport) {
        amrex::Print() << "Overriding default tke_schmidt_num for k-eqn RANS" << std::endl;
        tke_schmidt_num = one;
    };
    query_single_or_levels(pp, "theta_ref_scale", theta_ref_scale, lev, max_level);

    query_single_or_levels(pp, "isotropic_mixing", isotropic_mixing, lev, max_level);
    query_single_or_levels(pp, "use_richardson_correction", use_richardson_correction, lev, max_level);
    query_single_or_levels(pp, "critical_richardson", critical_richardson, lev, max_level);

    use_eddy_diffusivity =
      ((large_eddy_model != SubgridType::None) || (rans_model != ClosureType::None) ||
       (pbl_scheme != LayerScheme::None));
    use_k_equation =
      ((large_eddy_model == SubgridType::SubgridTke) || (rans_model == ClosureType::tkeTransport));
    has_tke_field =
      ((large_eddy_model == SubgridType::SubgridTke) || (rans_model == ClosureType::tkeTransport) ||
       (pbl_scheme == LayerScheme::MYJ)       || (pbl_scheme == LayerScheme::TWOHALF) ||
       (pbl_scheme == LayerScheme::TWOHALF_EDMF)  || uses_tke_family());

    if (has_tke_field) {
        query_single_or_levels(pp, "init_tke_from_u_scale", init_tke_from_u_scale, lev, max_level);
    }

    if (large_eddy_model == SubgridType::StrainEddy) {
      if (Cs == 0) {
        amrex::Error("Need to specify Cs for Smagorsinky LES");
      }
      if (planar_smag && isotropic_mixing) {
        amrex::Print() << "Turning off isotropic_mixing for 2-D StrainEddy" << std::endl;
        isotropic_mixing = false;
      }
    }

    query_single_or_levels(pp, "planar_smag_slope_limiter", planar_smag_slope_limiter, lev, max_level);
    query_single_or_levels(pp, "planar_smag_kh_cap", planar_smag_kh_cap, lev, max_level);
    if (!(planar_smag_kh_cap >= zero)) {
      amrex::Error("sim.planar_smag_kh_cap must be >= 0 (0 = no cap; MESO uses 10 m/s)");
    }
    planar_smag_limits_requested = (planar_smag_slope_limiter || planar_smag_kh_cap > zero);
    if (!planar_smag) {
      if (pp.countval("planar_smag_slope_limiter") == 1) { planar_smag_slope_limiter = false; }
      if (pp.countval("planar_smag_kh_cap") == 1)        { planar_smag_kh_cap = zero; }
      if (planar_smag_slope_limiter || planar_smag_kh_cap > zero) {
        amrex::Error("sim.planar_smag_slope_limiter and sim.planar_smag_kh_cap apply only to "
                     "sim.large_eddy_model = PlanarSmagorinsky (level " + std::to_string(lev) + ")");
      }
    }
  }

  void validate_solver_settings (amrex::GpuArray<ATMSIM_BC, AMREX_SPACEDIM*2>& physical_bc_kind)
  {
      if (pbl_needs_surface_layer() &&
          physical_bc_kind[amrex::Orientation(amrex::Direction::z,amrex::Orientation::low)] != ATMSIM_BC::sfc_layer ) {
          amrex::Abort("The selected PBL model requires SIMILARITY at lower boundary");
      }
      if ( (large_eddy_model == SubgridType::SubgridTke) && (wall_dissipation_coeff > 0) &&
           (physical_bc_kind[amrex::Orientation(amrex::Direction::z,amrex::Orientation::low)] != ATMSIM_BC::sfc_layer) &&
           (physical_bc_kind[amrex::Orientation(amrex::Direction::z,amrex::Orientation::low)] != ATMSIM_BC::inviscid_wall) &&
           (physical_bc_kind[amrex::Orientation(amrex::Direction::z,amrex::Orientation::low)] != ATMSIM_BC::viscous_wall) )
      {
          amrex::Warning("SubgridTke LES assumes wall at zlo when applying wall_dissipation_coeff");
      }
  }

  void display (int lev)
  {
    amrex::Print() << "Turbulence Settings at level " << lev << std::endl;

    if (
      large_eddy_model == SubgridType::None && rans_model == ClosureType::None &&
      pbl_scheme == LayerScheme::None) {
      amrex::Print() << "    Using DNS model at level " << lev << std::endl;
    } else if (large_eddy_model == SubgridType::StrainEddy) {
      if (planar_smag) {
        amrex::Print() << "    Using 2D StrainEddy LES model at level " << lev << std::endl;
      } else {
        amrex::Print() << "    Using StrainEddy LES model at level " << lev << std::endl;
      }
      if (use_richardson_correction) {
        amrex::Print() << "    StrainEddy uses Richardson number correction with critical_richardson = "
                       << critical_richardson << std::endl;
      }
      if (planar_smag) {
        amrex::Print() << "    MESO slope limiter       : " << planar_smag_slope_limiter << std::endl;
        if (planar_smag_kh_cap > zero) {
          amrex::Print() << "    K_h cap                 : " << planar_smag_kh_cap << " * Delta_h" << std::endl;
        } else {
          amrex::Print() << "    K_h cap                 : none" << std::endl;
        }
      }
    } else if (large_eddy_model == SubgridType::SubgridTke) {
      amrex::Print() << "    Using SubgridTke LES model at level " << lev << std::endl;
    } else if (rans_model == ClosureType::tkeTransport) {
      amrex::Print()
        << "    Using Axell & Liungman one-equation RANS k model at level " << lev
        << std::endl;
    } else {
      static const std::pair<LayerScheme, const char*> pbl_labels[] = {
        {LayerScheme::MYJ,                "MYJ"},
        {LayerScheme::TWOHALF,            "MYNN2.5"},
        {LayerScheme::TWOHALF_EDMF,       "TWOHALF_EDMF"},
        {LayerScheme::YSU,                "YSU"},
        {LayerScheme::MRF,                "MRF"},
        {LayerScheme::NATIVE_CLOSURE_PBL, "native LEGACY_CLOSURE_PBL"},
      };
      const char* pbl_label = nullptr;
      for (const auto& entry : pbl_labels) {
        if (entry.first == pbl_scheme) { pbl_label = entry.second; }
      }
      if (pbl_label == nullptr) {
        amrex::Error("Unknown turbulence model");
      }
      amrex::Print() << "    Using " << pbl_label << " PBL model at level " << lev << std::endl;
    }

    if (large_eddy_model != SubgridType::None) {
      if (large_eddy_model == SubgridType::StrainEddy) {
        amrex::Print() << "    Cs                      : " << Cs << std::endl;
      }
      if (large_eddy_model == SubgridType::SubgridTke) {
        amrex::Print() << "    Ce                      : " << Ce      << std::endl;
        amrex::Print() << "    Ce at wall              : " << wall_dissipation_coeff << std::endl;
        amrex::Print() << "    Ck                      : " << Ck      << std::endl;
        amrex::Print() << "    tke_schmidt_num                 : " << tke_schmidt_num << std::endl;

        amrex::Real smag_equivalent_coeff = std::sqrt(Ck * std::sqrt(Ck / Ce));
        amrex::Print() << "    equivalent Cs           : " << smag_equivalent_coeff
                       << std::endl;
      }
      amrex::Print() << "    isotropic mixing        : " << isotropic_mixing
                     << std::endl;
    }

    if (rans_model != ClosureType::None) {
      if (rans_model == ClosureType::tkeTransport) {
        amrex::Print() << "turb_visc_coeff_base                        : " << turb_visc_coeff_base << std::endl;
        amrex::Print() << "tke_schmidt_num                     : " << tke_schmidt_num << std::endl;
        amrex::Print() << "Cb                          : " << Cb << std::endl;
        amrex::Print() << "turb_reynolds_crit                     : " << turb_reynolds_crit << std::endl;
        amrex::Print() << "turb_reynolds_min                      : " << turb_reynolds_min << std::endl;
        amrex::Print() << "max_geom_lscale             : " << rans_length_max << std::endl;
        amrex::Print() << "rans_realize_limit          : " << rans_realize_limit << std::endl;
        amrex::Print() << "rans_tail_length       : " << rans_tail_length << std::endl;
        amrex::Print() << "rans_shear_scheme          : " << amrex::getEnumNameString(rans_shear_scheme) << std::endl;
        amrex::Print() << "rans_buoyancy_with_moisture         : " << rans_buoyancy_with_moisture << std::endl;
        amrex::Print() << "k_fixed_value_bc                 : " << k_fixed_value_bc << std::endl;
        amrex::Print() << "tke_lower_bound                   : " << tke_lower_bound << std::endl;
        amrex::Print() << "implicit_tke_sink    : " << implicit_tke_sink << std::endl;
        amrex::Print() << "consistent tail_mix_coeffs    : " << rans_matched_diffusivity << std::endl;
        amrex::Print() << "mix_len cap from PBL height  : " << rans_length_from_pblh
                       << " (floor " << rans_length_min << " m)" << std::endl;
      }
    }

    if ((large_eddy_model  == SubgridType::SubgridTke) ||
        (rans_model == ClosureType::tkeTransport)) {
      if (theta_ref_scale > 0) {
        amrex::Print() << "    reference pottemp         : " << theta_ref_scale << std::endl;
      } else {
        amrex::Print() << "    reference pottemp         : n/a" << std::endl;
      }
    }

    if ((large_eddy_model != SubgridType::None) || (rans_model != ClosureType::None)) {
      amrex::Print() << "    turb_prandtl_num                    : " << turb_prandtl_num << std::endl;
      amrex::Print() << "    turb_schmidt_num                    : " << turb_schmidt_num << std::endl;
    }

    if (pbl_scheme == LayerScheme::TWOHALF || pbl_scheme == LayerScheme::TWOHALF_EDMF) {
      amrex::Print() << "    pbl_mynn_config : "
                     << amrex::getEnumNameString(pbl_mynn_prognostic.config) << std::endl;
      amrex::Print() << "    pbl_mynn_Lt_alpha : " << pbl_mynn_prognostic.turb_len_coef << std::endl;
      amrex::Print() << "    pbl_mynn_A1 : " << pbl_mynn_prognostic.A1 << std::endl;
      amrex::Print() << "    pbl_mynn_A2 : " << pbl_mynn_prognostic.A2 << std::endl;
      amrex::Print() << "    pbl_mynn_B1 : " << pbl_mynn_prognostic.B1 << std::endl;
      amrex::Print() << "    pbl_mynn_B2 : " << pbl_mynn_prognostic.B2 << std::endl;
      amrex::Print() << "    pbl_mynn_C1 : " << pbl_mynn_prognostic.C1 << std::endl;
      amrex::Print() << "    pbl_mynn_C2 : " << pbl_mynn_prognostic.C2 << std::endl;
      amrex::Print() << "    pbl_mynn_C3 : " << pbl_mynn_prognostic.C3 << std::endl;
      amrex::Print() << "    pbl_mynn_C4 : " << pbl_mynn_prognostic.C4 << std::endl;
      amrex::Print() << "    pbl_mynn_C5 : " << pbl_mynn_prognostic.C5 << std::endl;
      amrex::Print() << "    pbl_mynn_surface_lm : " << pbl_mynn_prognostic.use_surface_mixlen << std::endl;
    } else if (pbl_scheme == LayerScheme::YSU) {
      amrex::Print() << "    pbl_ysu_inertial_freq              : "
                     << pbl_ysu_inertial_freq << std::endl;
      amrex::Print() << "    pbl_ysu_use_consistent_inertial    : "
                     << pbl_ysu_use_consistent_inertial << std::endl;
      amrex::Print() << "    pbl_ysu_land_critical_richardson                 : "
                     << pbl_ysu_land_critical_richardson << std::endl;
      amrex::Print() << "    enable_ysu_nonlocal_flux         : "
                     << enable_ysu_nonlocal_flux << std::endl;
      amrex::Print() << "    enable_ysu_saturation_clamp             : "
                     << enable_ysu_saturation_clamp << std::endl;
      amrex::Print() << "    enable_ysu_downward_mix                 : "
                     << enable_ysu_downward_mix << std::endl;
      amrex::Print() << "    enable_ysu_inversion_mix             : "
                     << enable_ysu_inversion_mix << std::endl;
      amrex::Print() << "    enable_ysu_cloud_pbl_depth              : "
                     << enable_ysu_cloud_pbl_depth << std::endl;
      amrex::Print() << "    ysu_cloud_water_thresh               : "
                     << ysu_cloud_water_thresh << std::endl;
      amrex::Print() << "    ysu_moist_mixing                      : "
                     << ysu_moist_mixing << std::endl;
      amrex::Print() << "    pbl_ysurevised_fine_bounds          : "
                     << pbl_ysurevised_fine_bounds << std::endl;
      amrex::Print() << "    enable_ysu_scale_aware                : "
                     << enable_ysu_scale_aware << std::endl;
      amrex::Print() << "    enable_ysu_scale_inversion_mix    : "
                     << enable_ysu_scale_inversion_mix << std::endl;
      amrex::Print() << "    pbl_blend_scale                   : "
                     << pbl_blend_scale << std::endl;
      amrex::Print() << "    pbl_blend_coeff_cap                    : "
                     << pbl_blend_coeff_cap << std::endl;
      amrex::Print() << "    enable_ysu_rad_tend_clamp        : "
                     << enable_ysu_rad_tend_clamp << std::endl;
      amrex::Print() << "    ysu_rad_tend_bound     : "
                     << ysu_rad_tend_bound << std::endl;
      amrex::Print() << "    enable_bulk_shear_correction       : "
                     << enable_bulk_shear_correction << std::endl;
      amrex::Print() << "    bulk_shear_coeff                 : "
                     << bulk_shear_coeff << std::endl;
      amrex::Print() << "    enable_pblh_filter              : "
                     << enable_pblh_filter << std::endl;
      amrex::Print() << "    pblh_filter_passes              : "
                     << pblh_filter_passes << std::endl;
      amrex::Print() << "    pblh_filter_weight              : "
                     << pblh_filter_weight << std::endl;
      amrex::Print() << "    enable_mrf_unclamped_perturb         : "
                     << enable_mrf_unclamped_perturb << std::endl;
      amrex::Print() << "    enable_qnse_stability_fns       : "
                     << enable_qnse_stability_fns << std::endl;
      if (enable_qnse_stability_fns) {
        amrex::Print() << "      qnse_stab_a_mom (momentum coeff)         : " << qnse_stab_a_mom << std::endl;
        amrex::Print() << "      qnse_stab_b_mom (momentum coeff)         : " << qnse_stab_b_mom << std::endl;
        amrex::Print() << "      qnse_stab_a_heat (heat coeff)             : " << qnse_stab_a_heat << std::endl;
        amrex::Print() << "      qnse_stab_b_heat (heat coeff)             : " << qnse_stab_b_heat << std::endl;
      }
    } else if (pbl_scheme == LayerScheme::MRF) {
      amrex::Print() << "    pbl_mrf_inertial_freq : " << pbl_mrf_inertial_freq
                     << std::endl;
      amrex::Print() << "    pbl_mrf_critical_richardson         : " << pbl_mrf_critical_richardson
                     << std::endl;
      amrex::Print() << "    pbl_mrf_stab_const       : " << pbl_mrf_stab_const
                     << std::endl;
      amrex::Print() << "    pbl_mrf_scale_factor            : " << pbl_mrf_scale_factor
                     << std::endl;
      amrex::Print() << "    enable_mrf_nonlocal_flux : " << enable_mrf_nonlocal_flux
                     << std::endl;
      amrex::Print() << "    enable_mrf_cloud_correction : " << enable_mrf_cloud_correction
                     << std::endl;
      amrex::Print() << "    pbl_mrf_fine_bounds     : " << pbl_mrf_fine_bounds
                     << std::endl;
      amrex::Print() << "    pbl_mrf_turb_schmidt_num               : " << pbl_mrf_turb_schmidt_num
                     << std::endl;
      amrex::Print() << "    enable_mrf_unclamped_perturb : " << enable_mrf_unclamped_perturb
                     << std::endl;
      amrex::Print() << "    pbl_mrf_alt_extent_index : " << pbl_mrf_alt_extent_index
                     << std::endl;
      amrex::Print() << "    pbl_mrf_fire_thermal_excess : " << mrf_fire_heating_on
                     << std::endl;
      amrex::Print() << "    mrf_fire_flux_threshold        : " << mrf_fire_flux_threshold
                     << std::endl;
      amrex::Print() << "    pbl_blend_scale   : " << pbl_blend_scale
                     << std::endl;
      amrex::Print() << "    pbl_blend_smag_const       : " << pbl_blend_smag_const
                     << std::endl;
      amrex::Print() << "    pbl_blend_coeff_cap    : " << pbl_blend_coeff_cap
                     << std::endl;
      amrex::Print() << "    pbl_blend_with_smag : " << pbl_blend_with_smag
                     << std::endl;
      amrex::Print() << "    enable_bulk_shear_correction : " << enable_bulk_shear_correction
                     << std::endl;
      amrex::Print() << "    bulk_shear_coeff           : " << bulk_shear_coeff
                     << std::endl;
      amrex::Print() << "    enable_pblh_filter        : " << enable_pblh_filter
                     << std::endl;
      amrex::Print() << "    pblh_filter_passes        : " << pblh_filter_passes
                     << std::endl;
      amrex::Print() << "    pblh_filter_weight        : " << pblh_filter_weight
                     << std::endl;
      amrex::Print() << "    enable_qnse_stability_fns       : "
                     << enable_qnse_stability_fns << std::endl;
      if (enable_qnse_stability_fns) {
        amrex::Print() << "      qnse_stab_a_mom (momentum coeff)         : " << qnse_stab_a_mom << std::endl;
        amrex::Print() << "      qnse_stab_b_mom (momentum coeff)         : " << qnse_stab_b_mom << std::endl;
        amrex::Print() << "      qnse_stab_a_heat (heat coeff)             : " << qnse_stab_a_heat << std::endl;
        amrex::Print() << "      qnse_stab_b_heat (heat coeff)             : " << qnse_stab_b_heat << std::endl;
      }
    }
  }

  SubgridType large_eddy_model = SubgridType::None;

  amrex::Real turb_prandtl_num = one / three;
  amrex::Real turb_prandtl_num_inv = three;

  amrex::Real turb_schmidt_num = one;
  amrex::Real turb_schmidt_num_inv = one;

  amrex::Real Cs = zero;
  bool planar_smag = false;
  bool planar_smag_slope_limiter = false;
  amrex::Real planar_smag_kh_cap = zero;
  bool planar_smag_limits_requested = false;

  amrex::Real Ce = amrex::Real(0.93);
  amrex::Real wall_dissipation_coeff = zero;
  amrex::Real Ck = amrex::Real(0.1);

  amrex::Real turb_visc_coeff_base = amrex::Real(0.5562);
  amrex::Real Cb = amrex::Real(0.35);
  amrex::Real turb_reynolds_crit = -one;
  amrex::Real turb_reynolds_min = -three;
  amrex::Real rans_length_max = amrex::Real(30.0);

  amrex::Real tke_schmidt_num = amrex::Real(0.5);
  amrex::Real theta_ref_scale = zero;
  BuoyancyTempKind buoyancy_temp_kind = BuoyancyTempKind::pottemp;
  BuoyancyTempKind pbl_buoyancy_temp_kind = BuoyancyTempKind::virt_pot_temp;

  bool isotropic_mixing = true;

  bool use_richardson_correction = true;
  amrex::Real critical_richardson = fourth;

  ClosureType rans_model = ClosureType::None;

  bool k_fixed_value_bc = false;

  amrex::Real tke_lower_bound = zero;

  bool implicit_tke_sink = false;

  bool rans_matched_diffusivity = false;

  bool rans_length_from_pblh = false;
  amrex::Real rans_length_min = one;

  amrex::Real rans_realize_limit = zero;

  amrex::Real rans_tail_length = zero;

  ReynoldsShearStencil rans_shear_scheme = ReynoldsShearStencil::central;

  bool rans_buoyancy_with_moisture = false;

  LayerScheme pbl_scheme = LayerScheme::None;

  bool uses_native_closure () const noexcept
  {
      return pbl_scheme == LayerScheme::NATIVE_CLOSURE_PBL;
  }

  bool uses_tke_family () const noexcept
  {
      return uses_native_closure();
  }

  bool pbl_handles_vertical_mix () const noexcept
  {
      return uses_native_closure() || (pbl_scheme == LayerScheme::TWOHALF_EDMF && mynnedmf_as_tendency);
  }

  bool diffusivity_is_anisotropic () const noexcept
  {
      return ( (large_eddy_model == SubgridType::StrainEddy && (planar_smag || !isotropic_mixing)) ||
               (large_eddy_model == SubgridType::SubgridTke   && !isotropic_mixing) ||
               (pbl_scheme != LayerScheme::None) );
  }

  bool pbl_needs_surface_layer () const noexcept
  {
      return (pbl_scheme == LayerScheme::TWOHALF)   ||
             (pbl_scheme == LayerScheme::TWOHALF_EDMF) ||
             (pbl_scheme == LayerScheme::YSU)      ||
             (pbl_scheme == LayerScheme::MRF)       ||
             uses_tke_family();
  }

  bool pbl_blocks_condensation () const noexcept
  {
      return uses_tke_family();
  }

  bool mynnedmf_as_tendency = false;

  bool uses_theta_nonlocal_flux () const noexcept
  {
      return (enable_mrf_nonlocal_flux && (pbl_scheme == LayerScheme::MRF)) ||
             (enable_ysu_nonlocal_flux && (pbl_scheme == LayerScheme::YSU));
  }

  bool uses_moisture_nonlocal_flux () const noexcept
  {
      return enable_mrf_nonlocal_flux && (pbl_scheme == LayerScheme::MRF);
  }

  bool uses_momentum_nonlocal_flux () const noexcept
  {
      return enable_ysu_nonlocal_flux && (pbl_scheme == LayerScheme::YSU);
  }

  MYNNClosureParams pbl_mynn_prognostic;
  MYNNRichardsonClosure pbl_mynn_diagnostic;

  bool use_eddy_diffusivity = false;
  bool use_k_equation =
    false;
  bool use_pbl_turb_energy =
    false;
  bool has_tke_field = false;

  bool init_tke_from_u_scale = false;

  amrex::Real tke_init_value = amrex::Real(1.e-6);

  amrex::Real pbl_ysu_inertial_freq =
    amrex::Real(1.0e-4);
  bool pbl_ysu_use_consistent_inertial =
    false;
  amrex::Real pbl_ysu_land_critical_richardson =
    fourth;
  bool enable_ysu_nonlocal_flux =
    true;
  bool enable_ysu_saturation_clamp =
    false;
  bool enable_ysu_downward_mix =
    true;
  bool enable_ysu_inversion_mix =
    true;
  bool enable_ysu_cloud_pbl_depth =
    true;
  amrex::Real ysu_cloud_water_thresh =
    amrex::Real(1.0e-4);
  bool ysu_moist_mixing = false;
  bool pbl_ysurevised_fine_bounds = false;
  bool enable_ysu_scale_aware =
    false;
  bool enable_ysu_scale_inversion_mix =
    true;
  bool enable_ysu_rad_tend_clamp = false;
  amrex::Real ysu_rad_tend_bound = amrex::Real(1.0);
  bool enable_bulk_shear_correction = false;
  amrex::Real bulk_shear_coeff = amrex::Real(100.0);
  bool enable_pblh_filter = false;
  int pblh_filter_passes = 1;
  amrex::Real pblh_filter_weight = amrex::Real(0.5);
  amrex::Real pbl_mrf_inertial_freq = amrex::Real(1.0e-4);
  amrex::Real pbl_mrf_critical_richardson   = amrex::Real(0.5);
  amrex::Real pbl_mrf_stab_const = amrex::Real(7.8);
  amrex::Real pbl_mrf_scale_factor      = amrex::Real(0.1);
  amrex::Real pbl_blend_scale   = amrex::Real(0.0);
  amrex::Real pbl_blend_smag_const       = amrex::Real(0.17);
  amrex::Real pbl_blend_coeff_cap    = amrex::Real(0.1);
  bool        pbl_blend_with_smag = true;
  bool enable_mrf_nonlocal_flux = false;
  bool        pbl_immersed_aware = false;
  amrex::Real pbl_immersed_z0    = amrex::Real(0.01);
  bool enable_mrf_cloud_correction = false;
  bool pbl_mrf_fine_bounds = false;
  amrex::Real pbl_mrf_turb_schmidt_num = amrex::Real(0);
  bool enable_mrf_unclamped_perturb = false;
  bool pbl_mrf_alt_extent_index = false;
  bool mrf_fire_heating_on = false;
  amrex::Real mrf_fire_flux_threshold = amrex::Real(50.0);
  bool enable_qnse_stability_fns = false;
  amrex::Real qnse_stab_a_mom = amrex::Real(2.5);
  amrex::Real qnse_stab_b_mom = amrex::Real(0.2);
  amrex::Real qnse_stab_a_heat = amrex::Real(2.5);
  amrex::Real qnse_stab_b_heat = amrex::Real(0.2);
  bool tke_transport_active = true;
  bool tke_mixing_3d_enabled = true;
};

#endif
