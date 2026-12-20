#ifndef ATMSIM_SURFACEBOUNDARY_H
#define ATMSIM_SURFACEBOUNDARY_H

#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#include <string>

#include "AMReX_Geometry.H"
#include "AMReX_ParmParse.H"
#include "AMReX_FArrayBox.H"
#include "AMReX_MultiFab.H"
#include "AMReX_iMultiFab.H"
#include "AMReX_MFInterpolater.H"
#include "AMReX_GpuMemory.H"

#include "AtmSim_IndexMap.H"
#include "AtmSim_Constants.H"
#include "ATMSIM_SurfaceRefAverager.H"
#include "AtmSim_PlanarBoundary.H"
#include "AtmSim_MOSTStress.H"
#include "AtmSim_MOSTUtils.H"
#include "ATMSIM_EBMOSTStress.H"
#include "ATMSIM_SurfaceOrigin.H"
#include "ATMSIM_TerrainGeometry.H"
#include "ATMSIM_PBLHeight.H"
#include "AtmSim_SurfaceForcer.H"
#include "ATMSIM_SkinTemperature.H"
#include "AtmSim_MicrophysicsUtils.H"
#include "ATMSIM_SaturationUtils.H"
#include "ATMSIM_EMBBOUND.H"

namespace atmsim_surface_boundary {

inline bool
planar_sources_ok_for_terrain (TerrainKind terrain_mode,
                                       bool use_sea,
                                       bool use_skin,
                                       bool use_coupled_sea,
                                       bool has_land_model_tsurf,
                                       bool has_land_model_fluxes)
{
    if (terrain_mode != TerrainKind::EB) { return true; }

    return !use_sea && !use_skin && !use_coupled_sea &&
           !has_land_model_tsurf && !has_land_model_fluxes;
}

}


class SurfaceBoundary
{

public:
  using LevelFabVector = amrex::Vector<std::unique_ptr<amrex::MultiFab>>;

  explicit SurfaceBoundary (amrex::Orientation face,
                         const amrex::Vector<amrex::Geometry>& geom,
                         bool& use_frame_rotation,
                         std::string a_input_scope,
                         LevelFabVector& vapor_mix_prim,
                         LevelFabVector& z_phys_nd,
                         const amrex::Vector<amrex::Vector<amrex::Real>>& level_heights_stag,
                         const MeshType& a_grid_kind,
                         const TerrainKind& a_terrain_kind,
                         const TurbulenceConfig& a_turb_settings,
                         amrex::Real a_kappa,
                         double forcing_start_time,
                         double forcing_end_time,
                         double forcing_interval = 0.0,
                         const amrex::Vector<const eb_*>& eb_objects = {},
                         SurfaceCoupler* ext_model = nullptr,
                         bool a_immersed_bldg_flag = false)
  : m_face(face),
    m_param_prefix(a_input_scope),
    m_geom(geom),
    m_use_frame(use_frame_rotation),
    m_forcing_start_time(forcing_start_time),
    m_forcing_end_time(forcing_end_time),
    m_forcing_interval(forcing_interval),
    m_eb_objects(eb_objects),
    m_terrain_kind(a_terrain_kind),
    m_immersed_bldg_flag(a_immersed_bldg_flag),
    m_rdOverCp(a_kappa),
    m_averager(face, geom, (z_phys_nd[0] != nullptr), a_input_scope, a_grid_kind, a_terrain_kind,
         level_heights_stag, eb_objects),
    m_ext_model(ext_model)
  {
      moisture_active = (vapor_mix_prim[0].get());

      m_surface_boundary_faces[static_cast<int>(face)] = 1;

      amrex::ParmParse pp(a_input_scope);
      m_roughness_given = pp.contains("most.z0");
      pp.queryAdd("most.z0", fixed_roughness);

      if (use_frame_rotation) {
          flux_method = FluxMethod::ROTATED_FLUX;
      } else {
          std::string flux_text_in;
          std::string flux_text{"moeng"};
          auto got_flux_text = pp.queryAdd("sfc_layer.flux_method", flux_text_in);
          if (got_flux_text) {
              flux_text = amrex::toLower(flux_text_in);
          }
          static const std::map<std::string, FluxMethod> flux_methods_by_name = {
              {"moeng",         FluxMethod::MOST_FLUX},
              {"sea_flux",      FluxMethod::SEA_FLUX},
              {"bulk_transfer", FluxMethod::BULK_TRANSFER},
              {"user_spec",     FluxMethod::USER_SPEC},
          };
          const auto found = flux_methods_by_name.find(flux_text);
          if (found == flux_methods_by_name.end()) {
              amrex::Abort("Unassigned SIMILARITY flux type!");
          }
          flux_method = found->second;
      }

      if (flux_method == FluxMethod::BULK_TRANSFER ||
          flux_method == FluxMethod::USER_SPEC ||
          flux_method == FluxMethod::SEA_FLUX) {
          AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
              m_face.coordDir() == 2 && m_face.isLow(),
              "BULK_TRANSFER, USER_SPEC, and SEA_FLUX surface-layer fluxes are supported only on the z-low face.");
      }

      pp.queryAdd("most.include_wstar", m_include_w_scale);

      std::string bl_height_text_in;
      std::string bl_height_text{"none"};
      auto got_bl_height = pp.queryAdd("most.pblh_calc", bl_height_text_in);
      if (got_bl_height) {
          bl_height_text = amrex::toLower(bl_height_text_in);
      }
      if (bl_height_text == "none") {
          layer_height_mode = BLHeightMethod::None;
      } else if (bl_height_text == "twohalf") {
          layer_height_mode = BLHeightMethod::TWOHALF;
      } else if (bl_height_text == "twohalf_edmf") {
          layer_height_mode = BLHeightMethod::TWOHALF_EDMF;
      } else if (bl_height_text == "ysu") {
          layer_height_mode = BLHeightMethod::YSU;
      } else if (bl_height_text == "mrf") {
          layer_height_mode = BLHeightMethod::MRF;
      } else if (bl_height_text == "ysunew") {
          static bool warned_ysu_alias = false;
          if (!warned_ysu_alias && amrex::ParallelDescriptor::IOProcessor()) {
              amrex::Warning(m_param_prefix + ".most.pblh_calc = YSURevised is deprecated; it is now YSU");
          }
          warned_ysu_alias = true;
          layer_height_mode = BLHeightMethod::YSU;
      } else {
          amrex::Abort("Unassigned BL_HEIGHT calc type!");
      }

      if (layer_height_mode != BLHeightMethod::None || m_include_w_scale) {
          AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
              m_face.coordDir() == 2 && m_face.isLow(),
              "SIMILARITY PBL-height calculation and conv_vel correction are supported only on the z-low face.");
      }

      if (m_include_w_scale && (layer_height_mode == BLHeightMethod::None)) {
          amrex::Abort("sim.most.include_wstar requires a PBL height: set "
                       "sim.most.pblh_calc to TWOHALF, or to TWOHALF_EDMF, YSU or MRF "
                       "with the same sim.pbl_scheme");
      }

      if (m_ext_model) {
          use_ext_model = true;
          amrex::Print() << " Using fluxes from surface model!" << std::endl;
          ext_model_fluxes = m_ext_model->exports_fluxes();
      }

      {
          amrex::Real pot_sst = amrex::Real(-1.);
          amrex::Real fixed_temp = amrex::Real(-1.);
          amrex::Real legacy_in = amrex::Real(-1.);
          const bool has_potential_surf_temp = pp.query("most.pot_surf_temp", pot_sst);
          const bool has_fixed_temp = pp.query("most.abs_surf_temp", fixed_temp);
          const bool has_legacy = pp.query("most.surf_theta_value",     legacy_in);
          if (int(has_potential_surf_temp) + int(has_fixed_temp) + int(has_legacy) > 1) {
              amrex::Abort("Specify only one of most.pot_surf_temp, most.abs_surf_temp "
                           "and the deprecated most.surf_theta_value");
          }
          if ((has_potential_surf_temp && !(pot_sst > amrex::Real(0))) ||
              (has_fixed_temp && !(fixed_temp > amrex::Real(0))) ||
              (has_legacy && !(legacy_in > amrex::Real(0)))) {
              amrex::Abort("most.pot_surf_temp, most.abs_surf_temp and most.surf_theta_value "
                           "must be positive band_values [K]");
          }
          if (has_legacy) {
              amrex::Print() << "WARNING: most.surf_theta_value is deprecated and is read as a surface "
                             << "potential temperature; use most.pot_surf_temp (potential) or "
                             << "most.abs_surf_temp (absolute) instead" << std::endl;
              pot_sst = legacy_in;
          }
          if (has_fixed_temp) {
              surf_theta_value = fixed_temp;
              surf_theta_is_fixed = true;
          } else {
              surf_theta_value = pot_sst;
          }
      }
      const bool atmsim_t_set = (surf_theta_value > amrex::Real(0));
      if (atmsim_t_set) { fallback_land_temp  = surf_theta_value; }

      if (surf_theta_is_fixed) {
          AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
              m_face.coordDir() == 2 && m_face.isLow() && m_terrain_kind != TerrainKind::EB,
              "most.abs_surf_temp is supported only on the z-low face without EB terrain");
          AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
              flux_method != FluxMethod::USER_SPEC && flux_method != FluxMethod::SEA_FLUX,
              "most.abs_surf_temp is not supported with user_spec or sea_flux fluxes; "
              "use most.pot_surf_temp");
      }

      bool atmsim_q_set = false;
      if (moisture_active) {
          pp.queryAdd("most.surf_q_value", surf_q_value);
          atmsim_q_set = (surf_q_value >= amrex::Real(0));
      }
      if (atmsim_q_set) { fallback_land_moist = surf_q_value; }

      if (flux_method == FluxMethod::USER_SPEC ||
          flux_method == FluxMethod::SEA_FLUX) {
          theta_method = ThetaMethod::FIXED_THETA_FLUX;
          moist_method = MoistMethod::FIXED_MOIST_FLUX;
          pp.get("most.ustar", input_u_scale);
          pp.get("most.temp_star", input_t_scale);
          pp.get("most.moist_star", input_q_scale);
          pp.queryAdd("most.rhosurf", input_rho_surf);
          if (input_q_scale != 0) {
              AMREX_ASSERT_WITH_MESSAGE(moisture_active,
              "Specified user_spec SIMILARITY qv flux without humidity_in model!");
          }
          amrex::Print() << "Using specified ustar, temp_star, moist_star for SIMILARITY = "
                         << input_u_scale << " " << input_t_scale << " "
                         << input_q_scale << std::endl;

      } else if (flux_method == FluxMethod::BULK_TRANSFER) {
          m_bulk_use_fixed_theta_flux = (pp.query("most.boundary_temp_flux", m_bulk_fixed_theta_flux) != 0);
          pp.get("most.Cd", m_drag_coeff);
          if (m_bulk_use_fixed_theta_flux) {
              if (!std::isfinite(m_bulk_fixed_theta_flux)) {
                  amrex::Abort("sim.most.boundary_temp_flux must be a finite number");
              }
              if (pp.contains("most.surf_warm_rate")) {
                  amrex::Abort("sim.most.boundary_temp_flux with sfc_layer.flux_method = bulk_transfer "
                               "imposes the surface heat flux; it may not be combined with "
                               "sim.most.surf_warm_rate");
              }
              if (pp.query("most.Ch", m_heat_coeff)) {
                  amrex::Print() << "WARNING: sim.most.Ch is not used: sim.most.boundary_temp_flux "
                                 << "imposes the bulk_transfer heat flux" << std::endl;
              }
          } else {
              pp.get("most.Ch", m_heat_coeff);
          }
          pp.get("most.Cq", m_vapor_transfer_coef);
          AMREX_ALWAYS_ASSERT_WITH_MESSAGE(atmsim_t_set,
              "bulk_transfer fluxes need most.pot_surf_temp or most.abs_surf_temp");
          fallback_land_temp = surf_theta_value;
          pp.get("most.surf_q_value", fallback_land_moist);
          if (m_bulk_use_fixed_theta_flux) {
              amrex::Print() << "Using specified Cd, Cq for SIMILARITY = " << m_drag_coeff << " " << m_vapor_transfer_coef
                             << " with an imposed surface heat flux most.boundary_temp_flux = "
                             << m_bulk_fixed_theta_flux << " K m/s" << std::endl;
          } else {
              amrex::Print() << "Using specified Cd, Ch, Cq for SIMILARITY = "
                             << m_drag_coeff << " " << m_heat_coeff << " "
                             << m_vapor_transfer_coef << std::endl;
          }

      } else {
          if (atmsim_t_set) {
              theta_method = ThetaMethod::FIXED_SURF_THETA;
              pp.queryAdd("most.surf_warm_rate", surf_warm_rate);

              surf_warm_rate /= amrex::Real(3600.0);

              if (pp.query("most.boundary_temp_flux", boundary_temp_flux)) {
                  amrex::Abort("Can only specify one of boundary_temp_flux or surf_warm_rate");
              }
          } else {
              pp.queryAdd("most.boundary_temp_flux", boundary_temp_flux);

              if (pp.query("most.surf_warm_rate", surf_warm_rate)) {
                  amrex::Abort("Can only specify one of boundary_temp_flux or surf_warm_rate");
              }
              if (std::abs(boundary_temp_flux) >
                  std::numeric_limits<amrex::Real>::epsilon()) {
                  theta_method = ThetaMethod::FIXED_THETA_FLUX;
              } else {
                  theta_method = ThetaMethod::ADIABATIC;
              }
          }

          if (atmsim_q_set) {
              moist_method = MoistMethod::FIXED_SURF_Q;
          } else {
              pp.queryAdd("most.boundary_moist_flux", boundary_moist_flux);
              if (std::abs(boundary_moist_flux) >
                  std::numeric_limits<amrex::Real>::epsilon()) {
                  moist_method = MoistMethod::FIXED_MOIST_FLUX;
              } else {
                  moist_method = MoistMethod::ADIABATIC;
              }
          }
      }

      if (theta_method == ThetaMethod::FIXED_THETA_FLUX ||
          (theta_method == ThetaMethod::ADIABATIC &&
           moist_method == MoistMethod::ADIABATIC)) {
          AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
              m_face.coordDir() == 2 && m_face.isLow(),
              "FIXED_THETA_FLUX and ADIABATIC surface-layer fluxes are supported only on the z-low face.");
      }

      if (flux_method == FluxMethod::SEA_FLUX)
      {
          pp.queryAdd("most.sea_flux.pot_temp_z0", ref_theta_rough);
          pp.queryAdd("most.sea_flux.sat_vapor_z0", ref_qsat_rough);
      }

      std::string deprecated_input;
      if (pp.queryAdd("most.roughness_type", deprecated_input) > 0) {
          amrex::Abort("most.roughness_type is deprecated; use "
                       "most.roughness_type_land and/or most.roughness_type_sea");
      }

      std::string rough_land_text_in;
      std::string rough_land_text{"constant"};
      auto got_rough_land =
          pp.queryAdd("most.roughness_type_land", rough_land_text_in);
      if (got_rough_land) {
          rough_land_text = amrex::toLower(rough_land_text_in);
      }
      if (rough_land_text == "constant") {
          rough_method_land = RoughMethod::FIXED_Z0;
      } else if (rough_land_text == "vegetation_table") {
          rough_method_land = RoughMethod::LAND_COVER_TABLE;
          const std::string key = a_input_scope + ".most.roughness_type_land = vegetation_table";
          if (m_face != amrex::Orientation(2, amrex::Orientation::low)) {
              amrex::Abort(key + " is supported only on the z-low face");
          }
          if (flux_method != FluxMethod::MOST_FLUX && flux_method != FluxMethod::ROTATED_FLUX) {
              amrex::Abort(key + " needs the moeng or rotate flux type: the user_spec, sea_flux and "
                           "bulk_transfer fluxes use no rough_len length over land");
          }
          if (m_terrain_kind == TerrainKind::EB) {
              amrex::Abort(key + " is not supported with EB terrain: the map is planar");
          }
          if (pp.contains("most.roughness_file_name")) {
              amrex::Abort(key + " cannot be used with " + a_input_scope +
                           ".most.roughness_file_name: both give each column its rough_len");
          }
      } else {
          amrex::Abort("Unassigned SIMILARITY rough_len type for land: " + rough_land_text_in +
                       " (constant or vegetation_table)");
      }

      pp.queryAdd("most.smooth_flow_viscosity", smooth_flow_limit);
      amrex::Print() << "The smooth-flow limit will be included for variable rough_len models over sea: " << smooth_flow_limit << "\n";

      std::string rough_sea_text_in;
      std::string rough_sea_text{"charnock"};
      auto got_rough_sea = pp.queryAdd("most.roughness_type_sea", rough_sea_text_in);
      if (got_rough_sea) {
          rough_sea_text = amrex::toLower(rough_sea_text_in);
      }
      if (rough_sea_text == "charnock") {
          rough_method_sea = RoughMethod::STRESS_SCALED;
          pp.queryAdd("most.charnock_constant", ustar_scale_coeff);
          if (ustar_scale_coeff > 0) {
              amrex::Print() << "If there is water, Charnock relation with C_a="
                             << ustar_scale_coeff << " will be used" << std::endl;
          } else {
              amrex::Print() << "If there is water, Charnock relation with variable "
                  "Charnock parameter (COARE3.0) will be used" << std::endl;
          }
      } else if (rough_sea_text == "coare3.0") {
          rough_method_sea = RoughMethod::STRESS_SCALED;
          amrex::Print() << "If there is water, Charnock relation with variable "
              "Charnock parameter (COARE3.0) will be used" << std::endl;
          ustar_scale_coeff = -1;
      } else if (rough_sea_text == "donelan") {
          rough_method_sea = RoughMethod::SPEED_DRAG;
      } else if (rough_sea_text == "modified_charnock") {
          rough_method_sea = RoughMethod::DEPTH_STRESS_SCALED;
          pp.queryAdd("most.modified_charnock_depth", depth);
          if (depth < amrex::Real(10.0) || depth > amrex::Real(100.0) ) {
              amrex::Print() << "Specified depth of " << depth
                             << " is outside the valid range of [10 100], resetting to bounds now."
                             << std::endl;
          }
          depth = amrex::min(amrex::max(depth,amrex::Real(10.0)),amrex::Real(100.0));
      } else if (rough_sea_text == "wave_coupled") {
          rough_method_sea = RoughMethod::WAVE_MODEL_ROUGH;
      } else if (rough_sea_text == "constant") {
          rough_method_sea = RoughMethod::FIXED_Z0;
      } else {
          amrex::Abort("Unassigned SIMILARITY rough_len type for sea!");
      }

      if (rough_method_land == RoughMethod::LAND_COVER_TABLE && m_roughness_given &&
          rough_method_sea != RoughMethod::FIXED_Z0) {
          amrex::Abort(a_input_scope + ".most.roughness_type_land = vegetation_table cannot be "
                       "used with " + a_input_scope + ".most.z0 unless " + a_input_scope +
                       ".most.roughness_type_sea = constant: the land columns take their "
                       "rough_len from the veg_type_map table, and most.z0 is then the rough_len "
                       "of the water columns only");
      }
      if (rough_method_land == RoughMethod::LAND_COVER_TABLE && !m_roughness_given &&
          rough_method_sea == RoughMethod::FIXED_Z0) {
          amrex::Abort(a_input_scope + ".most.roughness_type_land = vegetation_table with " +
                       a_input_scope + ".most.roughness_type_sea = constant needs " +
                       a_input_scope + ".most.z0, the rough_len of the water columns (for "
                       "instance 2e-4 m for a lake or calm sea)");
      }

      pp.queryAdd("most.drop_sst", m_ignore_sea);

      if (m_face.coordDir() == 2 && m_face.isLow()) {
          amrex::Vector<amrex::Real> current;
          if (pp.queryarr("most.surface_current", current)) {
              AMREX_ALWAYS_ASSERT_WITH_MESSAGE(current.size() == 2,
                  "most.surface_current takes two components, along x and y.");
              AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_terrain_kind != TerrainKind::EB,
                  "most.surface_current is not supported with EB terrain.");
              m_use_surface_drift = true;
              m_surface_drift_const[0] = current[0];
              m_surface_drift_const[1] = current[1];
          }
      }

      m_refresh_k_rans = (a_turb_settings.rans_model == ClosureType::tkeTransport &&
                         a_turb_settings.k_fixed_value_bc == true);
      if (m_refresh_k_rans) {
          AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
              m_face.coordDir() == 2 && m_face.isLow(),
              "RANS surface-layer k updates are supported only on the z-low face.");
      }
      if (m_refresh_k_rans) {
          inv_cmu_squared = one / (a_turb_settings.turb_visc_coeff_base * a_turb_settings.turb_visc_coeff_base);
          theta_ref_scale = a_turb_settings.theta_ref_scale;
          m_k_humid_buoyancy = a_turb_settings.rans_buoyancy_with_moisture && moisture_active;
      }

      m_stability = read_stability_funcs(pp);
      check_stability_functions_use();

  }

  void check_stability_functions_use () const
  {
      if (!m_stability.uses_quasi_normal()) { return; }
      const std::string key = m_param_prefix + ".most.stability_function_kind = qnse";
      if (flux_method != FluxMethod::MOST_FLUX && flux_method != FluxMethod::ROTATED_FLUX) {
          amrex::Abort(key + " needs the moeng flux type: the user_spec, sea_flux and bulk_transfer fluxes "
                       "use no similarity functions");
      }
      if (theta_method != ThetaMethod::FIXED_THETA_FLUX) {
          amrex::Abort(key + " needs a prescribed heat flux (most.boundary_temp_flux): the "
                       "prescribed-temperature kernels use the Jimenez (2012) functions on both "
                       "sides and the adiabatic kernels no stability function");
      }
  }

  void make_SurfaceBoundary_at_level (const int& lev,
                                   int nlevs,
                                   const amrex::Vector<amrex::MultiFab*>& mfv,
                                   std::unique_ptr<amrex::MultiFab>& pot_temp_prim,
                                   std::unique_ptr<amrex::MultiFab>& vapor_mix_prim,
                                   std::unique_ptr<amrex::MultiFab>& rain_mix_prim,
                                   std::unique_ptr<amrex::MultiFab>& z_phys_nd,
                                   amrex::MultiFab* sig_wave_height,
                                   amrex::MultiFab* WaveLength,
                                   amrex::MultiFab* turbDiffusivity,
                                   amrex::Vector<amrex::MultiFab*> land_store,
                                   amrex::Vector<std::string>      landsurf_data_name,
                                   amrex::Vector<amrex::MultiFab*> land_flux,
                                   amrex::Vector<std::string>      landsurf_flux_name,
                                   LevelFabVector& sst_by_lev,
                                   LevelFabVector& tsk_by_lev,
                                   amrex::Vector<std::unique_ptr<amrex::iMultiFab>>& land_flag_lev,
                                   const LevelFabVector* mapfac = nullptr)
  {
      m_averager.build_means_at_level(lev, mfv,
                                     pot_temp_prim, vapor_mix_prim, rain_mix_prim,
                                     z_phys_nd, mapfac);

      amrex::MultiFab& mf = *(mfv[0]);

      amrex::ParmParse pp(m_param_prefix);

      if (lev == 0) {
          const int nghost = 0;
          int land_mask_min = land_mask_min_reduce(*land_flag_lev[0].get(), nghost);
          amrex::ParallelDescriptor::ReduceIntMin(land_mask_min);

          m_var_roughness = (land_mask_min < 1) & (rough_method_sea != RoughMethod::FIXED_Z0);
          if (m_var_roughness) {
              AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                  m_face.coordDir() == 2 && m_face.isLow(),
                  "Variable sea rough_len surface-layer fluxes are supported only on the z-low face.");

              std::string rough_sea_text{"charnock"};
              pp.queryAdd("most.roughness_type_sea", rough_sea_text);
              amrex::Print() << "Variable sea rough_len (type " << rough_sea_text
                             << ")" << std::endl;
          }

          AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!m_use_surface_drift || land_mask_min < 1,
              "The surface current (most.surface_current or sim.couple_currents) moves "
              "only water, and the surface has none: set sim.on_land = 0 or supply a land "
              "mask with water.");
      }

      if (m_eddy_diff_lev.size() < lev+1) {
          m_wave_height_lev.resize(nlevs);
          m_wave_length_lev.resize(nlevs);
          m_eddy_diff_lev.resize(nlevs);

          m_land_data_lev.resize(nlevs);
          m_land_model_flux_lev.resize(nlevs);

          m_sea_lev.resize(nlevs);
          m_skin_lev.resize(nlevs);
          m_land_mask_lev.resize(nlevs);

          m_coupled_sea_lev.resize(nlevs, nullptr);
          m_coupled_sea_valid_lev.resize(nlevs, nullptr);

          m_surface_drift_x.resize(nlevs);
          m_surface_drift_y.resize(nlevs);
          m_rel_u_wind.resize(nlevs);
          m_rel_v_wind.resize(nlevs);
          m_coupled_drift_east_lev.resize(nlevs, nullptr);
          m_coupled_drift_north_lev.resize(nlevs, nullptr);
          m_coupled_drift_covered_lev.resize(nlevs, nullptr);
          m_coupled_drift_cos_lev.resize(nlevs, nullptr);
          m_coupled_drift_sin_lev.resize(nlevs, nullptr);
          m_coupled_frame_lev.resize(nlevs);
          m_coupled_frame_src_lev.resize(nlevs, nullptr);
          m_coupled_frame_src_ba_lev.resize(nlevs);
          m_coupled_frame_src_dm_lev.resize(nlevs);
          m_rel_k_upper.resize(nlevs, 0);
          m_rel_source_ba.resize(nlevs);

          z_0.resize(nlevs);
          u_scale.resize(nlevs);
          w_scale.resize(nlevs);
          tstar_mf.resize(nlevs);
          moisture_scale.resize(nlevs);
          temp_surf.resize(nlevs);
          surface_moisture.resize(nlevs);
          near_surf_source.resize(nlevs);
          mo_len.resize(nlevs);
          bl_height.resize(nlevs);
          m_plane_edges.resize(nlevs);
          m_land_model_held_profiles.resize(nlevs);
      }

      int sea_entry_count = sst_by_lev.size();
      m_sea_lev[lev].resize(sea_entry_count);
      for (int nt(0); nt < sea_entry_count; ++nt) {
          m_sea_lev[lev][nt] = sst_by_lev[nt].get();
      }
      int skin_entry_count = static_cast<int>(tsk_by_lev.size());
      m_skin_lev[lev].resize(skin_entry_count);
      for (int nt(0); nt < skin_entry_count; ++nt) {
          m_skin_lev[lev][nt] = tsk_by_lev[nt].get();
      }
      int land_mask_count = static_cast<int>(land_flag_lev.size());
      m_land_mask_lev[lev].resize(land_mask_count);
      for (int nt(0); nt < land_mask_count; ++nt) {
          m_land_mask_lev[lev][nt] = land_flag_lev[nt].get();
      }

      if (m_use_surface_drift) {
          define_surface_drift(lev, *mfv[Vars::xvel], *mfv[Vars::yvel]);
      }

      m_wave_height_lev[lev] = sig_wave_height;
      m_wave_length_lev[lev] = WaveLength;
      m_eddy_diff_lev[lev] = turbDiffusivity;

      pp.queryAdd("most.use_forcing_fluxes", m_use_forcing_fluxes);
      pp.queryAdd("most.use_sfc_sst", m_use_forcing_sea);
      if (rough_from_table() && m_use_forcing_fluxes) {
          amrex::Abort(m_param_prefix + ".most.roughness_type_land = vegetation_table cannot be "
                       "used with " + m_param_prefix + ".most.use_forcing_fluxes: the prescribed "
                       "fluxes use no rough_len length over land");
      }
      if (m_use_forcing_fluxes && m_use_forcing_sea) {
          amrex::Abort("Only one of most.use_forcing_fluxes and most.use_sfc_sst may be enabled");
      }
      if (m_bulk_use_fixed_theta_flux && (m_use_forcing_fluxes || m_use_forcing_sea)) {
          amrex::Abort("sim.most.boundary_temp_flux with sfc_layer.flux_method = bulk_transfer "
                       "imposes the surface heat flux; it cannot be combined with "
                       "most.use_forcing_fluxes or most.use_sfc_sst");
      }
      if (m_use_forcing_fluxes || m_use_forcing_sea) {
          if (m_use_forcing_fluxes) {
              AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!use_ext_model, "Cannot use surface flux forcing with LSM/CityCanopy model!");
              amrex::Real rho_surf_read = zero;
              pp.query("most.rhosurf", rho_surf_read);
              AMREX_ALWAYS_ASSERT_WITH_MESSAGE(rho_surf_read <= zero,
                  "most.rhosurf cannot be combined with most.use_forcing_fluxes");
          }
          if (m_terrain_kind == TerrainKind::EB) {
              amrex::Abort("Text-file surface forcing is not supported with EB terrain");
          }
          AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
              m_face.coordDir() == 2 && m_face.isLow(),
              "most.use_forcing_fluxes and most.use_sfc_sst are supported only on the z-low face.");

          std::string forcing_file = "";
          pp.queryAdd("most.forcing_file", forcing_file);
          if (forcing_file.empty()) {
              amrex::Abort("most.forcing_file must be set when using text-file surface forcing");
          }

          sfc = read_table(forcing_file, 1);

          const int min_entries = m_use_forcing_fluxes ? 5 : 2;
          if (static_cast<int>(sfc.size()) < min_entries) {
              amrex::Abort("Surface forcing file does not contain the required number of columns");
          }

          const amrex::Real origin_day = sfc[0][0];
          for (int i = 0; i < static_cast<int>(sfc[0].size()); ++i) {
              sfc[0][i] = 86400.0 * (sfc[0][i] - origin_day);
          }

          if (m_use_forcing_sea) {
              if (theta_method == ThetaMethod::FIXED_THETA_FLUX || surf_warm_rate != zero) {
                  amrex::Abort("most.use_sfc_sst cannot be combined with prescribed heat flux or surf_warm_rate");
              }
              if (moist_method == MoistMethod::FIXED_MOIST_FLUX) {
                  amrex::Abort("most.use_sfc_sst cannot be combined with prescribed humidity_in flux");
              }
              theta_method = ThetaMethod::FIXED_SURF_THETA;
              amrex::Print() << "Using SIMILARITY with prescribed SST from most.forcing_file '" << forcing_file << "' over sea" << std::endl;
          }

          if (m_use_forcing_fluxes) {
              flux_method = FluxMethod::USER_SPEC;
              amrex::Print() << "Using SIMILARITY with prescribed time-varying surface fluxes from '" << forcing_file << "'" << std::endl;
          }
      }
      check_stability_functions_use();

      if (surf_theta_is_fixed) {
          AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!m_use_forcing_fluxes,
              "most.abs_surf_temp cannot be combined with most.use_forcing_fluxes");
          AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
              (m_sea_lev[lev].empty() || !m_sea_lev[lev][0]) && !m_use_forcing_sea,
              "most.abs_surf_temp cannot be combined with SST/TSK or sfc-file SST input");
      }

      pp.queryAdd("most.use_lsm_skin_temperature", m_use_land_model_skin_temp);

      int data_count = static_cast<int>(land_store.size());
      int flux_count = static_cast<int>(land_flux.size());
      m_land_model_data_name.resize(data_count);
      m_land_data_lev[lev].resize(data_count);
      m_land_model_flux_name.resize(flux_count);
      m_land_model_flux_lev[lev].resize(flux_count);
      for (int n(0); n < data_count; ++n) {
          m_land_model_data_name[n]     = landsurf_data_name[n];
          m_land_data_lev[lev][n] = land_store[n];
          const std::string lower_name = amrex::toLower(landsurf_data_name[n]);
          if (lower_name == "sfc_tsurf_slot" || (m_use_land_model_skin_temp && lower_name == "t_sfc_mf") ||
              lower_name == "pottemp" || lower_name == "temp_surf") {
              m_has_land_model_tsurf  = true;
              m_land_model_tsurf_idx = n;
              m_land_model_tsurf_is_theta = (lower_name == "pottemp" || lower_name == "temp_surf");
          }
      }
      if (m_use_forcing_sea && m_use_coupled_sea) {
          amrex::Abort("most.use_sfc_sst cannot be combined with an ocean_vel LSM temp_surf input");
      }
      int n_valid_land_model_flux = 0;
      bool has_ground_heat_flux = false;
      for (int n(0); n < flux_count; ++n) {
          m_land_model_flux_name[n]     = landsurf_flux_name[n];
          m_land_model_flux_lev[lev][n] = land_flux[n];
          if (m_land_model_flux_lev[lev][n]) { ++n_valid_land_model_flux; }
          if (amrex::toLower(m_land_model_flux_name[n]) == "soil_t_flux") {
              has_ground_heat_flux = true;
          }
      }
      AMREX_ALWAYS_ASSERT((n_valid_land_model_flux==0 || n_valid_land_model_flux>=4 ||
                           (n_valid_land_model_flux==1 && has_ground_heat_flux)));
      if (n_valid_land_model_flux>=4) { m_has_land_model_fluxes = true; }

      const bool use_sea = (!m_sea_lev[lev].empty() && m_sea_lev[lev][0]);
      const bool use_skin = (!m_skin_lev[lev].empty() && m_skin_lev[lev][0]);

      if (m_bulk_use_fixed_theta_flux &&
          (use_sea || use_skin || m_has_land_model_tsurf || m_has_land_model_fluxes ||
           m_use_coupled_sea || use_ext_model)) {
          amrex::Abort("sim.most.boundary_temp_flux with sfc_layer.flux_method = bulk_transfer "
                       "imposes the surface heat flux; it cannot be combined with SST/TSK data, "
                       "a land-surface or surface model, or a coupled ocean_vel");
      }

      std::string fname;
      bool got_roughness = false;
      if ( (flux_method == FluxMethod::MOST_FLUX) ||
           (flux_method == FluxMethod::ROTATED_FLUX)) {
          int count = pp.countval("most.roughness_file_name");
          if (count > 1) {
              AMREX_ALWAYS_ASSERT(count >= lev+1);
              pp.query("most.roughness_file_name", fname, lev);
              got_roughness = true;
          } else if (count == 1) {
              if (lev == 0) {
                  pp.queryAdd("most.roughness_file_name", fname);
              } else {
                  fname = "";
              }
              got_roughness = true;
          }
      }
      if (got_roughness) {
          AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
              m_face.coordDir() == 2 && m_face.isLow(),
              "User_spec SIMILARITY rough_len is supported only on the z-low face.");
      }

      if (!atmsim_surface_boundary::planar_sources_ok_for_terrain(
              m_terrain_kind, use_sea, use_skin, m_use_coupled_sea,
              m_has_land_model_tsurf, m_has_land_model_fluxes)) {
          amrex::Abort(
              "EB SurfaceBoundary does not support planar SST/TSK, coupled SST, LSM surface "
              "temperature or fluxes; no mapping exists "
              "from those planar inputs to arbitrary EB cut cells.");
      }

      const int dir = m_face.coordDir();
      int sm_index;
      if (m_face.isLow()) {
          sm_index = m_geom[lev].Domain().smallEnd(dir);
      } else {
          sm_index = m_geom[lev].Domain().bigEnd(dir);
      }

      amrex::BoxArray ba = mf.boxArray();
      amrex::BoxArray ba_face_flux;
      amrex::IntVect ng{1,1,0};

      if (dir != 2) {
          const int domain_bottom_k = m_geom[lev].Domain().smallEnd(2);
          const int top_index_z = m_geom[lev].Domain().bigEnd(2);
          for (int ibox = 0; ibox < ba.size(); ++ibox) {
              AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                  ba[ibox].smallEnd(2) == domain_bottom_k && ba[ibox].bigEnd(2) == top_index_z,
                  "Surface layer boundaries on x/y faces require Cartesian grids that "
                  "span the full level z domain; partial-height refined grids and grids "
                  "decomposed in z are not supported. Set amr.max_grid_size_z accordingly.");
          }
      }

      if (m_terrain_kind == TerrainKind::EB) {
          ba_face_flux = ba;
          ng = amrex::IntVect{1,1,1};
      } else {
          amrex::BoxList bl2d = ba.boxList();
          for (auto& b : bl2d) {
            b.setRange(dir,sm_index);
          }
          ba_face_flux = amrex::BoxArray(std::move(bl2d));
          if (dir == 2) {
              ng = amrex::IntVect{1,1,0};
          } else {
              ng = mf.nGrowVect();
              ng[dir] = 0;
          }
      }

      const amrex::DistributionMapping& dm = mf.DistributionMap();
      const int ncomp = 1;

      if (m_terrain_kind != TerrainKind::EB && dir == 2) {
          const int boundary_plane_k = m_face.isLow()
              ? m_geom[lev].Domain().smallEnd(2)
              : m_geom[lev].Domain().bigEnd(2);
          m_plane_edges[lev].define(ba, ba_face_flux, dm, boundary_plane_k, m_face.isLow());
      }

      z_0[lev].define(ba_face_flux, dm, ncomp, ng);
      z_0[lev].setVal(fixed_roughness);
      if (got_roughness) {
          read_roughness_file(lev, fname);
      }

      if (!rough_from_table()) { check_ref_height_vs_roughness(lev); }

      u_scale[lev] = std::make_unique<amrex::MultiFab>(ba_face_flux, dm, ncomp, ng);
      u_scale[lev]->setVal(sentinel_large_value);

      w_scale[lev] = std::make_unique<amrex::MultiFab>(ba_face_flux, dm, ncomp, ng);
      w_scale[lev]->setVal(sentinel_large_value);

      tstar_mf[lev] = std::make_unique<amrex::MultiFab>(ba_face_flux, dm, ncomp, ng);
      tstar_mf[lev]->setVal(zero);

      moisture_scale[lev] = std::make_unique<amrex::MultiFab>(ba_face_flux, dm, ncomp, ng);
      moisture_scale[lev]->setVal(zero);

      mo_len[lev] = std::make_unique<amrex::MultiFab>(ba_face_flux, dm, ncomp, ng);
      mo_len[lev]->setVal(sentinel_large_value);

      bl_height[lev] = std::make_unique<amrex::MultiFab>(ba_face_flux, dm, ncomp, ng);
      bl_height[lev]->setVal(sentinel_large_value);

      temp_surf[lev] = std::make_unique<amrex::MultiFab>(ba_face_flux, dm, ncomp, ng);
      temp_surf[lev]->setVal(fallback_land_temp);

      surface_moisture[lev] = std::make_unique<amrex::MultiFab>(ba_face_flux, dm, ncomp, ng);
      surface_moisture[lev]->setVal(fallback_land_moist);

      m_land_model_held_profiles[lev].clear();
      if (lev > 0 && dir == 2 && m_face.isLow() && m_terrain_kind != TerrainKind::EB) {
          amrex::iMultiFab& held = m_land_model_held_profiles[lev];
          held.define(ba_face_flux, dm, 1, amrex::IntVect(1,1,0));
          held.setVal(0);
          for (amrex::MFIter mfi(held); mfi.isValid(); ++mfi) {
              if (m_plane_edges[lev].has_surface_source(mfi.index())) {
                  held[mfi].setVal<amrex::RunOn::Device>(1, mfi.validbox());
              }
          }
          held.FillBoundary(m_geom[lev].periodicity());
      }

      const amrex::iMultiFab& face_mask = *m_land_mask_lev[lev][0];
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          face_mask.boxArray().size() == mf.boxArray().size(),
          "Surface-layer mask and state must have the same number of boxes.");
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          face_mask.DistributionMap() == mf.DistributionMap(),
          "Surface-layer mask and state must have identical ownership.");
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          face_mask.boxArray().size() == u_scale[lev]->boxArray().size(),
          "Surface-layer mask and parameters must have the same number of boxes.");
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          face_mask.DistributionMap() == u_scale[lev]->DistributionMap(),
          "Surface-layer mask and parameters must have identical ownership.");

      set_immersed_face_params(lev);

      near_surf_source[lev] = std::make_unique<amrex::MultiFab>(ba_face_flux, dm, ncomp, ng);
      near_surf_source[lev]->setVal(
          surface_origin::origin_to_real(surface_origin::SurfaceOrigin::Missing));


      if (use_sea || use_skin || m_has_land_model_tsurf || m_use_coupled_sea || use_ext_model) {
          theta_method = ThetaMethod::FIXED_SURF_THETA;
          check_stability_functions_use();

          amrex::Print() << "Using SIMILARITY with specified surface temperature ";
          if (m_has_land_model_tsurf && !use_sea && !use_skin) {
              amrex::Print() << "(LSM: " << m_land_model_data_name[m_land_model_tsurf_idx] << ")";
          } else if (!use_sea && !use_skin) {
              amrex::Print() << "(land: T0, sea: none)";
          } else {
              m_ignore_sea = atmsim_surface_temperature::sea_is_ignored(m_ignore_sea, use_skin);
              if (use_skin) {
                  amrex::Print() << "(land: TSK, ";
              } else {
                  amrex::Print() << "(land: T0, ";
              }
              if (use_skin && !use_sea) {
                  amrex::Print() << "sea: TSK)";
              } else {
                  amrex::Print() << "sea: SST)";
                  AMREX_ALWAYS_ASSERT(m_sea_lev[lev][0]);
              }
          }
          if (m_use_coupled_sea) {
              amrex::Print() << " + coupled ocean_vel SST where covered";
          }
          amrex::Print() << std::endl;
      }
  }

  void set_immersed_face_params (const int& lev);

  void
  refresh_fluxes (const int& lev,
                 const double& time_from_origin,
                 const double& elapsed_low_time,
                 amrex::MultiFab& state_working,
                 const std::unique_ptr<amrex::MultiFab>& z_phys_nd,
                 const std::unique_ptr<amrex::MultiFab>& wall_dist_mf,
                 int max_iters = 100);

  template <typename FluxSolver>
  void iterate_fluxes (const int& lev,
                       const int& max_iters,
                       amrex::MultiFab& state_working,
                       const FluxSolver& similarity_flux,
                       bool on_land);

  void init_tke_from_u_scale (const int& lev,
                            amrex::MultiFab& cons,
                            const std::unique_ptr<amrex::MultiFab>& z_phys_nd,
                            const amrex::Real tke_scale = one,
                            const amrex::Real tke_depth = amrex::Real(700.0));

  void fill_plane_edges (const int& lev, amrex::MultiFab& mf);

  amrex::Real sfc_sum_reduce (const int& lev, const amrex::MultiFab& mf, int comp = 0) const;

  void impose_SurfaceBoundary_bcs (const int& lev,
                                amrex::Vector<const amrex::MultiFab*> mfs,
                                LevelFabVector& Stress_lev,
                                amrex::MultiFab* x_theta_flux,
                                amrex::MultiFab* y_theta_flux,
                                amrex::MultiFab* z_theta_flux,
                                amrex::MultiFab* x_vapor_flux,
                                amrex::MultiFab* y_vapor_flux,
                                amrex::MultiFab* z_vapor_flux,
                                const amrex::MultiFab* z_phys_mf,
                                amrex::MultiFab* mf_face_flux_out=nullptr);

  void impose_SurfaceBoundary_bcs_EB (const int& lev,
                                amrex::Vector<const amrex::MultiFab*> mfs,
                                amrex::Vector<LevelFabVector>& Stress_lev,
                                amrex::MultiFab* x_theta_flux,
                                amrex::MultiFab* y_theta_flux,
                                amrex::MultiFab* z_theta_flux,
                                amrex::MultiFab* x_vapor_flux,
                                amrex::MultiFab* y_vapor_flux,
                                amrex::MultiFab* z_vapor_flux);

  template <typename FluxEvaluator>
  void compute_SurfaceBoundary_bcs (const int& lev,
                                 amrex::Vector<const amrex::MultiFab*> mfs,
                                 LevelFabVector& Stress_lev,
                                 amrex::MultiFab* x_theta_flux,
                                 amrex::MultiFab* y_theta_flux,
                                 amrex::MultiFab* z_theta_flux,
                                 amrex::MultiFab* x_vapor_flux,
                                 amrex::MultiFab* y_vapor_flux,
                                 amrex::MultiFab* z_vapor_flux,
                                 const amrex::MultiFab* z_phys_mf,
                                 const FluxEvaluator& flux_evaluator,
                                 amrex::MultiFab* mf_face_flux_out=nullptr);

  template <typename FluxEvaluator>
  void compute_SurfaceBoundary_bcs_EB (const int& lev,
                                 amrex::Vector<const amrex::MultiFab*> mfs,
                                 amrex::Vector<LevelFabVector>& Stress_lev,
                                 amrex::MultiFab* x_theta_flux,
                                 amrex::MultiFab* y_theta_flux,
                                 amrex::MultiFab* z_theta_flux,
                                 amrex::MultiFab* x_vapor_flux,
                                 amrex::MultiFab* y_vapor_flux,
                                 amrex::MultiFab* z_vapor_flux,
                                 const FluxEvaluator& flux_evaluator);

  void derive_face_params_from_land_model_fluxes (const int& lev,
                                           amrex::MultiFab& state_working);

  [[nodiscard]] SurfaceFluxBundle get_land_model_flux_view (const int& lev,
                                                   const amrex::MFIter& mfi) const;

  void set_forcing_params_from_file (const int& lev,
                                        const amrex::MultiFab& state_working,
                                        const amrex::Real& theta_flux_in,
                                        const amrex::Real& q_flux_in,
                                        const amrex::Real& forcing_stress);

  void fill_tsurf_from_sea_and_skin (const int& lev,
                                    const double& time,
                                    const amrex::MultiFab& state_working,
                                    const std::unique_ptr<amrex::MultiFab>& z_phys_nd,
                                    atmsim_surface_temperature::ConvertFaultRecord* fail);

  void fill_tsurf_from_forcing_sea (const int& lev,
                                const double& time,
                                const amrex::MultiFab& state_working,
                                const std::unique_ptr<amrex::MultiFab>& z_phys_nd,
                                atmsim_surface_temperature::ConvertFaultRecord* fail);

  void fill_tsurf_from_coupled_sea (const int& lev,
                                    const amrex::MultiFab& state_working,
                                    const std::unique_ptr<amrex::MultiFab>& z_phys_nd,
                                    atmsim_surface_temperature::ConvertFaultRecord* fail);

  void fill_tsurf_from_absolute (const int& lev,
                                      const double& time,
                                      const amrex::MultiFab& state_working,
                                      const std::unique_ptr<amrex::MultiFab>& z_phys_nd,
                                      atmsim_surface_temperature::ConvertFaultRecord* fail);

  void fill_tsurf_from_skin_temp (const int& lev,
                                         const amrex::MultiFab& state_working,
                                         const std::unique_ptr<amrex::MultiFab>& z_phys_nd,
                                         atmsim_surface_temperature::ConvertFaultRecord* fail);

  void fill_qsurf_from_skin_humidity (const int& lev,
                                      const amrex::MultiFab& state_working,
                                      const std::unique_ptr<amrex::MultiFab>& z_phys_nd);

  void fill_qsurf_from_skin_humidity (const int& lev,
                                      const amrex::MultiFab& state_working,
                                      const std::unique_ptr<amrex::MultiFab>& z_phys_nd,
                                      atmsim_surface_temperature::ConvertFaultRecord* fail);

  void fill_qsurf_saturated (const int& lev,
                             const amrex::MultiFab& state_working,
                             const std::unique_ptr<amrex::MultiFab>& z_phys_nd);

  void fill_qsurf_saturated (const int& lev,
                             const amrex::MultiFab& state_working,
                             const std::unique_ptr<amrex::MultiFab>& z_phys_nd,
                             atmsim_surface_temperature::ConvertFaultRecord* fail);

  void set_bl_height (const int& lev, const amrex::MultiFab& bl_height_in);

  void update_forcing_time_idx (const amrex::Real& time);

  amrex::Real interpolate_forcing_series (const amrex::Real& time,
                                      int col) const;

  void get_land_model_tsurf (const int& lev,
                      const amrex::MultiFab& state_working,
                      const std::unique_ptr<amrex::MultiFab>& z_phys_nd,
                      atmsim_surface_temperature::ConvertFaultRecord* fail);

  void update_bl_height (const int& lev,
                    amrex::Vector<amrex::Vector<amrex::MultiFab>>& vars,
                    amrex::MultiFab* z_phys_center,
                    const MoistureSlots& humid_indices);

  void fill_bl_height_from_coarser (const int& lev);

  void inject_bl_height_from_coarser (const int& lev, amrex::MultiFab& fine) const;

  template <typename BLHeightEstimator>
  void compute_bl_height (const int& lev,
                     amrex::Vector<amrex::Vector<amrex::MultiFab>>& vars,
                     amrex::MultiFab* z_phys_center,
                     const BLHeightEstimator& est,
                     const MoistureSlots& humid_indices_in);

  void read_roughness_file (const int& lev,
                              const std::string& fname);

  void update_surf_theta (const double& time)
  {
      if (surf_theta_is_fixed) { return; }
      if (surf_warm_rate != 0) {
          int nlevs = static_cast<int>(temp_surf.size());
          for (int lev = 0; lev < nlevs; lev++) {
              if (!temp_surf[lev]) { continue; }
              temp_surf[lev]->setVal(surf_theta_value + surf_warm_rate * static_cast<amrex::Real>(time));
              amrex::Print() << "Surface temp at t=" << time << ": "
                             << surf_theta_value + surf_warm_rate * time << std::endl;
          }
      }
  }

  void update_mean_ptrs (const int& lev,
                        amrex::Vector<amrex::Vector<amrex::MultiFab>>& vars_prev,
                        LevelFabVector& pot_temp_prim,
                        LevelFabVector& vapor_mix_prim,
                        LevelFabVector& rain_mix_prim)
  {
      m_averager.refresh_field_ptrs(lev, vars_prev, pot_temp_prim, vapor_mix_prim, rain_mix_prim);
      if (m_use_surface_drift) {
          assemble_relative_winds(lev, vars_prev[lev][Vars::xvel], vars_prev[lev][Vars::yvel]);
          m_averager.set_wind_field_ptrs(lev, m_rel_u_wind[lev].get(), m_rel_v_wind[lev].get());
      }
  }

  void define_surface_drift (const int& lev, const amrex::MultiFab& xvel,
                               const amrex::MultiFab& yvel);

  void fill_surface_drift (const int& lev);

  void define_relative_winds (const int& lev, const amrex::MultiFab& xvel,
                                   const amrex::MultiFab& yvel, int top_face_k);

  void assemble_relative_winds (const int& lev, const amrex::MultiFab& xvel,
                                  const amrex::MultiFab& yvel);

  [[nodiscard]] bool use_surface_drift () const { return m_use_surface_drift; }

  [[nodiscard]] const amrex::MultiFab* get_surface_drift (const int& lev, int comp) const
  {
      const auto& current = (comp == 0) ? m_surface_drift_x : m_surface_drift_y;
      return (m_use_surface_drift && lev < static_cast<int>(current.size()))
             ? current[lev].get() : nullptr;
  }

  amrex::MultiFab* get_u_scale (const int& lev) { return u_scale[lev].get(); }

  amrex::MultiFab* get_w_scale (const int& lev) { return w_scale[lev].get(); }

  [[nodiscard]] bool computes_w_scale () const { return m_include_w_scale; }

  [[nodiscard]] bool computes_bl_height () const { return (layer_height_mode != BLHeightMethod::None); }

  amrex::MultiFab* get_t_scale (const int& lev) { return tstar_mf[lev].get(); }

  amrex::MultiFab* get_q_scale (const int& lev) { return moisture_scale[lev].get(); }

  amrex::MultiFab* get_mo_len (const int& lev) { return mo_len[lev].get(); }

  const stability_funcs& stability_functions () const { return m_stability; }

  amrex::MultiFab* find_pbl_depth (const int& lev) { return bl_height[lev].get(); }

  const amrex::MultiFab* get_surface_mean (const int& lev, int comp)
  {
      return m_averager.get_layer_mean(lev, comp);
  }

  bool mean_field_is_time_averaged () const { return m_averager.time_mean_enabled(); }

  int get_num_mean_fields () const { return m_averager.get_num_means(); }

  bool mean_field_is_initialized (const int& lev) const { return m_averager.time_mean_is_init(lev); }

  void set_mean_field_initialized (const int& lev) { m_averager.set_time_mean_init(lev); }

  amrex::MultiFab* get_mean_field_ptr (const int& lev, int comp) { return m_averager.get_layer_mean(lev, comp); }

  amrex::Vector<amrex::Real> get_mean_plane (const int& lev) const { return m_averager.get_plane_mean(lev); }

  bool set_mean_plane (const int& lev, const amrex::Vector<amrex::Real>& plane_mean_vals) { return m_averager.set_plane_mean(lev, plane_mean_vals); }

  amrex::MultiFab* get_surf_theta (const int& lev) { return temp_surf[lev].get(); }

  void set_skin_temp (const int& lev, const amrex::MultiFab* t_skin_mf)
  {
      if (lev >= static_cast<int>(m_skin_temp_lev.size())) {
          m_skin_temp_lev.resize(lev + 1, nullptr);
      }
      m_skin_temp_lev[lev] = t_skin_mf;
  }

  [[nodiscard]] std::string skin_temp_clash () const
  {
      if (m_terrain_kind == TerrainKind::EB) {
          return "the surface layer is on EB terrain";
      }
      if (m_use_frame) {
          return "sim.rotate_surface_flux is set";
      }
      if (theta_method != ThetaMethod::FIXED_SURF_THETA) {
          return "the surface layer does not compute its heat flux from a surface "
                 "temperature (set sim.most.pot_surf_temp or sim.most.abs_surf_temp, not a "
                 "flux or user_spec/bulk fluxes)";
      }
      if (surf_warm_rate != amrex::Real(0)) {
          return "sim.most.surf_warm_rate is set";
      }
      if (m_has_land_model_tsurf || use_ext_model) {
          return "a land-surface or surface model supplies the surface temperature";
      }
      return "";
  }

  void set_skin_humidity (const int& lev, const amrex::MultiFab* humidity_in,
                          bool with_resistance = false,
                          amrex::MultiFab* ground_fraction = nullptr)
  {
      if (lev >= static_cast<int>(m_skin_humidity_lev.size())) {
          m_skin_humidity_lev.resize(lev + 1, nullptr);
          m_skin_humidity_resist_lev.resize(lev + 1, 0);
          m_skin_ground_fraction_lev.resize(lev + 1, nullptr);
      }
      m_skin_humidity_lev[lev] = humidity_in;
      m_skin_humidity_resist_lev[lev] = with_resistance ? 1 : 0;
      m_skin_ground_fraction_lev[lev] = (humidity_in && with_resistance) ? ground_fraction : nullptr;
  }

  [[nodiscard]] std::string skin_moist_clash () const
  {
      const std::string temperature = skin_temp_clash();
      if (!temperature.empty()) { return temperature; }
      if (!moisture_active) {
          return "the run has no humidity_in model";
      }
      if (moist_method != MoistMethod::FIXED_SURF_Q) {
          return "the surface layer does not compute its humidity_in flux from a surface "
                 "mixing ratio (set sim.most.surf_q_value, not a flux)";
      }
      return "";
  }

  [[nodiscard]] std::string snow_rough_clash () const
  {
      if (m_terrain_kind == TerrainKind::EB) {
          return "the surface layer is on EB terrain";
      }
      if (flux_method != FluxMethod::MOST_FLUX && flux_method != FluxMethod::ROTATED_FLUX) {
          return "the surface layer's flux type is not moeng (or the rotated flux of "
                 "sim.rotate_surface_flux): the user_spec, sea_flux and bulk_transfer fluxes use no "
                 "rough_len length over land";
      }
      const amrex::ParmParse pp(m_param_prefix);
      if (pp.contains("most.roughness_file_name")) {
          return m_param_prefix + ".most.roughness_file_name gives each column its rough_len, "
                 "which the snowfall_src-free rough_len would replace";
      }
      return "";
  }

  bool set_fallback_roughness (amrex::Real z0)
  {
      if (m_roughness_given) { return false; }
      fixed_roughness = z0;
      amrex::ParmParse pp(m_param_prefix);
      pp.remove("most.z0");
      pp.add("most.z0", fixed_roughness);
      return true;
  }

  [[nodiscard]] amrex::Real rough_len () const { return fixed_roughness; }

  [[nodiscard]] bool rough_from_table () const
  {
      return rough_method_land == RoughMethod::LAND_COVER_TABLE;
  }

  [[nodiscard]] const std::string& input_namespace () const { return m_param_prefix; }

  [[nodiscard]] bool sea_rough_is_const () const
  {
      return rough_method_sea == RoughMethod::FIXED_Z0;
  }

  [[nodiscard]] bool land_roughness_is_static () const
  {
      return rough_method_land == RoughMethod::FIXED_Z0 ||
             rough_method_land == RoughMethod::LAND_COVER_TABLE;
  }

  void set_land_rough (int lev, const amrex::MultiFab& rough_profiles);

  void check_ref_height_vs_roughness (int lev) const
  {
      const amrex::MultiFab* ref_height = m_averager.get_ref_height(lev);
      if (ref_height && ref_height->boxArray() == z_0[lev].boxArray()) {
          amrex::MultiFab margin(z_0[lev].boxArray(), z_0[lev].DistributionMap(), 1, 0);
          amrex::MultiFab::Copy(margin, *ref_height, 0, 0, 1, 0);
          amrex::MultiFab::Subtract(margin, z_0[lev], 0, 0, 1, 0);
          if (margin.min(0) <= zero) {
              const std::string rough_key = rough_from_table()
                  ? "the rough_len of " + m_param_prefix + ".most.roughness_type_land = vegetation_table"
                    " (or of the water columns)"
                  : m_param_prefix + ".most.z0";
              amrex::Abort(m_param_prefix + ".most.ref_height (or the first cell center), "
                           + std::to_string(ref_height->min(0)) + " m at its lowest, must exceed "
                           + rough_key + ", "
                           + std::to_string(z_0[lev].max(0)) + " m at its largest, in every column");
          }
      }
  }

  bool use_forcing_fluxes () const { return m_use_forcing_fluxes; }

  bool rotates_sfc_fluxes () const { return m_use_frame; }

  void set_t_boundary (const int& lev, const amrex::Real sfc_tsurf_slot) { temp_surf[lev]->setVal(sfc_tsurf_slot); }

  amrex::MultiFab* get_surf_q (const int& lev) { return surface_moisture[lev].get(); }

  void set_qv_boundary (const int& lev, const amrex::Real q_surf_in) { surface_moisture[lev]->setVal(q_surf_in); }

  amrex::MultiFab* get_near_surf_source (const int& lev) { return near_surf_source[lev].get(); }

  amrex::MultiFab* get_ref_height (const int& lev) { return m_averager.get_ref_height(lev); }

  amrex::Real get_ref_height_min (const int& lev) { return (m_averager.get_ref_height(lev))->min(0); }

  amrex::MultiFab* get_rough (const int& lev) { return &z_0[lev]; }

  const amrex::MultiFab* get_rough (const int& lev) const { return &z_0[lev]; }

  bool sea_roughness_varies () const { return m_var_roughness; }

  amrex::iMultiFab* get_land_mask (const int& lev) { return m_land_mask_lev[lev][0]; }

  int land_mask_min_reduce (amrex::iMultiFab& land_flag,
                        const int& nghost)
  {
      int land_mask_min = amrex::ReduceMin(land_flag, nghost, [=] AMREX_GPU_HOST_DEVICE(
                      amrex::Box const& bx, amrex::Array4<int const> const& land_flags_arr) -> int
                      {
                          int local_min = std::numeric_limits<int>::max();
                          const auto lo = lbound(bx);
                          const auto hi = ubound(bx);
                          for (int j = lo.y; j <= hi.y; ++j) {
                              for (int i = lo.x; i <= hi.x; ++i) {
                                  local_min = std::min(local_min, land_flags_arr(i, j, 0));
                              }
                          }
                          return local_min;
                      });

      return land_mask_min;
  }

  void update_sea_ptr (const int lev, const int time_slot, amrex::MultiFab* sea_ptr) {
      AMREX_ALWAYS_ASSERT(time_slot >= 0 && time_slot < static_cast<int>(m_sea_lev[lev].size()));
      m_sea_lev[lev][time_slot] = sea_ptr;
  }

  void update_skin_ptr (const int lev, const int time_slot, amrex::MultiFab* skin_ptr) {
      AMREX_ALWAYS_ASSERT(time_slot >= 0 && time_slot < static_cast<int>(m_skin_lev[lev].size()));
      m_skin_lev[lev][time_slot] = skin_ptr;
  }

  void update_coupled_sea_ptr (const int lev,
                               amrex::MultiFab* sea_ptr,
                               amrex::iMultiFab* valid_flags_ptr) {
      m_coupled_sea_lev[lev]   = sea_ptr;
      m_coupled_sea_valid_lev[lev] = valid_flags_ptr;
  }

  void set_coupled_sst_on (const bool active) { m_use_coupled_sea = active; }

  void set_coupled_drift_active (const bool active)
  {
      if (!active || m_coupled_drift_active) { return; }
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!m_use_surface_drift,
          "most.surface_current cannot be combined with a coupled surface current "
          "(sim.couple_currents).");
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_face.coordDir() == 2 && m_face.isLow(),
          "A coupled surface current is supported only on the z-low face.");
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_terrain_kind != TerrainKind::EB,
          "A coupled surface current is not supported with EB terrain.");
      m_coupled_drift_active = true;
      m_use_surface_drift = true;
  }

  void update_coupled_surface_drift (const int& lev,
                                       const amrex::MultiFab& u_drift,
                                       const amrex::MultiFab& v_drift,
                                       const amrex::iMultiFab* covered,
                                       const amrex::MultiFab* grid_angle_cos,
                                       const amrex::MultiFab* rot_sin_mf);

  void set_surface_boundary_faces (const amrex::GpuArray<int, AMREX_SPACEDIM*2>& enabled_face_flags)
  {
      m_surface_boundary_faces = enabled_face_flags;
  }

  static amrex::Vector<amrex::Vector<amrex::Real>>
  read_table (const std::string& fname, const int skip_lines = 1);

  void fill_lateral_param_ghosts (const int& lev,
                                               amrex::MultiFab* chosen_field = nullptr);

  enum struct FluxMethod {
    MOST_FLUX = 0,
    USER_SPEC,
    BULK_TRANSFER,
    ROTATED_FLUX,
    SEA_FLUX
  };

  enum struct ThetaMethod {
    ADIABATIC = 0,
    FIXED_THETA_FLUX,
    FIXED_SURF_THETA
  };

  enum struct MoistMethod {
    ADIABATIC = 0,
    FIXED_MOIST_FLUX,
    FIXED_SURF_Q
  };

  enum struct RoughMethod {
    FIXED_Z0 = 0,
    STRESS_SCALED,
    DEPTH_STRESS_SCALED,
    SPEED_DRAG,
    WAVE_MODEL_ROUGH,
    LAND_COVER_TABLE
  };

  enum struct BLHeightMethod { None, TWOHALF, TWOHALF_EDMF, YSU, MRF };

  FluxMethod flux_method{FluxMethod::MOST_FLUX};
  ThetaMethod theta_method{ThetaMethod::ADIABATIC};
  MoistMethod moist_method{MoistMethod::ADIABATIC};
  RoughMethod rough_method_land{RoughMethod::FIXED_Z0};
  RoughMethod rough_method_sea{RoughMethod::STRESS_SCALED};
  BLHeightMethod layer_height_mode{BLHeightMethod::None};
  stability_funcs m_stability;

private:
  amrex::Orientation m_face;
  std::string m_param_prefix;
  amrex::Vector<amrex::Geometry> m_geom;
  amrex::Gpu::DeviceScalar<atmsim_surface_temperature::ConvertFaultRecord>
      m_convert_failure{atmsim_surface_temperature::ConvertFaultRecord{}};
  bool m_use_frame = false;
  amrex::GpuArray<int, AMREX_SPACEDIM*2> m_surface_boundary_faces{};
  double m_forcing_start_time;
  double m_forcing_end_time;
  double m_forcing_interval;

  bool m_include_w_scale = false;
  amrex::Real fixed_roughness{amrex::Real(0.1)};
  bool m_roughness_given{false};
  amrex::Real fallback_land_temp{amrex::Real(300.)};
  amrex::Real surf_theta_value{amrex::Real(-1.)};
  bool surf_theta_is_fixed{false};
  amrex::Real surf_warm_rate{0};
  amrex::Real boundary_temp_flux{0};
  amrex::Real fallback_land_moist{zero};
  amrex::Real surf_q_value{amrex::Real(-1.)};
  amrex::Real boundary_moist_flux{0};
  amrex::Real input_u_scale{0};
  amrex::Real input_t_scale{0};
  amrex::Real input_q_scale{0};
  amrex::Real input_rho_surf{0};
  bool surf_rho_given{false};
  amrex::Real ustar_scale_coeff{amrex::Real(0.0185)};
  bool smooth_flow_limit{true};
  amrex::Real depth{amrex::Real(30.0)};
  amrex::Vector<amrex::MultiFab> z_0;
  bool m_var_roughness{false};

  amrex::Real ref_theta_rough{amrex::Real(298.0)};
  amrex::Real ref_qsat_rough{amrex::Real(0.001)};

  bool moisture_active;
  bool m_has_land_model_fluxes = false;
  bool m_has_land_model_tsurf  = false;
  int  m_land_model_tsurf_idx = -1;
  bool m_land_model_tsurf_is_theta = false;
  bool m_use_land_model_skin_temp = false;

  bool m_use_forcing_fluxes = false;
  bool m_use_forcing_sea = false;
  int forcing_time_idx = 0;
  amrex::Vector<amrex::Vector<amrex::Real>> sfc;
  amrex::Real forcing_q_flux = zero;
  amrex::Real forcing_t_flux = zero;
  amrex::Real forcing_u_scale = zero;

  bool m_use_coupled_sea = false;

  amrex::Real m_drag_coeff = zero;
  amrex::Real m_heat_coeff = zero;
  amrex::Real m_vapor_transfer_coef = zero;
  bool m_bulk_use_fixed_theta_flux = false;
  amrex::Real m_bulk_fixed_theta_flux = zero;
  bool m_ignore_sea = false;

  amrex::Vector<const eb_*> m_eb_objects;
  TerrainKind m_terrain_kind;
  bool m_immersed_bldg_flag = false;
  amrex::Real m_rdOverCp = dry_r_over_spheat;
  SurfaceRefAverager m_averager;
  SurfaceCoupler* m_ext_model = nullptr;
  bool use_ext_model = false;
  bool ext_model_fluxes = false;
  LevelFabVector u_scale;
  LevelFabVector w_scale;
  LevelFabVector tstar_mf;
  LevelFabVector moisture_scale;
  LevelFabVector mo_len;
  LevelFabVector bl_height;
  LevelFabVector temp_surf;
  LevelFabVector surface_moisture;
  amrex::Vector<SurfaceProjector> m_plane_edges;
  amrex::Vector<amrex::iMultiFab> m_land_model_held_profiles;
  struct BLHeightProfiles
  {
      amrex::BoxArray ba;
      amrex::DistributionMapping dm;
      bool needed = false;
      bool spans_full_depth = true;
      amrex::BoxArray ba_profile;
      amrex::BoxArray ba_footprint;
      amrex::DistributionMapping dm_profile;
      amrex::MultiFab hold_profile;
      amrex::MultiFab hold_footprint;
  };
  amrex::Vector<BLHeightProfiles> m_bl_height_profiles;
  void define_bl_height_profiles (const int& lev,
                            const amrex::BoxArray& ba,
                            const amrex::DistributionMapping& dm);
  LevelFabVector near_surf_source;

  amrex::Vector<amrex::Vector<amrex::MultiFab*>>  m_sea_lev;
  amrex::Vector<amrex::Vector<amrex::MultiFab*>>  m_skin_lev;
  amrex::Vector<amrex::Vector<amrex::iMultiFab*>> m_land_mask_lev;

  amrex::Vector<amrex::MultiFab*>  m_coupled_sea_lev;
  amrex::Vector<amrex::iMultiFab*> m_coupled_sea_valid_lev;

  bool m_use_surface_drift = false;
  bool m_coupled_drift_active = false;
  amrex::Real m_surface_drift_const[2] = {zero, zero};
  LevelFabVector m_surface_drift_x;
  LevelFabVector m_surface_drift_y;
  amrex::Vector<const amrex::MultiFab*>  m_coupled_drift_east_lev;
  amrex::Vector<const amrex::MultiFab*>  m_coupled_drift_north_lev;
  amrex::Vector<const amrex::iMultiFab*> m_coupled_drift_covered_lev;
  amrex::Vector<const amrex::MultiFab*>  m_coupled_drift_cos_lev;
  amrex::Vector<const amrex::MultiFab*>  m_coupled_drift_sin_lev;
  LevelFabVector m_coupled_frame_lev;
  amrex::Vector<const amrex::MultiFab*>  m_coupled_frame_src_lev;
  amrex::Vector<amrex::BoxArray>            m_coupled_frame_src_ba_lev;
  amrex::Vector<amrex::DistributionMapping> m_coupled_frame_src_dm_lev;
  LevelFabVector m_rel_u_wind;
  LevelFabVector m_rel_v_wind;
  amrex::Vector<int> m_rel_k_upper;
  amrex::Vector<amrex::BoxArray> m_rel_source_ba;
  amrex::Vector<const amrex::MultiFab*> m_skin_temp_lev;
  amrex::Vector<const amrex::MultiFab*> m_skin_humidity_lev;
  amrex::Vector<int> m_skin_humidity_resist_lev;
  amrex::Vector<amrex::MultiFab*> m_skin_ground_fraction_lev;
  amrex::Vector<amrex::Vector<amrex::MultiFab*>>  m_land_data_lev;
  amrex::Vector<amrex::Vector<amrex::MultiFab*>>  m_land_model_flux_lev;
  amrex::Vector<std::string> m_land_model_data_name;
  amrex::Vector<std::string> m_land_model_flux_name;
  amrex::Vector<amrex::MultiFab*> m_wave_height_lev;
  amrex::Vector<amrex::MultiFab*> m_wave_length_lev;
  amrex::Vector<amrex::MultiFab*> m_eddy_diff_lev;

  bool m_refresh_k_rans = false;
  bool m_k_humid_buoyancy = false;
  amrex::Real inv_cmu_squared = zero;
  amrex::Real theta_ref_scale = zero;
};

#endif
