#ifndef ATMSIM_SLAND_H
#define ATMSIM_SLAND_H

#include <set>
#include <unordered_set>
#include <string>
#include <vector>
#include <memory>
#include <ctime>

#include <AMReX_FArrayBox.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_iMultiFab.H>
#include <AMReX_TableData.H>
#include <AMReX_ParmParse.H>

#include <AtmSim_NullSurf.H>
#include <AtmSim_IndexMap.H>
#include <AtmSim_StateData.H>
#include <ATMSIM_TerrainGeometry.H>
#include <AtmSim_LSM_Types.H>

#include <AtmSim_NCIface.H>

namespace LsmVar_SLAND {
   enum {
      sfc_tsurf_slot = 0,
      ustar,
      temp_star,
      moist_star,
      tref,
      ref_humidity_id,
      pref,
      dref,
      wind_ref_x,
      ref_wind_y,
      ref_rain_rate,
      ref_sw_dir_vis,
      ref_sw_dir_nir,
      ref_sw_dif_vis,
      ref_sw_dif_nir,
      ref_lw_down,
      cos_solar_zenith,
      tv,
      mv,
      soil_temp,
      soil_moist,
      sand_percent,
      clay_percent,
      soil_layer_depth,
      node_height,
      iface_z,
      soil_moist_nudge,
      soil_temp_nudge,
      wetness_over_sat,
      soil_relax_height,
      soil_temp_obs,
      soil_moist_obs,
       soil_transpiration_frac,
       wet_field_cap,
      wet_wilt_point,
      soil_heat_capacity,
      soil_thermal_cond,
      soil_porosity,
      theta_fc_mf,
      theta_wp_mf,
      sat_potential,
      soil_clapp_b,
      ks,
      lai,
      veg_kind,
      soil_category,
      cover_fraction,
      veg_fraction_min,
      veg_fraction_max,
      bottom_flux_u,
      bottom_flux_v,
      bottom_flux_q,
      bottom_flux_t,
      precip_rate_surf,
      surface_emissivity,
      surface_albedo_nir,
      surface_albedo_vis,
      surface_albedo_nir_diffuse,
      surface_albedo_vis_diffuse,
      VarCount
  };
}

namespace LsmFlux_SLAND {
    enum {
      t_flux_slot = 0,
      vapor_sfc_flux,
      stress13_mf,
      stress23_mf,
      mo_len,
      VarCount
    };
}

namespace SLAND_NetRad {
   enum {
     net_swup_canopy = 0,
     net_swup_ground,
     net_swdn_canopy,
     net_swdn_ground,
     net_sw_canopy,
     net_sw_ground,
     canopy_lw_emit,
     ground_lw_emit,
     net_lwup_canopy,
     net_lwup_ground,
     net_lwdn_canopy,
     net_lwdn_ground,
     net_lw_canopy,
     net_lw_ground,
     net_rad_canopy,
     net_rad_ground,
     VarCount
   };
}

namespace SLAND_Diag {
   enum {
     surface_precip_mf = 0,
     precip_rate_in,
     surface_precip,
     runoff_sfc_flux,
     drain,
     bottom_drain_flux,
     evap_wet,
     ground_heat_flux,
     VarCount
    };
}

namespace SLAND_DST {
    enum {
        therm_cond_idx,
        st_heat_cap,
        st_eff_conduct,
        alpha,
        beta,
        VarCount
    };
}
namespace SLAND_DSW {
    enum {
        wetness_weight,
        shallow_eff_cond,
        shallow_eff_vel,
        alpha,
        beta,
        layer_depth_mm,
        VarCount
    };
}

using SLandParameterTable = std::unordered_map<std::string, amrex::Vector<std::pair<std::string, amrex::Vector<amrex::Real>>>>;

struct SLandCellFailure {
    enum Code : int {
        none = 0,
        soil_state_nonfinite,
        ground_energy_nonfinite,
        ref_below_disp_height
    };
    int code = none;
    int i = 0;
    int j = 0;
    int k = 0;
    amrex::Real fail_value_first = 0.0;
    amrex::Real first_num = 0.0;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void sland_record_failure (SLandCellFailure* fail, const int code, const int i, const int j,
                         const amrex::Real fail_value_first, const amrex::Real first_num,
                         const int k = 0) noexcept
{
    if (amrex::Gpu::Atomic::CAS(&fail->code, static_cast<int>(SLandCellFailure::none), code)
        == static_cast<int>(SLandCellFailure::none)) {
        fail->i = i;
        fail->j = j;
        fail->k = k;
        fail->fail_value_first = fail_value_first;
        fail->first_num = first_num;
    }
}

class SLM : public NoLandSurf {

    using SharedFabHandle = std::shared_ptr<amrex::MultiFab>;

public:
    using NoLandSurf::Init;

    SLM () {}

    virtual ~SLM ();

    void
    Define (SolverSettings& sc) override;

    void
    Init (const int&  ,
          const amrex::MultiFab& state_working,
          const amrex::MultiFab& u_wind_in,
          const amrex::MultiFab& v_wind_in,
          const amrex::Geometry& geom,
          const amrex::Geometry& geom0,
          amrex::Vector<amrex::BCRec>& domain_bc_records,
          amrex::IntVect& refRatio,
          const amrex::Real& dt,
          std::unique_ptr<amrex::MultiFab>& z_phys_nd_given,
          amrex::Vector<amrex::Vector<std::string>>& init_data_paths) override;

    void
    Land_Regrid_Level (const int& lev,
                      const amrex::MultiFab& state_working,
                      const amrex::MultiFab& u_wind_in,
                      const amrex::MultiFab& v_wind_in,
                      const amrex::Geometry& geom,
                      const amrex::Geometry& geom0,
                      amrex::Vector<amrex::BCRec>& domain_bc_records,
                      amrex::IntVect& refRatio,
                      const amrex::Real& dt,
                      std::unique_ptr<amrex::MultiFab>& z_phys_nd_given,
                      amrex::Vector<amrex::Vector<std::string>>& init_data_paths,
                      const amrex::Geometry& donor_geom,
                      const amrex::Geometry& donor_land_geom,
                      const amrex::IntVect& donor_ref_ratio,
                      const bool has_donor_level) override;

    void
    Advance (const double& dt) override;

    void
    Advance (const amrex::Real& dt,
             const amrex::Real& t_new,
             const amrex::Real& t_start_val) override;

    void
    AdvanceSLand ();

    amrex::MultiFab*
    Land_Data_Ptr (const int& fieldIndex) override
    {
        AMREX_ALWAYS_ASSERT(fieldIndex < SLM::m_data_var_count && fieldIndex >= 0);
        int lsmVarId = LsmDataVarIndex[fieldIndex];
        AMREX_ALWAYS_ASSERT(lsmVarId < LsmVar_SLAND::VarCount && lsmVarId>=0);
        return lsm_var_fields[lsmVarId].get();
    }

    amrex::MultiFab*
    Land_Flux_Ptr (const int& fieldIndex) override
    {
        AMREX_ALWAYS_ASSERT(fieldIndex < SLM::m_flux_var_count && fieldIndex >= 0);
        int lsmVarId = LsmFluxVarIndex[fieldIndex];
        AMREX_ALWAYS_ASSERT(lsmVarId < LsmFlux_SLAND::VarCount && lsmVarId>=0);
        return lsm_flux_fields[lsmVarId].get();
    }

    amrex::Geometry
    Land_Geom ( ) override { return m_land_geom; }

    amrex::Geometry
    Land_Atmos_Geom () override { return m_geom; }

    void
    Land_Set_Donor_Data_Ptr (const int& fieldIndex,
                             amrex::MultiFab* source_var_in) override
    {
        AMREX_ALWAYS_ASSERT(fieldIndex >= 0 && fieldIndex < m_data_var_count);
        if (static_cast<int>(source_var_list.size()) != m_data_var_count) {
            source_var_list.resize(m_data_var_count, nullptr);
        }
        source_var_list[fieldIndex] = source_var_in;
    }

    void
    Land_Set_Donor_Flux_Ptr (const int& fieldIndex,
                             amrex::MultiFab* source_flux_in) override
    {
        AMREX_ALWAYS_ASSERT(fieldIndex >= 0 && fieldIndex < m_flux_var_count);
        if (static_cast<int>(source_flux_list.size()) != m_flux_var_count) {
            source_flux_list.resize(m_flux_var_count, nullptr);
        }
        source_flux_list[fieldIndex] = source_flux_in;
    }

    int
    Land_Unmapped_Size () override { return static_cast<int>(unmapped_field_list.size()); }

    amrex::MultiFab*
    Land_Unmapped_Ptr (const int& fieldIndex) override
    {
        AMREX_ALWAYS_ASSERT(fieldIndex >= 0 && fieldIndex < static_cast<int>(unmapped_field_list.size()));
        return lsm_var_fields[unmapped_field_list[fieldIndex]].get();
    }

    void
    Land_Set_Donor_Unmapped_Ptr (const int& fieldIndex,
                                  amrex::MultiFab* source_var_in) override
    {
        AMREX_ALWAYS_ASSERT(fieldIndex >= 0 && fieldIndex < static_cast<int>(unmapped_field_list.size()));
        if (source_unmapped_list.size() != unmapped_field_list.size()) {
            source_unmapped_list.resize(unmapped_field_list.size(), nullptr);
        }
        source_unmapped_list[fieldIndex] = source_var_in;
    }

    int
    Land_Surface_State_Size () override { return static_cast<int>(surface_field_list().size()); }

    amrex::MultiFab*
    Land_Surface_State_Ptr (const int& fieldIndex) override
    {
        const auto fields = surface_field_list();
        AMREX_ALWAYS_ASSERT(fieldIndex >= 0 && fieldIndex < static_cast<int>(fields.size()));
        return fields[fieldIndex];
    }

    void
    Land_Set_Donor_Surface_State_Ptr (const int& fieldIndex,
                                      amrex::MultiFab* source_var_in) override
    {
        const int n = static_cast<int>(surface_field_list().size());
        AMREX_ALWAYS_ASSERT(fieldIndex >= 0 && fieldIndex < n);
        if (static_cast<int>(source_surface_list.size()) != n) {
            source_surface_list.resize(n, nullptr);
        }
        source_surface_list[fieldIndex] = source_var_in;
    }

    amrex::Vector<amrex::MultiFab*>
    surface_field_list ()
    {
        return {&mw, &mws, &canop_temp_mf, &canopy_air_temp, &canopy_air_q, &ground_skin_temp, &prev_albedo_field, &snow_age_tau_field};
    }

    bool
    Land_Has_Atmos_State () override { return atmos_data_loaded; }

    void
    Land_Set_Donor_Has_Atmos_State (bool source_atmos_present_in) override
    {
        source_atmos_present = source_atmos_present_in;
    }

    void
    Land_Interpolate_From_Donor (const amrex::Geometry& donor_geom,
                                 const amrex::Geometry& donor_land_geom,
                                 const amrex::IntVect& ref_ratio,
                                 LandTransferMode mode) override;

    int
    Land_Data_Size () override { return SLM::m_data_var_count; }

    int
    Land_Flux_Size () override { return SLM::m_flux_var_count; }

    std::string
    Land_DataName (const int& fieldIndex) override
    {
        AMREX_ALWAYS_ASSERT(fieldIndex < SLM::m_data_var_count && fieldIndex >= 0);
        return LsmDataLabel[fieldIndex];
    }

    int
    Land_DataIndex (const std::string &varname) override
    {
        int fieldIndex = -1;
        std::string lower_varname = amrex::toLower(varname);
        for (int idx(0); idx<SLM::m_data_var_count; ++idx) {
            if (lower_varname == amrex::toLower(Land_DataName(idx))) {
                fieldIndex = idx;
            }
        }
        AMREX_ASSERT(fieldIndex != -1);
        return fieldIndex;
    }

    std::string
    Land_FluxName (const int& fieldIndex) override
    {
        AMREX_ALWAYS_ASSERT(fieldIndex < SLM::m_flux_var_count && fieldIndex >= 0);
        return LsmFluxLabel[fieldIndex];
    }

    int
    Land_FluxIndex (const std::string &varname) override
    {
        int fieldIndex = -1;
        std::string lower_varname = amrex::toLower(varname);
        for (int idx(0); idx<SLM::m_flux_var_count; ++idx) {
            if (lower_varname == amrex::toLower(Land_FluxName(idx))) {
                fieldIndex = idx;
            }
        }
        AMREX_ALWAYS_ASSERT(fieldIndex != -1);
        return fieldIndex;
    }

    std::unordered_map<std::string, std::string>&
    Land_MESOInputNames () override {
        return SLM::mesoinput_map;
    }

    void
    Import_Cons_To_Surface (const amrex::MultiFab& state_working, const amrex::MultiFab& u_wind_in, const amrex::MultiFab& v_wind_in) override;

    void
    Export_Surface_To_Cons (amrex::MultiFab& state_working) override;

    void
    Update_Land_Vars (amrex::MultiFab& state_working, amrex::MultiFab& u_wind_in, amrex::MultiFab& v_wind_in) override
    {
        this->Import_Cons_To_Surface(state_working, u_wind_in, v_wind_in);
        if (is_first_step) {
            if (use_mesoinput && !mesoinput_initialized) {
                this->setup_mesoinput_vars();
            } else if (!use_mesoinput) {
                this->init_sland_vars();
            }
        } else if (atmos_init_pending) {
            this->init_sland_vars();
        }
        atmos_init_pending = false;
    }

    bool Get_State_Updated () override { return m_state_updated; }

    void
    Refresh_Cons_Fields (amrex::MultiFab& state_working) override
    {
        this->Export_Surface_To_Cons(state_working);
    }

    void
    load_precip_input (const amrex::MultiFab* precip_rate_in) override;

    void
    load_terrain_inputs (const amrex::Vector<std::unique_ptr<amrex::MultiFab>>& surface_temp_in,
                        const amrex::Vector<std::unique_ptr<amrex::iMultiFab>>& land_mask_in) override;

    int Lsm_ModelKind () override
    {
        return LSM_Kind::SLM;
    }

    void writeSLand_Data (const OutputFormat plotfile_type, const amrex::Real cur_time, const std::string plotfile_stem, const int level_step, const int lev, const int last_level, amrex::MultiFab &fab, amrex::Geometry &geom, amrex::Vector<std::string> &varnames);

    void load_from_inputs ();

    void sland_init ();

    void setup_layer_depths ();

    void setup_soil_vars ();

    void setup_landtype ();

    void setup_soil_temp_init ();

    void init_sland_vars (bool reset_soil_obs = true);

    void setup_mesoinput_vars ();

    void setup_surface_outputs ();

    void rebuild_restart_state ();

    SLandParameterTable LoadParamTable (const std::string &filename, amrex::Vector<std::string> &veg_category_list, amrex::Vector<std::string> &soil_category_list);

    void check_param_tables ();

    void load_from_params ();

    void load_default_rad_params ();

    void UpdateLeafArea (const amrex::MFIter &mfi);

    void UpdateLeafAreaParams (const amrex::MFIter &mfi);

    void radiation_step (const amrex::MFIter &mfi);

    void compute_surface_albedo (const amrex::MFIter &mfi, int i, int j,
                        amrex::Real dt, amrex::Real cosz, amrex::Real snow_height, amrex::Real snow_cover_frac,
                        amrex::Real wet_canopy_frac, amrex::Real snow_water_eq_old, amrex::Real snow_water_eq, amrex::Real snowfall_rate,
                        amrex::Real tg, amrex::Real tv, amrex::Real eff_leaf_area, amrex::Real eff_stem_area,
                        const amrex::Real* smc, int soil_layer_total, amrex::Real veg_cover,
                        amrex::Real& prev_albedo, amrex::Real& snow_age_tau,
                        amrex::Real* ground_albedo_direct, amrex::Real* ground_albedo_diffuse, amrex::Real* albedo_direct, amrex::Real* albedo_diffuse,
                        amrex::Real* canopy_absorb_direct, amrex::Real* canopy_absorb_diffuse, amrex::Real* trans_dir_dir, amrex::Real* trans_dir_dif, amrex::Real* trans_dif_dif,
                        amrex::Real& sunlit_frac, amrex::Real* veg_refl_direct, amrex::Real* veg_refl_diffuse,
                        amrex::Real* ground_refl_direct, amrex::Real* ground_refl_diffuse, amrex::Real& between_gap_frac, amrex::Real& within_gap_frac,
                        amrex::Real* snow_albedo_direct, amrex::Real* snow_albedo_diffuse);

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static void surface_rad_calc (amrex::Real mpe, amrex::Real sunlit_frac, amrex::Real shaded_frac, amrex::Real eff_leaf_area, amrex::Real vai,
                               amrex::Real sunlit_leaf_area, amrex::Real shaded_leaf_area,
                               const amrex::GpuArray<amrex::Real,2>& solar_direct, const amrex::GpuArray<amrex::Real,2>& solar_diffuse,
                               const amrex::Real* canopy_absorb_direct, const amrex::Real* canopy_absorb_diffuse, const amrex::Real* trans_dir_dir,
                               const amrex::Real* trans_dir_dif, const amrex::Real* trans_dif_dif, const amrex::Real* ground_albedo_direct,
                               const amrex::Real* ground_albedo_diffuse, const amrex::Real* albedo_direct, const amrex::Real* albedo_diffuse,
                               const amrex::Real* veg_refl_direct, const amrex::Real* veg_refl_diffuse, const amrex::Real* ground_refl_direct, const amrex::Real* ground_refl_diffuse,
                               amrex::Real& par_sunlit, amrex::Real& par_shaded, amrex::Real& sav, amrex::Real& sag,
                               amrex::Real& fsa, amrex::Real& fsr, amrex::Real& veg_refl_sw, amrex::Real& ground_refl_sw);

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static void update_snow_age (amrex::Real dt, amrex::Real tg, amrex::Real snow_water_eq_old, amrex::Real snow_water_eq,
                                 amrex::Real aging_time_scale, amrex::Real grain_temp_coef, amrex::Real aging_coef_extra,
                                 amrex::Real impurity_aging, amrex::Real snow_swe_max,
                                 amrex::Real& snow_age_tau, amrex::Real& snow_age_factor);

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static void snow_albedo_bats (int band_count, amrex::Real snow_cover_frac, amrex::Real cosz, amrex::Real snow_age_factor,
                                     amrex::Real snowalb_cosz, amrex::Real snowalb_vis_fresh, amrex::Real snowalb_nir_fresh,
                                     amrex::Real snowalb_vis_aging, amrex::Real snowalb_nir_aging,
                                     amrex::Real snowalb_vis_direct, amrex::Real snowalb_nir_direct,
                                     amrex::Real* snow_albedo_direct, amrex::Real* snow_albedo_diffuse);

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static void ground_reflect_calc (int soil_layer_total, int band_count, int ice, int ist, amrex::Real snow_cover_frac,
                                  const amrex::Real* smc, const amrex::Real* snow_albedo_direct, const amrex::Real* snow_albedo_diffuse,
                                  amrex::Real cosz, amrex::Real tg,
                                  const amrex::Real* saturated_soil_albedo, const amrex::Real* dry_soil_albedo, const amrex::Real* lake_albedo,
                                  amrex::Real* ground_albedo_direct, amrex::Real* ground_albedo_diffuse);

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static void two_stream_calc (int ib, int ic, int veg_type_id, amrex::Real cosz, amrex::Real vai,
                                  amrex::Real wet_canopy_frac, amrex::Real t, const amrex::Real* ground_albedo_direct, const amrex::Real* ground_albedo_diffuse,
                                  const amrex::Real* rho, const amrex::Real* tau, amrex::Real veg_cover, int ist,
                                  amrex::Real xl, amrex::Real snow_single_scatter, amrex::Real snow_upscatter_direct, amrex::Real snow_upscatter_diffuse,
                                  int radiation_option, amrex::Real rc, amrex::Real hvt, amrex::Real hvb, amrex::Real den,
                                  amrex::Real* fab, amrex::Real* fre, amrex::Real* ftd, amrex::Real* fti,
                                  amrex::Real& leaf_proj_direct, amrex::Real* veg_refl, amrex::Real* ground_refl,
                                  amrex::Real& between_gap_frac, amrex::Real& within_gap_frac,
                                  amrex::Real& leaf_angle_xl_out, amrex::Real& leaf_orient_out, amrex::Real& leaf_angle_coef1_out, amrex::Real& leaf_angle_coef2_out);

    void exchange_coeffs (const amrex::MFIter &mfi, SLandCellFailure* fail);

    void compute_resistances (const amrex::MFIter &mfi);

    void compute_canopy_fluxes (const amrex::MFIter &mfi);

    void verify_canopy_not_frozen (const char* when) const;

    void solve_ground_skin_temp (const amrex::MFIter &mfi, SLandCellFailure* fail);

    void halt_on_cell_failure (const SLandCellFailure& fail) const;

    void verify_soil_values_finite (SLandCellFailure* fail) const;

    void update_soil_water (const amrex::MFIter &mfi);

    void update_soil_temp (const amrex::MFIter &mfi);

    void nudge_soil (const amrex::MFIter &mfi_box);

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static amrex::Real soil_humidity_factor (const amrex::Real &t, const amrex::Real &mps,
                                const amrex::Real &sw, const amrex::Real &B);

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static amrex::Real lerp_value (const amrex::Real t0, const amrex::Real t1,
                                      const amrex::Real t, const amrex::Real x,
                                      const amrex::Real y);


    void set_timestep_val (const amrex::Real &dt) {
        m_time_step = dt;
    }

    const amrex::Vector<const amrex::MultiFab*> &export_to_radiation ()
    {
        return sland_to_radiation_vars;
    }

    std::unordered_map<std::string, std::string>& get_radiation_output_map ()
    {
        return rad_name_map;
    }

    const std::vector<amrex::Real>& get_soil_layer_thickness () const { return m_landsurf_soil_dz; }

    static void GotoNextLine (std::istream& is);

    void SaveSnapshot (const int &lev, const std::string &checkpointname) const override;

    void RestoreSnapshot (const int &lev, const std::string &checkpointname) override;

    void init_reference_heights ();

    void prepare_processed_state (const bool keep_checkpoint_fields = false);

private:
    int m_data_var_count = 44;

    int m_flux_var_count = 5;

    amrex::Vector<int> LsmDataVarIndex;
    amrex::Vector<int> LsmFluxVarIndex;

    amrex::Vector<std::string> LsmDataLabel;
    amrex::Vector<std::string> LsmFluxLabel;

    amrex::Geometry m_geom;

    amrex::Geometry m_level0_geom;

    amrex::Geometry m_land_geom;

    amrex::Geometry m_lsm_level0_geom;

    amrex::Vector<amrex::BCRec> m_domain_bc_records;

    amrex::BoxArray lsm_boxes_2d;

    amrex::Real m_time_step;

    int m_lev = 0;

    int k_top_lsm;

    int k_bottom_lsm;

    amrex::Array<SharedFabHandle, LsmVar_SLAND::VarCount> lsm_var_fields;

    amrex::Array<SharedFabHandle, LsmFlux_SLAND::VarCount> lsm_flux_fields;

    amrex::Vector<amrex::MultiFab*> source_var_list;
    amrex::Vector<amrex::MultiFab*> source_flux_list;
    amrex::Vector<amrex::MultiFab*> source_unmapped_list;

    int m_soil_layer_count = 7;

    std::vector<amrex::Real> m_landsurf_soil_dz;
    std::string radiation_input_file;

    int default_land_category = 16;

    amrex::Real LEAF_AREA_INIT = zero;
    amrex::Vector<amrex::Real> init_clay;
    amrex::Vector<amrex::Real> init_sand;
    amrex::Vector<amrex::Real> sw0;
    amrex::Vector<amrex::Real> st0;
    amrex::Vector<amrex::Real> layer_relax_height;

    amrex::Real abs_temp_shift = zero;
    amrex::Real t00 = 300.0;
    static constexpr amrex::Real canopy_temp_max = 343.;

    bool terrain_enabled = false;

    bool soil_moist_nudging = false;
    bool soil_temp_nudging = false;
    amrex::Real soil_nudge_time = 86400.0;

    amrex::Real soil_roughness_length = 0.01;
    static constexpr amrex::Real frz_point_k = 273.15;
    bool m_canopy_init_checked = false;
    amrex::Real water_sat_max_init = 50.0;

    static constexpr amrex::Real virtual_temp_coef = 0.61;

    static constexpr amrex::Real cp = 1004.0;
    static constexpr amrex::Real water_heat_capacity = 4.1796e6;

    static constexpr amrex::Real sigma = 5.67e-8;

    amrex::Real max_canopy_resist = 5000.0;
    amrex::Real optimal_temp = 298.0;
    amrex::Real ref_height = half_value;
    amrex::MultiFab ref_height_field;

    static constexpr amrex::Real urban_emissivity_lw = 0.9;

    amrex::MultiFab canop_temp_mf;
    amrex::MultiFab mw;
    amrex::MultiFab mws;
    amrex::MultiFab t_skin_mf;
    amrex::MultiFab ground_skin_temp;
    amrex::MultiFab t_sfc_mf;
    amrex::MultiFab q_topsoil;
    amrex::MultiFab canopy_air_temp;
    amrex::MultiFab canopy_air_q;

    amrex::MultiFab ground_q;
    amrex::MultiFab dew_storage;

    amrex::iMultiFab is_land_field;
    amrex::iMultiFab land_category;
    amrex::iMultiFab root_layers;
    amrex::MultiFab LAI;
    amrex::MultiFab SAI;
    amrex::MultiFab surface_temp_field;

    amrex::iMultiFab veg_category;
    amrex::MultiFab veg_present;
    amrex::MultiFab veg_heat_capacity;
    amrex::MultiFab canopy_biomass;
    amrex::MultiFab leaf_size;
    amrex::MultiFab roughlen_surf;
    amrex::MultiFab mix_length_sfc;
    amrex::MultiFab specific_1;
    amrex::MultiFab specific_2;
    amrex::MultiFab veg_emissivity_lw;
    amrex::MultiFab soil_emissivity_lw;
    amrex::MultiFab ground_emissivity_lw;
    amrex::MultiFab ztop_val;
    amrex::MultiFab displacement_height;
    amrex::MultiFab Rgl;
    amrex::MultiFab min_canopy_resist;
    amrex::MultiFab rc_scale_field;
    amrex::MultiFab precip_extinction;
    amrex::MultiFab surface_precip;
    amrex::MultiFab water_mass_max;
    amrex::MultiFab water_sat_max;
    amrex::MultiFab SEALED_FRAC;

    amrex::MultiFab soil_temp_vars;
    amrex::MultiFab soil_moist_vars;

    amrex::MultiFab water_mass_inc;

    amrex::MultiFab evap_dry;
    amrex::MultiFab evap_wet;

    amrex::MultiFab sensible_flux_canopy;
    amrex::MultiFab sensible_flux_soil;
    amrex::MultiFab sensible_flux_air;

    amrex::MultiFab latent_flux_canopy;
    amrex::MultiFab latent_flux_soil;
    amrex::MultiFab latent_flux_air;
    amrex::MultiFab evap_canopy;
    amrex::MultiFab evap_soil;
    amrex::MultiFab evap_air;


    amrex::MultiFab r_a;
    amrex::MultiFab r_b;
    amrex::MultiFab r_c;
    amrex::MultiFab r_d;
    amrex::MultiFab soil_evap_res;
    static constexpr amrex::Real litter_resist = zero;


    amrex::MultiFab net_radiation_field;
    amrex::MultiFab canop_wet_frac;

    amrex::Real time = zero;

    amrex::Real start_time = -1.0;
    bool is_first_step = true;

    bool m_state_updated = false;

    std::string param_file_path = "LsmTable.TBL";
    std::string veg_data_source = "modis";
    std::string soil_data_source = "stas";
    int num_land_categories = -1;
    int num_veg_properties = -1;
    int num_soil_properties = -1;

    SLandParameterTable full_param_table;
    amrex::Vector<std::string> veg_category_names;
    amrex::Vector<std::string> soil_category_names;

    std::unordered_map<std::string, std::unique_ptr<amrex::Gpu::DeviceVector<amrex::Real>>> d_soil_properties;
    std::unordered_map<std::string, std::unique_ptr<amrex::Gpu::DeviceVector<amrex::Real>>> d_vegetation_properties;
    std::unordered_map<std::string, std::unique_ptr<amrex::Gpu::DeviceVector<amrex::Real>>> d_radiation_properties;

    std::vector<std::vector<amrex::Real>> stem_area_table;
    std::vector<std::vector<amrex::Real>> leaf_area_table;

    amrex::Gpu::DeviceVector<amrex::Real> d_leaf_area_curr;
    amrex::Gpu::DeviceVector<amrex::Real> d_leaf_area_next;
    amrex::Gpu::DeviceVector<amrex::Real> d_stem_area_curr;
    amrex::Gpu::DeviceVector<amrex::Real> d_stem_area_next;

    bool load_param_file = false;
    bool lai_interp_enabled = false;
    bool use_meso_lai = false;
    bool params_loaded = false;

    int radiation_option = 1;
    int albedo_option = 1;

    amrex::Real snow_upscatter_direct_rad = half_value;
    amrex::Real snow_upscatter_diffuse_rad = half_value;

    amrex::Real aging_time_scale_rad = 1.0e6;
    amrex::Real grain_temp_coef_rad = 5000.;
    amrex::Real aging_coef_extra_rad = 10.;
    amrex::Real impurity_aging_rad = 0.3;
    amrex::Real soil_resist_exp = 5.0;
    amrex::Real snowalb_cosz_rad = two;
    amrex::Real snowalb_vis_fresh_rad = 0.95;
    amrex::Real snowalb_nir_fresh_rad = 0.65;
    amrex::Real snowalb_vis_aging_rad = 0.2;
    amrex::Real snowalb_nir_aging_rad = half_value;
    amrex::Real snowalb_vis_direct_rad = 0.4;
    amrex::Real snowalb_nir_direct_rad = 0.4;
    amrex::Real snow_swe_max_rad = one;

    amrex::Real snow_emissivity_rad = 0.95;
    amrex::Real soil_emissivity_rad = 0.97;
    amrex::Real lake_emissivity_rad = 0.98;


    amrex::MultiFab prev_albedo_field;
    amrex::MultiFab snow_age_tau_field;

    std::vector<std::vector<amrex::Real>> veg_param_rows;
    amrex::TableData<amrex::Real, 2> d_veg_param_rows;

    amrex::Real m_calendar_day = -1.0;
    int m_orbit_year = -1;
    int m_orbit_month = -1;
    int m_orbit_day = -1;
    int m_orbit_second = -1;

    amrex::MultiFab *z_phys_nd;

    amrex::MultiFab sland_diag;

    amrex::Vector<const amrex::MultiFab*> sland_to_radiation_vars;

    inline static std::unordered_map<std::string, std::string> mesoinput_map = {
        {"DZS", "layer_width"},
        {"ZS", "node_height"},
        {"SOIL_TEMP", "soil_temp_top"},
        {"SOIL_MOIST", "wsoil"},
        {"LAI", "lai"},
        {"IVGTYP", "veg_kind"},
        {"ISLTYP", "soil_category"},
        {"TSK", "sfc_tsurf_slot"},
        {"VEG_FRACTION", "cover_fraction"},
        {"SHDMIN", "veg_fraction_min"},
        {"SHDMAX", "veg_fraction_max"},
    };

    inline static std::unordered_map<std::string, std::string> rad_name_map = {
        {"zenith_cosine_dst",   "sun_incidence_cos"},
        {"sw_flux_down", ""},
        {"sw_flux_dn_dir_vis", "SW_dw_dir_vis"},
        {"sw_flux_dn_dir_nir", "SW_dw_dir_nir"},
        {"sw_flux_dn_dif_vis", "SW_dw_dif_vis"},
        {"sw_flux_dn_dif_nir", "SW_dw_dif_nir"},
        {"lw_flux_down", "LW_dw"}
    };

    bool use_mesoinput = false;
    InitialSource m_init_mode = InitialSource::None;
    bool mesoinput_initialized = false;

    bool atmos_data_loaded = false;
    bool source_atmos_present = false;

    amrex::Vector<amrex::MultiFab*> source_surface_list;

    bool atmos_init_pending = false;

    amrex::Vector<int> unmapped_field_list;

    inline static const std::unordered_set<int> surface_var_set = {
      LsmVar_SLAND::sfc_tsurf_slot,
      LsmVar_SLAND::ustar,
      LsmVar_SLAND::temp_star,
      LsmVar_SLAND::moist_star,
      LsmVar_SLAND::tref,
      LsmVar_SLAND::ref_humidity_id,
      LsmVar_SLAND::pref,
      LsmVar_SLAND::dref,
      LsmVar_SLAND::wind_ref_x,
      LsmVar_SLAND::ref_wind_y,
      LsmVar_SLAND::ref_rain_rate,
      LsmVar_SLAND::ref_sw_dir_vis,
      LsmVar_SLAND::ref_sw_dir_nir,
      LsmVar_SLAND::ref_sw_dif_vis,
      LsmVar_SLAND::ref_sw_dif_nir,
      LsmVar_SLAND::ref_lw_down,
      LsmVar_SLAND::cos_solar_zenith,
      LsmVar_SLAND::tv,
      LsmVar_SLAND::mv,
      LsmVar_SLAND::bottom_flux_u,
      LsmVar_SLAND::bottom_flux_v,
      LsmVar_SLAND::bottom_flux_q,
      LsmVar_SLAND::bottom_flux_t,
      LsmVar_SLAND::precip_rate_surf,
      LsmVar_SLAND::lai,
      LsmVar_SLAND::veg_kind,
      LsmVar_SLAND::soil_category,
      LsmVar_SLAND::cover_fraction,
      LsmVar_SLAND::veg_fraction_min,
      LsmVar_SLAND::veg_fraction_max,
      LsmVar_SLAND::surface_emissivity,
      LsmVar_SLAND::surface_albedo_nir,
      LsmVar_SLAND::surface_albedo_vis,
      LsmVar_SLAND::surface_albedo_nir_diffuse,
      LsmVar_SLAND::surface_albedo_vis_diffuse,
    };

    static constexpr const char* LsmVarFullNames[] = {
      "sfc_tsurf_slot", "ustar", "temp_star", "moist_star", "ref_t", "ref_q", "ref_p", "ref_d", "ref_u", "ref_v", "ref_precip",
      "SW_dw_dir_vis", "SW_dw_dir_nir", "SW_dw_dif_vis", "SW_dw_dif_nir", "LW_dw", "zenith_angle",
      "tveg", "mv", "soil_temp_top", "wsoil", "sand_percent", "clay_percent", "layer_width", "node_height", "iface_z",
      "soil_moist_nudge", "soil_temp_nudge", "wetness_over_sat", "soil_relax_height", "soil_temp_obs", "soil_moist_obs", "soil_transpiration_frac", "wet_field_cap", "wet_wilt_point",
      "soil_heat_capacity", "soil_thermal_cond", "soil_porosity", "theta_fc_mf", "theta_wp_mf", "sat_potential", "soil_clapp_b", "ks","lai","veg_kind","soil_category",
      "cover_fraction", "veg_fraction_min", "veg_fraction_max", "surface_u", "surface_v", "surface_vapor", "surface_heat", "precip_soil", "surface_emissivity", "surface_albedo_nir", "surface_albedo_vis", "surface_albedo_nir_diffuse", "surface_albedo_vis_diffuse"
    };

    static_assert(sizeof(LsmVarFullNames)/sizeof(*LsmVarFullNames) == LsmVar_SLAND::VarCount);

    inline static const std::vector<std::string> diagnostic_labels = {
        "surface_precip_mf",
        "precip_rate_in",
        "surface_precip",
        "runoff_sfc",
        "drain",
        "bottom_drain_flux",
        "evap_wet",
        "ground_heat_flux"
    };

};
#endif
