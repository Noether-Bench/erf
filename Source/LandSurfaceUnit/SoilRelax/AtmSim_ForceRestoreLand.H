#ifndef ATMSIM_LAND_EBAL_MODEL_H_
#define ATMSIM_LAND_EBAL_MODEL_H_

#include <functional>
#include <limits>
#include <memory>
#include <string>

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_iMultiFab.H>
#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>
#include <AMReX_Vector.H>

#include <AtmSim_RadStruct.H>
#include <AtmSim_LandSurface.H>
#include <AtmSim_ForceRestoreHydrologyState.H>
#include <AtmSim_ForceRestorePrecipRate.H>
#include <AtmSim_ForceRestoreSnowState.H>
#include <AtmSim_ForceRestoreSoilIceState.H>
#include <ATMSIM_EBALSurfaceMaps.H>
#include <ATMSIM_EBALTypeMaps.H>
#include <ATMSIM_SurfaceRainfall.H>

class LandEbalModel
{
public:
    LandEbalModel () = default;

    void resize (int nlevs_max, const RadiationChoice& radiation_options);

    [[nodiscard]] bool active () const {
        return (m_radiation_options != nullptr) && m_radiation_options->ebal_radiation_selected() && m_radiation_options->ebal_enable;
    }

    void allocate_level_flags (int lev,
                       const RadiationChoice& radiation_options,
                       const amrex::BoxArray& ba2d,
                       const amrex::DistributionMapping& dm);

    [[nodiscard]] bool defined (int lev) const noexcept {
        return active() && lev >= 0 && lev < static_cast<int>(m_shortwave_albedo.size()) && m_shortwave_albedo[lev] != nullptr;
    }

    void populate_surface_forcing (int lev,
                       LandModelHost& lsm,
                       const amrex::Vector<const amrex::MultiFab*>& radiation_input_fields,
                       bool multilayer_land_active,
                       bool shortwave_from_radiation,
                       bool longwave_from_radiation,
                       const amrex::MultiFab* surface_sensible_flux,
                       const amrex::MultiFab* surface_latent_flux,
                       int surface_level_index,
                       const EBALSurfaceMaps& surface_map_set,
                       const amrex::MultiFab* footprint,
                       const amrex::iMultiFab* land_flag_map);

    struct Residual {
        amrex::Real sum = 0.0;
        amrex::Real max = 0.0;
        amrex::Long columns = 0;
    };

    [[nodiscard]] Residual residual (int lev, const amrex::MultiFab* footprint,
                                     const amrex::iMultiFab* land_flag_map) const;

    struct StepDiagnostics {
        amrex::Real surface_temp_mean = std::numeric_limits<amrex::Real>::quiet_NaN();
        amrex::Real surface_temp_max  = std::numeric_limits<amrex::Real>::quiet_NaN();
        amrex::Real surface_moisture_mean = std::numeric_limits<amrex::Real>::quiet_NaN();
        amrex::Real surface_moisture_max  = std::numeric_limits<amrex::Real>::quiet_NaN();
    };

    StepDiagnostics step (int lev, int nstep, amrex::Real step_duration,
                    bool surface_temp_is_external,
                    const amrex::MultiFab* footprint,
                    const amrex::iMultiFab* land_flag_map);

    void install_surface_maps (int lev, const EBALSurfaceMaps& surface_map_set);

    [[nodiscard]] const amrex::MultiFab* ebal_albedo (int lev) const {
        return defined(lev) ? m_shortwave_albedo[lev].get() : nullptr;
    }
    [[nodiscard]] const amrex::MultiFab* ebal_emissivity (int lev) const {
        return defined(lev) ? m_longwave_emissivity[lev].get() : nullptr;
    }

    [[nodiscard]] amrex::MultiFab* shortwave_albedo_data (int lev) { return defined(lev) ? m_shortwave_albedo[lev].get() : nullptr; }
    [[nodiscard]] amrex::MultiFab* longwave_emissivity_data (int lev) { return defined(lev) ? m_longwave_emissivity[lev].get() : nullptr; }

    [[nodiscard]] amrex::MultiFab* shortwave_net_data (int lev) { return defined(lev) ? m_shortwave_net_flux[lev].get() : nullptr; }
    [[nodiscard]] amrex::MultiFab* longwave_net_data (int lev) { return defined(lev) ? m_longwave_net_flux[lev].get() : nullptr; }

    [[nodiscard]] amrex::MultiFab* ebal_t_sfc (int lev) {
        return defined(lev) ? m_surface_temperature[lev].get() : nullptr;
    }
    [[nodiscard]] amrex::MultiFab* ebal_q_sfc (int lev) {
        return defined(lev) ? m_surface_moisture[lev].get() : nullptr;
    }

    [[nodiscard]] const amrex::MultiFab* ebal_hfx (int lev) const {
        return defined(lev) ? m_sensible_heat_flux[lev].get() : nullptr;
    }
    [[nodiscard]] const amrex::MultiFab* ebal_lh (int lev) const {
        return defined(lev) ? m_latent_heat_flux[lev].get() : nullptr;
    }

    bool fill_soil_heat_flux (int lev, amrex::MultiFab& dst, int dst_comp) const;

    void set_surface_type_provider (std::function<EBALTypeMaps(int)> source) {
        m_type_map_provider = std::move(source);
    }

    [[nodiscard]] bool fill_sfc_heat_capacity (int lev, amrex::MultiFab& dst, int dst_comp,
                                                   const amrex::MultiFab* footprint = nullptr,
                                                   const amrex::iMultiFab* land_flag_map = nullptr) const;

    [[nodiscard]] bool fill_moisture_coeff (int lev, amrex::MultiFab& dst, int dst_comp,
                                         const amrex::MultiFab* footprint = nullptr,
                                         const amrex::iMultiFab* land_flag_map = nullptr) const;

    void populate_moist_coeff_terms (int lev, amrex::MultiFab& dst) const;

    [[nodiscard]] bool fill_soil_evap_fraction (int lev, amrex::MultiFab& dst, int dst_comp,
                                                      const amrex::MultiFab* footprint = nullptr,
                                                      const amrex::iMultiFab* land_flag_map = nullptr) const;

    [[nodiscard]] amrex::MultiFab* ebal_ground_evap_share (int lev) noexcept;

    void note_columns_without_moist_coeff (int lev, const amrex::iMultiFab* land_flag_map) const;

    void set_model_clock (int lev, double unix_seconds);

    [[nodiscard]] amrex::Real canopy_foliage_area (int lev) const;

    [[nodiscard]] bool fill_canopy_lai (int lev, amrex::MultiFab& dst, int dst_comp,
                                             const amrex::MultiFab* footprint = nullptr,
                                             const amrex::iMultiFab* land_flag_map = nullptr) const;

    [[nodiscard]] const amrex::MultiFab* ebal_surface_moist (int lev,
                                                               const EBALTypeMaps& maps = EBALTypeMaps{});

    [[nodiscard]] const amrex::MultiFab* ebal_sfc_moisture_field (int lev) const
    {
        if (!active() || !m_radiation_options->ebal_surface_layer_uses_moisture ||
            lev < 0 || lev >= static_cast<int>(m_soil_water_state.size())) {
            return nullptr;
        }
        return m_soil_water_state[lev].get();
    }

    [[nodiscard]] amrex::Vector<amrex::MultiFab*> ebal_prognostic_vars (int lev);

    void water_begin_step (int lev, const SfcPrecipAccumFields& sources, int klo);

    void water_end_step (int lev, const SfcPrecipAccumFields& sources, int klo,
                             amrex::Real dt);

    [[nodiscard]] SoilRelaxColumn soil_view (int lev) const;

    [[nodiscard]] bool canopy_needs_shortwave () const {
        return m_radiation_options && m_radiation_options->ebal_enable && m_radiation_options->ebal_surface_layer_uses_moisture &&
               m_radiation_options->ebal_vegetation_type != 0 && m_radiation_options->ebal_soil_type != 0;
    }

    [[nodiscard]] bool ebal_deep_temperature_is_state () const {
        return active() &&
               (m_radiation_options->ebal_deep_prognostic_enable ||
                (m_radiation_options->ebal_prognostic_enable && m_radiation_options->ebal_init_t_deep_from_file));
    }

    [[nodiscard]] amrex::MultiFab* ebal_t_subsoil_state (int lev) {
        return (ebal_deep_temperature_is_state() && lev >= 0 && lev < static_cast<int>(m_deep_temperature.size()))
               ? m_deep_temperature[lev].get() : nullptr;
    }

    [[nodiscard]] bool ebal_deep_moisture_is_state () const {
        return active() &&
               (m_radiation_options->ebal_deep_prognostic_enable ||
                (m_radiation_options->ebal_prognostic_enable && m_radiation_options->ebal_init_soil_moisture_from_file));
    }

    [[nodiscard]] amrex::MultiFab* ebal_q_topsoil_state (int lev) {
        return (ebal_prognostic_active() && lev >= 0 && lev < static_cast<int>(m_surface_moisture.size()))
               ? m_surface_moisture[lev].get() : nullptr;
    }

    [[nodiscard]] amrex::MultiFab* ebal_q_subsoil_state (int lev) {
        return (ebal_deep_moisture_is_state() && lev >= 0 && lev < static_cast<int>(m_deep_moisture.size()))
               ? m_deep_moisture[lev].get() : nullptr;
    }

    [[nodiscard]] const amrex::MultiFab* ebal_t_subsoil (int lev) const {
        return defined(lev) ? m_deep_temperature[lev].get() : nullptr;
    }
    [[nodiscard]] const amrex::MultiFab* ebal_q_subsoil (int lev) const {
        return defined(lev) ? m_deep_moisture[lev].get() : nullptr;
    }

    [[nodiscard]] const amrex::MultiFab* hydrology_precip_rate (int lev) const {
        return active() ? m_precip_forcing.rate(lev) : nullptr;
    }
    [[nodiscard]] const amrex::MultiFab* hydrology_accumulators (int lev) {
        return active() ? m_water_budget.totals(lev) : nullptr;
    }

    [[nodiscard]] const amrex::MultiFab* snow_swe_mass (int lev) { return active() ? m_snowpack.swe(lev) : nullptr; }
    [[nodiscard]] const amrex::MultiFab* snow_accumulators (int lev) { return active() ? m_snowpack.totals(lev) : nullptr; }
    [[nodiscard]] const amrex::MultiFab* snow_state_field (int lev) { return active() ? m_snowpack.age(lev) : nullptr; }

    [[nodiscard]] const amrex::MultiFab* soil_frozen_field (int lev) { return active() ? m_frozen_soil.ice(lev) : nullptr; }
    [[nodiscard]] const amrex::MultiFab* soil_frozen_accumulators (int lev) { return active() ? m_frozen_soil.totals(lev) : nullptr; }

    void adjust_z0_for_snow_cover (int lev, amrex::MultiFab& z0, const RadiationChoice& radiation_options) const {
        if (active()) { m_snowpack.adjust_z0_for_snow(lev, z0, RelaxSnow::params(radiation_options)); }
    }

    [[nodiscard]] bool ebal_prognostic_active () const {
        return active() && m_radiation_options->ebal_prognostic_enable;
    }

    [[nodiscard]] const amrex::MultiFab* sfc_downwelling (int lev) const noexcept {
        return (active() && lev >= 0 && lev < static_cast<int>(m_surface_down.size()) &&
                m_surface_down[lev] && m_surface_down_set[lev] != 0) ? m_surface_down[lev].get() : nullptr;
    }

    [[nodiscard]] amrex::MultiFab* nest_down_rad (int lev) noexcept {
        return (active() && lev >= 0 && lev < static_cast<int>(m_surface_down.size()))
               ? m_surface_down[lev].get() : nullptr;
    }

    void flag_surface_down_set (int lev) {
        if (lev >= 0 && lev < static_cast<int>(m_surface_down.size()) && m_surface_down[lev]) { m_surface_down_set[lev] = 1; }
    }

    static constexpr int SURFACE_DOWN_BEAM = 0;
    static constexpr int SURFACE_DOWN_DIFFUSE = 1;
    static constexpr int SURFACE_DOWN_LONGWAVE = 2;
    static constexpr int SURFACE_DOWN_COUNT = 3;

    void flag_ebal_updated (int lev) {
        if (lev >= 0 && lev < static_cast<int>(m_ebal_updated.size())) { m_ebal_updated[lev] = 1; }
    }

    [[nodiscard]] const amrex::MultiFab* ebal_sw_net (int lev) const {
        return (defined(lev) && m_ebal_updated[lev] != 0) ? m_shortwave_net_flux[lev].get() : nullptr;
    }
    [[nodiscard]] const amrex::MultiFab* ebal_lw_net (int lev) const {
        return (defined(lev) && m_ebal_updated[lev] != 0) ? m_longwave_net_flux[lev].get() : nullptr;
    }

    void release_shortwave_restart (int lev) {
        if (lev >= 0 && lev < static_cast<int>(m_restart_shortwave_flux.size())) { m_restart_shortwave_flux[lev].reset(); }
    }

    void dump_checkpoint (int lev, const std::string& checkpointname) const;

    void restore_surface_fields (int lev, const std::string& restart_chkfile,
                          const amrex::Periodicity& period);

private:
    using FabLevels = amrex::Vector<std::unique_ptr<amrex::MultiFab>>;

    const RadiationChoice* m_radiation_options = nullptr;

    FabLevels m_shortwave_albedo;
    FabLevels m_longwave_emissivity;
    FabLevels m_surface_temperature;

    FabLevels m_shortwave_net_flux;
    FabLevels m_longwave_net_flux;
    FabLevels m_sensible_heat_flux;
    FabLevels m_latent_heat_flux;
    FabLevels m_ground_heat_flux;
    FabLevels m_relaxation_flux;
    FabLevels m_surface_moisture;
    FabLevels m_deep_temperature;
    FabLevels m_deep_moisture;
    SurfaceRelaxPrecipRate m_precip_forcing;
    SoilRelaxHydrology m_water_budget;
    bool m_snow_step_notice_shown = false;
    RelaxSnow m_snowpack;
    SoilIceState m_frozen_soil;
    FabLevels m_soil_water_state;
    FabLevels m_restart_shortwave_flux;
    mutable std::unique_ptr<EBALTypeTablesOnDevice> m_surface_type_tables;
    std::function<EBALTypeMaps(int)> m_type_map_provider;
    FabLevels m_soil_coeff;
    FabLevels m_soil_moisture_terms;
    amrex::Vector<int> m_moist_coeff_ready;
    FabLevels m_ground_evap_fraction;
    amrex::Vector<int> m_evap_fraction_formed;
    amrex::Vector<amrex::Real> m_canopy_foliage;
    amrex::Vector<double> m_canopy_foliage_time;
    amrex::Vector<int> m_moist_coeff_noted;

    FabLevels m_surface_down;
    amrex::Vector<int> m_surface_down_set;

    amrex::Vector<int> m_ebal_updated;
};

#endif
