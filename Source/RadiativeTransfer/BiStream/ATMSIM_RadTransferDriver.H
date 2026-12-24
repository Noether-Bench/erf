#ifndef ATMSIM_DUAL_FLUX_RADIATION_H_
#define ATMSIM_DUAL_FLUX_RADIATION_H_

#include <memory>
#include <string>

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_iMultiFab.H>
#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>
#include <AMReX_Vector.H>

#include <AtmSim_RadStruct.H>
#include <AtmSim_LandSurface.H>
#include <AtmSim_RadiationDiagnostics.H>
#include <ATMSIM_CanopyRadForcing.H>
#include <AtmSim_ForceRestoreLand.H>
#include <ATMSIM_EBALSurfaceMaps.H>

class DualFluxRadiation
{
public:
    DualFluxRadiation () = default;

    void resize (int nlevs_max);

    [[nodiscard]] bool active () const {
        return (m_radiation_options != nullptr) && m_radiation_options->enabled;
    }

    [[nodiscard]] const amrex::MultiFab* active_skin_temp_state (int lev) const noexcept {
        if (land_engaged()) { return m_restore_ground->ebal_t_sfc(lev); }
        return (lev >= 0 && lev < static_cast<int>(m_surface_temperature.size()))
            ? m_surface_temperature[lev].get() : nullptr;
    }

    void bind_land_source (LandEbalModel* land) noexcept { m_restore_ground = land; }


    void allocate_level_flags (int lev,
                       const RadiationChoice& radiation_options,
                       amrex::Real rdOverCp,
                       const amrex::BoxArray& ba2d,
                       const amrex::DistributionMapping& dm,
                       const amrex::BoxArray& ba,
                       const amrex::Box& domain,
                       bool with_land_forcing = false,
                       bool keep_direct_shortwave = false);

    void advance (int lev,
                  int nstep,
                  amrex::Real time,
                  amrex::Real step_duration,
                  const std::string& call_site,
                  const amrex::MultiFab& q_cell_prev,
                  const amrex::MultiFab* z_phys_nd,
                  const amrex::Geometry& geom,
                  LandModelHost& lsm,
                  const amrex::Vector<const amrex::MultiFab*>& radiation_input_fields,
                  bool multilayer_land_active,
                  amrex::MultiFab* heating_tendency,
                  amrex::MultiFab* rad_flux_mf,
                  const amrex::MultiFab* temp_surf,
                  const amrex::MultiFab* surface_sensible_flux,
                  const amrex::MultiFab* surface_latent_flux,
                  const amrex::MultiFab* north_mf,
                  const amrex::MultiFab* lon_fields,
                  double unix_seconds,
                  bool datetime_known,
                  const amrex::iMultiFab* land_flag_map = nullptr,
                  const EBALSurfaceMaps& surface_map_set = {});


    [[nodiscard]] bool nest_balance_active (int lev, const amrex::BoxArray& ba, const amrex::Box& dom) const;

    void clear_nest_radiation (int lev) {
        if (lev >= 0 && lev < static_cast<int>(m_flux_tally.size())) { m_flux_tally[lev] = FluxTally{}; }
    }

    [[nodiscard]] bool has_land_forcing (int lev) const noexcept {
        return lev >= 0 && lev < static_cast<int>(m_sw_down_surface.size()) && m_sw_down_surface[lev] != nullptr;
    }

    [[nodiscard]] const amrex::MultiFab* land_forcing_sw_down (int lev) const noexcept {
        return has_land_forcing(lev) ? m_sw_down_surface[lev].get() : nullptr;
    }
    [[nodiscard]] const amrex::MultiFab* land_forcing_lw_down (int lev) const noexcept {
        return has_land_forcing(lev) ? m_lw_down_sfc[lev].get() : nullptr;
    }
    [[nodiscard]] const amrex::MultiFab* land_forcing_zenith_cosine (int lev) const noexcept {
        return has_land_forcing(lev) ? m_zenith_cosine[lev].get() : nullptr;
    }
    [[nodiscard]] const amrex::MultiFab* land_forcing_direct_shortwave (int lev) const noexcept {
        return has_land_forcing(lev) ? m_sw_direct_surface[lev].get() : nullptr;
    }
    [[nodiscard]] double solar_day_of_year (int lev) const noexcept { return m_solar_day_of_year[lev]; }
    [[nodiscard]] double calc_solar_decl (int lev) const noexcept { return m_solar_decl_angle[lev]; }

    void store_land_forcing (int lev,
                             amrex::MultiFab* sw_flux_down,
                             amrex::MultiFab* lw_flux_down,
                             amrex::MultiFab* zenith_cosine_dst,
                             amrex::MultiFab* sw_direct_vis = nullptr,
                             amrex::MultiFab* sw_direct_nir = nullptr,
                             amrex::MultiFab* sw_diffuse_vis = nullptr,
                             amrex::MultiFab* sw_diffuse_nir = nullptr) const;

    void supply_canopy_view (int lev, int m_top, bool albedo_from_ground = false);

    [[nodiscard]] bool supplies_veg_forcing (int lev) const noexcept {
        return lev >= 0 && lev < static_cast<int>(m_veg.size()) && m_veg[lev] != nullptr;
    }

    [[nodiscard]] amrex::MultiFab* veg_beam_interp_source (int lev) noexcept {
        return supplies_veg_forcing(lev) ? m_veg[lev].get() : nullptr;
    }
    [[nodiscard]] amrex::MultiFab* veg_cosine_interp_source (int lev) noexcept {
        return supplies_veg_forcing(lev) ? m_veg_zenith_cosine[lev].get() : nullptr;
    }
    [[nodiscard]] amrex::MultiFab* veg_albedo_interp_source (int lev) noexcept {
        return supplies_veg_forcing(lev) ? m_veg_albedo[lev].get() : nullptr;
    }
    void mark_veg_interpolated (int lev, int nstep, double parent_epoch_time) {
        AMREX_ALWAYS_ASSERT(supplies_veg_forcing(lev));
        m_veg_step[lev] = nstep;
        m_veg_epoch_time[lev] = parent_epoch_time;
    }

    [[nodiscard]] double canopy_sample_time (int lev, int nstep) const {
        AMREX_ALWAYS_ASSERT(supplies_veg_forcing(lev) && m_veg_step[lev] == nstep);
        return m_veg_epoch_time[lev];
    }

    [[nodiscard]] DualStreamCanopyView canopy_view_for_step (int lev, int nstep) const noexcept {
        DualStreamCanopyView v;
        if (supplies_veg_forcing(lev) && m_veg_step[lev] == nstep) {
            v.beam = m_veg[lev].get();
            v.sun_incidence_cos = m_veg_zenith_cosine[lev].get();
            v.ground_beam_albedo = m_veg_albedo[lev].get();
        }
        return v;
    }

    void set_bldg_cover (int lev, const amrex::MultiFab& solid_mask, const amrex::Box& domain,
                             bool take_ground_facades = false, bool start_on_bldg_tops = false);

    enum BldgTop : int { BLDG_TOP_SET = 0, BLDG_TOP_ALBEDO = 1, BLDG_TOP_EMISSIVITY = 2, BLDG_TOP_TEMPERATURE = 3, BLDG_TOP_LIT = 4, BLDG_TOP_NCOMP = 5 };

    [[nodiscard]] bool columns_start_on_roof (int lev) const noexcept {
        return lev >= 0 && lev < static_cast<int>(m_bldg_top.size()) && m_bldg_top[lev] != nullptr;
    }

    [[nodiscard]] const amrex::iMultiFab* rooftop_id_map (int lev) const noexcept {
        return columns_start_on_roof(lev) ? m_bldg_top_k[lev].get() : nullptr;
    }

    [[nodiscard]] amrex::MultiFab* roof_field_for_step (int lev, int nstep);

    [[nodiscard]] bool roof_field_given (int lev) const noexcept {
        return columns_start_on_roof(lev) && m_bldg_top_step[lev] >= 0;
    }

    [[nodiscard]] bool gets_wall_buffer (int lev) const noexcept {
        return lev >= 0 && lev < static_cast<int>(m_ground_facades.size()) && m_ground_facades[lev] != nullptr;
    }

    [[nodiscard]] bool has_bldg_cover (int lev) const noexcept {
        return lev >= 0 && lev < static_cast<int>(m_has_bldg_cover.size()) && m_has_bldg_cover[lev] != 0;
    }

    [[nodiscard]] amrex::MultiFab* shadow_mask_for_step (int lev, int nstep);

    [[nodiscard]] amrex::MultiFab* wall_buffer_for_step (int lev, int nstep);

    [[nodiscard]] const amrex::MultiFab* ground_wall_view (int lev) const noexcept {
        return (lev >= 0 && lev < static_cast<int>(m_ground_facades.size()) && m_facades_step[lev] >= 0)
             ? m_ground_facades[lev].get() : nullptr;
    }


    [[nodiscard]] const amrex::MultiFab* immersed_footprint (int lev) const noexcept {
        return has_bldg_cover(lev) && lev < static_cast<int>(m_bldg_footprint.size())
             ? m_bldg_footprint[lev].get() : nullptr;
    }

    [[nodiscard]] const amrex::MultiFab* ground_occlusion (int lev) const noexcept {
        return (lev >= 0 && lev < static_cast<int>(m_ground_shade.size()) && m_shade_step[lev] >= 0)
             ? m_ground_shade[lev].get() : nullptr;
    }

    void mask_bldg_heating (int lev, amrex::MultiFab& heating_tendency) const;


    struct OrbitParamCache {
        int year = -9999;
        double ellipticity = 0.0;
        double axial_tilt_rad = 0.0;
        double mean_lon_equinox = 0.0;
        double perihelion_lon_rad = 0.0;
        bool logged_unscaled = false;
    };

private:
    struct FluxTally {
        bool valid = false;
        amrex::Real SHORTWAVE_surface = 0.0;
        amrex::Real SOLAR_TOP = 0.0;
        amrex::Real SHORTWAVE_reflected_top = 0.0;
        amrex::Real LONGWAVE_net_surface = 0.0;
        amrex::Real LONGWAVE_emitted_top = 0.0;
        amrex::Real heating_peak_value = 0.0;
    };

    const RadiationChoice* m_radiation_options = nullptr;
    amrex::Real m_rdOverCp = dry_r_over_spheat;
    OrbitParamCache m_orbit_params;

    amrex::Vector<std::unique_ptr<RadiationRecorder>> m_diagnostic_values;

    amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_shortwave_albedo;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_longwave_emissivity;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_surface_temperature;

    LandEbalModel* m_restore_ground = nullptr;
    [[nodiscard]] bool land_engaged () const noexcept { return m_restore_ground != nullptr && m_restore_ground->active(); }
    [[nodiscard]] amrex::MultiFab* shortwave_albedo_data (int lev) const {
        return land_engaged() ? m_restore_ground->shortwave_albedo_data(lev) : m_shortwave_albedo[lev].get();
    }
    [[nodiscard]] amrex::MultiFab* longwave_emissivity_data (int lev) const {
        return land_engaged() ? m_restore_ground->longwave_emissivity_data(lev) : m_longwave_emissivity[lev].get();
    }
    [[nodiscard]] amrex::MultiFab* skin_temp_view (int lev) const {
        return land_engaged() ? m_restore_ground->ebal_t_sfc(lev) : m_surface_temperature[lev].get();
    }

    amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_sw_down_surface;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_sw_direct_surface;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_lw_down_sfc;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_zenith_cosine;
    amrex::Vector<double> m_solar_day_of_year;
    amrex::Vector<double> m_solar_decl_angle;

    amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_veg;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_veg_zenith_cosine;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_veg_albedo;
    amrex::Vector<int> m_veg_top_level;
    amrex::Vector<int> m_veg_step;
    amrex::Vector<double> m_veg_epoch_time;

    amrex::Vector<std::unique_ptr<amrex::iMultiFab>> m_solid_mask;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>>  m_bldg_footprint;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>>  m_ground_shade;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>>  m_sw_beam_surface;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>>  m_ground_facades;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>>  m_ground_retain;
    amrex::Vector<int> m_facades_step;
    amrex::Vector<std::unique_ptr<amrex::iMultiFab>> m_bldg_top_k;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>>  m_bldg_top;
    amrex::Vector<int> m_bldg_top_step;
    amrex::Vector<int> m_shade_step;
    amrex::Vector<int> m_recalc_step;
    amrex::Vector<int> m_occluded_step;
    amrex::Vector<int> m_has_bldg_cover;
    amrex::Vector<int> m_water_notice;

    amrex::Vector<FluxTally> m_flux_tally;
};

void transfer_surface_plane (const amrex::MultiFab& src_plane, amrex::MultiFab& dst);

void write_sland_shortwave_plane (const amrex::MultiFab& sw_plane,
                                const amrex::MultiFab& beam_plane,
                                amrex::Real vis_band_fraction,
                                amrex::MultiFab* beam_vis,
                                amrex::MultiFab* beam_nir,
                                amrex::MultiFab* scattered_vis_mf,
                                amrex::MultiFab* scattered_nir_mf);

inline constexpr amrex::Real dual_flux_tsi_reference = 1360.9;

struct DualFluxSunDate {
    double frac_day = 1.0;
    double solar_declination_angle = 0.0;
    double dist_correction   = 1.0;
};

DualFluxSunDate two_stream_calendar_info (const RadiationChoice& rc, DualFluxRadiation::OrbitParamCache& orbit_params,
                                      double unix_seconds);

#endif
