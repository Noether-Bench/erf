#ifndef ATMSIM_PLOTFILE_SELECTION_H_
#define ATMSIM_PLOTFILE_SELECTION_H_

#include <algorithm>
#include <string>

#include <AMReX_Vector.H>

#include "AtmSim_StateData.H"

namespace atmsim_plotfile
{

inline bool radiation_heating_possible (RadiationKind radiation_kind)
{
    return radiation_kind != RadiationKind::None;
}

struct Plot3DFieldAvailability
{
    int conserved_comp_count = 0;

    int moist_comp_total = NHUMID_max;

    MoistureSlots humid_indices;

    bool time_average_enabled = false;
    bool interval_avg_enabled = false;
    bool radiation_heating_enabled = false;
    bool eddy_diffusivity_enabled = false;
    bool dissipation_enabled = false;
    bool wall_distance_enabled = false;
};

inline void
plot3d_fill_state_caps (Plot3DFieldAvailability& caps,
                               const MoistureSlots& mi,
                               const int moist_slots_count,
                               const int n_moisture_comps)
{
    caps.humid_indices     = mi;
    caps.moist_comp_total     = moist_slots_count;
    caps.conserved_comp_count = NUM_DRY_COMPS + NTRACERS + n_moisture_comps;
}

inline bool
plot3d_batch_resets_window_means (int plotfiles_done,
                                    bool interval_stats_flushed,
                                    bool accumulate_mean_vars,
                                    const std::string& reset_trigger)
{
    return plotfiles_done > 0 && interval_stats_flushed &&
           accumulate_mean_vars && reset_trigger == "plotfile";
}

inline int
plot3d_moisture_comp_index (const int q)
{
    if (q < 1 || q > 11) return -1;
    return RhoMoist1_comp + q - 1;
}

inline amrex::Vector<std::string>
snap3d_conserved_labels ()
{
    amrex::Vector<std::string> names = {"density", "masstheta", "rhoKE", "rhoadv_0"};
#if (NTRACERS_DUST == 1)
    names.push_back("rhoadv_dust");
#elif (NTRACERS_DUST > 1)
    for (int n = 0; n < NTRACERS_DUST; ++n) { names.push_back("rhoadv_dust_" + std::to_string(n)); }
#endif
    names.insert(names.end(), {
        "rhoQ1",  "rhoQ2",  "rhoQ3",
        "rhoQ4",  "rhoQ5",  "rhoQ6",
        "rhoQ7",  "rhoQ8",  "rhoQ9",
        "rhoQ10", "rhoQ11"
    });
    return names;
}

inline int
plot3d_cons_comp_of (const std::string& name)
{
    if (name == "density")  return ConsDensity_comp;
    if (name == "masstheta") return RhoPotTemp_comp;
    if (name == "rhoKE")    return RhoTurbEnergy_comp;
    if (name == "rhoadv_0") return RhoTracer_comp;
#if (NTRACERS_DUST == 1)
    if (name == "rhoadv_dust") return RhoAerosol_comp;
#elif (NTRACERS_DUST > 1)
    for (int n = 0; n < NTRACERS_DUST; ++n) {
        if (name == "rhoadv_dust_" + std::to_string(n)) return RhoAerosol_comp + n;
    }
#endif

    if (name.size() > 4 && name.compare(0, 4, "rhoQ") == 0) {
        int q = 0;
        for (std::size_t i = 4; i < name.size(); ++i) {
            const char c = name[i];
            if (c < '0' || c > '9') return -1;
            q = 10 * q + (c - '0');
            if (q > 11) return -1;
        }
        return plot3d_moisture_comp_index(q);
    }

    return -1;
}

inline bool
plot3d_always_available (const std::string& name)
{
    static constexpr const char* names[] = {
        "temp", "pottemp", "KE", "scalar", "soundspeed", "pert_t", "reflectivity",
        "max_reflectivity", "unstable_cape", "vorticity_x", "vorticity_y", "vorticity_z",
        "helicity", "local_helicity", "vort_stretching", "lateral_convergence",
        "magvel", "divU", "pres_hse", "dens_hse",
        "theta_hse", "exner_base", "vap_hse_base", "pressure", "pert_pres", "pert_dens", "buoy_force",
        "equiv_theta", "VPD", "dpdx", "dpdy", "dpdz", "pres_hse_x", "pres_hse_y",
        "pres_hse_z", "z_phys_mf", "detJ", "h_xi", "h_eta", "h_zeta",
        "mapfac", "north_mf", "lon_fields", "bl_height",
        "shoc_cloud_frac", "shoc_condensate", "shoc_condensate_var", "shoc_condensation", "w_condensate_moment", "w_virt_pot_temp_moment",
        "w_moment", "liq_pot_temp_moment", "qtot_moment", "qtot_liq_pot_temp_moment", "w_liq_pot_temp_moment", "w_qtot_moment", "w3",
        "stability_freq", "isotropy_ratio", "shear_production", "buoyancy_production", "tkin_dissipation",
        "mynn_cldfrac", "mynn_qc_bl", "mynn_qi_bl", "mynn_edmf_a", "mynn_edmf_w",
        "mynn_edmf_qt", "mynn_edmf_thl", "mynn_edmf_qc", "mynn_uw", "mynn_vw",
        "mynn_wthl", "mynn_wqv", "mynn_ztop", "mynn_maxmf",
        "terrain_IB_mask", "volfrac",
        "ibebal_nfaces", "ibebal_tskin", "ibseb_sw_abs", "ibseb_shadow",
        "ibseb_lw_net", "ibseb_f_sky", "ibebal_H", "ibseb_G",
        "Tau11", "Tau12", "StressXZ", "Tau21", "Tau22", "StressYZ",
        "Tau31", "Tau32", "Tau33", "sfs_heat_flux1", "sfs_heat_flux2", "heat_flux_zface",
        "sfs_scalar1_flux1", "sfs_scalar1_flux2", "sfs_scalar1_flux3", "sfs_scalar2_flux3"
    };

    for (const char* candidate : names) {
        if (name == candidate) return true;
    }

    return false;
}

inline bool
plot3d_interval_avg_diagnostic (const std::string& name)
{
    static constexpr const char* names[] = {
        "u_mean", "v_mean_fab", "w_avg", "pot_temp_mean",
        "uu_mean", "vv_mean", "ww_mean", "uw_mean", "vw_mean", "wtheta_mean",
        "uu_prime", "vv_prime", "ww_prime", "uw_fluct", "vw_fluct", "wtheta_fluct", "tke_resolved"
    };

    for (const char* candidate : names) {
        if (name == candidate) return true;
    }
    return false;
}

inline bool
plot3d_selection_has_window_mean_diag (
    const amrex::Vector<std::string>& names)
{
    return std::any_of(names.begin(), names.end(),
                       [] (const std::string& name) {
                           return plot3d_interval_avg_diagnostic(name);
                       });
}

inline bool
plot3d_fixed_var_usable (const std::string& name,
                                 const Plot3DFieldAvailability& caps)
{
    const MoistureSlots& mi = caps.humid_indices;

    const int conserved_comp = plot3d_cons_comp_of(name);
    if (conserved_comp >= 0) {
        if ( (conserved_comp >= RhoMoist1_comp) &&
             (conserved_comp <  RhoMoist1_comp + caps.moist_comp_total) ) {
            return mi.holds_comp(conserved_comp);
        }
        return (conserved_comp < caps.conserved_comp_count);
    }

    const auto moist_query_result = mi.query_target(name);
    if (moist_query_result.governed) return moist_query_result.available;

    if (name == "u_t_avg" || name == "v_t_avg" || name == "w_t_avg" ||
        name == "umag_t_avg") {
        return caps.time_average_enabled;
    }
    if (plot3d_interval_avg_diagnostic(name)) {
        return caps.interval_avg_enabled;
    }
    if (name == "qsrc_sw" || name == "qsrc_lw") {
        return caps.radiation_heating_enabled;
    }
    if (name == "nut" || name == "Kmv" || name == "Kmh" ||
        name == "Khv" || name == "Khh" || name == "Lturb") {
        return caps.eddy_diffusivity_enabled;
    }
    if (name == "Rt" || name == "cmu" || name == "cmu_stability_ratio" || name == "visc_cap_ratio" ||
        name == "lt_N2" || name == "lt_shear") {
        return caps.eddy_diffusivity_enabled;
    }
    if (name == "tke_sink") return caps.dissipation_enabled;
    if (name == "wall_dist_mf") return caps.wall_distance_enabled;

    return plot3d_always_available(name);
}

inline bool
plot3d_pressure_required (const amrex::Vector<std::string>& names)
{
    for (const auto& name : names) {
        if (name == "pressure" || name == "pert_pres" ||
            name == "dpdx" || name == "dpdy" || name == "dpdz" ||
            name == "equiv_theta" || name == "VPD" || name == "saturation_mix" ||
            name == "rel_humidity") {
            return true;
        }
    }
    return false;
}

inline amrex::Vector<std::string>
plot3d_chosen_count_labels (const amrex::Vector<std::string>& requested,
                                      const amrex::Vector<std::string>& configured)
{
    amrex::Vector<std::string> selected;
    for (const auto& requested_var_name : requested) {
        constexpr std::size_t count_suffix_len = 6;
        if (requested_var_name.size() > count_suffix_len &&
            requested_var_name.compare(requested_var_name.size() - count_suffix_len, count_suffix_len, "_count") == 0) {
            const std::string container = requested_var_name.substr(0, requested_var_name.size() - count_suffix_len);
            if (std::find(configured.cbegin(), configured.cend(), container) == configured.cend() ||
                std::find(selected.cbegin(), selected.cend(), container) != selected.cend()) {
                continue;
            }
            selected.push_back(container);
        }
    }
    return selected;
}

}

#endif
