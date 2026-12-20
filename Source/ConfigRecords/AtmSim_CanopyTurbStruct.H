#ifndef ATMSIM_FOREST_TURB_CLOSURE_H_
#define ATMSIM_FOREST_TURB_CLOSURE_H_

#include <cmath>
#include <string>

#include <AMReX_ParmParse.H>
#include <AMReX_REAL.H>
#include <AMReX_Utility.H>

struct ForestTurbClosure
{
    bool enabled = false;
    amrex::Real production_factor = amrex::Real(1.0);
    amrex::Real damp_coef = amrex::Real(4.0);
    amrex::Real length_scale_factor = amrex::Real(0.04);

    void load_settings (amrex::ParmParse& pp)
    {
        pp.query("forest_canopy_tke", enabled);
        const bool production_factor_given = pp.query("forest_canopy_beta_p", production_factor);
        const bool dissipation_factor_given = pp.query("forest_canopy_beta_d", damp_coef);
        const bool has_alpha  = pp.query("forest_canopy_length_alpha", length_scale_factor);

        if (!enabled && (production_factor_given || dissipation_factor_given || has_alpha)) {
            amrex::Warning("sim.forest_canopy_beta_p, sim.forest_canopy_beta_d and "
                           "sim.forest_canopy_length_alpha are not used without "
                           "sim.forest_canopy_tke = true");
        }
        if (!(production_factor >= amrex::Real(0.0) && production_factor <= amrex::Real(1.0))) {
            amrex::Abort("sim.forest_canopy_beta_p must be in [0, 1], the fraction of the "
                         "drag work that becomes TKE; got " + std::to_string(production_factor));
        }
        if (!(damp_coef >= amrex::Real(0.0) && std::isfinite(damp_coef))) {
            amrex::Abort("sim.forest_canopy_beta_d must be finite and not negative; got " +
                         std::to_string(damp_coef));
        }
        if (!(length_scale_factor >= amrex::Real(0.0) && length_scale_factor <= amrex::Real(1.0))) {
            amrex::Abort("sim.forest_canopy_length_alpha must be in [0, 1] (0 disables the "
                         "length scale cap); got " + std::to_string(length_scale_factor));
        }
        if (enabled && production_factor == amrex::Real(0.0) && damp_coef == amrex::Real(0.0) &&
            length_scale_factor == amrex::Real(0.0)) {
            amrex::Abort("sim.forest_canopy_tke = true with sim.forest_canopy_beta_p, "
                         "sim.forest_canopy_beta_d and sim.forest_canopy_length_alpha all "
                         "zero would change nothing; set sim.forest_canopy_tke = false");
        }
    }

    void validate_canopy_setup (bool forest_drag_enabled, bool tke_transport_all_levels,
                       bool implicit_damp_all_levels) const
    {
        if (!enabled) { return; }
        if (!forest_drag_enabled) {
            amrex::Abort("sim.forest_canopy_tke = true needs a forest: set sim.forest_file, "
                         "or the gridded sim.canopy_lai_file/canopy_top_path inputs");
        }
        if (!tke_transport_all_levels) {
            amrex::Abort("sim.forest_canopy_tke = true needs sim.rans_model = tkeTransport on every "
                         "level");
        }
        if (length_scale_factor > amrex::Real(0.0) && !implicit_damp_all_levels) {
            amrex::Abort("sim.forest_canopy_tke = true with sim.forest_canopy_length_alpha > 0 "
                         "needs sim.implicit_tke_sink = true on every level: the canopy_params "
                         "length cap makes the explicit TKE density_dissip_rate stiff (see the Forest "
                         "model section of the docs)");
        }
    }
};

#endif
