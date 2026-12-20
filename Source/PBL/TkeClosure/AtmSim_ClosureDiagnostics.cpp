#include "AtmSim_ClosureDiagnostics.H"

#include <AMReX_BLProfiler.H>

void
ClosureDiagnostics::diagnose_before_solve (ShocColumnFields& col,
                                        const ShocRunSettings& opts,
                                        amrex::Real dx,
                                        amrex::Real dy,
                                        double dt)
{
    {
        BL_PROFILE("LEGACY_CLOSURE_PBL::advance::structure");
        ShocLayerMetrics::estimate_surface_layer(col);
        ShocLayerMetrics::estimate_pbl_height(col);
        ShocLayerMetrics::mixing_length_and_stability(col, opts, dx, dy);
    }
    {
        BL_PROFILE("LEGACY_CLOSURE_PBL::advance::tke");
        ShocTurbEnergy::update_energy_and_diffusivity(col, opts, dt);
    }
}

void
ClosureDiagnostics::diagnose_after_solve (ShocColumnFields& col,
                                         const ShocRunSettings& opts,
                                         double dt)
{
    {
        BL_PROFILE("LEGACY_CLOSURE_PBL::advance::moments");
        ShocMomentStats::evaluate_all_moments(col, opts);
    }
    {
        BL_PROFILE("LEGACY_CLOSURE_PBL::advance::pdf");
        ShocDistrib::diagnose_distribution(col, opts, dt);
    }
}
