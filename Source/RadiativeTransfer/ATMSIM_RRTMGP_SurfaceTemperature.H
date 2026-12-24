#ifndef ATMSIM_RRTMGP_SURFACE_TEMPERATURE_H_
#define ATMSIM_RRTMGP_SURFACE_TEMPERATURE_H_

#include <AtmSim_Constants.H>
#include <ATMSIM_STATE_LAW.H>
#include <ATMSIM_SkinTemperature.H>

namespace correlated_k {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
reciprocal_exner_from_p (const amrex::Real pressure, const amrex::Real rdOverCp)
{
    return one / getExnerFromPressure(pressure, rdOverCp);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void
pick_surface_temperature (const bool on_land,
                              const bool has_land_t_sfc,
                              const bool valid_land_t_sfc,
                              const amrex::Real land_t_sfc,
                              const bool has_sfc_layer_model,
                              const amrex::Real sfc_layer_theta,
                              const amrex::Real sfc_pres_raw,
                              const amrex::Real rdOverCp,
                              const amrex::Real fallback_t_sfc,
                              amrex::Real& t_sfc_mf)
{
    const bool use_land_t_sfc = on_land && has_land_t_sfc && valid_land_t_sfc;

    if (use_land_t_sfc) {
        t_sfc_mf = land_t_sfc;
    } else if (has_sfc_layer_model &&
               atmsim_surface_temperature::potential_to_temperature(
                   sfc_layer_theta, sfc_pres_raw, rdOverCp, t_sfc_mf)) {
    } else {
        t_sfc_mf = fallback_t_sfc;
    }

}

}

#endif
