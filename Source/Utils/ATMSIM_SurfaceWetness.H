#ifndef ATMSIM_SURFACE_MOISTURE_H_
#define ATMSIM_SURFACE_MOISTURE_H_

#include <AMReX_Math.H>
#include <AMReX_Algorithm.H>

#include <AtmSim_MOSTUtils.H>

#include <cmath>

namespace atmsim_surface_moisture {

enum Component : int {
    SoilMoistScale = 0,
    VegCover,
    CanopyStomatalBase,
    SoilEvapBarrier,
    SoilSurfaceHumidity,
    VpdSensitivity,
    FoliageRoughness,
    MoistFieldCount
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
beta_blend_mixr (const amrex::Real beta,
                      const amrex::Real sat_mixr,
                      const amrex::Real air_mixr)
{
    const amrex::Real b = amrex::max(amrex::Real(0.0), amrex::min(amrex::Real(1.0), beta));
    return b * sat_mixr + (amrex::Real(1.0) - b) * air_mixr;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
humidity_stress_factor (const amrex::Real hs,
                       const amrex::Real sat_mixr,
                       const amrex::Real air_mixr)
{
    const amrex::Real water_shortfall = amrex::max(amrex::Real(0.0), sat_mixr - air_mixr);
    return amrex::max(amrex::Real(0.01), amrex::Real(1.0) / (amrex::Real(1.0) + hs * water_shortfall));
}

inline constexpr amrex::Real infinite_resistance = amrex::Real(1.0e6);

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
canopy_stomatal_resistance (const amrex::Real resist_before_vpd,
                   const amrex::Real hs,
                   const amrex::Real sat_mixr,
                   const amrex::Real air_mixr)
{
    const amrex::Real r_max = infinite_resistance;
    return amrex::min(r_max, resist_before_vpd / humidity_stress_factor(hs, sat_mixr, air_mixr));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
airflow_resistance (const amrex::Real wall_ref_height,
                        const amrex::Real z0,
                        const amrex::Real heat_psi,
                        const amrex::Real kappa,
                        const amrex::Real u_scale)
{
    const amrex::Real log_profile_heat = amrex::max(std::log(wall_ref_height / z0) - heat_psi, amrex::Real(1.0));
    return log_profile_heat / (kappa * amrex::max(u_scale, amrex::Real(1.0e-3)));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
aero_resistance (const stability_funcs& stab_fns,
                                      const amrex::Real wall_ref_height,
                                      const amrex::Real z0,
                                      const amrex::Real u_scale,
                                      const amrex::Real mo_len,
                                      const amrex::Real wind,
                                      const amrex::Real wind_lower_lim,
                                      const amrex::Real kappa,
                                      const amrex::Real unset)
{
    amrex::Real ustar = u_scale;
    amrex::Real heat_psi = amrex::Real(0.0);
    if (ustar == unset || !amrex::Math::isfinite(ustar)) {
        ustar = kappa * amrex::max(wind, wind_lower_lim) /
                amrex::max(std::log(wall_ref_height / z0), amrex::Real(1.0));
    } else if (mo_len != unset && amrex::Math::isfinite(mo_len) && mo_len != amrex::Real(0.0)) {
        heat_psi = stab_fns.calc_heat_psi_alt(wall_ref_height / mo_len);
    }
    return airflow_resistance(wall_ref_height, z0, heat_psi, kappa, ustar);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
two_source_blend_mixr (const amrex::Real r_a,
                                 const amrex::Real r_c,
                                 const amrex::Real soil_evap_res,
                                 const amrex::Real vegetated_area_fraction,
                                 const amrex::Real sat_mixr,
                                 const amrex::Real ground_rh,
                                 const amrex::Real air_mixr)
{
    const amrex::Real f = amrex::max(amrex::Real(0.0), amrex::min(amrex::Real(1.0), vegetated_area_fraction));
    const amrex::Real rh = amrex::max(amrex::Real(0.0), amrex::min(amrex::Real(1.0), ground_rh));
    return air_mixr + r_a * (f * (sat_mixr - air_mixr) / (r_a + r_c) +
                          (amrex::Real(1.0) - f) * (rh * sat_mixr - air_mixr) / (r_a + soil_evap_res));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
two_source_ground_frac (const amrex::Real r_a,
                         const amrex::Real r_c,
                         const amrex::Real soil_evap_res,
                         const amrex::Real vegetated_area_fraction,
                         const amrex::Real sat_mixr,
                         const amrex::Real ground_rh,
                         const amrex::Real air_mixr)
{
    const amrex::Real f = amrex::max(amrex::Real(0.0), amrex::min(amrex::Real(1.0), vegetated_area_fraction));
    if (!(f > amrex::Real(0.0))) { return amrex::Real(1.0); }
    const amrex::Real rh = amrex::max(amrex::Real(0.0), amrex::min(amrex::Real(1.0), ground_rh));
    const amrex::Real g = (amrex::Real(1.0) - f) * (rh * sat_mixr - air_mixr) / (r_a + soil_evap_res);
    const amrex::Real c = f * (sat_mixr - air_mixr) / (r_a + r_c);
    const amrex::Real sum = g + c;
    const amrex::Real eps = amrex::Real(1.0e-3) * (std::abs(g) + std::abs(c));
    const amrex::Real den = sum * sum + eps * eps;
    if (!amrex::Math::isfinite(den) || !(den > amrex::Real(0.0))) { return amrex::Real(0.0); }
    const amrex::Real s = g * sum / den;
    return amrex::Math::isfinite(s) ? s : amrex::Real(0.0);
}

}

#endif
