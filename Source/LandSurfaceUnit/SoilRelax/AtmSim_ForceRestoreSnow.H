#ifndef ATMSIM_RELAX_SNOW_H_
#define ATMSIM_RELAX_SNOW_H_

#include <cmath>
#include <limits>

#include <AMReX_Algorithm.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Math.H>
#include <AMReX_REAL.H>

#include <AtmSim_Constants.H>
#include <AtmSim_MicrophysicsConstants.H>
#include <AtmSim_NumConst.H>
#include <AtmSim_ForceRestoreSoilIce.H>
#include <ATMSIM_SimplifiedEBAL.H>


constexpr amrex::Real relax_snow_thaw_temp = amrex::Real(273.16);

constexpr amrex::Real relax_snow_roughness_weight = amrex::Real(0.408);

constexpr amrex::Real relax_snow_seconds_per_day = amrex::Real(86400.0);

constexpr amrex::Real relax_snow_fast_rate = amrex::Real(0.24);

constexpr amrex::Real relax_snow_cold_albedo_rate = amrex::Real(0.008);

constexpr amrex::Real relax_snow_negligible_swe = amrex::Real(1.0e-6);

constexpr amrex::Real relax_snow_conductivity_power = amrex::Real(1.88);

constexpr amrex::Real relax_snow_z0_multiplier = amrex::Real(5.0);

struct RelaxSnowParams
{
    amrex::Real swe_critical  = amrex::Real(10.0);
    amrex::Real shortwave_refl = amrex::Real(0.70);
    amrex::Real c_s    = amrex::Real(2.0e4);
    amrex::Real t_exit_top  = std::numeric_limits<amrex::Real>::max();
    amrex::Real temp_min  = std::numeric_limits<amrex::Real>::lowest();
    amrex::Real z0n    = amrex::Real(1.0e-3);
    bool        aging_on    = false;
    amrex::Real density_min   = amrex::Real(100.0);
    amrex::Real density_max   = amrex::Real(300.0);
    amrex::Real albedo_min   = amrex::Real(0.50);
    amrex::Real albedo_max   = amrex::Real(0.85);
    amrex::Real swe_refresh = amrex::Real(10.0);
    amrex::Real w_1       = amrex::Real(70.0);
    amrex::Real tau       = amrex::Real(86400.0);
    bool        mask_by_canopy = false;
};

struct RelaxSnowAge
{
    amrex::Real rho   = amrex::Real(100.0);
    amrex::Real alb   = amrex::Real(0.85);
    amrex::Real fresh = amrex::Real(0.0);
};

struct RelaxSnowFluxes
{
    amrex::Real snow_input    = amrex::Real(0.0);
    amrex::Real vapor_loss = amrex::Real(0.0);
    amrex::Real thaw_mass        = amrex::Real(0.0);
    amrex::Real vapor_cooling = amrex::Real(0.0);
};

template <class R>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
R relax_snow_cover_fraction (R w_n, R swe_critical) noexcept
{
    if (!(w_n > R(0.0)) || !amrex::Math::isfinite(w_n)) { return R(0.0); }
    return w_n / (w_n + swe_critical);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real relax_snow_mixed_albedo (amrex::Real bare_ground_albedo, amrex::Real w_n,
                                       const RelaxSnowParams& prm) noexcept
{
    const amrex::Real cover_weight = relax_snow_cover_fraction(w_n, prm.swe_critical);
    return (amrex::Real(1.0) - cover_weight) * bare_ground_albedo + cover_weight * prm.shortwave_refl;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real relax_snow_mixed_albedo (amrex::Real bare_ground_albedo, amrex::Real w_n, amrex::Real snow_albedo,
                                       const RelaxSnowParams& prm) noexcept
{
    const amrex::Real cover_weight = relax_snow_cover_fraction(w_n, prm.swe_critical);
    return (amrex::Real(1.0) - cover_weight) * bare_ground_albedo + cover_weight * snow_albedo;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real relax_snow_thermal_share (amrex::Real w_n, amrex::Real w_1) noexcept
{
    if (!(w_n > amrex::Real(0.0)) || !amrex::Math::isfinite(w_n)) { return amrex::Real(0.0); }
    return amrex::min(amrex::Real(1.0), w_n / w_1);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real relax_snow_canopy_buried (amrex::Real w_n, amrex::Real snow_dens,
                                                amrex::Real z0) noexcept
{
    if (!(w_n > amrex::Real(0.0)) || !amrex::Math::isfinite(w_n) ||
        !(snow_dens > amrex::Real(0.0)) || !amrex::Math::isfinite(snow_dens)) { return amrex::Real(0.0); }
    const amrex::Real h_n = w_n / snow_dens;
    if (!(h_n > amrex::Real(0.0))) { return amrex::Real(0.0); }
    const amrex::Real z = (z0 > amrex::Real(0.0)) ? z0 : amrex::Real(0.0);
    return h_n / (h_n + relax_snow_z0_multiplier * z);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real relax_snow_exposed_veg (amrex::Real veg, amrex::Real w_n, amrex::Real snow_dens,
                                           amrex::Real z0, const RelaxSnowParams& prm) noexcept
{
    if (!prm.mask_by_canopy) { return veg; }
    const amrex::Real veg_clamped = amrex::max(amrex::Real(0.0), amrex::min(amrex::Real(1.0), veg));
    if (!(veg_clamped > amrex::Real(0.0))) { return amrex::Real(0.0); }
    return veg_clamped * (amrex::Real(1.0) - relax_snow_canopy_buried(w_n, snow_dens, z0));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real relax_snow_canopy_albedo (amrex::Real snowfree_albedo, amrex::Real w_n,
                                              amrex::Real snow_albedo, amrex::Real veg,
                                              const RelaxSnowParams& prm) noexcept
{
    const amrex::Real cover_weight = relax_snow_cover_fraction(w_n, prm.swe_critical);
    const amrex::Real open = amrex::Real(1.0) - veg;
    return open * (amrex::Real(1.0) - cover_weight) * snowfree_albedo + open * cover_weight * snow_albedo + veg * snowfree_albedo;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real relax_snow_canopy_temp (amrex::Real t_s, amrex::Real t_p,
                                                   amrex::Real veg) noexcept
{
    return (amrex::Real(1.0) - veg) * t_s + veg * t_p;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real relax_snow_heat_capacity (amrex::Real snow_dens) noexcept
{
    return relax_soil_ice_specific_heat * snow_dens;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real relax_snow_conductivity (amrex::Real snow_dens) noexcept
{
    return relax_soil_ice_conductivity *
           std::pow(snow_dens / bulk_dens_rain, relax_snow_conductivity_power);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real relax_snow_inertia (amrex::Real snow_dens, amrex::Real tau) noexcept
{
    return ebal_relax_heat_capacity(relax_snow_conductivity(snow_dens),
                                           relax_snow_heat_capacity(snow_dens), tau);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real relax_snow_surface_capacity (amrex::Real w_n, amrex::Real snow_dens,
                                                      amrex::Real veg,
                                                      const RelaxSnowParams& prm) noexcept
{
    if (!prm.aging_on) { return prm.c_s; }
    const amrex::Real thermal_weight = relax_snow_thermal_share(w_n, prm.w_1);
    if (!(thermal_weight > amrex::Real(0.0)) || !(snow_dens > amrex::Real(0.0)) ||
        !amrex::Math::isfinite(snow_dens)) { return prm.c_s; }
    const amrex::Real bare = amrex::Real(1.0) - amrex::max(amrex::Real(0.0),
                                                           amrex::min(amrex::Real(1.0), veg));
    return prm.c_s + bare * thermal_weight * (relax_snow_inertia(snow_dens, prm.tau) - prm.c_s);
}

constexpr amrex::Real relax_snow_feedback_coeff = amrex::Real(100.0);

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real relax_snow_max_dt (const RelaxSnowParams& prm) noexcept
{
    const amrex::Real c = amrex::min(prm.c_s, relax_snow_inertia(prm.density_min, prm.tau));
    return amrex::Real(1.0) / (relax_snow_feedback_coeff / c
                               + amrex::Real(2.0) * amrex::Real(3.14159265358979323846) / prm.tau);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real relax_snow_densify (amrex::Real snow_dens, amrex::Real dt,
                                            const RelaxSnowParams& prm) noexcept
{
    const amrex::Real gain = -std::expm1(-relax_snow_fast_rate * dt / relax_snow_seconds_per_day);
    return snow_dens + (prm.density_max - snow_dens) * gain;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real relax_snow_albedo_decay (amrex::Real snow_albedo, amrex::Real t_s, amrex::Real dt,
                                           const RelaxSnowParams& prm) noexcept
{
    if (t_s < relax_snow_thaw_temp) {
        return amrex::max(prm.albedo_min,
                          snow_albedo - relax_snow_cold_albedo_rate * dt / relax_snow_seconds_per_day);
    }
    const amrex::Real gain = -std::expm1(-relax_snow_fast_rate * dt / relax_snow_seconds_per_day);
    return snow_albedo + (prm.albedo_min - snow_albedo) * gain;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real relax_snow_z0_fraction (amrex::Real w_n, amrex::Real swe_critical,
                                                   amrex::Real z0) noexcept
{
    if (!(w_n > amrex::Real(0.0)) || !amrex::Math::isfinite(w_n)) { return amrex::Real(0.0); }
    return w_n / (w_n + swe_critical + relax_snow_roughness_weight * GRAVITY_ACCEL * z0);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real relax_snow_blend_z0 (amrex::Real z0, amrex::Real w_n,
                                          const RelaxSnowParams& prm) noexcept
{
    const amrex::Real z0_weight = relax_snow_z0_fraction(w_n, prm.swe_critical, z0);
    return (amrex::Real(1.0) - z0_weight) * z0 + z0_weight * prm.z0n;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
RelaxSnowFluxes
relax_snow_advance (amrex::Real& w_n, amrex::Real& t_s, amrex::Real p_n, amrex::Real e,
                         amrex::Real dt, const RelaxSnowParams& prm) noexcept
{
    RelaxSnowFluxes out;
    if (!(p_n > zero) || !amrex::Math::isfinite(p_n)) { p_n = zero; }
    if (!(e > zero) || !amrex::Math::isfinite(e)) { e = zero; }

    const amrex::Real cover_weight = relax_snow_cover_fraction(w_n, prm.swe_critical);


    amrex::Real swe_next = w_n + p_n * dt;
    out.snow_input = swe_next - w_n;
    w_n = swe_next;

    swe_next = w_n - amrex::min(cover_weight * e * dt, amrex::max(w_n, amrex::Real(0.0)));
    out.vapor_loss = w_n - swe_next;
    w_n = swe_next;

    if (out.vapor_loss > zero) {
        const amrex::Real cooled_temp = amrex::max(amrex::min(t_s, prm.temp_min),
                                                t_s - heat_fusion * out.vapor_loss / prm.c_s);
        out.vapor_cooling = t_s - cooled_temp;
        t_s = cooled_temp;
    }

    if (w_n > zero && t_s > relax_snow_thaw_temp) {
        const amrex::Real potential = prm.c_s * (t_s - relax_snow_thaw_temp) / heat_fusion;
        if (potential < w_n) {
            swe_next = w_n - potential;
            out.thaw_mass = w_n - swe_next;
            w_n = swe_next;
            t_s = amrex::max(amrex::Real(relax_snow_thaw_temp),
                             relax_snow_thaw_temp + heat_fusion * (potential - out.thaw_mass) / prm.c_s);
        } else {
            out.thaw_mass = w_n;
            w_n = zero;
            t_s -= heat_fusion * out.thaw_mass / prm.c_s;
        }
    }
    if (t_s > prm.t_exit_top) { t_s = prm.t_exit_top; }
    return out;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
RelaxSnowFluxes
relax_snow_advance_aged (amrex::Real& w_n, amrex::Real& t_s, RelaxSnowAge& age,
                                amrex::Real p_n, amrex::Real e, amrex::Real veg,
                                amrex::Real dt, const RelaxSnowParams& prm,
                                amrex::Real z0 = amrex::Real(0.0),
                                amrex::Real t_p = amrex::Real(0.0)) noexcept
{
    RelaxSnowFluxes out;
    if (!(p_n > zero) || !amrex::Math::isfinite(p_n)) { p_n = zero; }
    if (!(e > zero) || !amrex::Math::isfinite(e)) { e = zero; }

    if (w_n == zero) {
        age.rho = prm.density_min;
        age.alb = prm.albedo_max;
        age.fresh = zero;
    }
    age.rho = amrex::min(prm.density_max, amrex::max(prm.density_min, age.rho));
    age.alb = amrex::min(prm.albedo_max, amrex::max(prm.albedo_min, age.alb));

    const amrex::Real cover_weight = relax_snow_cover_fraction(w_n, prm.swe_critical);
    const amrex::Real thermal_weight = relax_snow_thermal_share(w_n, prm.w_1);
    const amrex::Real veg_masked = relax_snow_exposed_veg(veg, w_n, age.rho, z0, prm);
    const amrex::Real c_t  = relax_snow_surface_capacity(w_n, age.rho, veg_masked, prm);
    const bool rho_valid_flag = age.rho > zero && amrex::Math::isfinite(age.rho);
    const amrex::Real c_n = rho_valid_flag ? relax_snow_inertia(age.rho, prm.tau) : zero;

    amrex::Real swe_next = w_n + p_n * dt;
    out.snow_input = swe_next - w_n;
    if (out.snow_input > zero) {
        const amrex::Real swe_prev = amrex::max(w_n, amrex::Real(0.0));
        age.rho += (prm.density_min - age.rho) * (out.snow_input / (swe_prev + out.snow_input));
        age.fresh += out.snow_input;
        if (age.fresh >= prm.swe_refresh) {
            age.alb = prm.albedo_max;
            age.fresh = zero;
        }
    }
    w_n = swe_next;

    swe_next = w_n - amrex::min(cover_weight * e * dt, amrex::max(w_n, amrex::Real(0.0)));
    out.vapor_loss = w_n - swe_next;
    w_n = swe_next;

    if (out.vapor_loss > zero) {
        const amrex::Real cooled_temp = amrex::max(amrex::min(t_s, prm.temp_min),
                                                t_s - heat_fusion * out.vapor_loss / c_t);
        out.vapor_cooling = t_s - cooled_temp;
        t_s = cooled_temp;
    }

    bool thawing = false;
    amrex::Real potential = zero;
    if (prm.mask_by_canopy) {
        const amrex::Real t_n = relax_snow_canopy_temp(t_s, t_p, veg_masked);
        thawing = w_n > zero && t_s > relax_snow_thaw_temp &&
                t_n > relax_snow_thaw_temp && thermal_weight > zero;
        if (thawing) {
            potential = amrex::min(thermal_weight * c_n * (t_n - relax_snow_thaw_temp),
                                   c_t * (t_s - relax_snow_thaw_temp)) / heat_fusion;
        }
    } else {
        thawing = w_n > zero && t_s > relax_snow_thaw_temp && thermal_weight > zero;
        if (thawing) {
            const amrex::Real thaw_capacity = amrex::min(thermal_weight * c_n, c_t);
            potential = thaw_capacity * (t_s - relax_snow_thaw_temp) / heat_fusion;
        }
    }
    if (thawing) {
        if (potential < w_n && w_n - potential >= relax_snow_negligible_swe) {
            swe_next = w_n - potential;
            out.thaw_mass = w_n - swe_next;
            w_n = swe_next;
        } else {
            out.thaw_mass = w_n;
            w_n = zero;
        }
        t_s = amrex::max(amrex::Real(relax_snow_thaw_temp),
                         t_s - heat_fusion * out.thaw_mass / c_t);
    }
    if (t_s > prm.t_exit_top) { t_s = prm.t_exit_top; }

    if (w_n > zero) {
        age.rho = relax_snow_densify(age.rho, dt, prm);
        age.alb = relax_snow_albedo_decay(age.alb, t_s, dt, prm);
    } else {
        age.rho = prm.density_min;
        age.alb = prm.albedo_max;
        age.fresh = zero;
    }
    return out;
}

#endif
