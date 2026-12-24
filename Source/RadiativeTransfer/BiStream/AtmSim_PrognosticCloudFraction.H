#ifndef ATMSIM_PROGNOSTIC_CLOUD_FRACTION_H_
#define ATMSIM_PROGNOSTIC_CLOUD_FRACTION_H_

#include <AMReX_GpuControl.H>
#include <AMReX_Math.H>
#include <AMReX_FArrayBox.H>
#include <cmath>


AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real constant_relative_humidity (amrex::Real qv, amrex::Real T, amrex::Real P)
{
    if (T <= 0.0 || P <= 0.0 || qv < 0.0 || !amrex::Math::isfinite(qv) ||
        !amrex::Math::isfinite(T) || !amrex::Math::isfinite(P)) {
        return 0.0;
    }

    const amrex::Real e0 = 611.2;
    const amrex::Real T0 = 273.15;
    const amrex::Real a = 17.62;
    const amrex::Real b = 243.12;

    const amrex::Real tc = T - T0;
    const amrex::Real arg = (tc + b > amrex::Real(0.0)) ? a * tc / (tc + b) : amrex::Real(-100.0);
    const amrex::Real sat_pressure = e0 * std::exp(arg);

    const amrex::Real epsilon = 0.622;
    amrex::Real saturation_mix = epsilon * sat_pressure / amrex::max(sat_pressure, P - sat_pressure);
    if (saturation_mix <= 0.0) {
        saturation_mix = 1.0e-6;
    }

    amrex::Real rh = qv / saturation_mix;
    if (rh < 0.0) rh = 0.0;
    if (rh > 1.0) rh = 1.0;

    return rh;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real diagnose_cloud_fraction_from_humidity_water (
    amrex::Real rh, amrex::Real qc,
    amrex::Real humidity_min, amrex::Real humidity_max,
    amrex::Real cloud_water_scale)
{
    if (!amrex::Math::isfinite(rh) || !amrex::Math::isfinite(qc) ||
        !amrex::Math::isfinite(humidity_min) || !amrex::Math::isfinite(humidity_max) ||
        !amrex::Math::isfinite(cloud_water_scale)) {
        return 0.0;
    }

    if (rh < 0.0) rh = 0.0;
    if (rh > 1.0) rh = 1.0;
    if (qc < 0.0) qc = 0.0;

    amrex::Real cf = 0.0;

    if (humidity_max > humidity_min) {
        amrex::Real frac_from_humidity = (rh - humidity_min) / (humidity_max - humidity_min);
        if (frac_from_humidity < 0.0) frac_from_humidity = 0.0;
        if (frac_from_humidity > 1.0) frac_from_humidity = 1.0;
        cf += frac_from_humidity;
    } else if (rh >= humidity_min) {
        cf += 1.0;
    }

    if (cloud_water_scale > 0.0) {
        amrex::Real frac_from_cloud_water = qc / cloud_water_scale;
        if (frac_from_cloud_water > 1.0) frac_from_cloud_water = 1.0;
        cf += frac_from_cloud_water;
    }

    if (cf < 0.0) cf = 0.0;
    if (cf > 1.0) cf = 1.0;

    if (!amrex::Math::isfinite(cf)) {
        cf = 0.0;
    }

    return cf;
}

#endif
