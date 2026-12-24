#ifndef ATMSIM_BULK_EFFECTIVE_RADIUS_H_
#define ATMSIM_BULK_EFFECTIVE_RADIUS_H_


#include <cmath>

#include <AMReX_REAL.H>
#include <AMReX_Algorithm.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Math.H>

#include "ATMSIM_BulkIceNumber.H"

namespace BulkRadius {

using amrex::Real;

constexpr Real wdm_qfloor = Real(1.0e-12);

constexpr Real r1 = Real(1.0e-12);
constexpr Real r2 = Real(1.0e-6);

constexpr Real liq_water_dens = Real(1000.0);

constexpr Real nc0 = Real(3.0e8);

constexpr Real liq_rad_min = Real(2.51);
constexpr Real liq_rad_max = Real(50.0);
constexpr Real ice_rad_min = Real(10.01);
constexpr Real ice_rad_max = Real(125.0);

constexpr Real liq_rad_default = Real(2.49);
constexpr Real ice_rad_default = Real(4.99);

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real ice_crystal_radius (const Real qi, const Real rho) noexcept
{
    const Real rqi = rho * qi;
    if (rqi <= r1) { return ice_rad_default; }
    const Real ni = bulk_ice_number(qi, rho, wdm_qfloor);
    const Real ice_diameter = Real(11.9) * std::sqrt(rqi / ni);
    return amrex::Clamp(Real(0.75) * Real(0.163) * ice_diameter * Real(1.0e6), Real(ice_rad_min), Real(ice_rad_max));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real single_moment_cloud_radius (const Real qc, const Real rho) noexcept
{
    const Real rqc = rho * qc;
    if (rqc <= r1) { return liq_rad_default; }
    const Real sphere_mass_coef = amrex::Math::pi<Real>() * liq_water_dens / Real(6.0);
    const Real cloud_slope_fixed = std::cbrt(sphere_mass_coef * nc0 / rqc);
    return amrex::Clamp(Real(1.5) / cloud_slope_fixed * Real(1.0e6), Real(liq_rad_min), Real(liq_rad_max));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real double_moment_cloud_radius (const Real qc, const Real nc, const Real rho) noexcept
{
    const Real rqc = rho * qc;
    if (rqc <= r1 || rho * nc <= r2) { return liq_rad_default; }
    const Real sphere_mass_coef = amrex::Math::pi<Real>() * liq_water_dens / Real(6.0);
    const Real cloud_dsd_gamma = Real(0.902745292950933611);
    const Real cloud_slope = Real(2.0) * cloud_dsd_gamma * std::cbrt(sphere_mass_coef * nc / rqc);
    return amrex::Clamp(Real(1.0e6) / cloud_slope, Real(liq_rad_min), Real(liq_rad_max));
}

}

#endif
