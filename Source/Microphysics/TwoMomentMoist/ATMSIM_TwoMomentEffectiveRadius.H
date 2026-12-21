#ifndef ATMSIM_TWOMOMENT_EFFECTIVE_RADIUS_H_
#define ATMSIM_TWOMOMENT_EFFECTIVE_RADIUS_H_


#include <cmath>

#include <AMReX_REAL.H>
#include <AMReX_Algorithm.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Math.H>

namespace TwoMomentRadius {

using amrex::Real;

constexpr Real mix_floor_small = Real(1.0e-14);

constexpr Real default_droplet_numconc = Real(250.0);

constexpr Real ice_rho_const = Real(500.0);

constexpr Real fluid_density = Real(997.0);

constexpr Real dcs = Real(125.0e-6);

constexpr Real slope_max_ice = Real(1.0) / Real(1.0e-6);
constexpr Real slope_min_ice = Real(1.0) / (Real(2) * dcs + Real(100.0e-6));

constexpr Real default_droplet_radius = Real(10.0);
constexpr Real default_ice_radius = Real(25.0);

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real ice_radius_from_slope (const Real lam) noexcept
{
    return Real(1.5e6) / lam;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real droplet_radius_from_slope (const Real cloud_gamma_shape, const Real cloud_slope) noexcept
{
    return (cloud_gamma_shape + Real(3.0)) / (Real(2.0) * cloud_slope) * Real(1.0e6);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real ice_crystal_radius (const Real qi, const Real ni) noexcept
{
    if (qi < mix_floor_small || ni <= Real(0.)) { return default_ice_radius; }
    const Real pi_times_ice_density = amrex::Math::pi<Real>() * ice_rho_const;
    const Real ice_slope = amrex::Clamp(std::cbrt(pi_times_ice_density * ni / qi), Real(slope_min_ice), Real(slope_max_ice));
    return ice_radius_from_slope(ice_slope);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real droplet_radius_from_mixratio (const Real qc, const Real nc, const Real p, const Real t) noexcept
{
    if (qc < mix_floor_small || nc <= Real(0.)) { return default_droplet_radius; }
    const Real droplet_conc_cm3 = nc * p / (Real(287.15) * t) * Real(1.0e-6);
    Real cloud_gamma_shape = Real(0.0005714) * droplet_conc_cm3 + Real(0.2714);
    cloud_gamma_shape = amrex::Clamp(Real(1.0) / (cloud_gamma_shape * cloud_gamma_shape) - Real(1.0), Real(2.0), Real(10.0));
    const Real gamma_moment_ratio = (cloud_gamma_shape + Real(1.0)) * (cloud_gamma_shape + Real(2.0)) * (cloud_gamma_shape + Real(3.0));
    const Real droplet_mass_factor = amrex::Math::pi<Real>() / Real(6.0) * fluid_density;
    const Real cloud_slope = amrex::Clamp(std::cbrt(droplet_mass_factor * nc * gamma_moment_ratio / qc),
                                   (cloud_gamma_shape + Real(1.0)) / Real(60.0e-6),
                                   (cloud_gamma_shape + Real(1.0)) / Real(1.0e-6));
    return droplet_radius_from_slope(cloud_gamma_shape, cloud_slope);
}

}

#endif
