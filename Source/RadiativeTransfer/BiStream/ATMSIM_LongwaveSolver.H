#ifndef ATMSIM_LONGWAVE_H_
#define ATMSIM_LONGWAVE_H_

#include <AMReX_GpuControl.H>
#include <AMReX_Math.H>
#include <AMReX_FArrayBox.H>
#include <AMReX_REAL.H>
#include <cmath>

constexpr amrex::Real blackbody_sigma = amrex::Real(5.670374419e-8);


template <typename Scalar>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Scalar
blackbody_emission (Scalar T, Scalar sigma)
{
  if (T <= 0.0) {
    return 0.0;
  }
  return sigma * T * T * T * T;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
longwave_transmittance (amrex::Real longwave_opt_depth)
{
  if (longwave_opt_depth < 0.0) {
    return 1.0;
  }
  return std::exp(-longwave_opt_depth);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
layer_longwave_up (amrex::Real longwave_up_below, amrex::Real layer_temperature,
                    amrex::Real sigma, amrex::Real longwave_opt_depth)
{
  amrex::Real transmit = longwave_transmittance(longwave_opt_depth);
  amrex::Real absorb = 1.0 - transmit;
  amrex::Real layer_emission = blackbody_emission(layer_temperature, sigma);
  return longwave_up_below * transmit + layer_emission * absorb;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
layer_longwave_down (amrex::Real longwave_down_above, amrex::Real layer_temperature,
                      amrex::Real sigma, amrex::Real longwave_opt_depth)
{
  amrex::Real transmit = longwave_transmittance(longwave_opt_depth);
  amrex::Real absorb = 1.0 - transmit;
  amrex::Real layer_emission = blackbody_emission(layer_temperature, sigma);
  return longwave_down_above * transmit + layer_emission * absorb;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
longwave_heating_rate (amrex::Real net_flux_top, amrex::Real net_flux_bottom,
                         amrex::Real dz, amrex::Real rho, amrex::Real cp)
{
  if (dz <= 0.0 || rho <= 0.0 || cp <= 0.0) {
    return 0.0;
  }
  amrex::Real vertical_flux_gradient = (net_flux_top - net_flux_bottom) / dz;
  amrex::Real layer_heating_rate = -vertical_flux_gradient / (rho * cp);
  if (!amrex::Math::isfinite(layer_heating_rate)) {
    return 0.0;
  }
  return layer_heating_rate;
}

#endif
