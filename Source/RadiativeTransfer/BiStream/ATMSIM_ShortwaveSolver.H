#ifndef ATMSIM_TWO_STREAM_SW_H_
#define ATMSIM_TWO_STREAM_SW_H_

#include <AMReX_GpuControl.H>
#include <AMReX_Math.H>
#include <AMReX_REAL.H>
#include <cmath>


AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
beam_flux_from_depth (amrex::Real column_optical_depth, amrex::Real S0,
                        amrex::Real sun_incidence_cos)
{
  if (sun_incidence_cos <= 0.0) {
    return 0.0;
  }
  return S0 * sun_incidence_cos * std::exp(-column_optical_depth / sun_incidence_cos);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
shortwave_heating_rate (amrex::Real flux_upper, amrex::Real flux_lower,
                         amrex::Real dz, amrex::Real rho, amrex::Real cp)
{
  if (dz <= 0.0 || rho <= 0.0 || cp <= 0.0) {
    return 0.0;
  }
  amrex::Real vertical_flux_gradient = (flux_upper - flux_lower) / dz;
  amrex::Real layer_heating_rate = vertical_flux_gradient / (rho * cp);
  if (!amrex::Math::isfinite(layer_heating_rate)) {
    return 0.0;
  }
  return layer_heating_rate;
}

struct ShortwaveLayerOptics
{
  amrex::Real diffuse_reflectance;
  amrex::Real diffuse_transmittance;
  amrex::Real direct_reflectance;
  amrex::Real direct_transmittance;
  amrex::Real unscattered_transmittance;
};

struct TwoStreamLayerTerms
{
  amrex::Real w0;
  amrex::Real anisotropy_g;
  amrex::Real scatter_coef1;
  amrex::Real scatter_coef2;
  amrex::Real k;
  amrex::Real E;
  amrex::Real E2;
  amrex::Real RT;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void
solve_direct_beam_layer (amrex::Real mu0, amrex::Real layer_transmit_mu, const TwoStreamLayerTerms& layer,
                              amrex::Real& direct_reflectance, amrex::Real& direct_transmittance)
{
  const amrex::Real forward_frac = (2.0 - 3.0 * layer.anisotropy_g * mu0) / 4.0;
  const amrex::Real backward_frac = 1.0 - forward_frac;
  const amrex::Real coupling_coef1 = layer.scatter_coef1 * backward_frac + layer.scatter_coef2 * forward_frac;
  const amrex::Real supercool_coef = layer.scatter_coef1 * forward_frac + layer.scatter_coef2 * backward_frac;
  const amrex::Real k_times_cos_zenith = layer.k * mu0;
  const amrex::Real RT2 = layer.w0 * layer.RT / (1.0 - k_times_cos_zenith * k_times_cos_zenith);
  const amrex::Real k_times_forward = layer.k * forward_frac;
  const amrex::Real k_times_backward = layer.k * backward_frac;
  direct_reflectance = RT2 * ((1.0 - k_times_cos_zenith) * (supercool_coef + k_times_forward)
                 - (1.0 + k_times_cos_zenith) * (supercool_coef - k_times_forward) * layer.E2
                 - 2.0 * (k_times_forward - supercool_coef * k_times_cos_zenith) * layer.E * layer_transmit_mu);
  direct_transmittance = -RT2 * ((1.0 + k_times_cos_zenith) * (coupling_coef1 + k_times_backward) * layer_transmit_mu
                  - (1.0 - k_times_cos_zenith) * (coupling_coef1 - k_times_backward) * layer.E2 * layer_transmit_mu
                  - 2.0 * (k_times_backward + coupling_coef1 * k_times_cos_zenith) * layer.E);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
ShortwaveLayerOptics
shortwave_layer_coeffs (amrex::Real tau, amrex::Real omega, amrex::Real g,
                             amrex::Real sun_incidence_cos)
{
  ShortwaveLayerOptics L{0.0, 1.0, 0.0, 0.0, 1.0};

  if (!(tau > 0.0) || !amrex::Math::isfinite(tau)) {
    return L;
  }
  if (!(sun_incidence_cos > 0.0)) {
    L.unscattered_transmittance = 0.0;
  }

  amrex::Real w0 = omega;
  if (!(w0 > 0.0) || !amrex::Math::isfinite(w0)) w0 = 0.0;
  if (w0 > 1.0) w0 = 1.0;
  amrex::Real anisotropy_g = g;
  if (!amrex::Math::isfinite(anisotropy_g)) anisotropy_g = 0.0;
  if (anisotropy_g > 1.0) anisotropy_g = 1.0;
  if (anisotropy_g < -1.0) anisotropy_g = -1.0;
  amrex::Real mu0 = (sun_incidence_cos > 0.0) ? sun_incidence_cos : 1.0;
  if (mu0 > 1.0) mu0 = 1.0;

  const amrex::Real scatter_coef1 = (8.0 - w0 * (5.0 + 3.0 * anisotropy_g)) / 4.0;
  const amrex::Real scatter_coef2 = 3.0 * w0 * (1.0 - anisotropy_g) / 4.0;

  amrex::Real eigenvalue_sq = (scatter_coef1 - scatter_coef2) * (scatter_coef1 + scatter_coef2);
  amrex::Real k;
  if constexpr (sizeof(amrex::Real) == sizeof(float)) {
    if (eigenvalue_sq < 0.0) eigenvalue_sq = 0.0;
    k = std::fmax(std::sqrt(eigenvalue_sq), amrex::Real(1.0e-3) / (amrex::Real(1.0) + scatter_coef1 * tau));
  } else {
    if (eigenvalue_sq < 1.0e-12) eigenvalue_sq = 1.0e-12;
    k = std::sqrt(eigenvalue_sq);
  }

  const amrex::Real E  = std::exp(-k * tau);
  const amrex::Real E2 = E * E;
  const amrex::Real D  = k * (1.0 + E2) + scatter_coef1 * (1.0 - E2);
  const amrex::Real RT = 1.0 / D;

  L.diffuse_reflectance = RT * scatter_coef2 * (1.0 - E2);
  L.diffuse_transmittance = RT * 2.0 * k * E;
  if (L.diffuse_reflectance < 0.0) L.diffuse_reflectance = 0.0;
  if (L.diffuse_transmittance < 0.0) L.diffuse_transmittance = 0.0;
  if (L.diffuse_reflectance + L.diffuse_transmittance > 1.0) {
    const amrex::Real s = 1.0 / (L.diffuse_reflectance + L.diffuse_transmittance);
    L.diffuse_reflectance *= s;
    L.diffuse_transmittance *= s;
  }

  if (!(sun_incidence_cos > 0.0)) {
    return L;
  }

  const amrex::Real unscattered_transmittance = std::exp(-tau / mu0);
  L.unscattered_transmittance = unscattered_transmittance;

  constexpr amrex::Real degeneracy_tolerance = (sizeof(amrex::Real) == sizeof(float)) ? amrex::Real(9.84e-3)
                                                                       : amrex::Real(1.21e-5);
  const TwoStreamLayerTerms layer{w0, anisotropy_g, scatter_coef1, scatter_coef2, k, E, E2, RT};
  amrex::Real direct_reflectance, direct_transmittance;
  const amrex::Real k_times_cos_zenith = k * mu0;
  if (std::abs(1.0 - k_times_cos_zenith) >= degeneracy_tolerance) {
    solve_direct_beam_layer(mu0, unscattered_transmittance, layer, direct_reflectance, direct_transmittance);
  } else {
    const amrex::Real cos_zenith_lower = (1.0 - degeneracy_tolerance) / k;
    const amrex::Real cos_zenith_upper = (1.0 + degeneracy_tolerance) / k;
    amrex::Real R_bot, theta_low, R_top, Temp_hi;
    solve_direct_beam_layer(cos_zenith_lower, std::exp(-tau / cos_zenith_lower), layer, R_bot, theta_low);
    solve_direct_beam_layer(cos_zenith_upper, std::exp(-tau / cos_zenith_upper), layer, R_top, Temp_hi);
    const amrex::Real a = (k_times_cos_zenith - (1.0 - degeneracy_tolerance)) / (2.0 * degeneracy_tolerance);
    direct_reflectance = R_bot + a * (R_top - R_bot);
    direct_transmittance = theta_low + a * (Temp_hi - theta_low);
  }

  if (!amrex::Math::isfinite(direct_reflectance) || direct_reflectance < 0.0) direct_reflectance = 0.0;
  if (!amrex::Math::isfinite(direct_transmittance) || direct_transmittance < 0.0) direct_transmittance = 0.0;
  const amrex::Real budget = 1.0 - unscattered_transmittance;
  if (direct_reflectance + direct_transmittance > budget) {
    const amrex::Real s = (direct_reflectance + direct_transmittance > 0.0) ? budget / (direct_reflectance + direct_transmittance) : 0.0;
    direct_reflectance *= s;
    direct_transmittance *= s;
  }
  L.direct_reflectance = direct_reflectance;
  L.direct_transmittance = direct_transmittance;
  return L;
}

#endif
