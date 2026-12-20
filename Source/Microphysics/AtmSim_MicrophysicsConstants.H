
#ifndef ATMSIM_MICROPHYSICS_CONSTANTS_H_
#define ATMSIM_MICROPHYSICS_CONSTANTS_H_

#include <AMReX_REAL.H>

#include "AtmSim_NumConst.H"

constexpr amrex::Real bulk_dens_rain         = amrex::Real(1000.);
constexpr amrex::Real bulk_dens_snow         = amrex::Real(100.);
constexpr amrex::Real bulk_dens_graupel         = amrex::Real(400.);
constexpr amrex::Real bulk_dens_water       = amrex::Real(1.000e3);

constexpr amrex::Real t_cloud_lo       = amrex::Real(253.16);
constexpr amrex::Real t_cloud_hi       = amrex::Real(273.16);
constexpr amrex::Real t_precip_lo       = amrex::Real(268.16);
constexpr amrex::Real t_precip_hi       = amrex::Real(283.16);
constexpr amrex::Real t_graupel_lo       = amrex::Real(223.16);
constexpr amrex::Real t_graupel_hi       = amrex::Real(283.16);

constexpr amrex::Real inv_cloud_span = one/(t_cloud_hi-t_cloud_lo);
constexpr amrex::Real inv_precip_span = one/(t_precip_hi-t_precip_lo);
constexpr amrex::Real inv_graupel_span = one/(t_graupel_hi-t_graupel_lo);

constexpr amrex::Real vel_coef_rain       = amrex::Real(842.);
constexpr amrex::Real vel_exp_rain       = amrex::Real(0.8);
constexpr amrex::Real vel_coef_snow       = amrex::Real(4.84);
constexpr amrex::Real vel_exp_snow       = fourth;
constexpr amrex::Real vel_coef_graupel       = amrex::Real(94.5);
constexpr amrex::Real vel_exp_graupel       = amrex::Real(0.5);

constexpr amrex::Real mix_exp_rain = vel_exp_rain / amrex::Real(4.0);
constexpr amrex::Real mix_exp_snow = vel_exp_snow / amrex::Real(4.0);
constexpr amrex::Real mix_exp_graupel = vel_exp_graupel / amrex::Real(4.0);

constexpr amrex::Real qc_thresh_liq         = amrex::Real(1.e-3);
constexpr amrex::Real qi_thresh_ice         = amrex::Real(1.e-4);
constexpr amrex::Real autoconv_rate_liq     = amrex::Real(1.e-3);
constexpr amrex::Real autoconv_rate_ice      = amrex::Real(1.e-3);

constexpr amrex::Real coll_eff_rain      = one;
constexpr amrex::Real coll_eff_snow_cloud      = one;
constexpr amrex::Real coll_eff_snow_ice      = amrex::Real(0.1);
constexpr amrex::Real coll_eff_graupel_cloud      = one;
constexpr amrex::Real coll_eff_graupel_ice      = amrex::Real(0.1);

constexpr amrex::Real intercept_rain       = amrex::Real(8.e6);
constexpr amrex::Real intercept_snow       = amrex::Real(3.e6);
constexpr amrex::Real intercept_graupel       = amrex::Real(4.e6);
constexpr amrex::Real precip_mix_floor = amrex::Real(1.e-8);

constexpr amrex::Real vapor_diffusion_coeff = amrex::Real(2.21e-05);
constexpr amrex::Real therm_cond_const  = amrex::Real(2.40e-02);
constexpr amrex::Real dyn_visc_air   = amrex::Real(1.717e-05);

constexpr amrex::Real latent_cond    = amrex::Real(2.501e6);
constexpr amrex::Real latent_fusion     = amrex::Real(3.337e5);
constexpr amrex::Real latent_sublim     = latent_cond+latent_fusion;

constexpr amrex::Real latent_vapor  = amrex::Real(2.5e6);
constexpr amrex::Real heat_fusion  = amrex::Real(3.337e5);

constexpr amrex::Real melt_temp    = amrex::Real(273.15);
constexpr amrex::Real water_triple_temp  = amrex::Real(273.15);
constexpr amrex::Real boil_temp    = amrex::Real(373.16);

#endif
