#ifndef ATMSIM_CONSTANTS_H_
#define ATMSIM_CONSTANTS_H_

#include <cmath>
#include <limits>
#include <AMReX_REAL.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Math.H>
#include "AtmSim_NumConst.H"

constexpr amrex::Real GRAVITY_ACCEL   = amrex::Real(9.81);
constexpr amrex::Real VON_KARMAN        = amrex::Real(0.41);
constexpr amrex::Real p_0          = amrex::Real(1.0e5);
constexpr amrex::Real Gamma        = amrex::Real(1.4);

constexpr amrex::Real molec_kinetic_k    = amrex::Real(1.38065e-23);
constexpr amrex::Real particles_per_mole = amrex::Real(6.02214e26);
constexpr amrex::Real air_molar_mass   = amrex::Real(28.966);

constexpr amrex::Real R_d          = amrex::Real(287.0);
constexpr amrex::Real R_v          = amrex::Real(461.505);
constexpr amrex::Real dry_spheat         = amrex::Real(1004.5);
constexpr amrex::Real vapor_spheat         = amrex::Real(1859.0);
constexpr amrex::Real liquid_spheat         = amrex::Real(4200.0);
constexpr amrex::Real ice_spheat         = amrex::Real(2106.0);

constexpr amrex::Real L_v          = amrex::Real(2.5e6);

constexpr amrex::Real virtual_temp_coef         = R_v / R_d - one;
constexpr amrex::Real dry_r_over_spheat        = R_d / dry_spheat;
constexpr amrex::Real dry_spheat_over_r        = dry_spheat / R_d;
constexpr amrex::Real vapor_over_dry_r        = R_v / R_d;
constexpr amrex::Real dry_over_vapor_r        = R_d / R_v;

constexpr amrex::Real inv_ref_pressure         = one/p_0;
constexpr amrex::Real inv_dry_gas_const         = one/R_d;
constexpr amrex::Real inv_gamma       = one/Gamma;

#ifdef AMREX_USE_FLOAT
constexpr amrex::Real sentinel_large_value = amrex::Real(1.e18);
#else
constexpr amrex::Real sentinel_large_value = amrex::Real(1.e150);
#endif

constexpr amrex::Real landsurf_missing = sentinel_large_value;

constexpr amrex::Real immersed_neutral_mo_len = amrex::Real(1.0e10);

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool is_valid_land_value (amrex::Real v)
{
    return amrex::Math::isfinite(v) && v < landsurf_missing;
}

constexpr amrex::Real land_max_precip_interval = amrex::Real(500.0);

static constexpr int  ORBITAL_YEAR_UNSET  = 2000000000;
#endif
