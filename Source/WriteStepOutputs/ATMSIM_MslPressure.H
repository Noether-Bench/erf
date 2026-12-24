#ifndef ATMSIM_MSL_PRESSURE_H_
#define ATMSIM_MSL_PRESSURE_H_

#include <AMReX_GpuQualifiers.H>
#include <AMReX_MultiFab.H>

#include "AtmSim_Constants.H"
#include "ATMSIM_STATE_LAW.H"


namespace msl_pressure_diagnostics
{

constexpr amrex::Real temp_gradient = amrex::Real(0.0065);
constexpr amrex::Real cap_threshold_temp = amrex::Real(290.66);
constexpr amrex::Real cap_quadratic_coeff = amrex::Real(0.005);
constexpr amrex::Real msl_altitude = amrex::Real(0.0);
constexpr amrex::Real ground_altitude_band = amrex::Real(1.0);

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real vapor_mass_frac_from_ratio (
    amrex::Real mixing_ratio_from_rh) noexcept
{
    return mixing_ratio_from_rh / (amrex::Real(1.0) + mixing_ratio_from_rh);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real vapor_adjusted_temp (amrex::Real temperature,
                                 amrex::Real vapor_mass_frac) noexcept
{
    return temperature * (amrex::Real(1.0) + virtual_temp_coef * vapor_mass_frac);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real apply_temperature_cap (amrex::Real vapor_adjusted_temp_ground,
                                     amrex::Real vapor_adjusted_temp_msl) noexcept
{
    if (vapor_adjusted_temp_msl > cap_threshold_temp &&
        vapor_adjusted_temp_ground <= cap_threshold_temp) {
        return cap_threshold_temp;
    } else if (vapor_adjusted_temp_msl > cap_threshold_temp &&
               vapor_adjusted_temp_ground > cap_threshold_temp) {
        return cap_threshold_temp -
               cap_quadratic_coeff *
               (vapor_adjusted_temp_ground - cap_threshold_temp) *
               (vapor_adjusted_temp_ground - cap_threshold_temp);
    }
    return vapor_adjusted_temp_msl;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real extrapolate_ground_pressure (
    amrex::Real pressure_at_lowest,
    amrex::Real vapor_adjusted_temp_lowest_level,
    amrex::Real vapor_adjusted_temp_ground,
    amrex::Real lowest_altitude,
    amrex::Real ground_altitude) noexcept
{
    const amrex::Real mean_scale_height = (R_d / GRAVITY_ACCEL) *
        (vapor_adjusted_temp_lowest_level + vapor_adjusted_temp_ground) /
        amrex::Real(2.0);
    return pressure_at_lowest * std::exp(
        (lowest_altitude - ground_altitude) / mean_scale_height);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real reduce_ground_pressure_to_msl (
    amrex::Real sfc_pres_raw,
    amrex::Real temp_at_lowest_level,
    amrex::Real vapor_mass_frac,
    amrex::Real lowest_altitude,
    amrex::Real ground_altitude) noexcept
{
    const amrex::Real vapor_adjusted_temp_lowest =
        vapor_adjusted_temp(temp_at_lowest_level, vapor_mass_frac);
    const amrex::Real vapor_adjusted_temp_ground =
        vapor_adjusted_temp_lowest + temp_gradient *
        (lowest_altitude - ground_altitude);
    const amrex::Real vapor_adjusted_temp_msl =
        vapor_adjusted_temp_lowest + temp_gradient *
        (lowest_altitude - msl_altitude);
    const amrex::Real capped_vapor_adjusted_temp_msl =
        apply_temperature_cap(vapor_adjusted_temp_ground,
                                vapor_adjusted_temp_msl);
    const amrex::Real scale_height_ground_msl =
        (R_d / GRAVITY_ACCEL) *
        (vapor_adjusted_temp_ground + capped_vapor_adjusted_temp_msl) /
        amrex::Real(2.0);

    if (amrex::Math::abs(ground_altitude - msl_altitude) <=
        ground_altitude_band) {
        return sfc_pres_raw;
    }
    return sfc_pres_raw * std::exp(
        (ground_altitude - msl_altitude) / scale_height_ground_msl);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real compute_from_atmsim_lowest_level_state (
    amrex::Real dry_air_rho,
    amrex::Real dry_theta_density,
    amrex::Real mixing_ratio_from_rh,
    amrex::Real lowest_altitude,
    amrex::Real ground_altitude) noexcept
{
    const amrex::Real vapor_mass_frac =
        vapor_mass_frac_from_ratio(mixing_ratio_from_rh);
    const amrex::Real pressure_lowest_cell =
        getPressureFromRhoTheta(dry_theta_density,
                     mixing_ratio_from_rh);
    const amrex::Real temp_at_lowest =
        getTempFromRhoRhoTheta(dry_air_rho,
                         dry_theta_density,
                         mixing_ratio_from_rh);
    const amrex::Real vapor_adjusted_temp_lowest =
        vapor_adjusted_temp(temp_at_lowest, vapor_mass_frac);
    const amrex::Real vapor_adjusted_temp_ground =
        vapor_adjusted_temp_lowest + temp_gradient *
        (lowest_altitude - ground_altitude);
    const amrex::Real pressure_ground = extrapolate_ground_pressure(
        pressure_lowest_cell, vapor_adjusted_temp_lowest, vapor_adjusted_temp_ground,
        lowest_altitude, ground_altitude);

    return reduce_ground_pressure_to_msl(
        pressure_ground, temp_at_lowest, vapor_mass_frac,
        lowest_altitude, ground_altitude);
}

void fill_msl_pressure (amrex::MultiFab& destination,
                              int target_comp,
                              const amrex::MultiFab& state_field,
                              const amrex::MultiFab& nodal_altitude,
                              int vap_comp_slot,
                              int klo);

}

#endif
