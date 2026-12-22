#ifndef ATMSIM_WARM_RAIN_UTILS_H_
#define ATMSIM_WARM_RAIN_UTILS_H_

#include <algorithm>
#include <cmath>
#include <limits>

#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include <AtmSim_NumConst.H>
#include <AtmSim_MicrophysicsConstants.H>
#include <AtmSim_MicrophysicsUtils.H>
#include <ATMSIM_SaturationUtils.H>

struct WarmRainSourceTerms {
    amrex::Real vapor_to_cloud_change;
    amrex::Real cloud_to_vapor_change;
    amrex::Real cloud_to_rain_change;
    amrex::Real rain_to_vapor_change;
};

struct WarmRainSatAdjustment {
    amrex::Real vapor_to_cloud_change;
    amrex::Real cloud_to_vapor_change;
};

struct WarmRainFaceState {
    amrex::Real rho;
    amrex::Real qp;
};

static constexpr amrex::Real warm_rain_cfl_limit = half_value;
static constexpr int warm_rain_max_substeps = 1000;
static constexpr amrex::Real warm_rain_depth_per_mass = amrex::Real(1.0) / bulk_dens_rain;
static constexpr amrex::Real warm_rain_mm_per_meter = amrex::Real(1000.0);
static constexpr amrex::Real warm_rain_fall_coeff = amrex::Real(36.34);
static constexpr amrex::Real warm_rain_fall_cgs_factor = amrex::Real(0.001);
static constexpr amrex::Real warm_rain_fall_precip_exp = amrex::Real(0.1364);
static constexpr amrex::Real warm_rain_fall_ref_density = amrex::Real(1.16);
static constexpr amrex::Real warm_rain_fall_density_exp = -half_value;

template <typename IndexT>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
IndexT warm_rain_face_donor_k (const IndexT k,
                               const IndexT zbox_hi) noexcept
{
    return (k == zbox_hi + 1) ? k - 1 : k;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real warm_rain_fall_speed (const amrex::Real rho,
                                       const amrex::Real qp) noexcept
{
    return warm_rain_fall_coeff
        * std::pow(rho * warm_rain_fall_cgs_factor * qp, warm_rain_fall_precip_exp)
        * std::pow(rho / warm_rain_fall_ref_density, warm_rain_fall_density_exp);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real warm_rain_precip_flux (const amrex::Real rho,
                                 const amrex::Real term_fall_vel,
                                 const amrex::Real qp) noexcept
{
    return rho * term_fall_vel * qp;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real warm_rain_capped_flux (const amrex::Real flux,
                                       const amrex::Real donor_air_density,
                                       const amrex::Real donor_precip_mix,
                                       const amrex::Real donor_jacobian,
                                       const amrex::Real coef) noexcept
{
    return amrex::min(flux, donor_air_density * donor_precip_mix * donor_jacobian / coef);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int warm_rain_num_substeps (const amrex::Real max_cfl_number) noexcept
{
    const amrex::Real ratio = max_cfl_number / warm_rain_cfl_limit;
    if (!(ratio <= amrex::Real(warm_rain_max_substeps))) {
        return warm_rain_max_substeps + 1;
    }
    return amrex::max(1, static_cast<int>(std::ceil(ratio)));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real warm_rain_fall_cfl (const amrex::Real term_fall_vel,
                                  const amrex::Real dt,
                                  const amrex::Real dz,
                                  const amrex::Real jacobian_at_donor) noexcept
{
    return term_fall_vel * dt / (dz * jacobian_at_donor);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real warm_rain_sizing_jacobian (const int k,
                                 const int zbox_lo,
                                 const int zbox_hi,
                                 const amrex::Real jacobian_at_donor,
                                 const amrex::Real jacobian_below) noexcept
{
    return (k > zbox_lo && k <= zbox_hi) ? amrex::min(jacobian_at_donor, jacobian_below) : jacobian_at_donor;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real warm_rain_depth_increment (const amrex::Real precip_column_mass) noexcept
{
    return precip_column_mass
        * warm_rain_depth_per_mass
        * warm_rain_mm_per_meter;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool warm_rain_is_negligible (const amrex::Real value) noexcept
{
    return std::fabs(value) < 1e-14;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
WarmRainSatAdjustment warm_rain_sat_adjust (const amrex::Real qv,
                                                           const amrex::Real qc,
                                                           const amrex::Real saturation_mix,
                                                           const amrex::Real sat_mix_dtemp,
                                                           const bool enable_condensation,
                                                           const amrex::Real latent_heat_ratio) noexcept
{
    WarmRainSatAdjustment rain_sources{amrex::Real(0), amrex::Real(0)};

    const amrex::Real fac = latent_heat_ratio * sat_mix_dtemp;

    if ((qv > saturation_mix) && enable_condensation) {
        rain_sources.vapor_to_cloud_change = std::min(qv, (qv - saturation_mix) / (amrex::Real(1) + fac));
    }

    if ((qv < saturation_mix) && (qc > amrex::Real(0)) && enable_condensation) {
        rain_sources.cloud_to_vapor_change = std::min(qc, (saturation_mix - qv) / (amrex::Real(1) + fac));
    }

    return rain_sources;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
WarmRainFaceState warm_rain_face_average (const int k,
                                     const int zbox_lo,
                                     const int zbox_hi,
                                     const amrex::Real air_density_lower,
                                     const amrex::Real air_density_k,
                                     const amrex::Real  ,
                                     const amrex::Real precip_upper) noexcept
{
    WarmRainFaceState face_avg_state{amrex::Real(0), amrex::Real(0)};

    if (k == zbox_hi + 1) {
        face_avg_state.rho = air_density_lower;
        face_avg_state.qp = amrex::Real(0);
    } else if (k == zbox_lo) {
        face_avg_state.rho = air_density_k;
        face_avg_state.qp = precip_upper;
    } else {
        face_avg_state.rho = amrex::Real(0.5) * (air_density_lower + air_density_k);
        face_avg_state.qp = precip_upper;
    }

    face_avg_state.qp = std::max(amrex::Real(0), face_avg_state.qp);
    return face_avg_state;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real warm_rain_sed_change (const amrex::Real fz_hi,
                                            const amrex::Real fz_lo,
                                            const amrex::Real rho,
                                            const amrex::Real cell_inv_jacobian,
                                            const amrex::Real coef) noexcept
{
    return cell_inv_jacobian * (amrex::Real(1) / rho) * (fz_hi - fz_lo) * coef;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
WarmRainSourceTerms compute_rain_sources (const amrex::Real qv,
                                              const amrex::Real qc,
                                              const amrex::Real qp,
                                              const amrex::Real rho,
                                              const amrex::Real pressure_scheme_units,
                                              const amrex::Real saturation_mix,
                                              const amrex::Real sat_mix_dtemp,
                                              const amrex::Real dt,
                                              const bool enable_condensation,
                                              const amrex::Real latent_heat_ratio) noexcept
{
    const WarmRainSatAdjustment sat_adjust_tendency =
        warm_rain_sat_adjust(qv, qc, saturation_mix, sat_mix_dtemp, enable_condensation, latent_heat_ratio);
    WarmRainSourceTerms rain_sources{
        sat_adjust_tendency.vapor_to_cloud_change,
        sat_adjust_tendency.cloud_to_vapor_change,
        amrex::Real(0),
        amrex::Real(0)};

    const amrex::Real capacity = amrex::max(
        amrex::Real(0), (saturation_mix - qv) / (amrex::Real(1) + latent_heat_ratio * sat_mix_dtemp));
    const amrex::Real sat_headroom = amrex::max(
        amrex::Real(0), capacity - sat_adjust_tendency.cloud_to_vapor_change);
    const amrex::Real vapor_effective = qv
        - sat_adjust_tendency.vapor_to_cloud_change
        + sat_adjust_tendency.cloud_to_vapor_change;

    if ((qp > amrex::Real(0)) && (saturation_mix > amrex::Real(0))
        && (pressure_scheme_units > amrex::Real(0))
        && (vapor_effective < saturation_mix) && (sat_headroom > amrex::Real(0))) {
        const amrex::Real coeff = amrex::Real(1.6)
            + amrex::Real(124.9) * std::pow(amrex::Real(0.001) * rho * qp, amrex::Real(0.2046));
        const amrex::Real uncapped_rain_evap = amrex::Real(1) / (amrex::Real(0.001) * rho)
            * (amrex::Real(1) - vapor_effective / saturation_mix)
            * coeff
            * std::pow(amrex::Real(0.001) * rho * qp, amrex::Real(0.525))
            / (amrex::Real(5.4e5) + amrex::Real(2.55e6) / (pressure_scheme_units * saturation_mix))
            * dt;
        rain_sources.rain_to_vapor_change = amrex::min(qp, amrex::min(uncapped_rain_evap, sat_headroom));
    }

    if (qc > amrex::Real(0)) {
        const amrex::Real qcc = qc;
        const amrex::Real cloud_mass_limit = amrex::max(
            amrex::Real(0), qc + sat_adjust_tendency.vapor_to_cloud_change - sat_adjust_tendency.cloud_to_vapor_change);
        amrex::Real autoconv_rate = amrex::Real(0);
        if (qcc > qc_thresh_liq) {
            autoconv_rate = autoconv_rate_liq;
        }

        amrex::Real accretion_rate = amrex::Real(0);
        accretion_rate = amrex::Real(2.2) * std::pow(qp, amrex::Real(0.875));
        rain_sources.cloud_to_rain_change = dt * (accretion_rate * qcc + autoconv_rate * (qcc - qc_thresh_liq));
        rain_sources.cloud_to_rain_change = amrex::min(rain_sources.cloud_to_rain_change, cloud_mass_limit);
    }

    return rain_sources;
}

#endif
