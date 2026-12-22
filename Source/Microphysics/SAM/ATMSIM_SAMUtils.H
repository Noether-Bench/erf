#ifndef ATMSIM_SAM_UTILS_H_
#define ATMSIM_SAM_UTILS_H_

#include <cmath>
#include <limits>
#include <sstream>

#include <AMReX.H>
#include <AMReX_Array4.H>
#include <AMReX_GpuQualifiers.H>

#include "AtmSim_Constants.H"
#include "AtmSim_MicrophysicsConstants.H"
#include "AtmSim_StateData.H"
#include "ATMSIM_STATE_LAW.H"
#include "AtmSim_IndexMap.H"
#include "AtmSim_MicrophysicsUtils.H"
#include "ATMSIM_SaturationUtils.H"

struct SAMPhaseWeights {
    amrex::Real omn{one};
    amrex::Real omp{one};
    amrex::Real omg{zero};
};

struct SAMPhaseTransfer {
    amrex::Real omn{one};
    amrex::Real vapor_mix_change{zero};
    amrex::Real liq_change{zero};
    amrex::Real ice_mix_change{zero};
    amrex::Real qv{zero};
    amrex::Real qcl{zero};
    amrex::Real qci{zero};
    amrex::Real qn{zero};
    amrex::Real qt{zero};
    amrex::Real tabs{zero};
};

struct SAMSourceTerms {
    amrex::Real cloud_auto{zero};
    amrex::Real rain_collect{zero};
    amrex::Real snow_collect{zero};
    amrex::Real graupel_collect{zero};
    amrex::Real ice_auto{zero};
    amrex::Real psi_derivative{zero};
    amrex::Real graupel_ice_collect{zero};
    amrex::Real dqc{zero};
    amrex::Real dqi{zero};
    amrex::Real dq_rain{zero};
    amrex::Real dq_snow{zero};
    amrex::Real dq_grau{zero};
    amrex::Real dqp{zero};
};

struct SAMPrimVars {
    amrex::Real rho{zero};
    amrex::Real pottemp{zero};
    amrex::Real tabs{zero};
    amrex::Real pressure_mbar{zero};
    amrex::Real qv{zero};
    amrex::Real qcl{zero};
    amrex::Real qci{zero};
    amrex::Real qn{zero};
    amrex::Real qt{zero};
    amrex::Real qpr{zero};
    amrex::Real qps{zero};
    amrex::Real qpg{zero};
    amrex::Real qp{zero};
};

struct SAMPrecipSettings {
    int moisture_mode{1};
    bool precip_on{true};
    amrex::Real dtn{zero};
    amrex::Real rdOverCp{zero};
    amrex::Real cond_latent_factor{zero};
    amrex::Real fusion_latent_factor{zero};
    amrex::Real sub_latent_factor{zero};
    amrex::Real eps{zero};
    amrex::Real expo_rain1{zero};
    amrex::Real expo_snow1{zero};
    amrex::Real expo_grau1{zero};
    amrex::Real expo_rain2{zero};
    amrex::Real expo_snow2{zero};
    amrex::Real expo_grau2{zero};
    SaturationFormula saturation_formula{SaturationFormula::PolyFitVapor};
};

struct SAMPrecipAudit {
    SAMSourceTerms rain_formation{};
    SAMSourceTerms collect_src{};
    SAMSourceTerms capped_terms{};
    SAMSourceTerms split_terms{};
    SAMSourceTerms evap_total{};
    amrex::Real saturation_mix{zero};
    amrex::Real omn{one};
    amrex::Real omp{one};
    amrex::Real omg{zero};
};

struct SAMLevelCoeffs {
    amrex::Real kernel_cr{zero};
    amrex::Real kernel_is{zero};
    amrex::Real kernel_cs{zero};
    amrex::Real ice_scale{zero};
    amrex::Real vent_s_sqrt{zero};
    amrex::Real vent_s_pow{zero};
    amrex::Real kernel_ig{zero};
    amrex::Real kernel_cg{zero};
    amrex::Real vent_g_sqrt{zero};
    amrex::Real vent_g_pow{zero};
    amrex::Real vent_r_sqrt{zero};
    amrex::Real vent_r_pow{zero};
};

struct SAMPrecipFaceMean {
    amrex::Real density_avg{zero};
    amrex::Real temperature_avg{zero};
    amrex::Real precip_avg{zero};
    amrex::Real omp{one};
    amrex::Real omg{zero};
    amrex::Real qrr{zero};
    amrex::Real qss{zero};
    amrex::Real qgg{zero};
};

struct SAMSpeciesFaceMean {
    amrex::Real density_avg{zero};
    amrex::Real temperature_avg{zero};
    amrex::Real rain_avg{zero};
    amrex::Real snow_avg{zero};
    amrex::Real graupel_avg{zero};
};

struct SAMInterfaceMean {
    amrex::Real density_avg{zero};
    amrex::Real temperature_avg{zero};
    amrex::Real cloud_ice_avg{zero};
    amrex::Real precip_avg{zero};
};

struct SAMSurfaceTotals {
    amrex::Real rainfall_src{zero};
    amrex::Real snowfall_src{zero};
    amrex::Real soft_ice{zero};
};

struct SAMSpeciesFluxes {
    amrex::Real rainfall_src{zero};
    amrex::Real snowfall_src{zero};
    amrex::Real soft_ice{zero};
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real sam_mbar_to_pascal (const amrex::Real& pressure_mbar) noexcept
{
    return amrex::Real(100.0) * pressure_mbar;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real sam_pascal_to_mbar (const amrex::Real& pres_in_pa) noexcept
{
    return amrex::Real(0.01) * pres_in_pa;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real sam_theta_from_mbar (const amrex::Real& tabs,
                                                        const amrex::Real& pressure_mbar,
                                                        const amrex::Real rdOverCp) noexcept
{
    return getThetaFromTempPressure(tabs, sam_mbar_to_pascal(pressure_mbar), rdOverCp);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SAMPrimVars sam_unpack_cell_thermo (
    const amrex::Real& rho,
    const amrex::Real& dens_potential,
    const amrex::Real& dens_vapor,
    const amrex::Real& dens_cloud_liq,
    const amrex::Real& dens_cloud_ice,
    const amrex::Real& dens_rain,
    const amrex::Real& rho_snowmix,
    const amrex::Real& dens_graupel,
    const PressureTempState& air_state) noexcept
{
    SAMPrimVars result{};
    result.rho = rho;
    result.pottemp = dens_potential / rho;
    result.qv = amrex::max(amrex::Real(0.0), dens_vapor / rho);
    result.qcl = amrex::max(amrex::Real(0.0), dens_cloud_liq / rho);
    result.qci = amrex::max(amrex::Real(0.0), dens_cloud_ice / rho);
    result.qn = result.qcl + result.qci;
    result.qt = result.qv + result.qn;
    result.qpr = amrex::max(amrex::Real(0.0), dens_rain / rho);
    result.qps = amrex::max(amrex::Real(0.0), rho_snowmix / rho);
    result.qpg = amrex::max(amrex::Real(0.0), dens_graupel / rho);
    result.qp = result.qpr + result.qps + result.qpg;
    result.tabs = air_state.temperature;
    result.pressure_mbar = sam_pascal_to_mbar(air_state.pressure_pascal);
    return result;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SAMPrimVars sam_unpack_cell_base (
    const amrex::Real& rho,
    const amrex::Real& dens_potential,
    const amrex::Real& dens_vapor,
    const amrex::Real& dens_cloud_liq,
    const amrex::Real& dens_cloud_ice,
    const amrex::Real& dens_rain,
    const amrex::Real& rho_snowmix,
    const amrex::Real& dens_graupel,
    const amrex::Real rdOverCp,
    const bool anelastic_p0_flag,
    const amrex::Real p0) noexcept
{
    const amrex::Real qv = amrex::max(amrex::Real(0.0), dens_vapor / rho);
    const PressureTempState air_state = state_from_rho_theta(
        rho, dens_potential, qv, rdOverCp,
        anelastic_p0_flag, p0);
    return sam_unpack_cell_thermo(
        rho, dens_potential, dens_vapor, dens_cloud_liq, dens_cloud_ice, dens_rain, rho_snowmix, dens_graupel,
        air_state);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SAMPrimVars sam_gather_micro_cell (
    const amrex::Array4<const amrex::Real>& states,
    const amrex::Array4<const amrex::Real>& base,
    const amrex::Array4<amrex::Real>& rho,
    const amrex::Array4<amrex::Real>& pottemp,
    const amrex::Array4<amrex::Real>& qv,
    const amrex::Array4<amrex::Real>& qc,
    const amrex::Array4<amrex::Real>& qi,
    const amrex::Array4<amrex::Real>& qn,
    const amrex::Array4<amrex::Real>& qt,
    const amrex::Array4<amrex::Real>& qpr,
    const amrex::Array4<amrex::Real>& qps,
    const amrex::Array4<amrex::Real>& qpg,
    const amrex::Array4<amrex::Real>& qp,
    const amrex::Array4<amrex::Real>& tabs,
    const amrex::Array4<amrex::Real>& pres,
    const amrex::Real rdOverCp,
    const bool anelastic_p0_flag,
    const int i, const int j, const int k) noexcept
{
    const amrex::Real cell_density = states(i,j,k,ConsDensity_comp);
    const amrex::Real p0 = anelastic_p0_flag
        ? base(i,j,k,ReferenceProfile::pbase_comp) : amrex::Real(0.0);
    const SAMPrimVars primitive_values_arr = sam_unpack_cell_base(
        cell_density, states(i,j,k,RhoPotTemp_comp),
        states(i,j,k,RhoMoist1_comp), states(i,j,k,RhoMoist2_comp),
        states(i,j,k,RhoMoist3_comp), states(i,j,k,RhoMoist4_comp),
        states(i,j,k,RhoMoist5_comp), states(i,j,k,RhoMoist6_comp), rdOverCp,
        anelastic_p0_flag, p0);
    rho(i,j,k) = primitive_values_arr.rho;
    pottemp(i,j,k) = primitive_values_arr.pottemp;
    qv(i,j,k) = primitive_values_arr.qv;
    qc(i,j,k) = primitive_values_arr.qcl;
    qi(i,j,k) = primitive_values_arr.qci;
    qn(i,j,k) = primitive_values_arr.qn;
    qt(i,j,k) = primitive_values_arr.qt;
    qpr(i,j,k) = primitive_values_arr.qpr;
    qps(i,j,k) = primitive_values_arr.qps;
    qpg(i,j,k) = primitive_values_arr.qpg;
    qp(i,j,k) = primitive_values_arr.qp;
    tabs(i,j,k) = primitive_values_arr.tabs;
    pres(i,j,k) = primitive_values_arr.pressure_mbar;
    return primitive_values_arr;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void sam_pack_cell (const SAMPrimVars& primitive_values_arr,
                            const amrex::Array4<amrex::Real>& cons_states_view,
                            const int& i,
                            const int& j,
                            const int& k) noexcept
{
    cons_states_view(i,j,k,RhoPotTemp_comp) = primitive_values_arr.rho * primitive_values_arr.pottemp;
    cons_states_view(i,j,k,RhoMoist1_comp) = primitive_values_arr.rho * amrex::max(amrex::Real(0.0), primitive_values_arr.qv);
    cons_states_view(i,j,k,RhoMoist2_comp) = primitive_values_arr.rho * amrex::max(amrex::Real(0.0), primitive_values_arr.qcl);
    cons_states_view(i,j,k,RhoMoist3_comp) = primitive_values_arr.rho * amrex::max(amrex::Real(0.0), primitive_values_arr.qci);
    cons_states_view(i,j,k,RhoMoist4_comp) = primitive_values_arr.rho * amrex::max(amrex::Real(0.0), primitive_values_arr.qpr);
    cons_states_view(i,j,k,RhoMoist5_comp) = primitive_values_arr.rho * amrex::max(amrex::Real(0.0), primitive_values_arr.qps);
    cons_states_view(i,j,k,RhoMoist6_comp) = primitive_values_arr.rho * amrex::max(amrex::Real(0.0), primitive_values_arr.qpg);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool sam_ice_disabled (const MoistureScheme& moist_physics_kind) noexcept
{
    return moist_physics_kind == MoistureScheme::BULK_NoIce ||
           moist_physics_kind == MoistureScheme::BULK_NoPrecip_NoIce;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool sam_precip_disabled (const MoistureScheme& moist_physics_kind) noexcept
{
    return moist_physics_kind == MoistureScheme::BULK_NoPrecip_NoIce;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real sam_liquid_fraction (const int& moist_mode_id,
                                       const amrex::Real& tabs,
                                       const amrex::Real an,
                                       const amrex::Real bn) noexcept
{
    if (moist_mode_id == 2) {
        return one;
    }
    if (tabs >= t_cloud_hi) {
        return one;
    }
    if (tabs <= t_cloud_lo) {
        return zero;
    }
    return an * tabs - bn;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real sam_rain_share (const int& moist_mode_id,
                                      const amrex::Real& tabs) noexcept
{
    if (moist_mode_id == 2) {
        return one;
    }
    return amrex::max(amrex::Real(0.0), amrex::min(amrex::Real(1.0), (tabs - t_precip_lo) * inv_precip_span));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real sam_graup_share (const int& moist_mode_id,
                                  const amrex::Real& tabs) noexcept
{
    if (moist_mode_id == 2) {
        return zero;
    }
    return amrex::max(amrex::Real(0.0), amrex::min(amrex::Real(1.0), (tabs - t_graupel_lo) * inv_graupel_span));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SAMPhaseTransfer sam_phase_transfer (const int& moist_mode_id,
                                               const amrex::Real& tabs,
                                               const amrex::Real& qn,
                                               const amrex::Real& qcl,
                                               const amrex::Real& qci,
                                               const amrex::Real cond_latent_factor,
                                               const amrex::Real fusion_latent_factor,
                                               const amrex::Real an,
                                               const amrex::Real bn) noexcept
{
    SAMPhaseTransfer result{};
    result.qcl = qcl;
    result.qci = qci;
    result.tabs = tabs;
    result.omn = sam_liquid_fraction(moist_mode_id, tabs, an, bn);

    if (moist_mode_id == 1) {
        if (tabs >= t_cloud_hi) {
            result.omn = one;
            result.ice_mix_change = qci;
            result.qci = zero;
            result.qcl += result.ice_mix_change;
            result.tabs -= fusion_latent_factor * result.ice_mix_change;
        } else if (tabs <= t_cloud_lo) {
            result.omn = zero;
            result.liq_change = qcl;
            result.qcl = zero;
            result.qci += result.liq_change;
            result.tabs += fusion_latent_factor * result.liq_change;
        } else {
            result.liq_change = qcl - qn * result.omn;
            result.ice_mix_change = qci - qn * (one - result.omn);
            result.qcl = qn * result.omn;
            result.qci = qn * (one - result.omn);
            result.tabs += fusion_latent_factor * result.liq_change;
            result.omn = sam_liquid_fraction(moist_mode_id, result.tabs, an, bn);
        }
    } else {
        result.omn = one;
        result.liq_change = qcl - qn;
        result.qcl = qn;
        result.qci = zero;
        result.tabs += cond_latent_factor * result.liq_change;
    }

    result.qn = result.qcl + result.qci;
    return result;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real sam_mixed_sat (const amrex::Real& omn,
                            const amrex::Real& q_sat_water,
                            const amrex::Real& sat_ice_mixratio) noexcept
{
    return omn * q_sat_water + (one - omn) * sat_ice_mixratio;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real sam_mixed_dsat_dtemp (const amrex::Real& omn,
                                const amrex::Real& dliq_frac,
                                const amrex::Real& q_sat_water,
                                const amrex::Real& sat_ice_mixratio,
                                const amrex::Real& dsat_liq,
                                const amrex::Real& dsat_ice) noexcept
{
    return omn * dsat_liq + (one - omn) * dsat_ice + dliq_frac * q_sat_water - dliq_frac * sat_ice_mixratio;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real sam_mixed_dice_dtemp (const amrex::Real& omn,
                               const amrex::Real& dliq_frac,
                               const amrex::Real& qn,
                               const amrex::Real& dsat_mix) noexcept
{
    return -dliq_frac * qn - (one - omn) * dsat_mix;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real sam_temp_residual (const amrex::Real& temperature_new,
                                 const amrex::Real& temperature_old,
                                 const amrex::Real cond_factor,
                                 const amrex::Real& qv,
                                 const amrex::Real& satvap_mixed,
                                 const amrex::Real fusion_factor,
                                 const amrex::Real& qi,
                                 const amrex::Real& qif) noexcept
{
    return -temperature_new + temperature_old + cond_factor * (qv - satvap_mixed) - fusion_factor * (qi - qif);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real sam_temp_residual_slope (const amrex::Real cond_factor,
                                            const amrex::Real fusion_factor,
                                            const amrex::Real& dsat_mix,
                                            const amrex::Real& dice_dtemp) noexcept
{
    return -one - cond_factor * dsat_mix + fusion_factor * dice_dtemp;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SAMSourceTerms sam_rain_formation_rates (const amrex::Real& dtn,
                                           const amrex::Real& qcc,
                                           const amrex::Real& qii,
                                           const amrex::Real& ice_scale_k) noexcept
{
    SAMSourceTerms result{};
    const amrex::Real autoconv_rate = (qcc > qc_thresh_liq) ? autoconv_rate_liq : zero;
    const amrex::Real ice_to_snow  = (qii > qi_thresh_ice) ? autoconv_rate_ice * ice_scale_k : zero;
    result.cloud_auto = dtn * autoconv_rate * (qcc - qc_thresh_liq);
    result.ice_auto = dtn * ice_to_snow  * (qii - qi_thresh_ice);
    return result;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SAMSourceTerms sam_collect_rates (const amrex::Real& dtn,
                                      const amrex::Real& qcc,
                                      const amrex::Real& qii,
                                      const amrex::Real& qpr,
                                      const amrex::Real& qps,
                                      const amrex::Real& qpg,
                                      const amrex::Real& expo_rain1,
                                      const amrex::Real& expo_snow1,
                                      const amrex::Real& expo_grau1,
                                      const amrex::Real& omp,
                                      const amrex::Real& omg,
                                      const amrex::Real& kernel_cr_k,
                                      const amrex::Real& kernel_cs_k,
                                      const amrex::Real& kernel_is_k,
                                      const amrex::Real& kernel_cg_k,
                                      const amrex::Real& kernel_ig_k) noexcept
{
    SAMSourceTerms result{};
    amrex::Real collect_cr = zero;
    amrex::Real collect_cs = zero;
    amrex::Real collect_is = zero;
    amrex::Real collect_cg = zero;
    amrex::Real collect_ig = zero;

    if (omp > amrex::Real(0.001)) {
        collect_cr = kernel_cr_k;
    }
    if (omp < amrex::Real(0.999) && omg < amrex::Real(0.999)) {
        collect_cs = kernel_cs_k;
        collect_is = kernel_is_k;
    }
    if (omp < amrex::Real(0.999) && omg > amrex::Real(0.001)) {
        collect_cg = kernel_cg_k;
        collect_ig = kernel_ig_k;
    }

    result.rain_collect = dtn * collect_cr * qcc * std::pow(qpr, expo_rain1);
    result.snow_collect = dtn * collect_cs * qcc * std::pow(qps, expo_snow1);
    result.graupel_collect = dtn * collect_cg * qcc * std::pow(qpg, expo_grau1);
    result.psi_derivative = dtn * collect_is * qii * std::pow(qps, expo_snow1);
    result.graupel_ice_collect = dtn * collect_ig * qii * std::pow(qpg, expo_grau1);
    return result;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SAMSourceTerms sam_scale_cloud_sinks (const amrex::Real& qcl,
                                          const amrex::Real& qci,
                                          const amrex::Real& eps,
                                          SAMSourceTerms result) noexcept
{
    result.dqc = result.cloud_auto + result.rain_collect + result.snow_collect + result.graupel_collect;
    result.dqi = result.ice_auto + result.psi_derivative + result.graupel_ice_collect;

    const amrex::Real liq_limiter = amrex::min(qcl, result.dqc) / (result.dqc + eps);
    const amrex::Real ice_limiter = amrex::min(qci, result.dqi) / (result.dqi + eps);

    result.cloud_auto *= liq_limiter;
    result.rain_collect *= liq_limiter;
    result.snow_collect *= liq_limiter;
    result.graupel_collect *= liq_limiter;
    result.ice_auto *= ice_limiter;
    result.psi_derivative *= ice_limiter;
    result.graupel_ice_collect *= ice_limiter;
    result.dqc = result.cloud_auto + result.rain_collect + result.snow_collect + result.graupel_collect;
    result.dqi = result.ice_auto + result.psi_derivative + result.graupel_ice_collect;

    return result;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SAMSourceTerms sam_split_rain_formation (SAMSourceTerms result,
                                                     const amrex::Real& omp,
                                                     const amrex::Real& omg) noexcept
{
    result.dq_rain = (result.cloud_auto + result.ice_auto) * omp + result.rain_collect;
    result.dq_snow = (result.cloud_auto + result.ice_auto) * (one - omp) * (one - omg) + result.snow_collect + result.psi_derivative;
    result.dq_grau = (result.cloud_auto + result.ice_auto) * (one - omp) * omg + result.graupel_collect + result.graupel_ice_collect;
    return result;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SAMSourceTerms sam_subsat_rates (const amrex::Real& qpr,
                                               const amrex::Real& qps,
                                               const amrex::Real& qpg,
                                               const amrex::Real& expo_rain2,
                                               const amrex::Real& expo_snow2,
                                               const amrex::Real& expo_grau2,
                                               const amrex::Real& vent_r_sqrt_k,
                                               const amrex::Real& vent_r_pow_k,
                                               const amrex::Real& vent_s_sqrt_k,
                                               const amrex::Real& vent_s_pow_k,
                                               const amrex::Real& vent_g_sqrt_k,
                                               const amrex::Real& vent_g_pow_k) noexcept
{
    SAMSourceTerms result{};
    result.dq_rain = vent_r_sqrt_k * std::sqrt(qpr) + vent_r_pow_k * std::pow(qpr, expo_rain2);
    result.dq_snow = vent_s_sqrt_k * std::sqrt(qps) + vent_s_pow_k * std::pow(qps, expo_snow2);
    result.dq_grau = vent_g_sqrt_k * std::sqrt(qpg) + vent_g_pow_k * std::pow(qpg, expo_grau2);
    return result;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SAMSourceTerms sam_clamp_subsat_terms (const amrex::Real& qpr,
                                                       const amrex::Real& qps,
                                                       const amrex::Real& qpg,
                                                       SAMSourceTerms result) noexcept
{
    result.dq_rain = amrex::min(qpr, result.dq_rain);
    result.dq_snow = amrex::min(qps, result.dq_snow);
    result.dq_grau = amrex::min(qpg, result.dq_grau);
    result.dqp = result.dq_rain + result.dq_snow + result.dq_grau;
    return result;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SAMPrimVars sam_precip_advance_cell (SAMPrimVars state,
                                   const SAMLevelCoeffs& coeffs,
                                   const SAMPrecipSettings& config,
                                   SAMPrecipAudit* diagnostics = nullptr) noexcept
{
    if (diagnostics != nullptr) {
        *diagnostics = {};
    }

    state.qn = state.qcl + state.qci;
    state.qt = state.qv  + state.qn;
    state.qp = state.qpr + state.qps + state.qpg;

    if (!config.precip_on || state.qn + state.qp <= zero) {
        return state;
    }

    amrex::Real omn;
    amrex::Real omp;
    amrex::Real omg;
    if (config.moisture_mode == 2) {
        omn = one;
        omp = one;
        omg = zero;
    } else {
        omn = sam_liquid_fraction(config.moisture_mode,
                                        state.tabs, inv_cloud_span, t_cloud_lo * inv_cloud_span);
        omp = sam_rain_share(config.moisture_mode,
                                       state.tabs);
        omg = sam_graup_share(config.moisture_mode,
                                   state.tabs);
    }

    if (diagnostics != nullptr) {
        diagnostics->omn = omn;
        diagnostics->omp = omp;
        diagnostics->omg = omg;
    }

    if (state.qn > zero) {
        SAMSourceTerms rain_sources =
            sam_rain_formation_rates(config.dtn, state.qcl, state.qci, coeffs.ice_scale);
        const SAMSourceTerms collect_terms =
            sam_collect_rates(config.dtn, state.qcl, state.qci, state.qpr, state.qps, state.qpg,
                                config.expo_rain1, config.expo_snow1, config.expo_grau1,
                                omp, omg,
                                coeffs.kernel_cr, coeffs.kernel_cs, coeffs.kernel_is,
                                coeffs.kernel_cg, coeffs.kernel_ig);
        if (diagnostics != nullptr) {
            diagnostics->rain_formation = rain_sources;
            diagnostics->collect_src = collect_terms;
        }

        rain_sources.rain_collect = collect_terms.rain_collect;
        rain_sources.snow_collect = collect_terms.snow_collect;
        rain_sources.graupel_collect = collect_terms.graupel_collect;
        rain_sources.psi_derivative = collect_terms.psi_derivative;
        rain_sources.graupel_ice_collect = collect_terms.graupel_ice_collect;
        rain_sources = sam_scale_cloud_sinks(state.qcl, state.qci,
                                               config.eps, rain_sources);
        if (diagnostics != nullptr) {
            diagnostics->capped_terms = rain_sources;
        }

        rain_sources = sam_split_rain_formation(rain_sources, omp, omg);
        if (diagnostics != nullptr) {
            diagnostics->split_terms = rain_sources;
        }

        const amrex::Real cloud_auto = rain_sources.cloud_auto;
        const amrex::Real ice_auto = rain_sources.ice_auto;

        state.qcl -= rain_sources.dqc;
        state.qci -= rain_sources.dqi;
        state.qpr += rain_sources.dq_rain;
        state.qps += rain_sources.dq_snow;
        state.qpg += rain_sources.dq_grau;

        state.qn = state.qcl + state.qci;
        state.qt = state.qv + state.qn;
        state.qp = state.qpr + state.qps + state.qpg;

        state.tabs += config.fusion_latent_factor * (cloud_auto * (one - omp) - ice_auto * omp
                          + rain_sources.snow_collect + rain_sources.graupel_collect);
        state.pottemp = sam_theta_from_mbar(state.tabs,
                                                                 state.pressure_mbar,
                                                                 config.rdOverCp);
    }

    amrex::Real q_sat_water;
    amrex::Real sat_ice_mixratio;
    atmsim_satq_water(state.tabs, state.pressure_mbar, q_sat_water, config.saturation_formula);
    atmsim_satq_ice(state.tabs, state.pressure_mbar, sat_ice_mixratio, config.saturation_formula);
    const amrex::Real saturation_mix = sam_mixed_sat(omn, q_sat_water, sat_ice_mixratio);
    if (diagnostics != nullptr) {
        diagnostics->saturation_mix = saturation_mix;
    }

    if (state.qp > zero && state.qv < saturation_mix) {
        SAMSourceTerms subsat_terms =
            sam_subsat_rates(state.qpr, state.qps, state.qpg,
                                         config.expo_rain2, config.expo_snow2, config.expo_grau2,
                                         coeffs.vent_r_sqrt, coeffs.vent_r_pow,
                                         coeffs.vent_s_sqrt, coeffs.vent_s_pow,
                                         coeffs.vent_g_sqrt, coeffs.vent_g_pow);

        const amrex::Real subsat_factor = config.dtn * (one - state.qv / saturation_mix);
        subsat_terms.dq_rain *= subsat_factor;
        subsat_terms.dq_snow *= subsat_factor;
        subsat_terms.dq_grau *= subsat_factor;
        subsat_terms = sam_clamp_subsat_terms(state.qpr,
                                                                 state.qps,
                                                                 state.qpg,
                                                                 subsat_terms);
        if (diagnostics != nullptr) {
            diagnostics->evap_total = subsat_terms;
        }

        state.qv += subsat_terms.dqp;
        state.qpr -= subsat_terms.dq_rain;
        state.qps -= subsat_terms.dq_snow;
        state.qpg -= subsat_terms.dq_grau;

        state.qt = state.qv + state.qn;
        state.qp = state.qpr + state.qps + state.qpg;

        state.tabs -= config.cond_latent_factor * subsat_terms.dq_rain
                    + config.sub_latent_factor * (subsat_terms.dq_snow + subsat_terms.dq_grau);
        state.pottemp = sam_theta_from_mbar(state.tabs,
                                                                 state.pressure_mbar,
                                                                 config.rdOverCp);
    }

    return state;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SAMLevelCoeffs sam_build_level_coeffs (const amrex::Real& rho,
                                               const amrex::Real& tabs,
                                               const amrex::Real& gamma_rain1,
                                               const amrex::Real& gamma_rain2,
                                               const amrex::Real& gamma_snow1,
                                               const amrex::Real& gamma_snow2,
                                               const amrex::Real& gamma_grau1,
                                               const amrex::Real& gamma_grau2,
                                               const SaturationFormula saturation_formula = SaturationFormula::PolyFitVapor) noexcept
{
    SAMLevelCoeffs row{};
    amrex::Real prefactor;
    amrex::Real rho_sqrt_scale = std::sqrt(amrex::Real(1.29) / rho);
    amrex::Real esat_liq = amrex::Real(100.0) * atmsim_satvp_water(tabs, saturation_formula);
    amrex::Real esat_ice = amrex::Real(100.0) * atmsim_satvp_ice(tabs, saturation_formula);

    amrex::Real heat_term = fourth * PI * intercept_snow * vel_coef_snow * gamma_snow1 * rho_sqrt_scale
        / std::pow((PI * bulk_dens_snow * intercept_snow / rho), ((three + vel_exp_snow) / amrex::Real(4.0)));
    amrex::Real coef2 = std::exp(amrex::Real(0.025) * (tabs - amrex::Real(273.15)));
    row.kernel_is = heat_term * coef2 * coll_eff_snow_ice;
    row.kernel_cs = heat_term * coll_eff_snow_cloud;
    row.ice_scale = coef2;

    heat_term = (latent_sublim / (tabs * R_v) - one) * latent_sublim / (therm_cond_const * tabs);
    coef2 = R_v * tabs / (vapor_diffusion_coeff * esat_ice);
    prefactor = two * PI * intercept_snow / (rho * (heat_term + coef2));
    prefactor *= (two / PI);
    row.vent_s_sqrt = prefactor * amrex::Real(0.65) * std::sqrt(rho / (PI * bulk_dens_snow * intercept_snow));
    row.vent_s_pow = prefactor * amrex::Real(0.44) * std::sqrt(vel_coef_snow * rho / dyn_visc_air) * gamma_snow2
        * std::sqrt(rho_sqrt_scale) * std::pow(rho / (PI * bulk_dens_snow * intercept_snow), ((amrex::Real(5.0) + vel_exp_snow) / amrex::Real(8.0)));

    heat_term = fourth * PI * intercept_graupel * vel_coef_graupel * gamma_grau1 * rho_sqrt_scale
        / std::pow((PI * bulk_dens_graupel * intercept_graupel / rho), ((three + vel_exp_graupel) / amrex::Real(4.0)));
    coef2 = std::exp(amrex::Real(0.025) * (tabs - amrex::Real(273.15)));
    row.kernel_ig = heat_term * coef2 * coll_eff_graupel_ice;
    row.kernel_cg = heat_term * coll_eff_graupel_cloud;

    heat_term = (latent_sublim / (tabs * R_v) - one) * latent_sublim / (therm_cond_const * tabs);
    coef2 = R_v * tabs / (vapor_diffusion_coeff * esat_ice);
    prefactor = two * PI * intercept_graupel / (rho * (heat_term + coef2));
    row.vent_g_sqrt = prefactor * amrex::Real(0.78) * std::sqrt(rho / (PI * bulk_dens_graupel * intercept_graupel));
    row.vent_g_pow = prefactor * amrex::Real(0.31) * std::sqrt(vel_coef_graupel * rho / dyn_visc_air) * gamma_grau2
        * std::sqrt(rho_sqrt_scale) * std::pow(rho / (PI * bulk_dens_graupel * intercept_graupel), ((amrex::Real(5.0) + vel_exp_graupel) / amrex::Real(8.0)));

    row.kernel_cr = fourth * PI * intercept_rain * vel_coef_rain * gamma_rain1 * rho_sqrt_scale
        / std::pow((PI * bulk_dens_rain * intercept_rain / rho), ((three + vel_exp_rain) / amrex::Real(4.0))) * coll_eff_rain;

    heat_term = (latent_cond / (tabs * R_v) - one) * latent_cond / (therm_cond_const * tabs);
    coef2 = R_v * tabs / (vapor_diffusion_coeff * esat_liq);
    prefactor = two * PI * intercept_rain / (rho * (heat_term + coef2));
    row.vent_r_sqrt = prefactor * amrex::Real(0.78) * std::sqrt(rho / (PI * bulk_dens_rain * intercept_rain));
    row.vent_r_pow = prefactor * amrex::Real(0.31) * std::sqrt(vel_coef_rain * rho / dyn_visc_air) * gamma_rain2
        * std::sqrt(rho_sqrt_scale) * std::pow(rho / (PI * bulk_dens_rain * intercept_rain), ((amrex::Real(5.0) + vel_exp_rain) / amrex::Real(8.0)));
    return row;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real sam_ice_fall_speed (const amrex::Real& cloud_ice_avg) noexcept
{
    return amrex::min(amrex::Real(0.4),
                      amrex::Real(8.66) * std::pow((amrex::max(amrex::Real(0.0), cloud_ice_avg) + amrex::Real(1.e-10)), amrex::Real(0.24)));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SAMInterfaceMean sam_face_mean (const int& k,
                                     const int& zbox_lo,
                                     const int& zbox_hi,
                                     const amrex::Real& air_density_lower,
                                     const amrex::Real& air_density_k,
                                     const amrex::Real temperature_km1,
                                     const amrex::Real temperature_k,
                                     const amrex::Real&  ,
                                     const amrex::Real& ice_face_value,
                                     const amrex::Real  ,
                                     const amrex::Real precip_upper) noexcept
{
    SAMInterfaceMean result{};
    if (k == zbox_lo) {
        result.density_avg = air_density_k;
        result.temperature_avg = temperature_k;
        result.cloud_ice_avg = ice_face_value;
        result.precip_avg = precip_upper;
    } else if (k == zbox_hi + 1) {
        result.density_avg = air_density_lower;
        result.temperature_avg = temperature_km1;
        result.cloud_ice_avg = zero;
        result.precip_avg = zero;
    } else {
        result.density_avg = half_value * (air_density_lower + air_density_k);
        result.temperature_avg = half_value * (temperature_km1 + temperature_k);
        result.cloud_ice_avg = ice_face_value;
        result.precip_avg = precip_upper;
    }
    return result;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int sam_donor_level (const int& face_level_idx,
                             const int& zbox_lo,
                             const int& zbox_hi) noexcept
{
    if (face_level_idx <= zbox_lo) {
        return zbox_lo;
    }
    if (face_level_idx >= zbox_hi + 1) {
        return zbox_hi;
    }
    return face_level_idx;
}

static constexpr amrex::Real sam_sed_cfl_limit = half_value;

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int sam_receiver_level (const int& face_level_idx,
                                const int& zbox_lo,
                                const int& zbox_hi) noexcept
{
    if (face_level_idx <= zbox_lo || face_level_idx >= zbox_hi + 1) {
        return sam_donor_level(face_level_idx, zbox_lo, zbox_hi);
    }
    return face_level_idx - 1;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real sam_sizing_jacobian (const amrex::Real& jacobian_at_donor,
                                  const amrex::Real& jacobian_receiver) noexcept
{
    return amrex::min(jacobian_at_donor, jacobian_receiver);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int sam_substep_count (const amrex::Real& max_cfl_number) noexcept
{
    return amrex::max(1, static_cast<int>(std::ceil(max_cfl_number / sam_sed_cfl_limit)));
}

inline void
sam_check_settle_substeps (const char* routine, const amrex::Real max_cfl_number)
{
    constexpr amrex::Real substep_cap = amrex::Real(1000.0);
    if (!std::isfinite(max_cfl_number) || (max_cfl_number / sam_sed_cfl_limit > substep_cap)) {
        std::ostringstream message;
        message.precision(17);
        message << routine << ": cannot form the gravity_collision_kernel substep count: the largest fall"
                << " Courant number is " << max_cfl_number << " (CFL_CEILING = " << sam_sed_cfl_limit
                << ", at most " << substep_cap << " substeps allowed)."
                << " The fall speeds or the cell heights are not usable.";
        amrex::Abort(message.str());
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real sam_sed_courant (const amrex::Real& sed_velocity,
                              const amrex::Real& dt,
                              const amrex::Real& dz,
                              const amrex::Real& detJ) noexcept
{
    return sed_velocity * dt / (dz * detJ);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real sam_species_max_sed_vel (const SAMSpeciesFaceMean& face_avg_state,
                                                 const amrex::Real& rain_fall_spd,
                                                 const amrex::Real& snow_fall_spd,
                                                 const amrex::Real& graup_fall_spd,
                                                 const amrex::Real& ref_density) noexcept
{
    const amrex::Real density_scale = std::sqrt(ref_density / face_avg_state.density_avg);
    amrex::Real vmax = zero;
    if (face_avg_state.rain_avg > zero) {
        vmax = amrex::max(vmax, rain_fall_spd * std::pow(face_avg_state.density_avg * face_avg_state.rain_avg, mix_exp_rain));
    }
    if (face_avg_state.snow_avg > zero) {
        vmax = amrex::max(vmax, snow_fall_spd * std::pow(face_avg_state.density_avg * face_avg_state.snow_avg, mix_exp_snow));
    }
    if (face_avg_state.graupel_avg > zero) {
        vmax = amrex::max(vmax, graup_fall_spd * std::pow(face_avg_state.density_avg * face_avg_state.graupel_avg, mix_exp_graupel));
    }
    return vmax * density_scale;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SAMPrecipFaceMean sam_precip_face_mean (const int& moist_mode_id,
                                          const amrex::Array4<const amrex::Real>& density_array,
                                          const amrex::Array4<const amrex::Real>& abs_temp_array,
                                          const amrex::Array4<const amrex::Real>& qprec_array,
                                          const int& i,
                                          const int& j,
                                          const int& k,
                                          const int& zbox_lo,
                                          const int& zbox_hi) noexcept
{
    SAMPrecipFaceMean result{};
    if (k == zbox_lo) {
        result.density_avg = density_array(i,j,k);
        result.temperature_avg = abs_temp_array(i,j,k);
        result.precip_avg = qprec_array(i,j,k);
    } else if (k == zbox_hi + 1) {
        result.density_avg = density_array(i,j,k-1);
        result.temperature_avg = abs_temp_array(i,j,k-1);
        result.precip_avg = zero;
    } else {
        result.density_avg = half_value * (density_array(i,j,k-1) + density_array(i,j,k));
        result.temperature_avg = half_value * (abs_temp_array(i,j,k-1) + abs_temp_array(i,j,k));
        result.precip_avg = qprec_array(i,j,k);
    }
    result.omp = sam_rain_share(moist_mode_id, result.temperature_avg);
    result.omg = sam_graup_share(moist_mode_id, result.temperature_avg);
    result.qrr = result.omp * result.precip_avg;
    result.qss = (one - result.omp) * (one - result.omg) * result.precip_avg;
    result.qgg = (one - result.omp) * result.omg * result.precip_avg;
    return result;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SAMSpeciesFaceMean sam_species_face_mean (const amrex::Array4<const amrex::Real>& density_array,
                                                             const amrex::Array4<const amrex::Real>& abs_temp_array,
                                                             const amrex::Array4<const amrex::Real>& rain_precip_array,
                                                             const amrex::Array4<const amrex::Real>& snow_precip_array,
                                                             const amrex::Array4<const amrex::Real>& graupel_precip_array,
                                                             const int& i,
                                                             const int& j,
                                                             const int& k,
                                                             const int& zbox_lo,
                                                             const int& zbox_hi) noexcept
{
    SAMSpeciesFaceMean result{};
    if (k == zbox_lo) {
        result.density_avg = density_array(i,j,k);
        result.temperature_avg = abs_temp_array(i,j,k);
        result.rain_avg = rain_precip_array(i,j,k);
        result.snow_avg = snow_precip_array(i,j,k);
        result.graupel_avg = graupel_precip_array(i,j,k);
    } else if (k == zbox_hi + 1) {
        result.density_avg = density_array(i,j,k-1);
        result.temperature_avg = abs_temp_array(i,j,k-1);
        result.rain_avg = zero;
        result.snow_avg = zero;
        result.graupel_avg = zero;
    } else {
        result.density_avg = half_value * (density_array(i,j,k-1) + density_array(i,j,k));
        result.temperature_avg = half_value * (abs_temp_array(i,j,k-1) + abs_temp_array(i,j,k));
        result.rain_avg = rain_precip_array(i,j,k);
        result.snow_avg = snow_precip_array(i,j,k);
        result.graupel_avg = graupel_precip_array(i,j,k);
    }
    return result;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real sam_total_flux_from_mean (const SAMPrecipFaceMean& face_avg_state,
                                             const amrex::Real& rain_fall_spd,
                                             const amrex::Real& snow_fall_spd,
                                             const amrex::Real& graup_fall_spd) noexcept
{
    if (face_avg_state.precip_avg <= precip_mix_floor) {
        return zero;
    }
    return face_avg_state.omp * rain_fall_spd * std::pow(face_avg_state.density_avg * face_avg_state.qrr, one + mix_exp_rain)
        + (one - face_avg_state.omp)
            * ((one - face_avg_state.omg) * snow_fall_spd * std::pow(face_avg_state.density_avg * face_avg_state.qss, one + mix_exp_snow)
               + face_avg_state.omg * graup_fall_spd * std::pow(face_avg_state.density_avg * face_avg_state.qgg, one + mix_exp_graupel));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SAMSpeciesFluxes sam_split_fluxes_from_mean (const SAMPrecipFaceMean& face_avg_state,
                                                                    const amrex::Real& rain_fall_spd,
                                                                    const amrex::Real& snow_fall_spd,
                                                                    const amrex::Real& graup_fall_spd) noexcept
{
    SAMSpeciesFluxes result{};
    if (face_avg_state.precip_avg <= precip_mix_floor) {
        return result;
    }

    result.rainfall_src = face_avg_state.omp * rain_fall_spd * std::pow(face_avg_state.density_avg * face_avg_state.qrr, one + mix_exp_rain);
    result.snowfall_src = (one - face_avg_state.omp) * (one - face_avg_state.omg)
        * snow_fall_spd * std::pow(face_avg_state.density_avg * face_avg_state.qss, one + mix_exp_snow);
    result.soft_ice = (one - face_avg_state.omp) * face_avg_state.omg
        * graup_fall_spd * std::pow(face_avg_state.density_avg * face_avg_state.qgg, one + mix_exp_graupel);
    return result;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SAMSpeciesFluxes sam_species_fluxes_from_mean (const SAMSpeciesFaceMean& face_avg_state,
                                                                     const amrex::Real& rain_fall_spd,
                                                                     const amrex::Real& snow_fall_spd,
                                                                     const amrex::Real& graup_fall_spd) noexcept
{
    SAMSpeciesFluxes result{};
    if (face_avg_state.rain_avg > zero) {
        result.rainfall_src = rain_fall_spd * std::pow(face_avg_state.density_avg * face_avg_state.rain_avg, one + mix_exp_rain);
    }
    if (face_avg_state.snow_avg > zero) {
        result.snowfall_src = snow_fall_spd * std::pow(face_avg_state.density_avg * face_avg_state.snow_avg, one + mix_exp_snow);
    }
    if (face_avg_state.graupel_avg > zero) {
        result.soft_ice = graup_fall_spd * std::pow(face_avg_state.density_avg * face_avg_state.graupel_avg, one + mix_exp_graupel);
    }
    return result;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real sam_total_flux_rescaled (const amrex::Real& sed_flux,
                                               const amrex::Real& ref_density,
                                               const amrex::Real& density_avg) noexcept
{
    return sed_flux * std::sqrt(ref_density / density_avg);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SAMSpeciesFluxes sam_species_fluxes_rescaled (const SAMSpeciesFluxes& species_fluxes,
                                                                      const amrex::Real& ref_density,
                                                                      const amrex::Real& density_avg) noexcept
{
    const amrex::Real density_scale = std::sqrt(ref_density / density_avg);
    return {
        species_fluxes.rainfall_src * density_scale,
        species_fluxes.snowfall_src * density_scale,
        species_fluxes.soft_ice * density_scale};
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real sam_cap_species_flux (const amrex::Real& unscaled_flux,
                                             const amrex::Real& donor_density,
                                             const amrex::Real& donor_q,
                                             const amrex::Real& jacobian_at_donor,
                                             const amrex::Real& coef) noexcept
{
    const amrex::Real supply_limit =
        donor_density * amrex::max(amrex::Real(0.0), donor_q) * jacobian_at_donor / coef;
    return amrex::min(unscaled_flux, supply_limit);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real sam_sed_tendency (const amrex::Real& fz_hi,
                                        const amrex::Real& fz_lo,
                                        const amrex::Real& rho,
                                        const amrex::Real& cell_inv_jacobian,
                                        const amrex::Real& coef) noexcept
{
    return cell_inv_jacobian * (one / rho) * (fz_hi - fz_lo) * coef;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SAMSurfaceTotals sam_surface_totals_from_fluxes (
    const SAMSpeciesFluxes& per_species_flux,
    const amrex::Real& dtn) noexcept
{
    SAMSurfaceTotals result{};
    result.rainfall_src = per_species_flux.rainfall_src * dtn / bulk_dens_rain * amrex::Real(1000.0);
    result.snowfall_src = per_species_flux.snowfall_src * dtn / bulk_dens_snow * amrex::Real(1000.0);
    result.soft_ice = per_species_flux.soft_ice * dtn / bulk_dens_graupel * amrex::Real(1000.0);
    return result;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SAMSurfaceTotals sam_surface_totals (const SAMPrecipFaceMean& face_avg_state,
                                                 const amrex::Real& ref_density,
                                                 const amrex::Real& rain_fall_spd,
                                                 const amrex::Real& snow_fall_spd,
                                                 const amrex::Real& graup_fall_spd,
                                                 const amrex::Real& dtn) noexcept
{
    const SAMSpeciesFluxes face_flux_parts =
        sam_split_fluxes_from_mean(face_avg_state, rain_fall_spd, snow_fall_spd, graup_fall_spd);

    return sam_surface_totals_from_fluxes(
        sam_species_fluxes_rescaled(face_flux_parts, ref_density, face_avg_state.density_avg),
        dtn);
}

#endif
