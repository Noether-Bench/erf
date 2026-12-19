#ifndef ATMSIM_RELAX_SOIL_ICE_H_
#define ATMSIM_RELAX_SOIL_ICE_H_

#include <cmath>

#include <AMReX_Algorithm.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Math.H>
#include <AMReX_REAL.H>

#include <AtmSim_MicrophysicsConstants.H>
#include <ATMSIM_SimplifiedEBAL.H>


constexpr amrex::Real relax_soil_ice_freeze_temp = amrex::Real(273.16);
constexpr amrex::Real relax_soil_ice_residual_water = amrex::Real(0.01);
constexpr amrex::Real relax_soil_ice_phase_timescale = amrex::Real(3300.0);
constexpr amrex::Real relax_soil_ice_veg_scale = amrex::Real(5.0);
constexpr amrex::Real relax_soil_ice_lai_scale = amrex::Real(30.0);
constexpr amrex::Real relax_soil_ice_specific_heat = amrex::Real(2106.0);
constexpr amrex::Real relax_soil_ice_solid_density = amrex::Real(900.0);
constexpr amrex::Real relax_soil_ice_conductivity = amrex::Real(2.22);

struct RelaxSoilIceParams
{
    amrex::Real d_s    = amrex::Real(0.1);
    amrex::Real d_2    = amrex::Real(1.0);
    amrex::Real sat_content  = amrex::Real(1.0);
    amrex::Real c_s    = amrex::Real(2.0e4);
    amrex::Real ice_inertia  = amrex::Real(1.7e5);
    amrex::Real soil_capacity = amrex::Real(2.0e6);
    amrex::Real lai    = amrex::Real(0.0);
    amrex::Real swe_critical  = amrex::Real(10.0);
};

struct RelaxSoilIceFluxes
{
    amrex::Real surface_ice_gain  = amrex::Real(0.0);
    amrex::Real surface_ice_loss    = amrex::Real(0.0);
    amrex::Real deep_ice_gain = amrex::Real(0.0);
    amrex::Real deep_ice_loss   = amrex::Real(0.0);
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real relax_soil_ice_inertia (amrex::Real tau) noexcept
{
    return ebal_relax_heat_capacity(
        amrex::Real(relax_soil_ice_conductivity),
        amrex::Real(relax_soil_ice_specific_heat) * amrex::Real(relax_soil_ice_solid_density), tau);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real relax_soil_ice_canopy_scale (amrex::Real veg, amrex::Real lai) noexcept
{
    if (!amrex::Math::isfinite(veg) || !amrex::Math::isfinite(lai)) { return amrex::Real(0.0); }
    const amrex::Real a = amrex::Real(1.0) - veg / amrex::Real(relax_soil_ice_veg_scale);
    const amrex::Real b = amrex::Real(1.0) - lai / amrex::Real(relax_soil_ice_lai_scale);
    return amrex::max(amrex::Real(0.0), amrex::min(amrex::Real(1.0), a)) *
           amrex::max(amrex::Real(0.0), amrex::min(amrex::Real(1.0), b));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real relax_soil_ice_freeze_fraction (amrex::Real w, amrex::Real sat_content) noexcept
{
    if (!amrex::Math::isfinite(w) || !(sat_content > amrex::Real(0.0))) { return amrex::Real(0.0); }
    return amrex::max(amrex::Real(0.0), amrex::min(amrex::Real(1.0),
                      (w - amrex::Real(relax_soil_ice_residual_water)) / sat_content));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real relax_soil_ice_thaw_fraction (amrex::Real w_f, amrex::Real sat_content) noexcept
{
    const amrex::Real room = sat_content - amrex::Real(relax_soil_ice_residual_water);
    if (!amrex::Math::isfinite(w_f) || !(room > amrex::Real(0.0))) { return amrex::Real(0.0); }
    return amrex::max(amrex::Real(0.0), amrex::min(amrex::Real(1.0), w_f / room));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real relax_soil_ice_frozen_depth (amrex::Real ice_deep, amrex::Real q_subsoil,
                                          amrex::Real d_2) noexcept
{
    if (!(ice_deep > amrex::Real(0.0))) { return amrex::Real(0.0); }
    const amrex::Real total = ice_deep + amrex::max(q_subsoil, amrex::Real(0.0));
    return d_2 * ice_deep / ((total > amrex::Real(0.0)) ? total : amrex::Real(1.0));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real relax_soil_ice_depth_limit (amrex::Real q_subsoil,
                                              const RelaxSoilIceParams& prm) noexcept
{
    const amrex::Real pottemp = amrex::max(amrex::Real(0.0), amrex::min(q_subsoil, prm.sat_content));
    const amrex::Real c_g = ebal_soil_heat_capacity(pottemp, prm.sat_content, prm.soil_capacity);
    if (!(c_g > amrex::Real(0.0))) { return amrex::Real(0.0); }
    return amrex::Real(4.0) * prm.c_s / c_g;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real relax_soil_ice_layer_step (amrex::Real& t, amrex::Real& liquid_water, amrex::Real& ice_water,
                                          amrex::Real liquid_thickness, amrex::Real ice_thickness, amrex::Real k_s,
                                          amrex::Real layer_capacity,
                                          amrex::Real bare_fraction, bool freezing_allowed, amrex::Real dt,
                                          const RelaxSoilIceParams& prm) noexcept
{
    const amrex::Real t_f = amrex::Real(relax_soil_ice_freeze_temp);
    const amrex::Real min_water_fraction = amrex::Real(relax_soil_ice_residual_water);
    const amrex::Real phase_time = amrex::Real(relax_soil_ice_phase_timescale);
    if (!amrex::Math::isfinite(t) || !amrex::Math::isfinite(liquid_water) ||
        !amrex::Math::isfinite(ice_water) || !(dt > amrex::Real(0.0)) ||
        !(bare_fraction > amrex::Real(0.0)) || !amrex::Math::isfinite(layer_capacity) ||
        !(layer_capacity > amrex::Real(0.0)) ||
        !(prm.sat_content > min_water_fraction) || !(liquid_thickness > amrex::Real(0.0)) || !(ice_thickness > amrex::Real(0.0))) {
        return amrex::Real(0.0);
    }
    bare_fraction = amrex::min(bare_fraction, amrex::Real(1.0));
    const amrex::Real phase_fraction = -std::expm1(-bare_fraction * dt / phase_time);

    if (t < t_f && freezing_allowed) {
        const amrex::Real eps = relax_soil_ice_freeze_fraction(liquid_water, prm.sat_content);
        const amrex::Real rate = bare_fraction * k_s * eps * prm.ice_inertia / (phase_time * layer_capacity);
        const amrex::Real heat_limit = layer_capacity * (t_f - t) * (-std::expm1(-rate * dt)) / heat_fusion;
        const amrex::Real water_limit = phase_fraction * bulk_dens_rain * ice_thickness *
                                     amrex::max(amrex::Real(0.0), liquid_water - min_water_fraction);
        const amrex::Real pore_limit = bulk_dens_rain * ice_thickness *
                                    amrex::max(amrex::Real(0.0), prm.sat_content - min_water_fraction - ice_water);
        const amrex::Real asked = amrex::max(amrex::Real(0.0),
                                             amrex::min(heat_limit, amrex::min(water_limit, pore_limit)));
        const amrex::Real swe_next = ice_water + asked / (bulk_dens_rain * ice_thickness);
        const amrex::Real moved = (swe_next - ice_water) * bulk_dens_rain * ice_thickness;
        ice_water = swe_next;
        liquid_water -= moved / (bulk_dens_rain * liquid_thickness);
        t = amrex::min(t_f, t + heat_fusion * moved / layer_capacity);
        return moved;
    }
    if (t > t_f && ice_water > amrex::Real(0.0)) {
        const amrex::Real eps = relax_soil_ice_thaw_fraction(ice_water, prm.sat_content);
        const amrex::Real rate = bare_fraction * k_s * eps * prm.ice_inertia / (phase_time * layer_capacity);
        const amrex::Real heat_limit = layer_capacity * (t - t_f) * (-std::expm1(-rate * dt)) / heat_fusion;
        const amrex::Real ice_limit = phase_fraction * bulk_dens_rain * ice_thickness * ice_water;
        const amrex::Real asked = amrex::max(amrex::Real(0.0), amrex::min(heat_limit, ice_limit));
        const amrex::Real swe_next = amrex::max(amrex::Real(0.0), ice_water - asked / (bulk_dens_rain * ice_thickness));
        const amrex::Real moved = (ice_water - swe_next) * bulk_dens_rain * ice_thickness;
        ice_water = swe_next;
        liquid_water += moved / (bulk_dens_rain * liquid_thickness);
        t = amrex::max(t_f, t - heat_fusion * moved / layer_capacity);
        return -moved;
    }
    return amrex::Real(0.0);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
RelaxSoilIceFluxes
relax_soil_ice_advance (amrex::Real& t_s, amrex::Real& t_subsoil, amrex::Real& q_s,
                             amrex::Real& q_subsoil, amrex::Real& ice_surface, amrex::Real& ice_deep,
                             amrex::Real w_n, amrex::Real veg, amrex::Real c_t, amrex::Real dt,
                             const RelaxSoilIceParams& prm) noexcept
{
    RelaxSoilIceFluxes out;
    amrex::Real cover_weight = amrex::Real(0.0);
    if (w_n > amrex::Real(0.0) && amrex::Math::isfinite(w_n)) { cover_weight = w_n / (w_n + prm.swe_critical); }
    const amrex::Real bare_fraction = amrex::Real(1.0) - cover_weight;

    const amrex::Real k_s = relax_soil_ice_canopy_scale(
        veg, (veg > amrex::Real(0.0)) ? prm.lai : amrex::Real(0.0));
    const amrex::Real m_s = relax_soil_ice_layer_step(t_s, q_s, ice_surface, prm.d_s, prm.d_s, k_s,
                                                         c_t, bare_fraction, true, dt, prm);
    if (m_s > amrex::Real(0.0)) { out.surface_ice_gain = m_s; } else { out.surface_ice_loss = -m_s; }

    const bool freezing_allowed = relax_soil_ice_frozen_depth(ice_deep, q_subsoil, prm.d_2) <
                            relax_soil_ice_depth_limit(q_subsoil, prm);
    const amrex::Real m_p = relax_soil_ice_layer_step(t_subsoil, q_subsoil, ice_deep, prm.d_2,
                                                         prm.d_2 - prm.d_s, amrex::Real(1.0),
                                                         prm.c_s, bare_fraction, freezing_allowed, dt, prm);
    if (m_p > amrex::Real(0.0)) { out.deep_ice_gain = m_p; } else { out.deep_ice_loss = -m_p; }
    return out;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real relax_soil_ice_porosity (amrex::Real sat_content, amrex::Real w_f) noexcept
{
    if (!(w_f > amrex::Real(0.0))) { return sat_content; }
    return amrex::max(amrex::min(sat_content, amrex::Real(relax_soil_ice_residual_water)), sat_content - w_f);
}

#endif
