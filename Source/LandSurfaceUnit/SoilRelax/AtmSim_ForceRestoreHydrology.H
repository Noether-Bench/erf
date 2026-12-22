#ifndef ATMSIM_SOIL_RELAX_HYDROLOGY_H_
#define ATMSIM_SOIL_RELAX_HYDROLOGY_H_

#include <AMReX_Algorithm.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Math.H>
#include <AMReX_REAL.H>
#include <cmath>

#include <AtmSim_MicrophysicsConstants.H>
#include <AtmSim_NumConst.H>
#include <AtmSim_ForceRestoreSoilIce.H>
#include <ATMSIM_SimplifiedEBAL.H>


constexpr amrex::Real soil_relax_c3_tau = 86400.0;

struct SoilRelaxHydrologyParams
{
    amrex::Real d_s   = 0.1;
    amrex::Real d_2   = 1.0;
    amrex::Real tau   = 86400.0;
    amrex::Real wfield_cap  = 0.0;
    amrex::Real sat_content = 1.0;
    amrex::Real c3    = 0.0;
    amrex::Real q_min = 0.0;
    amrex::Real q_max = 1.0;
    bool rainfall_src  = false;
    bool deep  = false;
    bool drain = false;
};

struct SoilRelaxHydrologyFluxes
{
    amrex::Real overland_flow   = 0.0;
    amrex::Real percolation = 0.0;
    amrex::Real water_shortfall  = 0.0;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real soil_relax_rain_rate (amrex::Real rain_total_end, amrex::Real rain_total_start,
                                     amrex::Real dt) noexcept
{
    if (!(dt > amrex::Real(0.0))) { return amrex::Real(0.0); }
    const amrex::Real d = rain_total_end - rain_total_start;
    if (!(d > amrex::Real(0.0)) || !amrex::Math::isfinite(d)) { return amrex::Real(0.0); }
    return d / dt;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SoilRelaxHydrologyFluxes
soil_relax_hydrology_step (amrex::Real& q_s, amrex::Real& q_subsoil, amrex::Real& t_subsoil,
                              amrex::Real t_s, amrex::Real p, amrex::Real e, amrex::Real dt,
                              const SoilRelaxHydrologyParams& prm,
                              amrex::Real ice_surface = amrex::Real(0.0),
                              amrex::Real ice_deep = amrex::Real(0.0),
                              const EbalMoistureCurve& c1 = EbalMoistureCurve{}) noexcept
{
    SoilRelaxHydrologyFluxes out;
    const amrex::Real sat_surface = relax_soil_ice_porosity(c1.active() ? c1.sat_content : prm.sat_content,
                                                                ice_surface);
    const amrex::Real ice_deep_col = (ice_deep > amrex::Real(0.0) && prm.d_2 > amrex::Real(0.0))
                               ? ice_deep * amrex::max(amrex::Real(0.0), prm.d_2 - prm.d_s) / prm.d_2
                               : amrex::Real(0.0);
    const amrex::Real sat_deep = relax_soil_ice_porosity(prm.sat_content, ice_deep_col);
    const amrex::Real wfield_cap = (ice_deep_col > amrex::Real(0.0) && prm.sat_content > amrex::Real(0.0))
                           ? prm.wfield_cap * (sat_deep / prm.sat_content) : prm.wfield_cap;
    if (!prm.rainfall_src) { p = zero; }
    if (!amrex::Math::isfinite(p)) { p = zero; }
    if (!amrex::Math::isfinite(e)) { e = zero; }

    amrex::Real surface_excess = zero;
    if (prm.rainfall_src && c1.active()) {
        const amrex::Real x = dt * p / (bulk_dens_rain * prm.d_s);
        const amrex::Real q_infiltrated = c1.advance(q_s, x);
        if (q_infiltrated > sat_surface) {
            const amrex::Real fits = amrex::max(amrex::Real(0.0), c1.phi(sat_surface) - c1.phi(q_s));
            surface_excess = amrex::min(bulk_dens_rain * prm.d_s * amrex::max(amrex::Real(0.0), x - fits), p * dt);
            q_s = sat_surface;
            out.overland_flow += surface_excess;
        } else {
            q_s = q_infiltrated;
        }
    } else if (prm.rainfall_src) {
        q_s += dt * p / (bulk_dens_rain * prm.d_s);
        if (q_s > sat_surface) {
            surface_excess = amrex::min(bulk_dens_rain * prm.d_s * (q_s - sat_surface), p * dt);
            q_s = sat_surface;
            out.overland_flow += surface_excess;
        }
    } else if (ice_surface > amrex::Real(0.0) && q_s > sat_surface) {
        q_s = sat_surface;
    }

    if (prm.deep) {
        q_subsoil += (dt * (p - e) - surface_excess) / (bulk_dens_rain * prm.d_2);

        if (prm.drain && q_subsoil > wfield_cap) {
            const amrex::Real removed = (q_subsoil - wfield_cap) *
                                        (one - std::exp(-prm.c3 * dt / soil_relax_c3_tau));
            q_subsoil -= removed;
            out.percolation = bulk_dens_rain * prm.d_2 * removed;
        }

        t_subsoil += (t_s - t_subsoil) * (one - std::exp(-dt / prm.tau));

        if (q_subsoil > sat_deep) {
            out.overland_flow += bulk_dens_rain * prm.d_2 * (q_subsoil - sat_deep);
            q_subsoil = sat_deep;
        }
    }

    if (prm.deep && q_subsoil < zero) {
        out.water_shortfall = -bulk_dens_rain * prm.d_2 * q_subsoil;
        q_subsoil = zero;
    }

    q_s = amrex::max(prm.q_min, amrex::min(prm.q_max, q_s));
    return out;
}

#endif
