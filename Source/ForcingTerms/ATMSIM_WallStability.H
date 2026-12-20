#ifndef ATMSIM_WALL_STABILITY_H_
#define ATMSIM_WALL_STABILITY_H_

#include <AMReX_Algorithm.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include <cmath>

namespace wall_stability
{
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real zeta_bound () noexcept { return amrex::Real(100.0); }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real floor_speed (amrex::Real speed, amrex::Real speed_floor) noexcept
    {
        return amrex::max(speed, speed_floor);
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real limit_mo_len (amrex::Real MoLen, amrex::Real wall_ref_height) noexcept
    {
        return std::copysign(amrex::max(std::abs(MoLen), wall_ref_height / zeta_bound()), MoLen);
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real limit_zeta (amrex::Real z, amrex::Real MoLen) noexcept
    {
        return amrex::min(amrex::max(z / MoLen, -zeta_bound()), zeta_bound());
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real psi_upper_bound (amrex::Real z, amrex::Real z0, amrex::Real factor) noexcept
    {
        const amrex::Real ln = std::log(z / z0);
        return amrex::min(factor * ln, ln);
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real clip_psi (amrex::Real psi, amrex::Real z, amrex::Real z0, amrex::Real factor) noexcept
    {
        return amrex::min(psi, psi_upper_bound(z, z0, factor));
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real psi_m_limited (amrex::Real mom_psi, amrex::Real z, amrex::Real z0, amrex::Real factor) noexcept
    {
        const amrex::Real ln = std::log(z / z0);
        return (factor < amrex::Real(1.0) && ln > amrex::Real(0.0)) ? amrex::min(mom_psi, factor * ln) : mom_psi;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real clip_ustar (amrex::Real ustar) noexcept
    {
        if (!(ustar > amrex::Real(0.0) && !std::isnan(ustar))) { ustar = amrex::Real(0.0); }
        if (!(ustar < amrex::Real(2.0) && !std::isnan(ustar))) { ustar = amrex::Real(2.0); }
        return ustar;
    }
}

#endif
