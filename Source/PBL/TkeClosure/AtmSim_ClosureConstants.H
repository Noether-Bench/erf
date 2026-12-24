#ifndef ATMSIM_CLOSURE_CONSTANTS_H_
#define ATMSIM_CLOSURE_CONSTANTS_H_

#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

namespace sgs_pbl::constants {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real tke_lower_limit () noexcept { return amrex::Real(4.0e-4); }

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real tke_margin_fraction () noexcept
{
#ifdef AMREX_USE_FLOAT
    return amrex::Real(1.0e-4);
#else
    return amrex::Real(1.0e-6);
#endif
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real tke_activity_cutoff () noexcept
{
    return tke_lower_limit() * (amrex::Real(1.0) + tke_margin_fraction());
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real latent_heat_fusion () noexcept { return amrex::Real(3.34e5); }

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real temperature_floor () noexcept { return amrex::Real(180.0); }

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real water_freezing_point () noexcept { return amrex::Real(273.15); }

}

#endif