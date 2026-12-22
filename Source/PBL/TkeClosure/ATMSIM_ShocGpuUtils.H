#ifndef ATMSIM_SHOC_GPU_UTILS_H_
#define ATMSIM_SHOC_GPU_UTILS_H_

#include <AMReX_FArrayBox.H>
#include <AMReX_Gpu.H>
#include <AMReX_REAL.H>

namespace sgs_pbl {

enum class InitLocation {
    Host,
    Device
};


inline InitLocation
preferred_init_location ()
{
#ifdef AMREX_USE_GPU
    return InitLocation::Device;
#else
    return InitLocation::Host;
#endif
}

inline void
fill_fab_value (amrex::FArrayBox& fab,
             amrex::Real value,
             InitLocation run_on)
{
    if (run_on == InitLocation::Host) {
        fab.template setVal<amrex::RunOn::Host>(value);
    } else {
        fab.template setVal<amrex::RunOn::Device>(value);
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
altitude_above_ground (amrex::Real z, amrex::Real z_sfc_val) noexcept
{
    return amrex::max(amrex::Real(0.0), z - z_sfc_val);
}

inline void
sync_device_stream ()
{
#ifdef AMREX_USE_GPU
    amrex::Gpu::streamSynchronize();
#endif
}

}

#endif
