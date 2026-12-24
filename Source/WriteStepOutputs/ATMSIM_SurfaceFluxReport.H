#ifndef ATMSIM_SURFACE_FLUX_DIAGNOSTICS_H_
#define ATMSIM_SURFACE_FLUX_DIAGNOSTICS_H_

#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include "AtmSim_Constants.H"

namespace flux_unit_conversion
{

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
theta_flux_to_sensible_wm2 (amrex::Real theta_density_flux) noexcept
{
    return dry_spheat * theta_density_flux;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
moist_flux_to_latent_wm2 (amrex::Real vapor_mass_flux) noexcept
{
    return L_v * vapor_mass_flux;
}

}

#endif
