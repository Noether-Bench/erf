#ifndef ATMSIM_EBAL_NEST_FORCING_H_
#define ATMSIM_EBAL_NEST_FORCING_H_

#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include "ATMSIM_RadiativeColumn.H"

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void ebal_nest_net_radiation (amrex::Real beam, amrex::Real face_diffuse_flux, amrex::Real lw_fixed,
                             amrex::Real direct_albedo, amrex::Real diffuse_albedo,
                             amrex::Real emit_factor, amrex::Real t_skin_mf, amrex::Real sigma,
                             amrex::Real& solar_net, amrex::Real& thermal_net) noexcept
{
    solar_net = (amrex::Real(1.0) - direct_albedo) * beam + (amrex::Real(1.0) - diffuse_albedo) * face_diffuse_flux;
    thermal_net = lw_fixed - gray_surface_up_flux(emit_factor, t_skin_mf, lw_fixed, sigma);
}

#endif
