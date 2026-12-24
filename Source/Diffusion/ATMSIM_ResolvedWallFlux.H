#ifndef ATMSIM_RESOLVED_WALL_FLUX_H_
#define ATMSIM_RESOLVED_WALL_FLUX_H_

#include "ATMSIM_EnclosureWallFlux.H"

namespace atmsim_resolved_wall_flux {

inline void apply (
    const amrex::Box& bx, const amrex::Box& domain, const int quantity,
    const int flux_evaluator, const amrex::Array4<const amrex::Real>& state,
    const amrex::Array4<const amrex::Real>& prim_state_view,
    const amrex::Array4<const amrex::Real>& background_state,
    const amrex::Array4<amrex::Real>& rhs,
    const amrex::Array4<amrex::Real>& xflux,
    const amrex::Array4<amrex::Real>& yflux,
    const amrex::Array4<amrex::Real>& zflux,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& inv_cell_size,
    const atmsim_wall_thermodynamics::Boundary& walls,
    const amrex::Real thermal_diffusivity, const amrex::Real scalar_diffusivity,
    const amrex::Real rdOverCp)
{
    AMREX_ALWAYS_ASSERT(!atmsim_enclosure_wall_flux::has_speed_dependent_face(walls));
    atmsim_enclosure_wall_flux::apply(
        bx, domain, quantity, flux_evaluator, state, prim_state_view, background_state,
        amrex::Array4<const amrex::Real>{},
        amrex::Array4<const amrex::Real>{},
        amrex::Array4<const amrex::Real>{},
        rhs, xflux, yflux, zflux, inv_cell_size, walls, thermal_diffusivity, scalar_diffusivity, rdOverCp);
}

}

#endif
