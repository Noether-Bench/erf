#ifndef ATMSIM_ENCLOSURE_WALL_STRESS_H_
#define ATMSIM_ENCLOSURE_WALL_STRESS_H_

#include <AMReX_Array4.H>
#include <AMReX_Box.H>
#include <AMReX_GpuContainers.H>

#include "Diffusion/ATMSIM_EnclosureWallFlux.H"
#include "AtmSim_IndexMap.H"

namespace atmsim_enclosure_wall_stress {

using amrex::Array4;
using amrex::Box;
using amrex::GpuArray;
using amrex::Real;

inline bool wall_stress_needs_similarity (
    const atmsim_wall_thermodynamics::Boundary& walls) noexcept
{
    for (const auto& wall : walls) {
        if (wall.momentum.model == atmsim_wall_thermodynamics::MomentumScheme::BulkFormula &&
            wall.momentum.provider == atmsim_wall_thermodynamics::TransferCoefficientSource::SIMILARITY) {
            return true;
        }
    }
    return false;
}

template <int DIR, bool UPPER_FACE>
AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
Real stored_tau_from_surface_force (Real surface_force) noexcept
{
    amrex::ignore_unused(DIR);
    return UPPER_FACE ? -surface_force : surface_force;
}

template <int DIR, bool UPPER_FACE>
AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
GpuArray<Real, AMREX_SPACEDIM>
surface_force_at_cell (
    int i, int j, int k,
    const Array4<const Real>& state,
    const Array4<const Real>& background_state,
    const Array4<const Real>& u,
    const Array4<const Real>& v,
    const Array4<const Real>& w,
    const atmsim_wall_thermodynamics::FaceSpec& wall,
    const GpuArray<Real, AMREX_SPACEDIM>& inv_cell_size,
    const Real rdOverCp,
    const bool condensate_present) noexcept
{
    const auto u_t = atmsim_enclosure_wall_flux::
        wall_relative_tangent_vel(DIR, i, j, k, u, v, w, wall);
    const Real U_t = atmsim_enclosure_wall_flux::tangent_norm(u_t);
    const Real rho = state(i,j,k,ConsDensity_comp);
    const bool similarity_momentum =
        wall.momentum.model == atmsim_wall_thermodynamics::MomentumScheme::BulkFormula &&
        wall.momentum.provider == atmsim_wall_thermodynamics::TransferCoefficientSource::SIMILARITY;
    const atmsim_enclosure_wall_flux::MomentumFaceSample sample{
        rho, u_t, U_t, Real(0.5) / inv_cell_size[DIR],
        similarity_momentum ? state(i,j,k,RhoPotTemp_comp) / rho : Real(0.0),
        similarity_momentum && condensate_present ? state(i,j,k,RhoMoist1_comp) / rho : Real(0.0),
        similarity_momentum ? background_state(i,j,k,ReferenceProfile::pbase_comp) : Real(0.0),
        similarity_momentum ? rdOverCp : Real(0.0),
        DIR == 2 ? (UPPER_FACE ? -1 : 1) : 0};
    return atmsim_enclosure_wall_flux::compute_momentum_fluxes(wall, sample).
        force_on_fluid;
}

template <int DIR, int TANGENT_AXIS, bool UPPER_FACE>
AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
Real mean_surface_force_component (
    int i, int j, int k,
    const Box& domain,
    const Array4<const Real>& state,
    const Array4<const Real>& background_state,
    const Array4<const Real>& u,
    const Array4<const Real>& v,
    const Array4<const Real>& w,
    const atmsim_wall_thermodynamics::FaceSpec& wall,
    const GpuArray<Real, AMREX_SPACEDIM>& inv_cell_size,
    const Real rdOverCp,
    const bool condensate_present) noexcept
{
    int cell_lower[AMREX_SPACEDIM] = {i, j, k};
    int cell_upper[AMREX_SPACEDIM] = {i, j, k};
    const int node = cell_lower[TANGENT_AXIS];
    cell_lower[TANGENT_AXIS] = amrex::max(domain.smallEnd(TANGENT_AXIS), node - 1);
    cell_upper[TANGENT_AXIS] = amrex::min(domain.bigEnd(TANGENT_AXIS), node);
    cell_lower[DIR] = UPPER_FACE ? domain.bigEnd(DIR) : domain.smallEnd(DIR);
    cell_upper[DIR] = cell_lower[DIR];

    const auto surface_force_lower = surface_force_at_cell<DIR,UPPER_FACE>(
        cell_lower[0], cell_lower[1], cell_lower[2], state, background_state, u, v, w, wall,
        inv_cell_size, rdOverCp, condensate_present);
    const auto surface_force_upper = surface_force_at_cell<DIR,UPPER_FACE>(
        cell_upper[0], cell_upper[1], cell_upper[2], state, background_state, u, v, w, wall,
        inv_cell_size, rdOverCp, condensate_present);
    return Real(0.5) * (surface_force_lower[TANGENT_AXIS] + surface_force_upper[TANGENT_AXIS]);
}

template <int DIR, int TANGENT_AXIS, bool UPPER_FACE>
AMREX_FORCE_INLINE
void impose_tangent_stress (
    const Box& bx,
    const Box& domain,
    const Array4<const Real>& state,
    const Array4<const Real>& background_state,
    const Array4<const Real>& u,
    const Array4<const Real>& v,
    const Array4<const Real>& w,
    const Array4<Real>& tau,
    const atmsim_wall_thermodynamics::FaceSpec& wall,
    const GpuArray<Real, AMREX_SPACEDIM>& inv_cell_size,
    const Real rdOverCp,
    const bool condensate_present)
{
    Box target = amrex::surroundingNodes(amrex::surroundingNodes(bx, DIR), TANGENT_AXIS);
    const int face = UPPER_FACE ? domain.bigEnd(DIR) + 1 : domain.smallEnd(DIR);
    target.setSmall(DIR, face);
    target.setBig(DIR, face);
    target.setSmall(TANGENT_AXIS,
                    amrex::max(target.smallEnd(TANGENT_AXIS), domain.smallEnd(TANGENT_AXIS)));
    target.setBig(TANGENT_AXIS,
                  amrex::min(target.bigEnd(TANGENT_AXIS), domain.bigEnd(TANGENT_AXIS) + 1));
    if (target.isEmpty()) { return; }

    amrex::ParallelFor(target,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        const Real surface_force = mean_surface_force_component<DIR,TANGENT_AXIS,UPPER_FACE>(
            i, j, k, domain, state, background_state, u, v, w, wall, inv_cell_size,
            rdOverCp, condensate_present);
        tau(i,j,k) = stored_tau_from_surface_force<DIR,UPPER_FACE>(surface_force);
    });
}

template <int DIR, bool UPPER_FACE>
AMREX_FORCE_INLINE
void impose_face_boundary (
    const Box& bx,
    const Box& domain,
    const Array4<const Real>& state,
    const Array4<const Real>& background_state,
    const Array4<const Real>& u,
    const Array4<const Real>& v,
    const Array4<const Real>& w,
    const Array4<Real>& shear_stress_12,
    const Array4<Real>& stress13_mf,
    const Array4<Real>& stress23_mf,
    const GpuArray<Real, AMREX_SPACEDIM>& inv_cell_size,
    const atmsim_wall_thermodynamics::Boundary& walls,
    const Real rdOverCp,
    const bool condensate_present)
{
    if constexpr (UPPER_FACE) {
        if (bx.bigEnd(DIR) != domain.bigEnd(DIR)) { return; }
    } else {
        if (bx.smallEnd(DIR) != domain.smallEnd(DIR)) { return; }
    }

    const auto wall = walls[2*DIR + (UPPER_FACE ? 1 : 0)];
    if (!atmsim_enclosure_wall_flux::needs_tangent_momentum(wall)) {
        return;
    }

    if constexpr (DIR == 0) {
        impose_tangent_stress<DIR,1,UPPER_FACE>(bx, domain, state, background_state, u, v, w,
                                         shear_stress_12, wall, inv_cell_size, rdOverCp, condensate_present);
        impose_tangent_stress<DIR,2,UPPER_FACE>(bx, domain, state, background_state, u, v, w,
                                         stress13_mf, wall, inv_cell_size, rdOverCp, condensate_present);
    } else if constexpr (DIR == 1) {
        impose_tangent_stress<DIR,0,UPPER_FACE>(bx, domain, state, background_state, u, v, w,
                                         shear_stress_12, wall, inv_cell_size, rdOverCp, condensate_present);
        impose_tangent_stress<DIR,2,UPPER_FACE>(bx, domain, state, background_state, u, v, w,
                                         stress23_mf, wall, inv_cell_size, rdOverCp, condensate_present);
    } else {
        impose_tangent_stress<DIR,0,UPPER_FACE>(bx, domain, state, background_state, u, v, w,
                                         stress13_mf, wall, inv_cell_size, rdOverCp, condensate_present);
        impose_tangent_stress<DIR,1,UPPER_FACE>(bx, domain, state, background_state, u, v, w,
                                         stress23_mf, wall, inv_cell_size, rdOverCp, condensate_present);
    }
}

inline void apply (
    const Box& bx,
    const Box& domain,
    const Array4<const Real>& state,
    const Array4<const Real>& background_state,
    const Array4<const Real>& u,
    const Array4<const Real>& v,
    const Array4<const Real>& w,
    const Array4<Real>& shear_stress_12,
    const Array4<Real>& stress13_mf,
    const Array4<Real>& stress23_mf,
    const GpuArray<Real, AMREX_SPACEDIM>& inv_cell_size,
    const atmsim_wall_thermodynamics::Boundary& walls,
    const Real rdOverCp,
    const bool condensate_present)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !wall_stress_needs_similarity(walls) ||
        (background_state.nComp() > ReferenceProfile::pbase_comp &&
         state.nComp() > RhoPotTemp_comp &&
         (!condensate_present || state.nComp() > RhoMoist1_comp)),
        "CondenseVapor Chamber SIMILARITY momentum stress requires valid thermodynamic and base-state arrays");
    impose_face_boundary<0,false>(bx, domain, state, background_state, u, v, w, shear_stress_12, stress13_mf, stress23_mf, inv_cell_size, walls, rdOverCp, condensate_present);
    impose_face_boundary<0,true >(bx, domain, state, background_state, u, v, w, shear_stress_12, stress13_mf, stress23_mf, inv_cell_size, walls, rdOverCp, condensate_present);
    impose_face_boundary<1,false>(bx, domain, state, background_state, u, v, w, shear_stress_12, stress13_mf, stress23_mf, inv_cell_size, walls, rdOverCp, condensate_present);
    impose_face_boundary<1,true >(bx, domain, state, background_state, u, v, w, shear_stress_12, stress13_mf, stress23_mf, inv_cell_size, walls, rdOverCp, condensate_present);
    impose_face_boundary<2,false>(bx, domain, state, background_state, u, v, w, shear_stress_12, stress13_mf, stress23_mf, inv_cell_size, walls, rdOverCp, condensate_present);
    impose_face_boundary<2,true >(bx, domain, state, background_state, u, v, w, shear_stress_12, stress13_mf, stress23_mf, inv_cell_size, walls, rdOverCp, condensate_present);
}

inline void apply (
    const Box& bx,
    const Box& domain,
    const Array4<const Real>& state,
    const Array4<const Real>& u,
    const Array4<const Real>& v,
    const Array4<const Real>& w,
    const Array4<Real>& shear_stress_12,
    const Array4<Real>& stress13_mf,
    const Array4<Real>& stress23_mf,
    const GpuArray<Real, AMREX_SPACEDIM>& inv_cell_size,
    const atmsim_wall_thermodynamics::Boundary& walls)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !wall_stress_needs_similarity(walls),
        "CondenseVapor Chamber SIMILARITY momentum requires the base-state-aware wall-stress overload");
    apply(bx, domain, state, Array4<const Real>{}, u, v, w,
          shear_stress_12, stress13_mf, stress23_mf, inv_cell_size, walls, Real(0.0), false);
}

inline bool has_momentum_face (
    const atmsim_wall_thermodynamics::Boundary& walls) noexcept
{
    for (const auto& wall : walls) {
        if (atmsim_enclosure_wall_flux::needs_tangent_momentum(wall)) {
            return true;
        }
    }
    return false;
}

}

#endif
