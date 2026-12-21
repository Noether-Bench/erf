#ifndef ATMSIM_WALL_STENCIL_WEIGHTS_H_
#define ATMSIM_WALL_STENCIL_WEIGHTS_H_

#include <AMReX_REAL.H>
#include <AMReX_GpuQualifiers.H>
#include "AtmSim_NumConst.H"

struct WallStencilWeights {
    amrex::Real wall_weight;
    amrex::Real c_0;
    amrex::Real c_1;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
WallStencilWeights
WallDerivCoeffs (const amrex::Real dz0, const amrex::Real dz1) noexcept
{
    const amrex::Real f  = (dz1 / dz0) + two;
    const amrex::Real f2 = f*f;
    const amrex::Real c3 = two / (f - f2);
    const amrex::Real c2 = -f2*c3;
    const amrex::Real c1 = -(one-f2)*c3;
    return {c1, c2, c3};
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
WallStencilWeights
WallDerivCoeffsUniform () noexcept
{
    return {-eight_over_three, three, -third};
}

#endif
