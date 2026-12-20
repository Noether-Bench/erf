#ifndef ATMSIM_TERRAIN_METRIC_FACTOR_H_
#define ATMSIM_TERRAIN_METRIC_FACTOR_H_

#include <AMReX_REAL.H>
#include <AMReX_GpuQualifiers.H>


AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
MomTerrainWeight (const int stagger_axis,
                        const amrex::Real h_xi, const amrex::Real h_eta,
                        const amrex::Real mx, const amrex::Real my) noexcept
{
    const amrex::Real ax = h_xi * mx;
    const amrex::Real ay = h_eta * my;
    const amrex::Real normal_stress_coef = amrex::Real(4.0) / amrex::Real(3.0);
    return (stagger_axis == 0) ? normal_stress_coef*ax*ax + ay*ay
                          : ax*ax + normal_stress_coef*ay*ay;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
TerrainMetricCellFactor (const amrex::Real h_xi, const amrex::Real h_eta,
                           const amrex::Real mx, const amrex::Real my) noexcept
{
    const amrex::Real ax = h_xi * mx;
    const amrex::Real ay = h_eta * my;
    return ax*ax + ay*ay;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool
TerrainMetricInteriorFace (const int face_zlevel, const int dom_lo, const int dom_hi) noexcept
{
    return (face_zlevel > dom_lo) && (face_zlevel <= dom_hi);
}

#endif
