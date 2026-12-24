#ifndef ATMSIM_INTERPOLATION_UTILS_H
#define ATMSIM_INTERPOLATION_UTILS_H

#include <AMReX_FArrayBox.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_REAL.H>
#include <AMReX_Array4.H>
#include "ATMSIM_TerrainCoordMap.H"


namespace ATMSIM {
namespace Interpolation {

template <typename ParticleType>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
void sampleFields (
    const ParticleType& p,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& plo,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& dxi,
    const amrex::Array4<const amrex::Real>* field_views,
    amrex::ParticleReal* sampled_vals,
    int field_total
) {
    for (int i = 0; i < field_total; ++i) {
        cic_interpolate(p, plo, dxi, field_views[i], &sampled_vals[i], 1);
    }
}

template <typename ParticleType, typename FieldView>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
bool stencilBeyondZ (
    const ParticleType& p,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& plo,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& dxi,
    const FieldView& zheight_fn
) noexcept
{
    const int pk = int(amrex::Math::floor((p.pos(AMREX_SPACEDIM-1) - plo[AMREX_SPACEDIM-1])
                                          * dxi[AMREX_SPACEDIM-1]));
    return (pk < zheight_fn.begin[2] || pk + 2 >= zheight_fn.end[2]);
}

}
}

#endif
