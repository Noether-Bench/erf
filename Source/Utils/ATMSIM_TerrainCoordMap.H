#ifndef ATMSIM_TERRAIN_CONVERSION_H_
#define ATMSIM_TERRAIN_CONVERSION_H_

#include <AMReX_Algorithm.H>
#include <AMReX_Array.H>
#include <AMReX_Array4.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>


namespace ATMSIM {
namespace ParticleCoordMap {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
face_height_at (amrex::Real x, amrex::Real y, int face_k_idx,
              amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& plo,
              amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& dxi,
              amrex::Array4<amrex::Real const> const& height_arr) noexcept
{
    const amrex::Real lx = (x - plo[0]) * dxi[0];
    const amrex::Real ly = (y - plo[1]) * dxi[1];
    const auto hlo = amrex::lbound(height_arr);
    const auto hhi = amrex::ubound(height_arr);
    const int  ix = amrex::Clamp(static_cast<int>(amrex::Math::floor(lx)), hlo.x, hhi.x - 1);
    const int  iy = amrex::Clamp(static_cast<int>(amrex::Math::floor(ly)), hlo.y, hhi.y - 1);
    const amrex::Real fx = amrex::Clamp(lx - static_cast<amrex::Real>(ix), amrex::Real(0), amrex::Real(1));
    const amrex::Real fy = amrex::Clamp(ly - static_cast<amrex::Real>(iy), amrex::Real(0), amrex::Real(1));
    return height_arr(ix  , iy  , face_k_idx) * (amrex::Real(1) - fx) * (amrex::Real(1) - fy)
         + height_arr(ix+1, iy  , face_k_idx) *                fx     * (amrex::Real(1) - fy)
         + height_arr(ix  , iy+1, face_k_idx) * (amrex::Real(1) - fx) *                fy
         + height_arr(ix+1, iy+1, face_k_idx) *                fx     *                fy;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
height_from_zeta (amrex::Real x, amrex::Real y, amrex::Real zeta,
             amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& plo,
             amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& dxi,
             amrex::Array4<amrex::Real const> const& height_arr) noexcept
{
    if (!height_arr) {
        return zeta;
    }
    const amrex::Real lz = (zeta - plo[AMREX_SPACEDIM-1]) * dxi[AMREX_SPACEDIM-1];
    const int  k  = static_cast<int>(amrex::Math::floor(lz));
    const amrex::Real fz = lz - static_cast<amrex::Real>(k);
    const amrex::Real lower_height = face_height_at(x, y, k    , plo, dxi, height_arr);
    const amrex::Real upper_height = face_height_at(x, y, k + 1, plo, dxi, height_arr);
    return (amrex::Real(1) - fz) * lower_height + fz * upper_height;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
coord_from_height (amrex::Real x, amrex::Real y, amrex::Real z,
             amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& plo,
             amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& dxi,
             amrex::Array4<amrex::Real const> const& height_arr,
             int k_max) noexcept
{
    if (!height_arr) {
        return z;
    }
    const int zbox_lo = amrex::max(0,     height_arr.begin[2]);
    const int zbox_hi = amrex::min(k_max, height_arr.end[2] - 2);
    int k = zbox_lo;
    while (k < zbox_hi) {
        const amrex::Real upper_height = face_height_at(x, y, k + 1, plo, dxi, height_arr);
        if (z < upper_height) { break; }
        ++k;
    }
    const amrex::Real lower_height = face_height_at(x, y, k    , plo, dxi, height_arr);
    const amrex::Real upper_height = face_height_at(x, y, k + 1, plo, dxi, height_arr);
    const amrex::Real fz = (upper_height > lower_height)
                         ? (z - lower_height) / (upper_height - lower_height)
                         : amrex::Real(0);
    return plo[AMREX_SPACEDIM-1]
         + (static_cast<amrex::Real>(k) + fz) / dxi[AMREX_SPACEDIM-1];
}

}
}

#endif
