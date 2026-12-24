#ifndef ATMSIM_PBL_RIB_CROSSING_H_
#define ATMSIM_PBL_RIB_CROSSING_H_

#include <AMReX_REAL.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Algorithm.H>

struct CrossingResult {
    int          k_bltop;
    amrex::Real  bl_height;
    bool         crossed;
};

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
bltop_floor (amrex::Real zl1, amrex::Real dz1) noexcept
{
    return amrex::max(zl1 + amrex::Real(0.5) * dz1, amrex::Real(10.0));
}

template <typename RichardsonFn, typename ZAt>
AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
CrossingResult
scan_threshold_crossing (int surf_k, int khi, amrex::Real RichCrit,
                   RichardsonFn const& richardson_at, ZAt const& height_at,
                   amrex::Real bltop_min, amrex::Real bltop_max) noexcept
{
    amrex::Real ri_previous = richardson_at(surf_k);
    amrex::Real lower_height   = height_at(surf_k);
    for (int k = surf_k + 1; k <= khi; ++k) {
        const amrex::Real ri_current = richardson_at(k);
        const amrex::Real z_k   = height_at(k);
        if (ri_current >= RichCrit) {
            if (ri_previous >= RichCrit) {
                return CrossingResult{surf_k, amrex::max(amrex::min(lower_height, bltop_max), bltop_min), true};
            }
            const amrex::Real bl_height = lower_height + (z_k - lower_height) / (ri_current - ri_previous) * (RichCrit - ri_previous);
            return CrossingResult{k, amrex::max(amrex::min(bl_height, bltop_max), bltop_min), true};
        }
        ri_previous = ri_current;
        lower_height   = z_k;
    }
    return CrossingResult{khi, amrex::max(amrex::min(lower_height, bltop_max), bltop_min), false};
}

#endif
