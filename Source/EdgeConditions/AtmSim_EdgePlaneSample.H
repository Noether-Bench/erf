#ifndef ATMSIM_EDGE_PLANE_SAMPLE_H
#define ATMSIM_EDGE_PLANE_SAMPLE_H

#include <cmath>

#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

enum class IndexWrap { Clamp, Periodic };

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int fold_to_domain_index (int lo, int hi, IndexWrap wrap, int i) noexcept
{
    if (i >= lo && i <= hi) { return i; }
    if (wrap == IndexWrap::Periodic) {
        const int n = hi - lo + 1;
        const int r = (i - lo) % n;
        return lo + ((r < 0) ? r + n : r);
    }
    return (i < lo) ? lo : hi;
}

struct PlaneSample { int lo; int hi; amrex::Real w; };

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
PlaneSample locate_plane_sample (int plo, int phi, IndexWrap wrap, int i, int ratio, bool nodal) noexcept
{
    using amrex::Real;
    const Real x  = (nodal ? Real(i) : Real(i) + Real(0.5)) / Real(ratio) - Real(0.5);
    const int  i0 = static_cast<int>(std::floor(x));
    const Real w  = x - Real(i0);
    return { fold_to_domain_index(plo, phi, wrap, i0  ),
             fold_to_domain_index(plo, phi, wrap, i0+1), w };
}

#endif
