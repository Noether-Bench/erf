#ifndef ATMSIM_IBEBAL_WALLFUNCTION_H
#define ATMSIM_IBEBAL_WALLFUNCTION_H

#include <AMReX_REAL.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Algorithm.H>
#include <cmath>

namespace ibebal {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void bulk_stability_factors (amrex::Real Rib, amrex::Real height_to_roughness, amrex::Real a2,
                    amrex::Real& Fm, amrex::Real& Fh) noexcept
{
    const amrex::Real one  = amrex::Real(1.0);
    const amrex::Real b    = amrex::Real(9.4);
    const amrex::Real stab_mom_coef = amrex::Real(7.4);
    const amrex::Real stab_heat_coef = amrex::Real(5.3);
    const amrex::Real s = std::sqrt(amrex::max(-Rib, amrex::Real(0.0)) * height_to_roughness);
    if (Rib < amrex::Real(0.0)) {
        Fm = one - b * Rib / (one + stab_mom_coef * a2 * b * s);
        Fh = one - b * Rib / (one + stab_heat_coef * a2 * b * s);
    } else {
        const amrex::Real q = one + amrex::Real(0.5) * b * Rib;
        Fm = one / (q * q);
        Fh = Fm;
    }
}

}

#endif
