#ifndef ATMSIM_RANS_CLOSURE_H_
#define ATMSIM_RANS_CLOSURE_H_

#include <cmath>
#include <limits>
#include <AMReX_REAL.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Algorithm.H>
#include "AtmSim_NumConst.H"

namespace RANS_LENGTH_SCALE {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real harmonic_length (amrex::Real raw_length, amrex::Real rans_length_max)
{
    return rans_length_max * raw_length / (rans_length_max + raw_length);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real soft_clip_richardson (amrex::Real Rt, amrex::Real turb_reynolds_crit, amrex::Real turb_reynolds_min)
{
    if (Rt >= turb_reynolds_crit) { return Rt; }
    const amrex::Real x = Rt - turb_reynolds_crit;
    const amrex::Real a = turb_reynolds_min - turb_reynolds_crit;
    return turb_reynolds_crit + a * x / (x + a);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real stratified_length (amrex::Real l_g, amrex::Real N2, amrex::Real tke,
                         amrex::Real Turb_const_cubed, amrex::Real inv_len_const_sq,
                         amrex::Real turb_reynolds_crit, amrex::Real turb_reynolds_min,
                         amrex::Real eps)
{
    amrex::Real length;
    if (std::abs(N2) <= eps) {
        length = l_g;
    } else if (N2 > eps) {
        length = std::sqrt(one /
                (one / (l_g * l_g) + inv_len_const_sq * N2 / tke));
    } else {
        const amrex::Real Rt = soft_clip_richardson(l_g*l_g * N2 / (tke * Turb_const_cubed * Turb_const_cubed),
                                         turb_reynolds_crit, turb_reynolds_min);
        length = l_g * std::sqrt(one - Turb_const_cubed*Turb_const_cubed * inv_len_const_sq * Rt);
    }
    return length;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real unstable_length_cap (amrex::Real l_g, amrex::Real Turb_const_cubed,
                                   amrex::Real inv_len_const_sq, amrex::Real turb_reynolds_min)
{
    return l_g * std::sqrt(one - Turb_const_cubed*Turb_const_cubed * inv_len_const_sq * turb_reynolds_min);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real density_dissip_rate (amrex::Real rho, amrex::Real Turb_const_cubed,
                         amrex::Real tke, amrex::Real length)
{
    return rho * Turb_const_cubed * std::pow(tke,amrex::Real(1.5)) / length;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real richardson_from_length (amrex::Real length, amrex::Real N2, amrex::Real tke,
                        amrex::Real Turb_const_cubed)
{
    return length*length * N2 / (tke * Turb_const_cubed * Turb_const_cubed);
}


AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real cmu (amrex::Real Rt, amrex::Real turb_visc_coeff_base)
{
    return (turb_visc_coeff_base + amrex::Real(0.108)*Rt)
         / (one + amrex::Real(0.308)*Rt + amrex::Real(0.00837)*Rt*Rt);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real cmu_stability_ratio (amrex::Real Rt, amrex::Real turb_visc_coeff_base)
{
    return turb_visc_coeff_base / (1 + amrex::Real(0.277)*Rt);
}

constexpr amrex::Real turb_richardson_floor = amrex::Real(-3.5986889);

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real cmu_zero_crossing (amrex::Real turb_visc_coeff_base)
{
    return -turb_visc_coeff_base / amrex::Real(0.108);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real realizable_eddy_visc (amrex::Real nut, amrex::Real tke, amrex::Real S,
                            amrex::Real Cr, amrex::Real& ratio)
{
    constexpr amrex::Real eps = std::numeric_limits<amrex::Real>::epsilon();
    AMREX_ASSERT(Cr > amrex::Real(0));
    const amrex::Real cap = Cr * tke / amrex::max(S, eps);
    ratio = nut / cap;
    return amrex::min(nut, cap);
}

}

#endif
