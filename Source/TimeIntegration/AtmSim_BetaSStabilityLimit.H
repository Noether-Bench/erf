#ifndef ATMSIM_OFF_CENTER_STABILITY_LIMIT_H_
#define ATMSIM_OFF_CENTER_STABILITY_LIMIT_H_

#include <AMReX_Algorithm.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
OffCenterCourantLimit (amrex::Real sigma2, amrex::Real lambda)
{
    const amrex::Real unity_val(1.0);
    const amrex::Real two_val(2.0);
    return amrex::min((two_val*sigma2 + unity_val - lambda)/(unity_val + lambda), unity_val);
}

inline amrex::Real
StableConstantOffCenter (amrex::Real acoustic_offcenter, amrex::Real max_slope_sq, amrex::Real lambda)
{
    return amrex::max(acoustic_offcenter, OffCenterCourantLimit(max_slope_sq, lambda));
}

#endif
