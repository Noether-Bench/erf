#ifndef ATMSIM_AEROSOL_OPTICAL_DEPTH_H_
#define ATMSIM_AEROSOL_OPTICAL_DEPTH_H_

#include <AMReX_GpuControl.H>
#include <AMReX_Math.H>
#include <AMReX_FArrayBox.H>
#include <cmath>


AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real diagnose_aerosol_thickness_constant (amrex::Real constant_thickness)
{
    if (!amrex::Math::isfinite(constant_thickness)) {
        return 0.0;
    }

    amrex::Real thickness_clipped = constant_thickness;
    if (thickness_clipped < 0.0) thickness_clipped = 0.0;
    if (thickness_clipped > 100.0) thickness_clipped = 100.0;

    return thickness_clipped;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real diagnose_aerosol_thickness_exponential (amrex::Real level_height,
                                            amrex::Real dz,
                                            amrex::Real surface_thickness,
                                            amrex::Real efold_height_m)
{
    if (!amrex::Math::isfinite(level_height) || !amrex::Math::isfinite(dz) ||
        !amrex::Math::isfinite(surface_thickness) || !amrex::Math::isfinite(efold_height_m)) {
        return 0.0;
    }
    if (efold_height_m <= 0.0 || dz <= 0.0) {
        return 0.0;
    }
    if (surface_thickness < 0.0) {
        return 0.0;
    }
    if (level_height < 0.0) {
        level_height = 0.0;
    }

    amrex::Real arg = -level_height / efold_height_m;
    if (arg < -100.0) {
        return 0.0;
    }

    amrex::Real aerosol_thickness = (surface_thickness / efold_height_m) * dz * std::exp(arg);

    if (aerosol_thickness < 0.0)   aerosol_thickness = 0.0;
    if (aerosol_thickness > 100.0) aerosol_thickness = 100.0;

    return aerosol_thickness;
}


AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real diagnose_aerosol_thickness_table (int k)
{
    (void)k;
    return 0.0;
}

#endif
