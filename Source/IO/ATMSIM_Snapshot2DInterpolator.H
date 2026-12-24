#ifndef ATMSIM_SNAPSHOT2DINTERPOLATOR_H_
#define ATMSIM_SNAPSHOT2DINTERPOLATOR_H_

#include <AMReX_MultiFab.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include "AtmSim_Plotfile2DSampledLevel.H"


namespace plotfile_slab
{

struct LevelBracket
{
    int klo = -1;
    int khi = -1;
    bool found = false;
};

struct WindSourceSet
{
    const amrex::MultiFab* xvel = nullptr;
    const amrex::MultiFab* yvel = nullptr;
    const amrex::MultiFab* zvel = nullptr;
    const amrex::MultiFab* grid_angle_cos = nullptr;
    const amrex::MultiFab* rot_sin_mf = nullptr;
};

struct ImmersedSourceSet
{
    const amrex::MultiFab* terrain_immersed_mask = nullptr;
    const amrex::MultiFab* ibebal_nfaces = nullptr;
    const amrex::MultiFab* ibebal_tskin = nullptr;
    const amrex::MultiFab* ibebal_H = nullptr;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool target_between_coords (amrex::Real target,
                                  amrex::Real c0,
                                  amrex::Real c1) noexcept
{
    return (c0 <= target && target <= c1) ||
           (c1 <= target && target <= c0);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real lerp_between (amrex::Real lower_value,
                                amrex::Real upper_value,
                                amrex::Real lower_coord,
                                amrex::Real upper_coord,
                                amrex::Real target) noexcept
{
    if (upper_coord == lower_coord) {
        return lower_value;
    }

    const amrex::Real weight = (target - lower_coord) / (upper_coord - lower_coord);
    return lower_value + weight * (upper_value - lower_value);
}

void interpolate_level_component (amrex::MultiFab& dst,
                                   int dst_comp,
                                   const Diag2DOutputDescriptor& descriptor,
                                   const amrex::MultiFab& cons,
                                   const amrex::MultiFab* z_phys_center,
                                   const amrex::MultiFab& z_phys_nd,
                                   const amrex::MultiFab& z_surface_node,
                                   bool have_cc_heights,
                                   const MoistureSlots& humid_indices,
                                   int klo,
                                   int khi,
                                   const WindSourceSet& sampled_wind_sources = {},
                                   const amrex::MultiFab* hydrostatic_pressure = nullptr,
                                   const ImmersedSourceSet& immersed_inputs = {});

}

#endif
