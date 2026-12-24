#ifndef ATMSIM_SLOW_RHS_PRE_UTILS_H_
#define ATMSIM_SLOW_RHS_PRE_UTILS_H_

#include <AMReX_Array4.H>

#include <AtmSim_Constants.H>

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
zmom_pressure_buoyancy_term (const amrex::Array4<const amrex::Real>& total_water_arr,
                                  int i, int j, int k, bool moisture_active,
                                  amrex::Real gpz, amrex::Real bl_pressure_grad_z,
                                  amrex::Real buoy_force)
{
    amrex::Real q = moisture_active
        ? half_value * (total_water_arr(i,j,k) + total_water_arr(i,j,k-1))
        : zero;
    return (-gpz - bl_pressure_grad_z + buoy_force) / (one + q);
}

#endif
