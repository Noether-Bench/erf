#ifndef ATMSIM_SURFACE_LAYER_STRESS_H_
#define ATMSIM_SURFACE_LAYER_STRESS_H_

#include "AMReX_GpuQualifiers.H"
#include "AMReX_REAL.H"

namespace surface_stress_utils {

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
divide_stress_by_density (
  amrex::Real density_weighted_stress, amrex::Real rho)
{
  return density_weighted_stress / rho;
}

struct BlendedFaceStress
{
  amrex::Real blended_stress;
  amrex::Real lower_kinematic_stash;
  amrex::Real upper_kinematic_stash;
};

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
BlendedFaceStress
blend_stress_sources (
  amrex::Real lower_density,
  amrex::Real upper_density,
  amrex::Real lower_kinematic_stress,
  amrex::Real upper_kinematic_stress,
  bool lower_cell_regular,
  bool upper_cell_regular,
  amrex::Real monin_obukhov_stress)
{
  const amrex::Real half = amrex::Real(0.5);
  BlendedFaceStress result{
    amrex::Real(0.0),
    lower_cell_regular ? lower_kinematic_stress
              : divide_stress_by_density(monin_obukhov_stress, lower_density),
    upper_cell_regular ? upper_kinematic_stress
               : divide_stress_by_density(monin_obukhov_stress, upper_density)};

  if (lower_cell_regular && upper_cell_regular) {
    result.blended_stress =
      half * lower_density * lower_kinematic_stress + half * upper_density * upper_kinematic_stress;
  } else if (lower_cell_regular) {
    result.blended_stress =
      half * lower_density * lower_kinematic_stress + half * monin_obukhov_stress;
  } else if (upper_cell_regular) {
    result.blended_stress =
      half * upper_density * upper_kinematic_stress + half * monin_obukhov_stress;
  } else {
    result.blended_stress = monin_obukhov_stress;
  }

  return result;
}

}

#endif
