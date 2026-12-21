#ifndef ATMSIM_BULK_ICE_NUMBER_H_
#define ATMSIM_BULK_ICE_NUMBER_H_


#include <cmath>

#include <AMReX_REAL.H>
#include <AMReX_Algorithm.H>
#include <AMReX_GpuQualifiers.H>

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real bulk_ice_number (amrex::Real qi, amrex::Real den, amrex::Real mixratio_floor_arg) noexcept
{
    amrex::Real temp = den * amrex::max(qi, mixratio_floor_arg);
    temp = std::sqrt(std::sqrt(temp * temp * temp));
    return amrex::min(amrex::max(amrex::Real(5.38e7) * temp, amrex::Real(1.e3)), amrex::Real(1.e6));
}

#endif
