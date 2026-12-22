#ifndef ATMSIM_Microphysics_Utils_H
#define ATMSIM_Microphysics_Utils_H

#include <algorithm>
#include <cmath>
#include <AMReX_REAL.H>
#include <AMReX_Array.H>
#include <AtmSim_Constants.H>
#include "ATMSIM_STATE_LAW.H"

struct PressureTempState {
    amrex::Real pressure_pascal;
    amrex::Real temperature;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
PressureTempState state_from_rho_theta (
    const amrex::Real rho,
    const amrex::Real dens_potential,
    const amrex::Real qv,
    const amrex::Real rdOverCp,
    const bool anelastic_p0_flag,
    const amrex::Real p0) noexcept
{
    if (anelastic_p0_flag) {
        const amrex::Real pottemp = dens_potential / rho;
        return {p0, getTempFromPressureTheta(p0, pottemp, rdOverCp)};
    }

    return {getPressureFromRhoTheta(dens_potential, qv),
            getTempFromRhoRhoTheta(rho, dens_potential, qv)};
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real atmsim_gamma_fn (amrex::Real x){
    AMREX_ALWAYS_ASSERT(x > amrex::Real(0));
    return std::exp(std::lgamma(x));
}
#endif
