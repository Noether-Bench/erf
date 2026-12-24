#ifndef ATMSIM_MOIST_PERTURBATION_H_
#define ATMSIM_MOIST_PERTURBATION_H_


#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include "ATMSIM_STATE_LAW.H"

namespace atmsim_moist_perturbation {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void
disturb_temp_and_vapor (const amrex::Real rho, const amrex::Real masstheta,
                                const amrex::Real rho_vapor, const amrex::Real dT,
                                const amrex::Real dqv, const bool perturb_temp_flag,
                                const bool moisture_flag, const amrex::Real rdOverCp,
                                amrex::Real& drho, amrex::Real& delta_rhoqv) noexcept
{
    const amrex::Real qv     = moisture_flag ? rho_vapor / rho : amrex::Real(0.0);
    const amrex::Real vapor_new = moisture_flag ? qv + dqv : amrex::Real(0.0);

    amrex::Real advanced_density = rho;
    if (perturb_temp_flag) {
        const amrex::Real temp_pre_perturb     = getTempFromRhoRhoTheta(rho, masstheta, qv);
        const amrex::Real P         = getPressureFromRhoTheta(masstheta, vapor_new);
        const amrex::Real pot_temp_adjusted = getThetaFromTempPressure(temp_pre_perturb + dT, P, rdOverCp);
        advanced_density = getRhoFromThetaPressure(pot_temp_adjusted, P, rdOverCp, vapor_new);
    }

    drho   = advanced_density - rho;
    delta_rhoqv = moisture_flag ? advanced_density * vapor_new - rho * qv : amrex::Real(0.0);
}

}

#endif
