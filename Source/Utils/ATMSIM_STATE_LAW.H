#ifndef ATMSIM_EOS_H_
#define ATMSIM_EOS_H_
#include <AtmSim_Constants.H>
#include <AMReX.H>
#include <AMReX_IntVect.H>
#include <AMReX_MFIter.H>
#include <cmath>

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real getThetaFromTempPressure (const amrex::Real T, const amrex::Real P, const amrex::Real rdOverCp)
{
    return T * std::pow(p_0/P, rdOverCp);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real getTempFromPressureTheta (const amrex::Real P, const amrex::Real th, const amrex::Real rdOverCp)
{
    return th / std::pow(p_0/P, rdOverCp);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real getTempFromRhoRhoTheta (const amrex::Real rho, const amrex::Real masstheta, const amrex::Real qv=amrex::Real(0))
{
    amrex::Real eos_pressure = p_0 * std::pow(R_d * masstheta * (amrex::Real(1) + vapor_over_dry_r*qv) * inv_ref_pressure, Gamma);
    return eos_pressure / (R_d * rho * (amrex::Real(1) + vapor_over_dry_r*qv));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real getThetaFromRhoTemp (const amrex::Real rho, const amrex::Real T, const amrex::Real rdOverCp, const amrex::Real qv=amrex::Real(0))
{
    amrex::Real eos_pressure = rho * R_d * T * (amrex::Real(1) + vapor_over_dry_r*qv);

    return T * std::pow((p_0/eos_pressure),rdOverCp);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real getPressureFromRhoTheta (const amrex::Real masstheta, const amrex::Real qv = amrex::Real(0))
{
    return p_0 * std::pow(R_d * masstheta * ( amrex::Real(1) + vapor_over_dry_r*qv) * inv_ref_pressure, Gamma);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real getRhoFromThetaPressure (const amrex::Real th, const amrex::Real p, const amrex::Real rdOverCp, const amrex::Real qv=amrex::Real(0))
{
    return std::pow(p_0, rdOverCp) * std::pow(p, inv_gamma) / (R_d * th * (amrex::Real(1) + vapor_over_dry_r*qv) );
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real getRhoFromTempPressure (const amrex::Real T, const amrex::Real p, const amrex::Real qv=amrex::Real(0))
{
    return p / ( R_d * T * (amrex::Real(1) + vapor_over_dry_r*qv) );
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real getDpDrAtConstTheta (const amrex::Real rho, const amrex::Real pottemp, const amrex::Real qv=amrex::Real(0))
{
    return Gamma * p_0 * std::pow( (R_d * pottemp * (amrex::Real(1) + vapor_over_dry_r*qv) * inv_ref_pressure), Gamma) * std::pow(rho, Gamma-amrex::Real(1)) ;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real getExnerFromPressure (const amrex::Real P, const amrex::Real rdOverCp)
{
    return std::pow(P * inv_ref_pressure, rdOverCp);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real getExnerFromRhoTheta (const amrex::Real masstheta, const amrex::Real rdOverCp, const amrex::Real qv=amrex::Real(0) )
{
    return std::pow(R_d * masstheta *  (amrex::Real(1) + vapor_over_dry_r*qv) * inv_ref_pressure, Gamma * rdOverCp);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real getRhoThetaFromPressure (const amrex::Real p, const amrex::Real qv=amrex::Real(0))
{
    return std::pow(p*std::pow(p_0, Gamma-1), inv_gamma) * inv_dry_gas_const / (amrex::Real(1) + vapor_over_dry_r*qv) ;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real vapor_pressure_from_rh (const amrex::Real p_s, const amrex::Real RH)
{
    return p_s*RH;
}

#endif

