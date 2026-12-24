#ifndef ATMSIM_PROB_H_
#define ATMSIM_PROB_H_

#include <string>

#include "AMReX_REAL.H"
#include "AtmSim_ProbCommon.H"
#include "CaseSetup/ATMSIM_CloudChamber.H"
#include "CaseSetup/ATMSIM_IsoTurbAnelastic.H"

class Problem : public ProblemSetup
{
public:
    Problem (const amrex::Real* problo, const amrex::Real* probhi);

#include "CaseSetup/ATMSIM_InitDensityHSE.H"
#include "CaseSetup/ATMSIM_InitDisturbance.H"
#include "CaseSetup/ATMSIM_InitRayleighDamping.H"
#include "CaseSetup/ATMSIM_UpdateSources.H"

private:
    atmsim_cloud_chamber::Initialization m_chamber_init_params;
    atmsim_isoturb_anelastic::Config m_isotropic_turb_config;
    atmsim_isoturb_anelastic::ForcingGainHistory m_isotropic_turb_runtime;
};

#endif
