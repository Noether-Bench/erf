#ifndef ATMSIM_CLOSURE_DIAGNOSTICS_H_
#define ATMSIM_CLOSURE_DIAGNOSTICS_H_

#include "AtmSim_ClosureColumnData.H"
#include "ATMSIM_ShocMomentStats.H"
#include "ATMSIM_ShocDistrib.H"
#include "ATMSIM_ShocLayerMetrics.H"
#include "ATMSIM_ShocTurbEnergy.H"

class ClosureDiagnostics
{
public:
    static void diagnose_before_solve (ShocColumnFields& col,
                                       const ShocRunSettings& opts,
                                       amrex::Real dx,
                                       amrex::Real dy,
                                       double dt);

    static void diagnose_after_solve (ShocColumnFields& col,
                                        const ShocRunSettings& opts,
                                        double dt);
};

#endif
