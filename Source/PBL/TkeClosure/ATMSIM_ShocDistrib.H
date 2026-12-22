#ifndef ATMSIM_SHOC_DISTRIB_H_
#define ATMSIM_SHOC_DISTRIB_H_

#include "AtmSim_ClosureColumnData.H"

class ShocDistrib
{
public:
    static void diagnose_distribution (ShocColumnFields& col,
                              const ShocRunSettings& opts,
                              double dt);
};

#endif
