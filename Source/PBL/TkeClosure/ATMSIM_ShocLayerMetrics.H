#ifndef ATMSIM_SHOC_STRUCTURE_H_
#define ATMSIM_SHOC_STRUCTURE_H_

#include "AtmSim_ClosureColumnData.H"

class ShocLayerMetrics
{
public:
    static void estimate_surface_layer (ShocColumnFields& col);
    static void estimate_pbl_height (ShocColumnFields& col);
    static void mixing_length_and_stability (ShocColumnFields& col,
                                           const ShocRunSettings& opts,
                                           amrex::Real dx,
                                           amrex::Real dy);
};

#endif
