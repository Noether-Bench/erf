#ifndef ATMSIM_SHOC_TURB_ENERGY_H_
#define ATMSIM_SHOC_TURB_ENERGY_H_

#include "AtmSim_ClosureColumnData.H"

class ShocTurbEnergy
{
public:
    static void evaluate_shear_source (const ShocColumnFields& col,
                                          amrex::FArrayBox& shear_source_iface);

    static void integrate_stability_profile (const ShocColumnFields& col,
                                            amrex::Vector<amrex::Real>& brunt_int);

    static void update_energy_and_diffusivity (ShocColumnFields& col,
                                                const ShocRunSettings& opts,
                                                double dt);
};

#endif
