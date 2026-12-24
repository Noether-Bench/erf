#ifndef ATMSIM_SHOC_DIFFUSION_SOLVER_H_
#define ATMSIM_SHOC_DIFFUSION_SOLVER_H_

#include "AtmSim_ClosureColumnData.H"

class ShocDiffusionSolver
{
public:
    static void save_baseline_state (ShocColumnFields& col);

    static void compute_iface_factor (const ShocColumnFields& col,
                              int ic,
                              double dt,
                              const amrex::Vector<amrex::Real>& rho_iface,
                              amrex::Vector<amrex::Real>& iface_factor);

    static void compute_inv_dp_center (const ShocColumnFields& col,
                                    int ic,
                                    amrex::Vector<amrex::Real>& inv_dp_center);

    AMREX_GPU_HOST_DEVICE
    static amrex::Real temp_from_thetal (amrex::Real liq_pot_temp,
                                            amrex::Real ql,
                                            amrex::Real pressure_ratio_pow);

    AMREX_GPU_HOST_DEVICE
    static amrex::Real vapor_from_total (amrex::Real qw,
                                      amrex::Real ql);

    static void advance_column_diffusion (ShocColumnFields& col,
                                        const ShocRunSettings& opts,
                                        double dt);

    static void finalize_cell_state (ShocColumnFields& col,
                                   const ShocRunSettings& opts,
                                   double dt);

    static void commit_prognostic_fields (ShocColumnFields& col,
                                    const ShocRunSettings& opts,
                                    double dt);
};

#endif
