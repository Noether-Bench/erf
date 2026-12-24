#ifndef ATMSIM_SHOC_MOMENTS_H_
#define ATMSIM_SHOC_MOMENTS_H_

#include "AtmSim_ClosureColumnData.H"

class ShocMomentStats
{
public:
    static void compute_covariance (const ShocColumnFields& col,
                                   amrex::Real tune_factor,
                                   const amrex::FArrayBox& isotropy_iface,
                                   const amrex::FArrayBox& tkh_iface,
                                   const amrex::FArrayBox& field_a,
                                   const amrex::FArrayBox& field_b,
                                   amrex::FArrayBox& out_field);

    static void compute_vert_flux (const ShocColumnFields& col,
                               const amrex::FArrayBox& tkh_iface,
                               const amrex::FArrayBox& in_field,
                               amrex::FArrayBox& vert_flux);

    static void evaluate_second_moments (ShocColumnFields& col,
                                         const ShocRunSettings& opts);

    static void bound_third_moment (const ShocColumnFields& col,
                                    const amrex::FArrayBox& w_sec_iface,
                                    amrex::FArrayBox& w3);

    static void evaluate_third_moments (ShocColumnFields& col,
                                        const ShocRunSettings& opts);

    static void evaluate_all_moments (ShocColumnFields& col,
                                  const ShocRunSettings& opts);
};

#endif
