#ifndef ATMSIM_SBM_AMR_VERIFY_H_
#define ATMSIM_SBM_AMR_VERIFY_H_


#include <AMReX_Geometry.H>
#include <AMReX_IntVect.H>
#include <AMReX_MultiFab.H>

struct SolverSettings;

namespace atmsim_sbm {

struct SBMAMRCoarseSnapshot;
struct SBMSchemaSpec;

namespace sbm_qual_checks {

void check_run_config (const SolverSettings& choice, int max_level);

void augment_layout_spec (SBMSchemaSpec& spec, const SolverSettings& choice);

void audit_split_ghost_pads (const amrex::MultiFab& destination,
                                const amrex::MultiFab& fine_source_bins,
                                const amrex::MultiFab& fine_source_totals,
                                const amrex::MultiFab& coarse_bin_prev,
                                const amrex::MultiFab& coarse_bin_next,
                                const SBMAMRCoarseSnapshot& parent,
                                const amrex::Geometry& fine_grid,
                                double pottemp,
                                int stage,
                                double target_clock);

[[nodiscard]] amrex::IntVect first_coarse_only_pad (const amrex::MultiFab& mask);

}
}

#endif
