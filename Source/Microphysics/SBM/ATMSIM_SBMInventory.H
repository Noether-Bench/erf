#ifndef ATMSIM_SBM_INVENTORY_H_
#define ATMSIM_SBM_INVENTORY_H_

#include <AMReX.H>
#include <AMReX_IntVect.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_REAL.H>

#include <cstdint>
#include <limits>

namespace atmsim_sbm {

struct InventoryRoundingBudget
{
    std::uint64_t leaf_term_count{0};
    std::uint64_t operation_tally{0};
    int sum_tree_depth{0};
    amrex::Real roundoff_multiplier{0};
};

inline InventoryRoundingBudget
composite_mass_tolerance (const std::uint64_t coarse_zone_count,
                              const std::uint64_t fine_cells,
                              const amrex::IntVect& ratio,
                              const bool with_interpolation,
                              const std::uint64_t leaf_substeps = 0,
                              const std::uint64_t boundary_face_operations = 0)
{
    std::uint64_t fine_per_coarse = 1U;
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        fine_per_coarse *= static_cast<std::uint64_t>(ratio[dir]);
    }
    AMREX_ALWAYS_ASSERT(fine_per_coarse > 0U &&
                        fine_cells % fine_per_coarse == 0U &&
                        coarse_zone_count >= fine_cells / fine_per_coarse);
    InventoryRoundingBudget roundoff;
    roundoff.leaf_term_count = coarse_zone_count - fine_cells / fine_per_coarse + fine_cells;
    for (int ranks = amrex::ParallelDescriptor::NProcs(); ranks > 1;
         ranks = (ranks + 1) / 2) {
        ++roundoff.sum_tree_depth;
    }
    roundoff.operation_tally =
        8U * roundoff.leaf_term_count * (1U + leaf_substeps) + 6U * boundary_face_operations +
        2U * static_cast<std::uint64_t>(roundoff.sum_tree_depth) + 1U +
        (with_interpolation ? fine_per_coarse + 6U : 0U);
    const amrex::Real q = static_cast<amrex::Real>(roundoff.operation_tally) *
                          std::numeric_limits<amrex::Real>::epsilon();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(q < amrex::Real(1.0),
        "SBM composite inventory check: operation count times machine epsilon "
        "reaches one, so this grid cannot be checked at this precision");
    roundoff.roundoff_multiplier = q / (amrex::Real(1.0) - q);
    return roundoff;
}

}

#endif
