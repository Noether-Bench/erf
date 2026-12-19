#ifndef ATMSIM_SBM_CONSTRAINT_BUNDLES_H_
#define ATMSIM_SBM_CONSTRAINT_BUNDLES_H_

#include "ATMSIM_SBMSchema.H"

#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include <cmath>
#include <string>
#include <utility>
#include <vector>

namespace atmsim_sbm {

struct ConstraintWeight {
    int component{0};
    amrex::Real coefficient{0.0};
};

struct SumRequirement {
    std::string meaning_key;
    std::vector<ConstraintWeight> terms;
};

struct ConstraintBundle {
    int distribution_id{0};
    int bin{0};
    std::string meaning_key;
    MomentDegree moment_scheme{MomentDegree::SingleMoment};
    std::vector<int> members;
    std::vector<int> transport_components;
    std::vector<int> companion_property_indices;
    std::vector<SumRequirement> constraints;

    [[nodiscard]] bool contains (const int component) const noexcept;
    [[nodiscard]] amrex::Real evaluate (const SumRequirement& constraint,
                                        const std::vector<amrex::Real>& state) const;
    [[nodiscard]] bool is_feasible (const std::vector<amrex::Real>& state,
                                   amrex::Real* smallest_margin = nullptr,
                                   std::string* violated_constraint = nullptr) const;
};

struct ConstraintSlotDescriptor {
    int bundle_index{0};
    int distribution_id{0};
    int bin{0};
    int constraint_ordinal{0};
    int weight_start{0};
    int weight_count{0};
};

struct PackedConstraintSet {
    std::vector<ConstraintSlotDescriptor> constraints;
    std::vector<ConstraintWeight> terms;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real evaluate_constraint_slot (const ConstraintSlotDescriptor& constraint,
                                            const ConstraintWeight* terms,
                                            const amrex::Real* state) noexcept
{
    amrex::Real result = amrex::Real(0.0);
    for (int i = 0; i < constraint.weight_count; ++i) {
        const auto& term = terms[constraint.weight_start + i];
        result = std::fma(term.coefficient, state[term.component], result);
    }
    return result;
}

struct CompanionSupportDescriptor {
    int bundle_index{0};
    int companion_index{0};
    int property_state_index{-1};
    int mass_state_index{-1};
    int number_state_index{-1};
    int carrier_state_index{-1};
    int dual_moment{0};
    amrex::Real pivot{amrex::Real(1.0)};
    amrex::Real lower_limit{amrex::Real(0.0)};
    amrex::Real upper_limit{amrex::Real(0.0)};
    int has_lower_limit{0};
    int has_upper_limit{0};
};

[[nodiscard]] std::vector<ConstraintBundle>
make_constraint_bundles (const SBMSchema& layout);

[[nodiscard]] PackedConstraintSet
make_constraint_slot_descriptors (const SBMSchema& layout);

[[nodiscard]] PackedConstraintSet
pack_constraint_bundles (const std::vector<ConstraintBundle>& groups,
                           int state_width);

[[nodiscard]] std::vector<CompanionSupportDescriptor>
make_companion_support_descriptors (const SBMSchema& layout);

struct ConstraintClosureBatch {
    std::vector<int> bundle_indices;
    std::vector<int> components;
};

[[nodiscard]] std::vector<ConstraintClosureBatch>
plan_constraint_closure_chunks (const SBMSchema& layout, int groups_per_batch);

[[nodiscard]] EdgeMapResult
transform_dual_moment (amrex::Real C, amrex::Real M,
                      amrex::Real lower, amrex::Real upper);

[[nodiscard]] std::pair<amrex::Real, amrex::Real>
inverse_dual_moment (amrex::Real L, amrex::Real H,
                    amrex::Real lower, amrex::Real upper);

[[nodiscard]] bool
property_support_is_feasible (amrex::Real property, amrex::Real carrier_concentration,
                                amrex::Real lower, amrex::Real upper,
                                amrex::Real tolerance = 0.0) noexcept;

}

#endif
