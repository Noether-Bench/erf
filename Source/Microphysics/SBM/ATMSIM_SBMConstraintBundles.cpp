#include "ATMSIM_SBMConstraintBundles.H"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace atmsim_sbm {

namespace {

void push_requirement (ConstraintBundle& group, std::string id,
                     std::initializer_list<ConstraintWeight> terms)
{
    group.constraints.push_back({std::move(id), std::vector<ConstraintWeight>(terms)});
}

bool finite (const amrex::Real x) noexcept { return std::isfinite(x); }

}

bool ConstraintBundle::contains (const int component) const noexcept
{
    for (const int member : members) if (member == component) return true;
    return false;
}

amrex::Real ConstraintBundle::evaluate (const SumRequirement& constraint,
                                       const std::vector<amrex::Real>& state) const
{
    amrex::Real result = amrex::Real(0.0);
    for (const auto& term : constraint.terms) {
        if (term.component < 0 || term.component >= static_cast<int>(state.size())) {
            throw std::out_of_range("constraint references an unavailable component");
        }
        result = std::fma(term.coefficient, state[static_cast<std::size_t>(term.component)], result);
    }
    return result;
}

bool ConstraintBundle::is_feasible (const std::vector<amrex::Real>& state,
                                  amrex::Real* smallest_margin,
                                  std::string* violated_constraint) const
{
    amrex::Real minimum = std::numeric_limits<amrex::Real>::infinity();
    for (const auto& constraint : constraints) {
        const amrex::Real value = evaluate(constraint, state);
        if (!finite(value)) {
            if (violated_constraint) *violated_constraint = constraint.meaning_key;
            if (smallest_margin) *smallest_margin = value;
            return false;
        }
        minimum = std::min(minimum, value);
        const amrex::Real scale = [&]() {
            amrex::Real s = amrex::Real(0.0);
            for (const auto& term : constraint.terms) {
                if (term.component >= 0 && term.component < static_cast<int>(state.size())) {
                    s += std::abs(term.coefficient * state[static_cast<std::size_t>(term.component)]);
                }
            }
            return s;
        }();
        const amrex::Real tolerance = amrex::Real(128.0) *
            std::numeric_limits<amrex::Real>::epsilon() * scale;
        if (value < -tolerance) {
            if (violated_constraint) *violated_constraint = constraint.meaning_key;
            if (smallest_margin) *smallest_margin = value;
            return false;
        }
    }
    if (smallest_margin) *smallest_margin = minimum;
    return true;
}

std::vector<ConstraintBundle> make_constraint_bundles (const SBMSchema& layout)
{
    std::vector<ConstraintBundle> groups;
    for (const auto& spectral_group : layout.pop_list()) {
        const int nbins = spectral_group.grid.nbins();
        for (int bin = 0; bin < nbins; ++bin) {
            ConstraintBundle group;
            group.distribution_id = spectral_group.distribution_id;
            group.bin = bin;
            group.meaning_key = spectral_group.meaning_key + ".bin." + std::to_string(bin);
            group.moment_scheme = spectral_group.moment_scheme;
            const int mass = spectral_group.mass_start + bin;
            group.members.push_back(mass);
            group.transport_components.push_back(mass);
            const int number = spectral_group.number_start >= 0 ? spectral_group.number_start + bin : -1;
            if (number >= 0) {
                group.members.push_back(number);
                group.transport_components.push_back(number);
                const amrex::Real lower = spectral_group.grid.edges()[static_cast<std::size_t>(bin)];
                const amrex::Real upper = spectral_group.grid.edges()[static_cast<std::size_t>(bin + 1)];
                const amrex::Real denominator = upper - lower;
                push_requirement(group, "number_nonnegative", {{number, amrex::Real(1.0)}});
                push_requirement(group, "endpoint_low",
                               {{number, upper / denominator},
                                {mass, -amrex::Real(1.0) / denominator}});
                push_requirement(group, "endpoint_high",
                               {{mass, amrex::Real(1.0) / denominator},
                                {number, -lower / denominator}});
            } else {
                push_requirement(group, "mass_nonnegative", {{mass, amrex::Real(1.0)}});
            }

            for (std::size_t companion_index = 0;
                 companion_index < layout.companion_properties().size(); ++companion_index) {
                const auto& property = layout.companion_properties()[companion_index];
                if (property.carrier_distribution != spectral_group.distribution_id) continue;
                const int property_state_index = layout.property_start(static_cast<int>(companion_index)) + bin;
                group.members.push_back(property_state_index);
                group.transport_components.push_back(property_state_index);
                group.companion_property_indices.push_back(static_cast<int>(companion_index));
                push_requirement(group, property.meaning_key + ".nonnegative", {{property_state_index, amrex::Real(1.0)}});

                const bool has_lower_bound = finite(property.supp_lo_val) && property.supp_lo_val > amrex::Real(0.0);
                const bool has_upper_bound = finite(property.supp_hi_val) &&
                    property.supp_hi_val >= property.supp_lo_val;
                if (has_upper_bound) {
                    if (number >= 0) {
                        push_requirement(group, property.meaning_key + ".support_upper",
                                       {{number, property.supp_hi_val},
                                        {property_state_index, -amrex::Real(1.0)}});
                    } else {
                        const amrex::Real pivot = spectral_group.grid.pivot(bin);
                        push_requirement(group, property.meaning_key + ".support_upper",
                                       {{mass, property.supp_hi_val / pivot},
                                        {property_state_index, -1.0}});
                    }
                }
                if (has_lower_bound) {
                    if (number >= 0) {
                        push_requirement(group, property.meaning_key + ".support_lower",
                                       {{number, -property.supp_lo_val},
                                        {property_state_index, amrex::Real(1.0)}});
                    } else {
                        const amrex::Real pivot = spectral_group.grid.pivot(bin);
                        push_requirement(group, property.meaning_key + ".support_lower",
                                       {{mass, -property.supp_lo_val / pivot},
                                        {property_state_index, amrex::Real(1.0)}});
                    }
                }

                if (property.kind == PropertyCategory::MassCappedSubset) {
                    if (number >= 0) {
                        push_requirement(group, property.meaning_key + ".carrier_mass_minus_subset",
                                       {{mass, amrex::Real(1.0)}, {property_state_index, -amrex::Real(1.0)}});
                    } else {
                        push_requirement(group, property.meaning_key + ".carrier_mass_minus_subset",
                                       {{mass, amrex::Real(1.0)}, {property_state_index, -amrex::Real(1.0)}});
                    }
                }
            }
            groups.push_back(std::move(group));
        }
    }
    return groups;
}

PackedConstraintSet pack_constraint_bundles (const std::vector<ConstraintBundle>& groups,
                                                  const int state_width)
{
    if (state_width < 0) {
        throw std::invalid_argument("SBM production constraints require a nonnegative state size");
    }
    PackedConstraintSet flattened;
    for (std::size_t gi = 0; gi < groups.size(); ++gi) {
        const auto& group = groups[gi];
        for (std::size_t ci = 0; ci < group.constraints.size(); ++ci) {
            const auto& constraint = group.constraints[ci];
            if (constraint.terms.empty() ||
                constraint.terms.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
                flattened.terms.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) -
                    constraint.terms.size()) {
                throw std::invalid_argument(
                    "SBM production constraints require a nonempty representable sparse term range: " +
                    constraint.meaning_key);
            }
            ConstraintSlotDescriptor descriptor;
            descriptor.bundle_index = static_cast<int>(gi);
            descriptor.distribution_id = group.distribution_id;
            descriptor.bin = group.bin;
            descriptor.constraint_ordinal = static_cast<int>(ci);
            descriptor.weight_start = static_cast<int>(flattened.terms.size());
            descriptor.weight_count = static_cast<int>(constraint.terms.size());
            for (const auto& term : constraint.terms) {
                if (term.component < 0 || term.component >= state_width ||
                    !finite(term.coefficient)) {
                    throw std::invalid_argument(
                        "SBM production constraint has an invalid sparse term: " +
                        constraint.meaning_key);
                }
                flattened.terms.push_back(term);
            }
            flattened.constraints.push_back(descriptor);
        }
    }
    return flattened;
}

PackedConstraintSet make_constraint_slot_descriptors (const SBMSchema& layout)
{
    return pack_constraint_bundles(make_constraint_bundles(layout), layout.ncomp());
}

std::vector<CompanionSupportDescriptor>
make_companion_support_descriptors (const SBMSchema& layout)
{
    std::vector<CompanionSupportDescriptor> result;
    const auto groups = make_constraint_bundles(layout);
    for (std::size_t bundle_index = 0; bundle_index < groups.size(); ++bundle_index) {
        const auto& group = groups[bundle_index];
        const auto spectral_group = std::find_if(layout.pop_list().begin(), layout.pop_list().end(),
            [&](const DistributionSchema& candidate) {
                return candidate.distribution_id == group.distribution_id;
            });
        if (spectral_group == layout.pop_list().end()) {
            throw std::logic_error("SBM attached-property group references an unknown spectral_group");
        }
        for (const int companion_index : group.companion_property_indices) {
            const auto& property = layout.companion_properties()[static_cast<std::size_t>(companion_index)];
            CompanionSupportDescriptor descriptor;
            descriptor.bundle_index = static_cast<int>(bundle_index);
            descriptor.companion_index = companion_index;
            descriptor.property_state_index = layout.property_start(companion_index) + group.bin;
            descriptor.mass_state_index = spectral_group->mass_start + group.bin;
            descriptor.number_state_index = spectral_group->number_start >= 0 ?
                spectral_group->number_start + group.bin : -1;
            descriptor.dual_moment = descriptor.number_state_index >= 0 ? 1 : 0;
            descriptor.carrier_state_index = descriptor.dual_moment ?
                descriptor.number_state_index : descriptor.mass_state_index;
            descriptor.pivot = spectral_group->grid.pivot(group.bin);
            const amrex::Real support_norm = descriptor.dual_moment ?
                amrex::Real(1.0) : descriptor.pivot;
            descriptor.lower_limit = property.supp_lo_val / support_norm;
            descriptor.upper_limit = property.supp_hi_val / support_norm;
            descriptor.has_lower_limit = finite(property.supp_lo_val) ? 1 : 0;
            descriptor.has_upper_limit = finite(property.supp_hi_val) ? 1 : 0;
            result.push_back(descriptor);
        }
    }
    return result;
}

std::vector<ConstraintClosureBatch>
plan_constraint_closure_chunks (const SBMSchema& layout, const int groups_per_batch)
{
    if (groups_per_batch <= 0) {
        throw std::invalid_argument("SBM scratch chunk size must be a positive number of complete groups");
    }
    const auto groups = make_constraint_bundles(layout);
    std::vector<ConstraintClosureBatch> chunks;
    for (std::size_t bundle_index = 0; bundle_index < groups.size(); ++bundle_index) {
        if (chunks.empty() ||
            static_cast<int>(chunks.back().bundle_indices.size()) >= groups_per_batch) {
            chunks.push_back({});
        }
        auto& chunk = chunks.back();
        chunk.bundle_indices.push_back(static_cast<int>(bundle_index));
        for (const int component : groups[bundle_index].members) {
            if (std::find(chunk.components.begin(), chunk.components.end(), component) == chunk.components.end()) {
                chunk.components.push_back(component);
            }
        }
    }
    return chunks;
}

EdgeMapResult transform_dual_moment (const amrex::Real C, const amrex::Real M,
                                        const amrex::Real lower, const amrex::Real upper)
{
    return SizeBinGrid::dual_moment_to_endpoints(C, M, lower, upper);
}

std::pair<amrex::Real, amrex::Real> inverse_dual_moment (const amrex::Real L, const amrex::Real H,
                                                        const amrex::Real lower, const amrex::Real upper)
{
    return SizeBinGrid::endpoints_to_dual_moment(L, H, lower, upper);
}

bool property_support_is_feasible (const amrex::Real property,
                                     const amrex::Real carrier_concentration,
                                     const amrex::Real lower,
                                     const amrex::Real upper,
                                     const amrex::Real tolerance) noexcept
{
    if (!finite(property) || !finite(carrier_concentration) || !finite(lower) || !finite(upper) ||
        carrier_concentration < amrex::Real(0.0) || lower < amrex::Real(0.0) || upper < lower) return false;
    if (carrier_concentration == amrex::Real(0.0)) {
        return std::abs(property) <= tolerance;
    }
    return property >= lower * carrier_concentration - tolerance &&
           property <= upper * carrier_concentration + tolerance;
}

}
