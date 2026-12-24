#ifndef ATMSIM_SBM_REBIN_H_
#define ATMSIM_SBM_REBIN_H_

#include "ATMSIM_SBMSchema.H"

#include <AMReX_Algorithm.H>
#include <AMReX_Array4.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Math.H>
#include <AMReX_REAL.H>

#include <cmath>
#include <limits>
#include <vector>

namespace atmsim_sbm {

enum class RebinStatus {
    Ok, NoLeftoverWater, BelowGridRange, Overrange, NumericalUnderrange, Invalid
};
enum class BinDistributionStatus { Occupied, Empty, Invalid };

struct PopulationRebinView {
    int distribution_id{-1};
    MomentDegree moment_scheme{MomentDegree::SingleMoment};
    SpectrumAxisKind grid_coordinate{SpectrumAxisKind::Mass};
    const amrex::Real* edges{nullptr};
    const amrex::Real* bin_anchors{nullptr};
    int nbins{0};
    int mass_start{-1};
    int number_start{-1};
    int state_width{0};
    const int* property_state_starts{nullptr};
    int attribute_count{0};
};

[[nodiscard]] PopulationRebinView
select_population_view (const SBMSchema& layout, int distribution_id) noexcept;

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool valid_population_rebin_context (const PopulationRebinView& spectral_group) noexcept
{
    if (spectral_group.distribution_id < 0 ||
        spectral_group.grid_coordinate != SpectrumAxisKind::Mass ||
        (spectral_group.moment_scheme != MomentDegree::SingleMoment &&
         spectral_group.moment_scheme != MomentDegree::DoubleMoment) ||
        spectral_group.nbins <= 0 || spectral_group.edges == nullptr ||
        spectral_group.state_width < spectral_group.nbins || spectral_group.mass_start < 0 ||
        spectral_group.attribute_count < 0 ||
        spectral_group.attribute_count > spectral_group.state_width / spectral_group.nbins ||
        (spectral_group.attribute_count > 0 && spectral_group.property_state_starts == nullptr)) {
        return false;
    }
    if (spectral_group.mass_start > spectral_group.state_width - spectral_group.nbins) return false;
    if (spectral_group.moment_scheme == MomentDegree::SingleMoment) {
        if (spectral_group.number_start != -1 || spectral_group.bin_anchors == nullptr) return false;
    } else if (spectral_group.number_start < 0 ||
               spectral_group.number_start > spectral_group.state_width - spectral_group.nbins) {
        return false;
    }
    if (spectral_group.moment_scheme == MomentDegree::DoubleMoment &&
        spectral_group.number_start < spectral_group.mass_start + spectral_group.nbins &&
        spectral_group.mass_start < spectral_group.number_start + spectral_group.nbins) {
        return false;
    }
    return true;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool valid_population_rebin_view (const PopulationRebinView& spectral_group) noexcept
{
    if (!valid_population_rebin_context(spectral_group)) return false;
    for (int edge = 0; edge <= spectral_group.nbins; ++edge) {
        const amrex::Real value = spectral_group.edges[edge];
        if (!amrex::Math::isfinite(value) || value < amrex::Real(0.0) ||
            (edge > 0 && !(spectral_group.edges[edge - 1] < value))) {
            return false;
        }
    }
    if (spectral_group.moment_scheme == MomentDegree::SingleMoment) {
        for (int bin = 0; bin < spectral_group.nbins; ++bin) {
            const amrex::Real pivot = spectral_group.bin_anchors[bin];
            if (!amrex::Math::isfinite(pivot) || pivot <= amrex::Real(0.0) ||
                pivot < spectral_group.edges[bin] || pivot > spectral_group.edges[bin + 1] ||
                (bin > 0 && !(spectral_group.bin_anchors[bin - 1] < pivot))) {
                return false;
            }
        }
    }
    for (int property = 0; property < spectral_group.attribute_count; ++property) {
        const int offset = spectral_group.property_state_starts[property];
        if (offset < 0 || offset > spectral_group.state_width - spectral_group.nbins ||
            (offset < spectral_group.mass_start + spectral_group.nbins &&
             spectral_group.mass_start < offset + spectral_group.nbins)) {
            return false;
        }
        if (spectral_group.moment_scheme == MomentDegree::DoubleMoment &&
            offset < spectral_group.number_start + spectral_group.nbins &&
            spectral_group.number_start < offset + spectral_group.nbins) {
            return false;
        }
        for (int previous = 0; previous < property; ++previous) {
            const int earlier_offset = spectral_group.property_state_starts[previous];
            if (offset < earlier_offset + spectral_group.nbins &&
                earlier_offset < offset + spectral_group.nbins) {
                return false;
            }
        }
    }
    return true;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool same_population_scope (const PopulationRebinView& left,
                              const PopulationRebinView& right) noexcept
{
    return left.distribution_id == right.distribution_id &&
           left.moment_scheme == right.moment_scheme &&
           left.grid_coordinate == right.grid_coordinate &&
           left.edges == right.edges && left.bin_anchors == right.bin_anchors &&
           left.nbins == right.nbins && left.mass_start == right.mass_start &&
           left.number_start == right.number_start &&
           left.state_width == right.state_width &&
           left.property_state_starts == right.property_state_starts &&
           left.attribute_count == right.attribute_count;
}

struct RouteTarget {
    int bin{-1};
    amrex::Real count_weight{0.0};
    amrex::Real particle_mass{0.0};
};

struct ParcelRoutingPlan {
    PopulationRebinView spectral_group{};
    RebinStatus status{RebinStatus::Invalid};
    amrex::Real parcel_count{0.0};
    amrex::Real parcel_particle_mass{0.0};
    int target_count{0};
    RouteTarget destinations[2]{};
    amrex::Real leftover_count_weight{0.0};
    bool snapped_to_edge{false};
};

namespace rebin_detail {

enum class ProductOutcome { Ok, Underrange, Invalid };
enum class QuotientOutcome { Ok, Underrange, Invalid };

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool is_finite_nonneg (const amrex::Real value) noexcept
{
    return amrex::Math::isfinite(value) && value >= amrex::Real(0.0);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
ProductOutcome guarded_product (const amrex::Real left, const amrex::Real right,
                               amrex::Real& result) noexcept
{
    if (!is_finite_nonneg(left) || !is_finite_nonneg(right)) return ProductOutcome::Invalid;
    result = left * right;
    if (!amrex::Math::isfinite(result)) return ProductOutcome::Invalid;
    if (left > amrex::Real(0.0) && right > amrex::Real(0.0) &&
        result == amrex::Real(0.0)) return ProductOutcome::Underrange;
    return ProductOutcome::Ok;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
QuotientOutcome guarded_quotient (const amrex::Real numerator,
                                 const amrex::Real denominator,
                                 amrex::Real& result) noexcept
{
    if (!is_finite_nonneg(numerator) || !amrex::Math::isfinite(denominator) ||
        !(denominator > amrex::Real(0.0))) return QuotientOutcome::Invalid;
    result = numerator / denominator;
    if (!amrex::Math::isfinite(result)) return QuotientOutcome::Invalid;
    if (numerator > amrex::Real(0.0) && result == amrex::Real(0.0)) {
        return QuotientOutcome::Underrange;
    }
    return QuotientOutcome::Ok;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool product_is_finite (const amrex::Real left, const amrex::Real right,
                     amrex::Real& result) noexcept
{
    return guarded_product(left, right, result) == ProductOutcome::Ok;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
RebinStatus rebin_status_from_product (const ProductOutcome status) noexcept
{
    return status == ProductOutcome::Underrange ? RebinStatus::NumericalUnderrange :
           status == ProductOutcome::Ok ? RebinStatus::Ok : RebinStatus::Invalid;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
RebinStatus rebin_status_from_quotient (const QuotientOutcome status) noexcept
{
    return status == QuotientOutcome::Underrange ? RebinStatus::NumericalUnderrange :
           status == QuotientOutcome::Ok ? RebinStatus::Ok : RebinStatus::Invalid;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool within_boundary_tolerance (const amrex::Real value, const amrex::Real endpoint,
                               const bool at_lower_edge) noexcept
{
    const amrex::Real direction = at_lower_edge ?
        -std::numeric_limits<amrex::Real>::infinity() :
         std::numeric_limits<amrex::Real>::infinity();
    amrex::Real tolerance_bound = endpoint;
    for (int step = 0; step < 4; ++step) {
        tolerance_bound = std::nextafter(tolerance_bound, direction);
    }
    return at_lower_edge ? value >= tolerance_bound : value <= tolerance_bound;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool plan_is_consistent (const PopulationRebinView& spectral_group,
                               const ParcelRoutingPlan& plan) noexcept
{
    if (!valid_population_rebin_context(spectral_group) ||
        !same_population_scope(spectral_group, plan.spectral_group) ||
        !amrex::Math::isfinite(plan.parcel_count) ||
        !amrex::Math::isfinite(plan.parcel_particle_mass) ||
        plan.parcel_count < amrex::Real(0.0) || plan.parcel_particle_mass < amrex::Real(0.0) ||
        plan.target_count < 0 || plan.target_count > 2 ||
        !is_finite_nonneg(plan.leftover_count_weight) ||
        plan.leftover_count_weight > amrex::Real(1.0)) return false;

    if (plan.parcel_count == amrex::Real(0.0)) {
        return plan.status == RebinStatus::Ok && plan.target_count == 0 &&
               plan.leftover_count_weight == amrex::Real(0.0) &&
               !plan.snapped_to_edge;
    }

    if (spectral_group.moment_scheme == MomentDegree::DoubleMoment) {
        if (plan.parcel_particle_mass == amrex::Real(0.0)) {
            return plan.status == RebinStatus::NoLeftoverWater &&
                   plan.target_count == 0 &&
                   plan.leftover_count_weight == amrex::Real(1.0) &&
                   !plan.snapped_to_edge;
        }
        const amrex::Real lower = spectral_group.edges[0];
        const amrex::Real top = spectral_group.edges[spectral_group.nbins];
        int expected_bin = -1;
        amrex::Real target_mass = plan.parcel_particle_mass;
        bool normalized = false;
        if (plan.parcel_particle_mass < lower) {
            if (!within_boundary_tolerance(plan.parcel_particle_mass, lower, true)) return false;
            expected_bin = 0;
            target_mass = lower;
            normalized = true;
        } else if (plan.parcel_particle_mass > top) {
            if (!within_boundary_tolerance(plan.parcel_particle_mass, top, false)) return false;
            expected_bin = spectral_group.nbins - 1;
            target_mass = top;
            normalized = true;
        }
        if (plan.status != RebinStatus::Ok || plan.target_count != 1 ||
            plan.leftover_count_weight != amrex::Real(0.0) ||
            plan.snapped_to_edge != normalized) return false;
        const auto& route = plan.destinations[0];
        return (expected_bin < 0 || route.bin == expected_bin) &&
               route.count_weight == amrex::Real(1.0) &&
               route.particle_mass == target_mass && route.bin >= 0 &&
               route.bin < spectral_group.nbins && target_mass >= spectral_group.edges[route.bin] &&
               (target_mass < spectral_group.edges[route.bin + 1] ||
                (route.bin == spectral_group.nbins - 1 &&
                 target_mass <= spectral_group.edges[route.bin + 1]));
    }

    const amrex::Real first = spectral_group.bin_anchors[0];
    const amrex::Real last = spectral_group.bin_anchors[spectral_group.nbins - 1];
    if (plan.parcel_particle_mass == amrex::Real(0.0)) {
        return plan.status == RebinStatus::NoLeftoverWater &&
               plan.target_count == 0 &&
               plan.leftover_count_weight == amrex::Real(1.0) &&
               !plan.snapped_to_edge;
    }
    if (plan.parcel_particle_mass < first) {
        amrex::Real first_bin_weight = amrex::Real(0.0);
        if (guarded_quotient(plan.parcel_particle_mass, first, first_bin_weight) !=
            QuotientOutcome::Ok) return false;
        return plan.status == RebinStatus::NoLeftoverWater && !plan.snapped_to_edge &&
               plan.target_count == 1 && plan.leftover_count_weight ==
               amrex::Real(1.0) - first_bin_weight && plan.destinations[0].bin == 0 &&
               plan.destinations[0].count_weight == first_bin_weight &&
               plan.destinations[0].particle_mass == first;
    }
    if (plan.parcel_particle_mass > last || plan.status == RebinStatus::NoLeftoverWater) {
        return false;
    }
    if (plan.target_count == 1) {
        const int anchor_bin = plan.destinations[0].bin;
        if (anchor_bin < 0 || anchor_bin >= spectral_group.nbins) return false;
        return plan.status == RebinStatus::Ok && !plan.snapped_to_edge &&
               plan.target_count == 1 && plan.leftover_count_weight == amrex::Real(0.0) &&
               plan.parcel_particle_mass == spectral_group.bin_anchors[anchor_bin] &&
               plan.destinations[0].bin == anchor_bin &&
               plan.destinations[0].count_weight == amrex::Real(1.0) &&
               plan.destinations[0].particle_mass == spectral_group.bin_anchors[anchor_bin];
    }
    if (plan.target_count != 2) return false;
    const int left_bin = plan.destinations[0].bin;
    if (left_bin < 0 || left_bin + 1 >= spectral_group.nbins ||
        plan.destinations[1].bin != left_bin + 1) return false;
    const amrex::Real lower = spectral_group.bin_anchors[left_bin];
    const amrex::Real upper = spectral_group.bin_anchors[left_bin + 1];
    if (!(plan.parcel_particle_mass > lower && plan.parcel_particle_mass < upper)) return false;
    const amrex::Real width = upper - lower;
    amrex::Real left_weight = amrex::Real(0.0);
    amrex::Real right_weight = amrex::Real(0.0);
    if (guarded_quotient(upper - plan.parcel_particle_mass, width, left_weight) !=
            QuotientOutcome::Ok ||
        guarded_quotient(plan.parcel_particle_mass - lower, width, right_weight) !=
            QuotientOutcome::Ok) return false;
    return plan.status == RebinStatus::Ok && !plan.snapped_to_edge &&
           plan.target_count == 2 && plan.leftover_count_weight == amrex::Real(0.0) &&
           plan.destinations[0].bin == left_bin &&
           plan.destinations[0].count_weight == left_weight &&
           plan.destinations[0].particle_mass == lower &&
           plan.destinations[1].bin == left_bin + 1 &&
           plan.destinations[1].count_weight == right_weight &&
           plan.destinations[1].particle_mass == upper;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool well_formed_two_moment_moments (const PopulationRebinView& spectral_group,
                                   const int bin, const amrex::Real number,
                                   const amrex::Real mass) noexcept
{
    if (!valid_population_rebin_context(spectral_group) ||
        spectral_group.moment_scheme != MomentDegree::DoubleMoment || bin < 0 || bin >= spectral_group.nbins ||
        !is_finite_nonneg(number) || !is_finite_nonneg(mass)) return false;
    if (number == amrex::Real(0.0)) return mass == amrex::Real(0.0);
    if (mass <= amrex::Real(0.0)) return false;
    amrex::Real mean = amrex::Real(0.0);
    if (guarded_quotient(mass, number, mean) != QuotientOutcome::Ok) return false;
    const amrex::Real lower = spectral_group.edges[bin];
    const amrex::Real upper = spectral_group.edges[bin + 1];
    return amrex::Math::isfinite(mean) && mean >= lower &&
           (mean < upper || (bin == spectral_group.nbins - 1 && mean <= upper));
}

struct RebinCellStateView {
    amrex::Array4<const amrex::Real> values;
    int i{0};
    int j{0};
    int k{0};

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real operator[] (const int component) const noexcept
    {
        return values(i, j, k, component);
    }
};

template <typename StateAccessor>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool well_formed_two_moment_bin_state_view (const PopulationRebinView& spectral_group,
                                          const int bin, const StateAccessor& state,
                                          const int state_size) noexcept
{
    if (!valid_population_rebin_context(spectral_group) ||
        state_size != spectral_group.state_width || bin < 0 || bin >= spectral_group.nbins ||
        spectral_group.moment_scheme != MomentDegree::DoubleMoment) return false;
    const amrex::Real mass = state[spectral_group.mass_start + bin];
    const amrex::Real number = state[spectral_group.number_start + bin];
    if (!well_formed_two_moment_moments(spectral_group, bin, number, mass)) return false;
    if (number == amrex::Real(0.0)) {
        for (int property = 0; property < spectral_group.attribute_count; ++property) {
            if (state[spectral_group.property_state_starts[property] + bin] != amrex::Real(0.0)) {
                return false;
            }
        }
    }
    for (int property = 0; property < spectral_group.attribute_count; ++property) {
        const amrex::Real amount = state[spectral_group.property_state_starts[property] + bin];
        if (!is_finite_nonneg(amount)) return false;
        if (number == amrex::Real(0.0)) continue;
        amrex::Real per_count = amrex::Real(0.0);
        if (guarded_quotient(amount, number, per_count) != QuotientOutcome::Ok) return false;
    }
    return true;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool well_formed_two_moment_bin_state (const PopulationRebinView& spectral_group,
                                     const int bin, const amrex::Real* state,
                                     const int state_size) noexcept
{
    if (state == nullptr) return false;
    return well_formed_two_moment_bin_state_view(spectral_group, bin, state, state_size);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool well_formed_two_moment_bin_state (const PopulationRebinView& spectral_group,
                                     const int bin,
                                     const RebinCellStateView& state,
                                     const int state_size) noexcept
{
    return well_formed_two_moment_bin_state_view(spectral_group, bin, state, state_size);
}

template <typename StateAccessor>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool well_formed_one_moment_bin_state_view (const PopulationRebinView& spectral_group,
                                          const int bin, const StateAccessor& state,
                                          const int state_size) noexcept
{
    if (!valid_population_rebin_context(spectral_group) ||
        state_size != spectral_group.state_width || bin < 0 || bin >= spectral_group.nbins ||
        spectral_group.moment_scheme != MomentDegree::SingleMoment) return false;
    const amrex::Real mass = state[spectral_group.mass_start + bin];
    if (!is_finite_nonneg(mass)) return false;
    amrex::Real number = amrex::Real(0.0);
    if (guarded_quotient(mass, spectral_group.bin_anchors[bin], number) != QuotientOutcome::Ok) {
        return false;
    }
    for (int property = 0; property < spectral_group.attribute_count; ++property) {
        const amrex::Real amount = state[spectral_group.property_state_starts[property] + bin];
        if (!is_finite_nonneg(amount)) return false;
        if (number == amrex::Real(0.0)) {
            if (amount != amrex::Real(0.0)) return false;
        } else {
            amrex::Real per_count = amrex::Real(0.0);
            if (guarded_quotient(amount, number, per_count) != QuotientOutcome::Ok) {
                return false;
            }
        }
    }
    return true;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool well_formed_one_moment_bin_state (const PopulationRebinView& spectral_group,
                                     const int bin, const amrex::Real* state,
                                     const int state_size) noexcept
{
    if (state == nullptr) return false;
    return well_formed_one_moment_bin_state_view(spectral_group, bin, state, state_size);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool well_formed_one_moment_bin_state (const PopulationRebinView& spectral_group,
                                     const int bin,
                                     const RebinCellStateView& state,
                                     const int state_size) noexcept
{
    return well_formed_one_moment_bin_state_view(spectral_group, bin, state, state_size);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool well_formed_persisted_bin_state (const PopulationRebinView& spectral_group,
                                    const int bin, const amrex::Real* state,
                                    const int state_size) noexcept
{
    return spectral_group.moment_scheme == MomentDegree::SingleMoment ?
        well_formed_one_moment_bin_state(spectral_group, bin, state, state_size) :
        well_formed_two_moment_bin_state(spectral_group, bin, state, state_size);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool well_formed_persisted_bin_state (const PopulationRebinView& spectral_group,
                                    const int bin,
                                    const RebinCellStateView& state,
                                    const int state_size) noexcept
{
    return spectral_group.moment_scheme == MomentDegree::SingleMoment ?
        well_formed_one_moment_bin_state(spectral_group, bin, state, state_size) :
        well_formed_two_moment_bin_state(spectral_group, bin, state, state_size);
}

}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
ParcelRoutingPlan plan_parcel_routing (const PopulationRebinView spectral_group,
                                       const amrex::Real parcel_count,
                                       const amrex::Real particle_mass) noexcept
{
    ParcelRoutingPlan plan;
    plan.spectral_group = spectral_group;
    plan.parcel_count = parcel_count;
    plan.parcel_particle_mass = particle_mass;
    if (!valid_population_rebin_context(spectral_group) ||
        !amrex::Math::isfinite(parcel_count) || !amrex::Math::isfinite(particle_mass) ||
        parcel_count < amrex::Real(0.0) || particle_mass < amrex::Real(0.0)) {
        return plan;
    }
    if (parcel_count == amrex::Real(0.0)) {
        plan.status = RebinStatus::Ok;
        return plan;
    }

    if (spectral_group.moment_scheme == MomentDegree::DoubleMoment) {
        if (particle_mass == amrex::Real(0.0)) {
            plan.status = RebinStatus::NoLeftoverWater;
            plan.leftover_count_weight = amrex::Real(1.0);
            return plan;
        }
        if (particle_mass < spectral_group.edges[0]) {
            if (!rebin_detail::within_boundary_tolerance(
                    particle_mass, spectral_group.edges[0], true)) {
                plan.status = RebinStatus::BelowGridRange;
                return plan;
            }
            plan.status = RebinStatus::Ok;
            plan.target_count = 1;
            plan.destinations[0] = {0, amrex::Real(1.0), spectral_group.edges[0]};
            plan.snapped_to_edge = true;
            return plan;
        }
        if (particle_mass > spectral_group.edges[spectral_group.nbins]) {
            if (!rebin_detail::within_boundary_tolerance(
                    particle_mass, spectral_group.edges[spectral_group.nbins], false)) {
                plan.status = RebinStatus::Overrange;
                return plan;
            }
            plan.status = RebinStatus::Ok;
            plan.target_count = 1;
            plan.destinations[0] = {spectral_group.nbins - 1, amrex::Real(1.0),
                                    spectral_group.edges[spectral_group.nbins]};
            plan.snapped_to_edge = true;
            return plan;
        }
        const int bin = particle_mass == spectral_group.edges[spectral_group.nbins] ?
            spectral_group.nbins - 1 :
            amrex::bisect(spectral_group.edges, 0, spectral_group.nbins, particle_mass);
        plan.status = RebinStatus::Ok;
        plan.target_count = 1;
        plan.destinations[0] = {bin, amrex::Real(1.0), particle_mass};
        return plan;
    }

    if (particle_mass == amrex::Real(0.0)) {
        plan.status = RebinStatus::NoLeftoverWater;
        plan.leftover_count_weight = amrex::Real(1.0);
        return plan;
    }
    if (particle_mass < spectral_group.bin_anchors[0]) {
        amrex::Real first_bin_weight = amrex::Real(0.0);
        const auto quotient_outcome = rebin_detail::guarded_quotient(
            particle_mass, spectral_group.bin_anchors[0], first_bin_weight);
        if (quotient_outcome != rebin_detail::QuotientOutcome::Ok) {
            plan.status = rebin_detail::rebin_status_from_quotient(quotient_outcome);
            return plan;
        }
        plan.status = RebinStatus::NoLeftoverWater;
        plan.target_count = 1;
        plan.destinations[0] = {0, first_bin_weight, spectral_group.bin_anchors[0]};
        plan.leftover_count_weight = amrex::Real(1.0) - first_bin_weight;
        return plan;
    }
    if (particle_mass > spectral_group.bin_anchors[spectral_group.nbins - 1]) {
        plan.status = RebinStatus::Overrange;
        return plan;
    }
    const int left_bin = particle_mass == spectral_group.bin_anchors[spectral_group.nbins - 1] ?
        spectral_group.nbins - 1 :
        amrex::bisect(spectral_group.bin_anchors, 0, spectral_group.nbins - 1, particle_mass);
    if (particle_mass == spectral_group.bin_anchors[left_bin]) {
        plan.status = RebinStatus::Ok;
        plan.target_count = 1;
        plan.destinations[0] = {left_bin, amrex::Real(1.0), spectral_group.bin_anchors[left_bin]};
        return plan;
    }
    if (left_bin + 1 < spectral_group.nbins) {
        const amrex::Real lower = spectral_group.bin_anchors[left_bin];
        const amrex::Real upper = spectral_group.bin_anchors[left_bin + 1];
        const amrex::Real width = upper - lower;
        amrex::Real left_weight = amrex::Real(0.0);
        amrex::Real right_weight = amrex::Real(0.0);
        const auto left_outcome = rebin_detail::guarded_quotient(
            upper - particle_mass, width, left_weight);
        const auto right_outcome = rebin_detail::guarded_quotient(
            particle_mass - lower, width, right_weight);
        if (left_outcome != rebin_detail::QuotientOutcome::Ok ||
            right_outcome != rebin_detail::QuotientOutcome::Ok) {
            const auto quotient_outcome =
                left_outcome != rebin_detail::QuotientOutcome::Ok ? left_outcome : right_outcome;
            plan.status = rebin_detail::rebin_status_from_quotient(quotient_outcome);
            return plan;
        }
        plan.status = RebinStatus::Ok;
        plan.target_count = 2;
        plan.destinations[0] = {left_bin, left_weight, lower};
        plan.destinations[1] = {left_bin + 1, right_weight, upper};
        return plan;
    }
    return plan;
}

struct ParcelApplicationCoreResult {
    RebinStatus status{RebinStatus::Invalid};
    amrex::Real leftover_count{0.0};
    amrex::Real leftover_water_content{0.0};
    amrex::Real snapped_water_adjustment{0.0};
    bool snapped_to_edge{false};
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
ParcelApplicationCoreResult apply_parcel_routing_core (
    const PopulationRebinView spectral_group, const ParcelRoutingPlan plan,
    const amrex::Real* attribute_parcel_amounts, const int attribute_count,
    amrex::Real* leftover_attributes, const int leftover_capacity,
    amrex::Real* proposed_state, const int state_size) noexcept
{
    ParcelApplicationCoreResult result;
    result.status = plan.status;
    if (plan.status != RebinStatus::Ok && plan.status != RebinStatus::NoLeftoverWater) {
        return result;
    }
    if (!valid_population_rebin_context(spectral_group) ||
        !same_population_scope(spectral_group, plan.spectral_group) ||
        !amrex::Math::isfinite(plan.parcel_count) ||
        !amrex::Math::isfinite(plan.parcel_particle_mass) ||
        plan.parcel_count < amrex::Real(0.0) || plan.parcel_particle_mass < amrex::Real(0.0) ||
        attribute_count != spectral_group.attribute_count ||
        (attribute_count > 0 && (attribute_parcel_amounts == nullptr || leftover_attributes == nullptr)) ||
        leftover_capacity < attribute_count || proposed_state == nullptr ||
        state_size != spectral_group.state_width || plan.target_count < 0 ||
        plan.target_count > 2 || !amrex::Math::isfinite(plan.leftover_count_weight) ||
        plan.leftover_count_weight < amrex::Real(0.0) ||
        plan.leftover_count_weight > amrex::Real(1.0)) {
        result.status = RebinStatus::Invalid;
        return result;
    }
    if (!rebin_detail::plan_is_consistent(spectral_group, plan)) {
        result.status = RebinStatus::Invalid;
        return result;
    }
    for (int property = 0; property < attribute_count; ++property) {
        if (!rebin_detail::is_finite_nonneg(attribute_parcel_amounts[property])) {
            result.status = RebinStatus::Invalid;
            return result;
        }
    }
    if (plan.parcel_count == amrex::Real(0.0)) {
        for (int property = 0; property < attribute_count; ++property) {
            if (attribute_parcel_amounts[property] != amrex::Real(0.0)) {
                result.status = RebinStatus::Invalid;
                return result;
            }
        }
    }
    amrex::Real weight_total = plan.leftover_count_weight;
    for (int destination = 0; destination < plan.target_count; ++destination) {
        const auto& route = plan.destinations[destination];
        if (route.bin < 0 || route.bin >= spectral_group.nbins ||
            !amrex::Math::isfinite(route.count_weight) || route.count_weight < amrex::Real(0.0) ||
            route.count_weight > amrex::Real(1.0) ||
            !rebin_detail::is_finite_nonneg(route.particle_mass)) {
            result.status = RebinStatus::Invalid;
            return result;
        }
        for (int previous = 0; previous < destination; ++previous) {
            if (plan.destinations[previous].bin == route.bin) {
                result.status = RebinStatus::Invalid;
                return result;
            }
        }
        weight_total += route.count_weight;
    }
    if (plan.parcel_count > amrex::Real(0.0)) {
        const amrex::Real weight_slack = amrex::Real(16.0) *
            std::numeric_limits<amrex::Real>::epsilon();
        if (!amrex::Math::isfinite(weight_total) ||
            std::abs(weight_total - amrex::Real(1.0)) > weight_slack ||
            ((plan.status == RebinStatus::NoLeftoverWater) !=
             (plan.leftover_count_weight > amrex::Real(0.0)))) {
            result.status = RebinStatus::Invalid;
            return result;
        }
    } else if (plan.target_count != 0 ||
               plan.leftover_count_weight != amrex::Real(0.0)) {
        result.status = RebinStatus::Invalid;
        return result;
    }

    amrex::Real leftover_count = amrex::Real(0.0);
    auto product_outcome = rebin_detail::guarded_product(
        plan.parcel_count, plan.leftover_count_weight, leftover_count);
    if (product_outcome != rebin_detail::ProductOutcome::Ok) {
        result.status = rebin_detail::rebin_status_from_product(product_outcome);
        return result;
    }
    amrex::Real snapped_water_adjustment = amrex::Real(0.0);
    for (int property = 0; property < attribute_count; ++property) {
        amrex::Real residual = amrex::Real(0.0);
        product_outcome = rebin_detail::guarded_product(
            attribute_parcel_amounts[property], plan.leftover_count_weight, residual);
        if (product_outcome != rebin_detail::ProductOutcome::Ok) {
            result.status = rebin_detail::rebin_status_from_product(product_outcome);
            return result;
        }
    }
    for (int destination = 0; destination < plan.target_count; ++destination) {
        const auto& route = plan.destinations[destination];
        amrex::Real count_increment = amrex::Real(0.0);
        amrex::Real mass_gain = amrex::Real(0.0);
        const amrex::Real delivered_mass = route.particle_mass;
        product_outcome = rebin_detail::guarded_product(
            plan.parcel_count, route.count_weight, count_increment);
        if (product_outcome == rebin_detail::ProductOutcome::Ok) {
            product_outcome = rebin_detail::guarded_product(
                count_increment, delivered_mass, mass_gain);
        }
        if (product_outcome != rebin_detail::ProductOutcome::Ok) {
            result.status = rebin_detail::rebin_status_from_product(product_outcome);
            return result;
        }
        if (spectral_group.moment_scheme == MomentDegree::DoubleMoment && plan.snapped_to_edge) {
            const amrex::Real mass_gap =
                route.particle_mass - plan.parcel_particle_mass;
            if (!amrex::Math::isfinite(mass_gap) ||
                mass_gap == amrex::Real(0.0)) {
                result.status = RebinStatus::Invalid;
                return result;
            }
            const amrex::Real mass_gap_magnitude = mass_gap < amrex::Real(0.0) ?
                -mass_gap : mass_gap;
            amrex::Real adjustment_magnitude = amrex::Real(0.0);
            product_outcome = rebin_detail::guarded_product(
                plan.parcel_count, mass_gap_magnitude, adjustment_magnitude);
            if (product_outcome != rebin_detail::ProductOutcome::Ok) {
                result.status = rebin_detail::rebin_status_from_product(product_outcome);
                return result;
            }
            const amrex::Real correction = mass_gap < amrex::Real(0.0) ?
                -adjustment_magnitude : adjustment_magnitude;
            if (!amrex::Math::isfinite(correction) ||
                !amrex::Math::isfinite(snapped_water_adjustment + correction)) {
                result.status = RebinStatus::Invalid;
                return result;
            }
            snapped_water_adjustment += correction;
        }
        const int mass_state_index = spectral_group.mass_start + route.bin;
        const amrex::Real prior_mass = proposed_state[mass_state_index];
        if (!rebin_detail::is_finite_nonneg(prior_mass) ||
            !rebin_detail::is_finite_nonneg(prior_mass + mass_gain)) {
            result.status = RebinStatus::Invalid;
            return result;
        }
        const amrex::Real updated_mass = prior_mass + mass_gain;
        amrex::Real updated_count = amrex::Real(0.0);
        if (spectral_group.number_start >= 0) {
            const int number_state_index = spectral_group.number_start + route.bin;
            const amrex::Real prior_count = proposed_state[number_state_index];
            if (!rebin_detail::is_finite_nonneg(prior_count)) {
                result.status = RebinStatus::Invalid;
                return result;
            }
            updated_count = prior_count + count_increment;
            if (!rebin_detail::is_finite_nonneg(updated_count)) {
                result.status = RebinStatus::Invalid;
                return result;
            }
            if (updated_count == amrex::Real(0.0)) {
                if (updated_mass != amrex::Real(0.0)) {
                    result.status = RebinStatus::Invalid;
                    return result;
                }
            } else {
                amrex::Real mean = amrex::Real(0.0);
                const auto quotient_outcome = rebin_detail::guarded_quotient(
                    updated_mass, updated_count, mean);
                if (quotient_outcome != rebin_detail::QuotientOutcome::Ok) {
                    result.status = rebin_detail::rebin_status_from_quotient(quotient_outcome);
                    return result;
                }
                if (!rebin_detail::well_formed_two_moment_moments(
                        spectral_group, route.bin, updated_count, updated_mass)) {
                    result.status = RebinStatus::Invalid;
                    return result;
                }
            }
        } else {
            const auto quotient_outcome = rebin_detail::guarded_quotient(
                updated_mass, spectral_group.bin_anchors[route.bin], updated_count);
            if (quotient_outcome != rebin_detail::QuotientOutcome::Ok) {
                result.status = rebin_detail::rebin_status_from_quotient(quotient_outcome);
                return result;
            }
        }
        for (int property = 0; property < attribute_count; ++property) {
            amrex::Real increment = amrex::Real(0.0);
            const int component = spectral_group.property_state_starts[property] + route.bin;
            const amrex::Real prior_value = proposed_state[component];
            product_outcome = rebin_detail::guarded_product(
                attribute_parcel_amounts[property], route.count_weight, increment);
            if (product_outcome != rebin_detail::ProductOutcome::Ok) {
                result.status = rebin_detail::rebin_status_from_product(product_outcome);
                return result;
            }
            if (!rebin_detail::is_finite_nonneg(prior_value)) {
                result.status = RebinStatus::Invalid;
                return result;
            }
            const amrex::Real next_value = prior_value + increment;
            if (!rebin_detail::is_finite_nonneg(next_value)) {
                result.status = RebinStatus::Invalid;
                return result;
            }
            if (updated_count == amrex::Real(0.0)) {
                if (next_value != amrex::Real(0.0)) {
                    result.status = RebinStatus::Invalid;
                    return result;
                }
            } else {
                amrex::Real per_count = amrex::Real(0.0);
                const auto quotient_outcome = rebin_detail::guarded_quotient(
                    next_value, updated_count, per_count);
                if (quotient_outcome != rebin_detail::QuotientOutcome::Ok) {
                    result.status = rebin_detail::rebin_status_from_quotient(quotient_outcome);
                    return result;
                }
            }
        }
    }

    for (int destination = 0; destination < plan.target_count; ++destination) {
        const auto& route = plan.destinations[destination];
        const amrex::Real count_increment = plan.parcel_count * route.count_weight;
        const amrex::Real delivered_mass = route.particle_mass;
        proposed_state[spectral_group.mass_start + route.bin] += count_increment * delivered_mass;
        if (spectral_group.number_start >= 0) {
            proposed_state[spectral_group.number_start + route.bin] += count_increment;
        }
        for (int property = 0; property < attribute_count; ++property) {
            proposed_state[spectral_group.property_state_starts[property] + route.bin] +=
                attribute_parcel_amounts[property] * route.count_weight;
        }
    }
    for (int property = 0; property < attribute_count; ++property) {
        leftover_attributes[property] =
            attribute_parcel_amounts[property] * plan.leftover_count_weight;
    }
    result.leftover_count = leftover_count;
    result.leftover_water_content = amrex::Real(0.0);
    result.snapped_water_adjustment = snapped_water_adjustment;
    result.snapped_to_edge = plan.snapped_to_edge;
    return result;
}

struct BinDistributionView {
    PopulationRebinView spectral_group{};
    int bin{-1};
    bool empty{true};
    bool snapped_to_edge{false};
    amrex::Real number{0.0};
    amrex::Real particle_mass{0.0};
    const amrex::Real* attribute_per_particle{nullptr};
    int attribute_count{0};
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
BinDistributionStatus build_bin_distribution_core (
    const PopulationRebinView spectral_group, const int bin,
    const amrex::Real* stored_state, const int state_size,
    amrex::Real* attribute_per_particle, const int attribute_capacity,
    BinDistributionView& reconstruction) noexcept
{
    if (!valid_population_rebin_context(spectral_group) || bin < 0 || bin >= spectral_group.nbins ||
        stored_state == nullptr || state_size != spectral_group.state_width ||
        attribute_capacity < spectral_group.attribute_count ||
        (spectral_group.attribute_count > 0 && attribute_per_particle == nullptr)) {
        return BinDistributionStatus::Invalid;
    }
    if (!rebin_detail::well_formed_persisted_bin_state(
            spectral_group, bin, stored_state, state_size)) {
        return BinDistributionStatus::Invalid;
    }
    const amrex::Real mass = stored_state[spectral_group.mass_start + bin];
    if (!rebin_detail::is_finite_nonneg(mass)) return BinDistributionStatus::Invalid;
    BinDistributionView next;
    next.spectral_group = spectral_group;
    next.bin = bin;
    next.attribute_per_particle = attribute_per_particle;
    next.attribute_count = spectral_group.attribute_count;
    if (spectral_group.moment_scheme == MomentDegree::SingleMoment) {
        next.particle_mass = spectral_group.bin_anchors[bin];
        if (rebin_detail::guarded_quotient(
                mass, next.particle_mass, next.number) != rebin_detail::QuotientOutcome::Ok) {
            return BinDistributionStatus::Invalid;
        }
    } else {
        const amrex::Real number = stored_state[spectral_group.number_start + bin];
        if (!rebin_detail::is_finite_nonneg(number)) return BinDistributionStatus::Invalid;
        if (!rebin_detail::well_formed_two_moment_bin_state(
                spectral_group, bin, stored_state, state_size)) {
            return BinDistributionStatus::Invalid;
        }
        const amrex::Real lower = spectral_group.edges[bin];
        const amrex::Real upper = spectral_group.edges[bin + 1];
        EdgeMapResult endpoints;
        if (!try_moments_to_edges(number, mass, lower, upper, endpoints)) {
            return BinDistributionStatus::Invalid;
        }
        next.number = number;
        next.snapped_to_edge = false;
        if (number > amrex::Real(0.0)) {
            if (rebin_detail::guarded_quotient(
                    mass, number, next.particle_mass) != rebin_detail::QuotientOutcome::Ok) {
                return BinDistributionStatus::Invalid;
            }
        }
    }
    next.empty = next.number == amrex::Real(0.0);
    if (next.empty) next.particle_mass = amrex::Real(0.0);
    for (int property = 0; property < spectral_group.attribute_count; ++property) {
        const amrex::Real amount = stored_state[
            spectral_group.property_state_starts[property] + bin];
        if (!rebin_detail::is_finite_nonneg(amount)) return BinDistributionStatus::Invalid;
        if (next.empty) {
            if (amount != amrex::Real(0.0)) return BinDistributionStatus::Invalid;
        } else {
            amrex::Real per_count = amrex::Real(0.0);
            if (rebin_detail::guarded_quotient(
                    amount, next.number, per_count) != rebin_detail::QuotientOutcome::Ok) {
                return BinDistributionStatus::Invalid;
            }
        }
    }
    for (int property = 0; property < spectral_group.attribute_count; ++property) {
        const amrex::Real amount = stored_state[
            spectral_group.property_state_starts[property] + bin];
        if (next.empty) {
            attribute_per_particle[property] = amrex::Real(0.0);
        } else if (rebin_detail::guarded_quotient(
                       amount, next.number, attribute_per_particle[property]) !=
                   rebin_detail::QuotientOutcome::Ok) {
            return BinDistributionStatus::Invalid;
        }
    }
    reconstruction = next;
    return next.empty ? BinDistributionStatus::Empty : BinDistributionStatus::Occupied;
}

struct IntervalTotalsCoreResult {
    amrex::Real number{0.0};
    amrex::Real water_content{0.0};
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool accumulate_interval_core (const BinDistributionView reconstruction,
                              const amrex::Real lower, const amrex::Real upper,
                              const bool closed_top, amrex::Real* companion_properties,
                              const int attribute_capacity,
                              IntervalTotalsCoreResult& integral) noexcept
{
    if (!amrex::Math::isfinite(lower) || !amrex::Math::isfinite(upper) || !(lower < upper) ||
        !rebin_detail::is_finite_nonneg(reconstruction.number) ||
        !rebin_detail::is_finite_nonneg(reconstruction.particle_mass) ||
        reconstruction.attribute_count < 0 || attribute_capacity < reconstruction.attribute_count ||
        (reconstruction.attribute_count > 0 &&
         (reconstruction.attribute_per_particle == nullptr || companion_properties == nullptr)) ||
        (!reconstruction.empty && reconstruction.number <= amrex::Real(0.0)) ||
        (reconstruction.empty && (reconstruction.number != amrex::Real(0.0) ||
                                  reconstruction.particle_mass != amrex::Real(0.0)))) {
        return false;
    }
    for (int property = 0; property < reconstruction.attribute_count; ++property) {
        const amrex::Real value = reconstruction.attribute_per_particle[property];
        if (!rebin_detail::is_finite_nonneg(value) ||
            (reconstruction.empty && value != amrex::Real(0.0))) {
            return false;
        }
    }
    const bool contains = !reconstruction.empty && reconstruction.particle_mass >= lower &&
        (reconstruction.particle_mass < upper ||
         (closed_top && reconstruction.particle_mass == upper));
    IntervalTotalsCoreResult next;
    if (contains) {
        next.number = reconstruction.number;
        if (!rebin_detail::product_is_finite(reconstruction.number,
                                           reconstruction.particle_mass, next.water_content)) {
            return false;
        }
        for (int property = 0; property < reconstruction.attribute_count; ++property) {
            amrex::Real amount = amrex::Real(0.0);
            if (!rebin_detail::product_is_finite(reconstruction.number,
                    reconstruction.attribute_per_particle[property], amount)) {
                return false;
            }
        }
    }
    for (int property = 0; property < reconstruction.attribute_count; ++property) {
        amrex::Real amount = amrex::Real(0.0);
        if (contains && !rebin_detail::product_is_finite(reconstruction.number,
                reconstruction.attribute_per_particle[property], amount)) {
            return false;
        }
        companion_properties[property] = amount;
    }
    integral = next;
    return true;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool apply_delta_to_candidate_core (const PopulationRebinView spectral_group,
                                      const BinDistributionView reconstruction,
                                      amrex::Real* proposed_state,
                                      const int state_size) noexcept
{
    if (!valid_population_rebin_context(spectral_group) ||
        !same_population_scope(spectral_group, reconstruction.spectral_group) ||
        reconstruction.bin < 0 || reconstruction.bin >= spectral_group.nbins ||
        proposed_state == nullptr || state_size != spectral_group.state_width ||
        reconstruction.attribute_count != spectral_group.attribute_count ||
        (reconstruction.attribute_count > 0 && reconstruction.attribute_per_particle == nullptr) ||
        !rebin_detail::is_finite_nonneg(reconstruction.number) ||
        !rebin_detail::is_finite_nonneg(reconstruction.particle_mass) ||
        (!reconstruction.empty && reconstruction.number <= amrex::Real(0.0)) ||
        (reconstruction.empty && (reconstruction.number != amrex::Real(0.0) ||
                                  reconstruction.particle_mass != amrex::Real(0.0)))) {
        return false;
    }
    if (!reconstruction.empty) {
        if (spectral_group.moment_scheme == MomentDegree::SingleMoment) {
            if (reconstruction.particle_mass != spectral_group.bin_anchors[reconstruction.bin]) return false;
        }
    }
    amrex::Real mass = amrex::Real(0.0);
    if (!rebin_detail::product_is_finite(reconstruction.number,
                                      reconstruction.particle_mass, mass)) {
        return false;
    }
    amrex::Real implied_count = reconstruction.number;
    if (spectral_group.moment_scheme == MomentDegree::SingleMoment) {
        if (rebin_detail::guarded_quotient(
                mass, spectral_group.bin_anchors[reconstruction.bin], implied_count) !=
            rebin_detail::QuotientOutcome::Ok) return false;
    } else if (!rebin_detail::well_formed_two_moment_moments(
                   spectral_group, reconstruction.bin, implied_count, mass)) {
        return false;
    }
    for (int property = 0; property < spectral_group.attribute_count; ++property) {
        const amrex::Real value = reconstruction.attribute_per_particle[property];
        amrex::Real amount = amrex::Real(0.0);
        if (!rebin_detail::is_finite_nonneg(value) ||
            (reconstruction.empty && value != amrex::Real(0.0)) ||
            !rebin_detail::product_is_finite(reconstruction.number, value, amount)) {
            return false;
        }
        if (implied_count == amrex::Real(0.0)) {
            if (amount != amrex::Real(0.0)) return false;
        } else {
            amrex::Real per_count = amrex::Real(0.0);
            if (rebin_detail::guarded_quotient(
                    amount, implied_count, per_count) !=
                rebin_detail::QuotientOutcome::Ok) return false;
        }
    }
    const int bin = reconstruction.bin;
    proposed_state[spectral_group.mass_start + bin] = mass;
    if (spectral_group.number_start >= 0) {
        proposed_state[spectral_group.number_start + bin] = reconstruction.number;
    }
    for (int property = 0; property < spectral_group.attribute_count; ++property) {
        proposed_state[spectral_group.property_state_starts[property] + bin] =
            reconstruction.number * reconstruction.attribute_per_particle[property];
    }
    return true;
}

struct ParcelApplicationResult {
    RebinStatus status{RebinStatus::Invalid};
    amrex::Real leftover_count{0.0};
    amrex::Real leftover_water_content{0.0};
    amrex::Real snapped_water_adjustment{0.0};
    bool snapped_to_edge{false};
    std::vector<amrex::Real> leftover_attributes;
};

[[nodiscard]] ParcelApplicationResult
apply_parcel_routing (const SBMSchema& layout, const ParcelRoutingPlan& plan,
                      const std::vector<amrex::Real>& attribute_parcel_amounts,
                      std::vector<amrex::Real>& proposed_state);

struct BinDistribution {
    int distribution_id{-1};
    int bin{-1};
    bool empty{true};
    bool snapped_to_edge{false};
    amrex::Real number{0.0};
    amrex::Real particle_mass{0.0};
    std::vector<amrex::Real> attribute_per_particle;
};

[[nodiscard]] BinDistributionStatus
build_bin_distribution (const SBMSchema& layout, int distribution_id, int bin,
                 const std::vector<amrex::Real>& stored_state,
                 BinDistribution& reconstruction);

struct IntervalTotals {
    amrex::Real number{0.0};
    amrex::Real water_content{0.0};
    std::vector<amrex::Real> companion_properties;
};

[[nodiscard]] bool
accumulate_range_moments (const BinDistribution& reconstruction,
                    amrex::Real lower, amrex::Real upper, bool closed_top,
                    IntervalTotals& integral);

[[nodiscard]] bool
apply_delta_to_candidate (const SBMSchema& layout,
                            const BinDistribution& reconstruction,
                            std::vector<amrex::Real>& proposed_state);

}

#endif
