#include "ATMSIM_SBMRebin.H"

#include <algorithm>
#include <utility>

namespace atmsim_sbm {

PopulationRebinView select_population_view (const SBMSchema& layout,
                                         const int distribution_id) noexcept
{
    const auto& pop_list = layout.pop_list();
    const auto found = std::find_if(pop_list.begin(), pop_list.end(),
        [distribution_id](const DistributionSchema& spectral_group) {
            return spectral_group.distribution_id == distribution_id;
        });
    if (found == pop_list.end()) return {};

    PopulationRebinView view;
    view.distribution_id = found->distribution_id;
    view.moment_scheme = found->moment_scheme;
    view.grid_coordinate = found->grid.grid_coordinate();
    view.edges = found->grid.edges().data();
    view.bin_anchors = found->grid.bin_anchors().data();
    view.nbins = found->grid.nbins();
    view.mass_start = found->mass_start;
    view.number_start = found->number_start;
    view.state_width = layout.ncomp();
    view.property_state_starts = found->property_state_starts.data();
    view.attribute_count = static_cast<int>(found->property_state_starts.size());
    if (!valid_population_rebin_context(view)) return {};
    return view;
}

ParcelApplicationResult
apply_parcel_routing (const SBMSchema& layout, const ParcelRoutingPlan& plan,
                      const std::vector<amrex::Real>& attribute_parcel_amounts,
                      std::vector<amrex::Real>& proposed_state)
{
    ParcelApplicationResult result;
    result.status = plan.status;
    if (plan.status != RebinStatus::Ok && plan.status != RebinStatus::NoLeftoverWater) {
        return result;
    }
    if (&attribute_parcel_amounts == &proposed_state) {
        result.status = RebinStatus::Invalid;
        return result;
    }
    const auto spectral_group = select_population_view(layout, plan.spectral_group.distribution_id);
    if (spectral_group.attribute_count >= 0) {
        result.leftover_attributes.resize(static_cast<std::size_t>(spectral_group.attribute_count),
                                          amrex::Real(0.0));
    }
    const auto core = apply_parcel_routing_core(
        spectral_group, plan,
        attribute_parcel_amounts.data(), static_cast<int>(attribute_parcel_amounts.size()),
        result.leftover_attributes.data(), static_cast<int>(result.leftover_attributes.size()),
        proposed_state.data(), static_cast<int>(proposed_state.size()));
    result.status = core.status;
    result.leftover_count = core.leftover_count;
    result.leftover_water_content = core.leftover_water_content;
    result.snapped_water_adjustment = core.snapped_water_adjustment;
    result.snapped_to_edge = core.snapped_to_edge;
    return result;
}

BinDistributionStatus
build_bin_distribution (const SBMSchema& layout, const int distribution_id, const int bin,
                 const std::vector<amrex::Real>& stored_state,
                 BinDistribution& reconstruction)
{
    const auto spectral_group = select_population_view(layout, distribution_id);
    std::vector<amrex::Real> properties(
        spectral_group.attribute_count >= 0 ? static_cast<std::size_t>(spectral_group.attribute_count) : 0u,
        amrex::Real(0.0));
    BinDistributionView view;
    const auto status = build_bin_distribution_core(
        spectral_group, bin, stored_state.data(), static_cast<int>(stored_state.size()),
        properties.data(), static_cast<int>(properties.size()), view);
    if (status == BinDistributionStatus::Invalid) return status;

    BinDistribution next;
    next.distribution_id = distribution_id;
    next.bin = bin;
    next.empty = view.empty;
    next.snapped_to_edge = view.snapped_to_edge;
    next.number = view.number;
    next.particle_mass = view.particle_mass;
    next.attribute_per_particle = std::move(properties);
    reconstruction = std::move(next);
    return status;
}

bool accumulate_range_moments (const BinDistribution& reconstruction,
                         const amrex::Real lower, const amrex::Real upper,
                         const bool closed_top, IntervalTotals& integral)
{
    std::vector<amrex::Real> properties(reconstruction.attribute_per_particle.size(),
                                        amrex::Real(0.0));
    BinDistributionView view;
    view.bin = reconstruction.bin;
    view.empty = reconstruction.empty;
    view.snapped_to_edge = reconstruction.snapped_to_edge;
    view.number = reconstruction.number;
    view.particle_mass = reconstruction.particle_mass;
    view.attribute_per_particle = reconstruction.attribute_per_particle.data();
    view.attribute_count = static_cast<int>(reconstruction.attribute_per_particle.size());
    IntervalTotalsCoreResult core;
    if (!accumulate_interval_core(view, lower, upper, closed_top,
                                 properties.data(), static_cast<int>(properties.size()), core)) {
        return false;
    }
    IntervalTotals next;
    next.number = core.number;
    next.water_content = core.water_content;
    next.companion_properties = std::move(properties);
    integral = std::move(next);
    return true;
}

bool apply_delta_to_candidate (const SBMSchema& layout,
                                 const BinDistribution& reconstruction,
                                 std::vector<amrex::Real>& proposed_state)
{
    const auto spectral_group = select_population_view(layout, reconstruction.distribution_id);
    BinDistributionView view;
    view.spectral_group = spectral_group;
    view.bin = reconstruction.bin;
    view.empty = reconstruction.empty;
    view.snapped_to_edge = reconstruction.snapped_to_edge;
    view.number = reconstruction.number;
    view.particle_mass = reconstruction.particle_mass;
    view.attribute_per_particle = reconstruction.attribute_per_particle.data();
    view.attribute_count = static_cast<int>(reconstruction.attribute_per_particle.size());
    return apply_delta_to_candidate_core(spectral_group, view, proposed_state.data(),
                                            static_cast<int>(proposed_state.size()));
}

}
