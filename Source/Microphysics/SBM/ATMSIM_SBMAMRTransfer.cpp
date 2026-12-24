#include "ATMSIM_SBMAMRTransfer.H"

#include "AncillaryState/ATMSIM_AuxiliaryMappedTransport.H"
#include "ATMSIM_SBMAMRTime.H"
#include "ATMSIM_SBMConstraintBundles.H"
#include "ATMSIM_SBMRebin.H"
#include "ATMSIM_SBMRestart.H"

#include <AMReX_Arena.H>
#include <AMReX_FillPatchUtil.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <sstream>
#include <utility>
#include <vector>

namespace atmsim_sbm {

void SBMTransferMemoryLedger::begin () noexcept
{
    start_bytes = static_cast<std::uint64_t>(amrex::TotalBytesAllocatedInFabs());
    high_water_bytes = start_bytes;
    shrink_collective_votes = 0;
    chunk_lead_components.clear();
}

void SBMTransferMemoryLedger::sample () noexcept
{
    high_water_bytes = std::max(high_water_bytes,
        static_cast<std::uint64_t>(amrex::TotalBytesAllocatedInFabs()));
}

namespace atmsim_detail_SBMAMRTransfer {

using amrex::MultiFab;
using amrex::Real;

bool all_ranks_agree (const bool rank_ok,
                          const std::string& local_failure_text,
                          const char* remote_failure_text,
                          std::string& diagnostic)
{
    int any_rank_bad = rank_ok ? 0 : 1;
    amrex::ParallelDescriptor::ReduceIntMax(any_rank_bad);
    if (any_rank_bad == 0) {
        diagnostic.clear();
        return true;
    }
    diagnostic = rank_ok || local_failure_text.empty()
                     ? remote_failure_text
                     : local_failure_text;
    return false;
}

bool check_view_structure (const SBMAMRLevelView& view,
                              const SBMSchema& layout, const char* label,
                              std::string& diagnostic)
{
    diagnostic.clear();
    if (view.spectrum == nullptr || view.dry_rho_field == nullptr ||
        view.mapped_weight == nullptr) {
        diagnostic = std::string(label) + " SBM transfer tuple is incomplete";
        return false;
    }
    if (!std::isfinite(view.spectrum_clock) ||
        !std::isfinite(view.dry_rho_clock) ||
        !std::isfinite(view.weight_clock) ||
        !clock_matches_exact(view.spectrum_clock, view.dry_rho_clock) ||
        !clock_matches_exact(view.spectrum_clock, view.weight_clock)) {
        diagnostic = std::string(label) +
                     " spectrum, dry-air density, and mapped measure times do not match";
        return false;
    }
    if (view.spectrum->nComp() != layout.ncomp() ||
        view.density_index < 0 ||
        view.density_index >= view.dry_rho_field->nComp() ||
        view.weight_component < 0 ||
        view.weight_component >= view.mapped_weight->nComp() ||
        !atmsim_ancillary::SameBoxLayout(*view.spectrum, *view.dry_rho_field) ||
        !atmsim_ancillary::SameBoxLayout(*view.spectrum, *view.mapped_weight)) {
        diagnostic = std::string(label) +
                     " spectrum, density, and measure have incompatible component or cell layouts";
        return false;
    }
    return true;
}

bool check_view_carriers (const SBMAMRLevelView& view, const char* label,
                             std::string& diagnostic)
{
    std::string density_report;
    std::string metric_diagnostic;
    const bool density_valid = atmsim_ancillary::CheckPositiveFiniteComponent(
        *view.dry_rho_field, view.density_index, density_report);
    const bool measure_valid = atmsim_ancillary::CheckPositiveFiniteComponent(
        *view.mapped_weight, view.weight_component, metric_diagnostic);
    if (!density_valid) {
        diagnostic = std::string(label) + " dry-air density: " + density_report;
        return false;
    }
    if (!measure_valid) {
        diagnostic = std::string(label) + " mapped measure: " + metric_diagnostic;
        return false;
    }
    diagnostic.clear();
    return true;
}

bool check_view_spectrum (const SBMAMRLevelView& view,
                             const SBMSchema& layout, const int level,
                             const SBMStateValidator* intake_gate,
                             const char* label, std::string& diagnostic)
{
    const bool is_feasible = intake_gate != nullptr
        ? intake_gate->is_feasible(*view.spectrum, level, diagnostic)
        : authoritative_state_acceptable(*view.spectrum, layout, level,
                                         &diagnostic);
    if (!is_feasible) {
        diagnostic = std::string(label) + " authoritative spectrum: " + diagnostic;
        return false;
    }
    diagnostic.clear();
    return true;
}

bool ratio_is_usable (const amrex::IntVect& ratio, std::string& diagnostic)
{
    for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
        if (ratio[direction] <= 0) {
            diagnostic = "SBM transfer refinement ratio must be positive in every direction";
            return false;
        }
    }
    return true;
}

bool build_mapped_chunk (const MultiFab& spectrum, const MultiFab& measure,
                        const int weight_component,
                        const std::vector<int>& components,
                        const amrex::Gpu::DeviceVector<int>& device_comp_list,
                        MultiFab& mapped, MultiFab& support, MultiFab& invalid)
{
    amrex::ignore_unused(components);
    const int ncomp = static_cast<int>(components.size());
    const int* device_comp_ptr = device_comp_list.data();
    for (amrex::MFIter mfi(spectrum, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box box = mfi.tilebox();
        const auto state = spectrum.const_array(mfi);
        const auto omega = measure.const_array(mfi);
        const auto output = mapped.array(mfi);
        const auto positive = support.array(mfi);
        const auto bad = invalid.array(mfi);
        amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            int cell_fault_flag = bad(i, j, k, 0) > Real(0.0) ? 1 : 0;
            const Real scale = omega(i, j, k, weight_component);
            for (int local = 0; local < ncomp; ++local) {
                const int component = device_comp_ptr[local];
                Real amount = Real(0.0);
                const auto status = rebin_detail::guarded_product(
                    scale, state(i, j, k, component), amount);
                output(i, j, k, local) = amount;
                positive(i, j, k, local) = amount > Real(0.0)
                    ? Real(1.0) : Real(0.0);
                if (status != rebin_detail::ProductOutcome::Ok) cell_fault_flag = 1;
            }
            bad(i, j, k, 0) = static_cast<Real>(cell_fault_flag);
        });
    }
    return true;
}

void store_coarsened_chunk (const MultiFab& mapped,
                             const MultiFab& coarse_positive_mask,
                             const MultiFab& measure,
                             const int weight_component,
                             const MultiFab& coverage,
                             const std::vector<int>& components,
                             const amrex::Gpu::DeviceVector<int>& device_comp_list,
                             MultiFab& candidate, MultiFab& dropped_mass,
                             MultiFab& invalid)
{
    const int ncomp = static_cast<int>(components.size());
    const int* device_comp_ptr = device_comp_list.data();
    for (amrex::MFIter mfi(candidate, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box box = mfi.tilebox();
        const auto amount = mapped.const_array(mfi);
        const auto support = coarse_positive_mask.const_array(mfi);
        const auto omega = measure.const_array(mfi);
        const auto mask = coverage.const_array(mfi);
        const auto output = candidate.array(mfi);
        const auto bad = invalid.array(mfi);
        const auto lost = dropped_mass.array(mfi);
        amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            if (mask(i, j, k, 0) <= Real(0.0)) return;
            int cell_fault_flag = bad(i, j, k, 0) > Real(0.0) ? 1 : 0;
            int cell_dropped_flag = lost(i, j, k, 0) > Real(0.0) ? 1 : 0;
            const Real scale = omega(i, j, k, weight_component);
            for (int local = 0; local < ncomp; ++local) {
                const int component = device_comp_ptr[local];
                const Real h = amount(i, j, k, local);
                if (support(i, j, k, local) > Real(0.0) && h == Real(0.0)) {
                    cell_dropped_flag = 1;
                }
                Real value = Real(0.0);
                const auto status = rebin_detail::guarded_quotient(h, scale, value);
                output(i, j, k, component) = value;
                if (status != rebin_detail::QuotientOutcome::Ok) cell_fault_flag = 1;
            }
            bad(i, j, k, 0) = static_cast<Real>(cell_fault_flag);
            lost(i, j, k, 0) = static_cast<Real>(cell_dropped_flag);
        });
    }
}

bool build_carrier_relative_chunk (
    const MultiFab& spectrum, const MultiFab& density,
    const int density_index, const std::vector<int>& components,
    const amrex::Gpu::DeviceVector<int>& device_comp_list,
    MultiFab& intensive, MultiFab& invalid, const MultiFab* live_mask_mf)
{
    const int ncomp = static_cast<int>(components.size());
    const int* device_comp_ptr = device_comp_list.data();
    const bool is_masked = live_mask_mf != nullptr;
    for (amrex::MFIter mfi(spectrum, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box box = mfi.tilebox();
        const auto state = spectrum.const_array(mfi);
        const auto rho = density.const_array(mfi);
        const auto output = intensive.array(mfi);
        const auto bad = invalid.array(mfi);
        const auto used = is_masked ? live_mask_mf->const_array(mfi)
                                   : amrex::Array4<const Real>{};
        amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            int cell_fault_flag = bad(i, j, k, 0) > Real(0.0) ? 1 : 0;
            const Real carrier_fields = rho(i, j, k, density_index);
            for (int local = 0; local < ncomp; ++local) {
                Real value = Real(0.0);
                const auto status = rebin_detail::guarded_quotient(
                    state(i, j, k, device_comp_ptr[local]), carrier_fields, value);
                output(i, j, k, local) = value;
                if (status != rebin_detail::QuotientOutcome::Ok) cell_fault_flag = 1;
            }
            if (is_masked && used(i, j, k, 0) <= Real(0.0)) cell_fault_flag = 0;
            bad(i, j, k, 0) = static_cast<Real>(cell_fault_flag);
        });
    }
    return true;
}

bool rebuild_carrier_relative_chunk (
    const MultiFab& intensive, const MultiFab& density,
    const int density_index, const MultiFab& measure,
    const int weight_component, const std::vector<int>& components,
    const amrex::Gpu::DeviceVector<int>& device_comp_list,
    MultiFab& candidate, MultiFab& invalid, const MultiFab* live_mask_mf)
{
    const int ncomp = static_cast<int>(components.size());
    const int* device_comp_ptr = device_comp_list.data();
    const bool is_masked = live_mask_mf != nullptr;
    for (amrex::MFIter mfi(candidate, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box box = mfi.tilebox();
        const auto z = intensive.const_array(mfi);
        const auto rho = density.const_array(mfi);
        const auto omega = measure.const_array(mfi);
        const auto output = candidate.array(mfi);
        const auto bad = invalid.array(mfi);
        const auto used = is_masked ? live_mask_mf->const_array(mfi)
                                   : amrex::Array4<const Real>{};
        amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            if (is_masked && used(i, j, k, 0) <= Real(0.0)) return;
            int cell_fault_flag = bad(i, j, k, 0) > Real(0.0) ? 1 : 0;
            const Real carrier_fields = rho(i, j, k, density_index);
            const Real scale = omega(i, j, k, weight_component);
            for (int local = 0; local < ncomp; ++local) {
                Real value = Real(0.0);
                Real amount = Real(0.0);
                const auto value_outcome = rebin_detail::guarded_product(
                    carrier_fields, z(i, j, k, local), value);
                const auto amount_outcome = rebin_detail::guarded_product(
                    scale, value, amount);
                output(i, j, k, device_comp_ptr[local]) = value;
                if (value_outcome != rebin_detail::ProductOutcome::Ok ||
                    amount_outcome != rebin_detail::ProductOutcome::Ok) {
                    cell_fault_flag = 1;
                }
            }
            bad(i, j, k, 0) = static_cast<Real>(cell_fault_flag);
        });
    }
    return true;
}

bool check_mapped_carrier_inventory (const SBMAMRLevelView& coarse,
                                        const SBMAMRLevelView& fine,
                                        const amrex::IntVect& ratio,
                                        SBMTransferMemoryLedger* memory_ledger,
                                        std::string& diagnostic,
                                        const MultiFab* refined_mask = nullptr)
{
    std::uint64_t fine_children_per_cell = 1;
    for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
        const auto factor = static_cast<std::uint64_t>(ratio[direction]);
        if (factor == 0 ||
            fine_children_per_cell > std::numeric_limits<std::uint64_t>::max() / factor) {
            return all_ranks_agree(false,
                "mapped carrier_fields refinement child count overranges",
                "mapped carrier_fields refinement child count is invalid on another MPI rank",
                diagnostic);
        }
        fine_children_per_cell *= factor;
    }
    const Real half_machine_eps = std::numeric_limits<Real>::epsilon() / Real(2.0);
    const Real fine_op_count = static_cast<Real>(fine_children_per_cell) + Real(3.0);
    const Real parent_op_count = Real(3.0);
    if (!std::isfinite(fine_op_count) || !(fine_op_count * half_machine_eps < Real(1.0)) ||
        !(parent_op_count * half_machine_eps < Real(1.0))) {
        diagnostic = "mapped carrier_fields roundoff envelope is not defined for this refinement ratio and precision";
        return all_ranks_agree(false, diagnostic,
            "mapped carrier_fields roundoff envelope is invalid on another MPI rank",
            diagnostic);
    }
    const Real fine_error_bound = fine_op_count * half_machine_eps /
                            (Real(1.0) - fine_op_count * half_machine_eps);
    const Real parent_error_bound = parent_op_count * half_machine_eps /
                              (Real(1.0) - parent_op_count * half_machine_eps);

    MultiFab fine_carrier_vals(fine.spectrum->boxArray(),
                          fine.spectrum->DistributionMap(), 1, 0);
    MultiFab fine_cover_mask;
    if (refined_mask == nullptr) {
        fine_cover_mask.define(fine.spectrum->boxArray(),
                             fine.spectrum->DistributionMap(), 1, 0);
        fine_cover_mask.setVal(Real(1.0));
    }
    const MultiFab& child_cover_mask =
        refined_mask != nullptr ? *refined_mask : fine_cover_mask;
    MultiFab coarse_carrier_mean(coarse.spectrum->boxArray(),
                            coarse.spectrum->DistributionMap(), 1, 0);
    MultiFab coarse_cover_frac(coarse.spectrum->boxArray(),
                             coarse.spectrum->DistributionMap(), 1, 0);
    MultiFab fine_fault_mask(fine.spectrum->boxArray(),
                          fine.spectrum->DistributionMap(), 1, 0);
    MultiFab coarse_fault_mask(coarse.spectrum->boxArray(),
                            coarse.spectrum->DistributionMap(), 1, 0);
    fine_fault_mask.setVal(Real(0.0));
    coarse_fault_mask.setVal(Real(0.0));
    if (memory_ledger != nullptr) memory_ledger->sample();

    for (amrex::MFIter mfi(*fine.spectrum, amrex::TilingIfNotGPU());
         mfi.isValid(); ++mfi) {
        const amrex::Box box = mfi.tilebox();
        const auto rho = fine.dry_rho_field->const_array(mfi);
        const auto omega = fine.mapped_weight->const_array(mfi);
        const auto checked = child_cover_mask.const_array(mfi);
        const auto output = fine_carrier_vals.array(mfi);
        const auto bad = fine_fault_mask.array(mfi);
        amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            Real product = Real(0.0);
            const auto status = rebin_detail::guarded_product(
                omega(i, j, k, fine.weight_component),
                rho(i, j, k, fine.density_index), product);
            output(i, j, k, 0) = product;
            bad(i, j, k, 0) =
                status == rebin_detail::ProductOutcome::Ok ||
                        checked(i, j, k, 0) <= Real(0.0)
                    ? Real(0.0) : Real(1.0);
        });
    }

    coarse_cover_frac.setVal(Real(0.0));
    amrex::average_down(child_cover_mask, coarse_cover_frac, 0, 1, ratio);
    coarse_carrier_mean.setVal(Real(0.0));
    amrex::average_down(fine_carrier_vals, coarse_carrier_mean, 0, 1, ratio);

    MultiFab carrier_residual(coarse.spectrum->boxArray(),
                           coarse.spectrum->DistributionMap(), 1, 0);
    MultiFab carrier_error_limit(coarse.spectrum->boxArray(),
                               coarse.spectrum->DistributionMap(), 1, 0);
    carrier_residual.setVal(Real(0.0));
    carrier_error_limit.setVal(Real(0.0));
    for (amrex::MFIter mfi(*coarse.spectrum, amrex::TilingIfNotGPU());
         mfi.isValid(); ++mfi) {
        const amrex::Box box = mfi.tilebox();
        const auto rho = coarse.dry_rho_field->const_array(mfi);
        const auto omega = coarse.mapped_weight->const_array(mfi);
        const auto fine_averaged_view = coarse_carrier_mean.const_array(mfi);
        const auto coverage = coarse_cover_frac.const_array(mfi);
        const auto bad = coarse_fault_mask.array(mfi);
        const auto error = carrier_residual.array(mfi);
        const auto tolerance = carrier_error_limit.array(mfi);
        amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            if (coverage(i, j, k, 0) <= Real(0.0)) return;
            Real coarse_carrier_product = Real(0.0);
            const auto status = rebin_detail::guarded_product(
                omega(i, j, k, coarse.weight_component),
                rho(i, j, k, coarse.density_index), coarse_carrier_product);
            const Real fine_value = fine_averaged_view(i, j, k, 0);
            const Real fine_bound_term = Real(1.0) * fine_error_bound;
            const Real parent_bound_term = Real(1.0) * parent_error_bound;
            const Real allowed =
                fine_bound_term * amrex::Math::abs(fine_value) /
                    (Real(1.0) - fine_bound_term) +
                parent_bound_term * amrex::Math::abs(coarse_carrier_product);
            const Real residual = amrex::Math::abs(fine_value - coarse_carrier_product);
            const bool finite = amrex::Math::isfinite(fine_value) &&
                                amrex::Math::isfinite(coarse_carrier_product) &&
                                amrex::Math::isfinite(allowed) &&
                                amrex::Math::isfinite(residual);
            error(i, j, k, 0) = finite ? residual : Real(0.0);
            tolerance(i, j, k, 0) = finite ? allowed : Real(0.0);
            bad(i, j, k, 0) =
                status == rebin_detail::ProductOutcome::Ok && finite &&
                        residual <= allowed
                    ? Real(0.0) : Real(1.0);
        });
    }

    const bool fine_products_valid = fine_fault_mask.max(0, 0, true) <= Real(0.0);
    const bool parent_identity_valid = coarse_fault_mask.max(0, 0, true) <= Real(0.0);
    const Real budget_residual_max = carrier_residual.max(0, 0, true);
    const Real max_error_limit = carrier_error_limit.max(0, 0, true);
    const bool rank_ok = fine_products_valid && parent_identity_valid;
    std::ostringstream local_failure_text;
    if (!fine_products_valid) {
        local_failure_text << "mapped dry-carrier_fields product is not representable";
    } else if (!parent_identity_valid) {
        local_failure_text << "mapped dry-carrier_fields child inventory differs from its parent beyond the operation-count rounding envelope"
                         << ": max_abs_residual="
                         << std::setprecision(std::numeric_limits<Real>::max_digits10)
                         << budget_residual_max << ", max_allowed_roundoff="
                         << max_error_limit << ", refinement_children="
                         << fine_children_per_cell << ", fine_error_bound=" << fine_error_bound
                         << ", parent_error_bound=" << parent_error_bound;
    }
    if (!all_ranks_agree(
            rank_ok,
            local_failure_text.str(),
            "mapped dry-carrier_fields child inventory differs on another MPI rank",
            diagnostic)) {
        return false;
    }
    diagnostic.clear();
    return true;
}

bool candidate_is_disjoint (const MultiFab& candidate,
                            const SBMAMRLevelView& view)
{
    using ByteSpan = std::pair<std::uintptr_t, std::uintptr_t>;
    const auto storage_spans = [] (const MultiFab& field) {
        std::vector<ByteSpan> ranges;
        ranges.reserve(static_cast<std::size_t>(field.size()));
        for (amrex::MFIter mfi(field); mfi.isValid(); ++mfi) {
            const auto& fab = field[mfi];
            const auto begin = reinterpret_cast<std::uintptr_t>(fab.dataPtr());
            const auto size = static_cast<std::uintptr_t>(fab.box().numPts()) *
                              static_cast<std::uintptr_t>(fab.nComp()) * sizeof(Real);
            ranges.emplace_back(begin, begin + size);
        }
        return ranges;
    };
    const auto candidate_spans = storage_spans(candidate);
    const auto overlaps = [&candidate, &candidate_spans, &storage_spans]
                          (const MultiFab& field) {
        if (&candidate == &field) { return true; }
        const auto field_spans = storage_spans(field);
        for (const auto& candidate_span : candidate_spans) {
            for (const auto& field_span : field_spans) {
                if (candidate_span.first < field_span.second &&
                    field_span.first < candidate_span.second) {
                    return true;
                }
            }
        }
        return false;
    };
    return view.spectrum != nullptr && view.dry_rho_field != nullptr &&
           view.mapped_weight != nullptr && !overlaps(*view.spectrum) &&
           !overlaps(*view.dry_rho_field) && !overlaps(*view.mapped_weight);
}

}
using namespace atmsim_detail_SBMAMRTransfer;

bool ApplyMappedSeamCorrectionChunk (
    MultiFab& private_trial, const MultiFab& reflux_increment,
    const MultiFab& mapped_weight, const MultiFab& shadowed_coarse_mask,
    const std::vector<int>& global_comp_ids, MultiFab& bad_cell_mask,
    std::string& diagnostic)
{
    diagnostic.clear();
    bool local_shape_valid = !global_comp_ids.empty() &&
        reflux_increment.nComp() >= static_cast<int>(global_comp_ids.size()) &&
        bad_cell_mask.nComp() == 1 && mapped_weight.nComp() > 0 &&
        shadowed_coarse_mask.nComp() == 1 &&
        private_trial.boxArray() == reflux_increment.boxArray() &&
        private_trial.boxArray() == mapped_weight.boxArray() &&
        private_trial.boxArray() == shadowed_coarse_mask.boxArray() &&
        private_trial.boxArray() == bad_cell_mask.boxArray() &&
        private_trial.DistributionMap() == reflux_increment.DistributionMap() &&
        private_trial.DistributionMap() == mapped_weight.DistributionMap() &&
        private_trial.DistributionMap() == shadowed_coarse_mask.DistributionMap() &&
        private_trial.DistributionMap() == bad_cell_mask.DistributionMap();
    for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
        local_shape_valid = local_shape_valid &&
            shadowed_coarse_mask.nGrowVect()[direction] >= 1;
    }
    for (const int component : global_comp_ids) {
        local_shape_valid = local_shape_valid && component >= 0 &&
            component < private_trial.nComp();
    }
    if (!all_ranks_agree(
            local_shape_valid,
            "localized SBM YA correction fields or component map are incompatible",
            "localized SBM YA correction fields are incompatible on another MPI rank",
            diagnostic)) {
        return false;
    }

    amrex::Gpu::DeviceVector<int> device_comp_list(global_comp_ids.size());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, global_comp_ids.begin(),
                     global_comp_ids.end(), device_comp_list.begin());
    const int* components = device_comp_list.data();
    const int global_comp_count = static_cast<int>(global_comp_ids.size());
    for (amrex::MFIter mfi(private_trial, amrex::TilingIfNotGPU());
         mfi.isValid(); ++mfi) {
        const amrex::Box box = mfi.tilebox();
        const auto values = private_trial.array(mfi);
        const auto delta = reflux_increment.const_array(mfi);
        const auto omega = mapped_weight.const_array(mfi);
        const auto mask_covered = shadowed_coarse_mask.const_array(mfi);
        const auto bad = bad_cell_mask.array(mfi);
        amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            int cell_fault_flag = bad(i, j, k, 0) > Real(0.0) ? 1 : 0;
            bool has_covered_face_adj = false;
            for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
                int lo_i = i, lo_j = j, lo_k = k;
                int hi_i = i, hi_j = j, hi_k = k;
                if (direction == 0) { --lo_i; ++hi_i; }
                if (direction == 1) { --lo_j; ++hi_j; }
                if (direction == 2) { --lo_k; ++hi_k; }
                has_covered_face_adj = has_covered_face_adj ||
                    mask_covered(lo_i, lo_j, lo_k, 0) > Real(0.5) ||
                    mask_covered(hi_i, hi_j, hi_k, 0) > Real(0.5);
            }
            const Real scale = omega(i, j, k, 0);
            for (int local = 0; local < global_comp_count; ++local) {
                const Real fixup_delta = delta(i, j, k, local);
                if (fixup_delta == Real(0.0)) continue;
                if (mask_covered(i, j, k, 0) > Real(0.5) ||
                    !has_covered_face_adj) {
                    cell_fault_flag = 1;
                    continue;
                }
                Real mapped_before = Real(0.0);
                const auto map_outcome = rebin_detail::guarded_product(
                    scale, values(i, j, k, components[local]), mapped_before);
                const Real mapped_updated = mapped_before + fixup_delta;
                Real physical_updated = Real(0.0);
                const auto quotient_outcome = rebin_detail::guarded_quotient(
                    mapped_updated, scale, physical_updated);
                if (map_outcome != rebin_detail::ProductOutcome::Ok ||
                    quotient_outcome != rebin_detail::QuotientOutcome::Ok ||
                    !amrex::Math::isfinite(fixup_delta) ||
                    !amrex::Math::isfinite(mapped_updated)) {
                    cell_fault_flag = 1;
                    continue;
                }
                values(i, j, k, components[local]) = physical_updated;
            }
            bad(i, j, k, 0) = static_cast<Real>(cell_fault_flag);
        });
    }
    return true;
}

bool MappedSeamCorrectionMaskIsValid (const MultiFab& bad_cell_mask,
                                        std::string& diagnostic)
{
    const bool rank_ok = bad_cell_mask.max(0, 0, true) <= Real(0.0);
    return all_ranks_agree(
        rank_ok,
        "YA reflux produced a correction outside the uncovered coarse/fine interface mask or its mapped update was unrepresentable",
        "YA reflux correction support or mapped update was invalid on another MPI rank",
        diagnostic);
}

static bool coarsen_mapped_spectrum_impl (
    const SBMSchema& layout, const SBMAMRLevelView& fine,
    const SBMAMRLevelView& coarse, const amrex::IntVect& ratio,
    const int coarse_level, MultiFab& coarse_trial,
    const bool candidate_is_exclusive, const int groups_per_chunk_cap,
    const bool backward_chunk_order, const SBMStateValidator* intake_gate,
    SBMTransferMemoryLedger* memory_ledger,
    const std::optional<double> cross_level_step_min,
    const MultiFab* shadowed_coarse_mask,
    std::string& diagnostic)
{
    diagnostic.clear();
    if (memory_ledger != nullptr) memory_ledger->begin();
    std::string ratio_report;
    const bool ratio_valid = ratio_is_usable(ratio, ratio_report);
    const bool has_coarse_index = coarse_level >= 0;
    std::string fine_structure_report;
    std::string coarse_structure_report;
    const bool fine_structure_valid = check_view_structure(
        fine, layout, "fine", fine_structure_report);
    const bool coarse_structure_valid = check_view_structure(
        coarse, layout, "coarse", coarse_structure_report);
    const bool times_match = cross_level_step_min.has_value()
        ? sem_time_match(fine.spectrum_clock, coarse.spectrum_clock,
                                *cross_level_step_min)
        : clock_matches_exact(fine.spectrum_clock,
                                      coarse.spectrum_clock);
    const bool fine_boxes_align =
        ratio_valid && fine_structure_valid &&
        fine.spectrum->boxArray().coarsenable(ratio);
    const bool local_structure_valid = ratio_valid && has_coarse_index && fine_structure_valid &&
                                    coarse_structure_valid && times_match &&
                                    fine_boxes_align;
    const std::string structure_report =
        !ratio_valid ? ratio_report
        : !has_coarse_index ? "restriction coarse level must be nonnegative"
        : !fine_structure_valid ? fine_structure_report
        : !coarse_structure_valid ? coarse_structure_report
        : !times_match ? "restriction requires fine and coarse state tuples at the same semantic time"
        : !fine_boxes_align
              ? "restriction fine BoxArray is not coarsenable by the refinement ratio; fine boxes must align to complete coarse cells"
                     : std::string{};
    if (!all_ranks_agree(
            local_structure_valid, structure_report,
            "SBM restriction input tuple is invalid on another MPI rank",
            diagnostic)) {
        return false;
    }

    const bool candidate_shape_valid =
        coarse_trial.nComp() == layout.ncomp() &&
        atmsim_ancillary::SameBoxLayout(coarse_trial, *coarse.spectrum);
    const bool cover_shape_valid = shadowed_coarse_mask == nullptr ||
        (shadowed_coarse_mask->nComp() >= 1 &&
         shadowed_coarse_mask->boxArray() == coarse.spectrum->boxArray() &&
         shadowed_coarse_mask->DistributionMap() ==
             coarse.spectrum->DistributionMap());
    const bool disjoint_from_fine = candidate_is_disjoint(coarse_trial, fine);
    const bool disjoint_from_coarse = candidate_is_disjoint(coarse_trial, coarse);
    const bool local_candidate_valid = candidate_shape_valid && cover_shape_valid &&
                                    disjoint_from_fine && disjoint_from_coarse;
    if (!all_ranks_agree(
            local_candidate_valid,
            "restriction candidate must be separate from both input tuples and match the coarse SBM layout, as must any covered-parent mask",
            "SBM restriction candidate aliases an input on another MPI rank",
            diagnostic)) {
        return false;
    }

    std::string fine_carrier_report;
    std::string coarse_carrier_report;
    const bool fine_carriers_valid = check_view_carriers(
        fine, "fine", fine_carrier_report);
    const bool coarse_carriers_valid = check_view_carriers(
        coarse, "coarse", coarse_carrier_report);
    std::string fine_spectrum_report;
    std::string coarse_spectrum_report;
    const bool fine_spectrum_valid = check_view_spectrum(
        fine, layout, coarse_level + 1, intake_gate, "fine",
        fine_spectrum_report);
    const bool coarse_spectrum_valid = check_view_spectrum(
        coarse, layout, coarse_level, intake_gate, "coarse",
        coarse_spectrum_report);
    const bool local_sources_valid = fine_carriers_valid && coarse_carriers_valid &&
                                  fine_spectrum_valid && coarse_spectrum_valid;
    const std::string source_report =
        !fine_carriers_valid ? fine_carrier_report
        : !coarse_carriers_valid ? coarse_carrier_report
        : !fine_spectrum_valid ? fine_spectrum_report
        : !coarse_spectrum_valid ? coarse_spectrum_report
                              : std::string{};
    if (!all_ranks_agree(
            local_sources_valid, source_report,
            "SBM restriction source is inadmissible on another MPI rank",
            diagnostic)) {
        return false;
    }

    if (groups_per_chunk_cap <= 0) {
        diagnostic = "SBM restriction chunk group limit must be positive";
        return all_ranks_agree(false, diagnostic,
            "SBM restriction chunk group limit is invalid on another MPI rank",
            diagnostic);
    }
    const auto chunks = plan_constraint_closure_chunks(
        layout, groups_per_chunk_cap);
    int widest_chunk_span = 0;
    for (std::size_t pass = 0; pass < chunks.size(); ++pass) {
        const std::size_t chunk_slot = backward_chunk_order
            ? chunks.size() - 1U - pass : pass;
        const auto& chunk = chunks[chunk_slot];
        widest_chunk_span = std::max(
            widest_chunk_span, static_cast<int>(chunk.components.size()));
    }
    if (!all_ranks_agree(
            widest_chunk_span > 0,
            "SBM restriction layout has no complete semantic component groups",
            "SBM restriction layout has no complete semantic component groups on another MPI rank",
            diagnostic)) {
        return false;
    }

    MultiFab fine_mapped_chunk(fine.spectrum->boxArray(),
                          fine.spectrum->DistributionMap(),
                          widest_chunk_span, 0);
    MultiFab fine_positive_chunk(fine.spectrum->boxArray(),
                                fine.spectrum->DistributionMap(),
                                widest_chunk_span, 0);
    MultiFab coarse_mapped_chunk(coarse.spectrum->boxArray(),
                            coarse.spectrum->DistributionMap(),
                            widest_chunk_span, 0);
    MultiFab coarse_positive_chunk(coarse.spectrum->boxArray(),
                                  coarse.spectrum->DistributionMap(),
                                  widest_chunk_span, 0);
    MultiFab fine_cover_mask;
    MultiFab coarse_cover_buffer;
    if (shadowed_coarse_mask == nullptr) {
        fine_cover_mask.define(fine.spectrum->boxArray(),
                             fine.spectrum->DistributionMap(), 1, 0);
        coarse_cover_buffer.define(coarse.spectrum->boxArray(),
                                       coarse.spectrum->DistributionMap(), 1, 0);
    }
    MultiFab dropped_positive_mass(coarse.spectrum->boxArray(),
                                   coarse.spectrum->DistributionMap(), 1, 0);
    MultiFab fine_fault_mask(fine.spectrum->boxArray(),
                          fine.spectrum->DistributionMap(), 1, 0);
    MultiFab coarse_fault_mask(coarse.spectrum->boxArray(),
                            coarse.spectrum->DistributionMap(), 1, 0);
    MultiFab owned_candidate_buffer;
    MultiFab* work = &coarse_trial;
    if (!candidate_is_exclusive) {
        owned_candidate_buffer.define(coarse.spectrum->boxArray(),
                                       coarse.spectrum->DistributionMap(),
                                       layout.ncomp(), 0);
        work = &owned_candidate_buffer;
    }
    if (memory_ledger != nullptr) memory_ledger->sample();
    MultiFab::Copy(*work, *coarse.spectrum, 0, 0, layout.ncomp(), 0);
    fine_fault_mask.setVal(Real(0.0));
    coarse_fault_mask.setVal(Real(0.0));
    dropped_positive_mass.setVal(Real(0.0));
    if (shadowed_coarse_mask == nullptr) {
        fine_cover_mask.setVal(Real(1.0));
        coarse_cover_buffer.setVal(Real(0.0));
        amrex::average_down(fine_cover_mask, coarse_cover_buffer, 0, 1, ratio);
    }
    const MultiFab& coarse_cover_frac = shadowed_coarse_mask != nullptr
        ? *shadowed_coarse_mask : coarse_cover_buffer;
    amrex::Gpu::DeviceVector<int> device_comp_list(
        static_cast<std::size_t>(widest_chunk_span));
    for (std::size_t pass = 0; pass < chunks.size(); ++pass) {
        const std::size_t chunk_slot = backward_chunk_order
            ? chunks.size() - 1U - pass : pass;
        const auto& chunk = chunks[chunk_slot];
        if (memory_ledger != nullptr && !chunk.components.empty()) {
            memory_ledger->chunk_lead_components.push_back(
                chunk.components.front());
        }
        const int chunk_comp_count = static_cast<int>(chunk.components.size());
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, chunk.components.begin(),
                         chunk.components.end(), device_comp_list.begin());
        build_mapped_chunk(*fine.spectrum, *fine.mapped_weight,
                          fine.weight_component, chunk.components,
                          device_comp_list, fine_mapped_chunk,
                          fine_positive_chunk, fine_fault_mask);
        amrex::average_down(fine_mapped_chunk, coarse_mapped_chunk, 0,
                            chunk_comp_count, ratio);
        amrex::average_down(fine_positive_chunk, coarse_positive_chunk, 0,
                            chunk_comp_count, ratio);
        store_coarsened_chunk(coarse_mapped_chunk, coarse_positive_chunk,
                               *coarse.mapped_weight,
                               coarse.weight_component, coarse_cover_frac,
                               chunk.components, device_comp_list, *work,
                               dropped_positive_mass, coarse_fault_mask);
    }

    const bool fine_mapped_valid = fine_fault_mask.max(0, 0, true) <= Real(0.0);
    const bool coarse_recovery_valid =
        coarse_fault_mask.max(0, 0, true) <= Real(0.0);
    const bool positive_mass_kept =
        dropped_positive_mass.max(0, 0, true) <= Real(0.0);
    const bool local_positive_mass_kept = fine_mapped_valid &&
                                         coarse_recovery_valid &&
                                         positive_mass_kept;
    const std::string local_transfer_report =
        !fine_mapped_valid
            ? "forming fine mapped amount H=omega*U overranged or underranged"
        : !coarse_recovery_valid
            ? "recovering coarse spectrum U=H/omega overranged or underranged"
        : !positive_mass_kept
            ? "restriction averaging underflow erased positive mapped support to zero"
            : std::string{};
    if (memory_ledger != nullptr) {
        ++memory_ledger->shrink_collective_votes;
    }
    if (!all_ranks_agree(local_positive_mass_kept,
                             local_transfer_report,
                             "mapped restriction overranged, underranged, or erased positive support on another MPI rank",
                             diagnostic)) {
        return false;
    }

    std::string candidate_admission_report;
    const bool candidate_accepted = intake_gate != nullptr
        ? intake_gate->is_feasible(*work, coarse_level,
                                candidate_admission_report)
        : authoritative_state_acceptable(*work, layout, coarse_level,
                                         &candidate_admission_report);
    const bool local_candidate_accepted = candidate_accepted;
    const std::string candidate_report = !candidate_accepted
        ? "restricted SBM candidate is inadmissible: " +
              candidate_admission_report
        : std::string{};
    if (!all_ranks_agree(
            local_candidate_accepted, candidate_report,
            "restricted SBM candidate is inadmissible on another MPI rank",
            diagnostic)) {
        return false;
    }
    if (!candidate_is_exclusive) {
        MultiFab::Copy(coarse_trial, *work, 0, 0, layout.ncomp(), 0);
    }
    return true;
}

bool CoarsenMappedSpectrum (const SBMSchema& layout,
                             const SBMAMRLevelView& fine,
                             const SBMAMRLevelView& coarse,
                             const amrex::IntVect& ratio,
                             const int coarse_level,
                             MultiFab& coarse_trial,
                             std::string& diagnostic,
                             const int groups_per_chunk_cap,
                             const bool backward_chunk_order,
                             const SBMStateValidator* intake_gate,
                             SBMTransferMemoryLedger* memory_ledger,
                             const std::optional<double> cross_level_step_min)
{
    return coarsen_mapped_spectrum_impl(layout, fine, coarse, ratio,
                                         coarse_level, coarse_trial, false,
                                         groups_per_chunk_cap,
                                         backward_chunk_order, intake_gate,
                                         memory_ledger,
                                         cross_level_step_min, nullptr,
                                         diagnostic);
}

bool CoarsenMappedSpectrumExclusive (const SBMSchema& layout,
                                    const SBMAMRLevelView& fine,
                                    const SBMAMRLevelView& coarse,
                                    const amrex::IntVect& ratio,
                                    const int coarse_level,
                                    MultiFab& private_trial,
                                    std::string& diagnostic,
                                    const int groups_per_chunk_cap,
                                    const bool backward_chunk_order,
                                    const SBMStateValidator* intake_gate,
                                    SBMTransferMemoryLedger* memory_ledger,
                                    const std::optional<double> cross_level_step_min,
                                    const MultiFab* shadowed_coarse_mask)
{
    return coarsen_mapped_spectrum_impl(layout, fine, coarse, ratio,
                                         coarse_level, private_trial, true,
                                         groups_per_chunk_cap,
                                         backward_chunk_order, intake_gate,
                                         memory_ledger,
                                         cross_level_step_min,
                                         shadowed_coarse_mask, diagnostic);
}

static bool refine_carrier_relative_chunks (
    const SBMSchema& layout, const SBMAMRLevelView& coarse,
    const SBMAMRLevelView& fine_bin_target,
    const amrex::Geometry& parent_geometry,
    const amrex::Geometry& fine_grid,
    const amrex::IntVect& ratio, MultiFab& work,
    const int groups_per_chunk_cap, const bool backward_chunk_order,
    SBMTransferMemoryLedger* memory_ledger,
    std::string& diagnostic,
    const MultiFab* refined_mask = nullptr)
{
    if (groups_per_chunk_cap <= 0) {
        diagnostic = "SBM prolongation chunk group limit must be positive";
        return all_ranks_agree(false, diagnostic,
            "SBM prolongation chunk group limit is invalid on another MPI rank",
            diagnostic);
    }
    const auto chunks = plan_constraint_closure_chunks(
        layout, groups_per_chunk_cap);
    int widest_chunk_span = 0;
    for (const auto& chunk : chunks) {
        widest_chunk_span = std::max(
            widest_chunk_span, static_cast<int>(chunk.components.size()));
    }
    if (!all_ranks_agree(
            widest_chunk_span > 0,
            "SBM prolongation layout has no complete semantic component groups",
            "SBM prolongation layout has no complete semantic component groups on another MPI rank",
            diagnostic)) {
        return false;
    }

    MultiFab coarse_relative_chunk(coarse.spectrum->boxArray(),
                            coarse.spectrum->DistributionMap(),
                            widest_chunk_span, 0);
    MultiFab fine_relative_chunk(work.boxArray(), work.DistributionMap(),
                          widest_chunk_span, 0);
    MultiFab coarse_fault_mask(coarse.spectrum->boxArray(),
                            coarse.spectrum->DistributionMap(), 1, 0);
    MultiFab fine_fault_mask(work.boxArray(), work.DistributionMap(), 1, 0);
    coarse_fault_mask.setVal(Real(0.0));
    fine_fault_mask.setVal(Real(0.0));
    MultiFab parent_cover_mask;
    if (refined_mask != nullptr) {
        parent_cover_mask.define(coarse.spectrum->boxArray(),
                           coarse.spectrum->DistributionMap(), 1, 0);
        parent_cover_mask.setVal(Real(0.0));
        amrex::average_down(*refined_mask, parent_cover_mask, 0, 1, ratio);
    }
    if (memory_ledger != nullptr) memory_ledger->sample();

    amrex::Gpu::DeviceVector<int> device_comp_list(
        static_cast<std::size_t>(widest_chunk_span));
    amrex::PhysBCFunctNoOp noop_phys_bc;
    for (std::size_t pass = 0; pass < chunks.size(); ++pass) {
        const std::size_t chunk_slot = backward_chunk_order
            ? chunks.size() - 1U - pass : pass;
        const auto& chunk = chunks[chunk_slot];
        if (memory_ledger != nullptr && !chunk.components.empty()) {
            memory_ledger->chunk_lead_components.push_back(
                chunk.components.front());
        }
        const int chunk_comp_count = static_cast<int>(chunk.components.size());
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, chunk.components.begin(),
                         chunk.components.end(), device_comp_list.begin());
        build_carrier_relative_chunk(
            *coarse.spectrum, *coarse.dry_rho_field,
            coarse.density_index, chunk.components, device_comp_list,
            coarse_relative_chunk, coarse_fault_mask,
            refined_mask != nullptr ? &parent_cover_mask : nullptr);

        amrex::Vector<amrex::BCRec> bcs(
            static_cast<std::size_t>(chunk_comp_count));
        for (auto& bc : bcs) {
            for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
                const int type = fine_grid.isPeriodic(direction)
                    ? amrex::BCType::int_dir : amrex::BCType::foextrap;
                bc.setLo(direction, type);
                bc.setHi(direction, type);
            }
        }
        amrex::InterpFromCoarseLevel(
            fine_relative_chunk, amrex::IntVect(0),
            static_cast<Real>(coarse.spectrum_clock), coarse_relative_chunk, 0, 0,
            chunk_comp_count, parent_geometry, fine_grid,
            noop_phys_bc, 0, noop_phys_bc, 0, ratio,
            &amrex::pc_interp, bcs, 0);
        rebuild_carrier_relative_chunk(
            fine_relative_chunk, *fine_bin_target.dry_rho_field,
            fine_bin_target.density_index, *fine_bin_target.mapped_weight,
            fine_bin_target.weight_component, chunk.components, device_comp_list,
            work, fine_fault_mask, refined_mask);
    }

    const bool rebuilt_valid =
        coarse_fault_mask.max(0, 0, true) <= Real(0.0) &&
        fine_fault_mask.max(0, 0, true) <= Real(0.0);
    return all_ranks_agree(
        rebuilt_valid,
        "forming or reconstructing a chunked carrier_fields-relative SBM state overranged or underranged",
        "forming or reconstructing a chunked carrier_fields-relative SBM state failed on another MPI rank",
        diagnostic);
}

static bool refine_carrier_relative_spectrum_impl (
    const SBMSchema& layout, const SBMAMRLevelView& coarse,
    const SBMAMRLevelView& fine_bin_target,
    const amrex::Geometry& parent_geometry,
    const amrex::Geometry& fine_grid,
    const amrex::IntVect& ratio, const int fine_level,
    MultiFab& fine_trial, const bool candidate_is_exclusive,
    const int groups_per_chunk_cap, const bool backward_chunk_order,
    const SBMStateValidator* intake_gate,
    SBMTransferMemoryLedger* memory_ledger,
    std::string& diagnostic)
{
    diagnostic.clear();
    if (memory_ledger != nullptr) memory_ledger->begin();
    std::string ratio_report;
    const bool ratio_valid = ratio_is_usable(ratio, ratio_report);
    const bool has_coarse_index = fine_level > 0;

    std::string coarse_structure_report;
    std::string fine_structure_report;
    const bool coarse_structure_valid = check_view_structure(
        coarse, layout, "coarse", coarse_structure_report);
    const bool fine_structure_valid = check_view_structure(
        fine_bin_target, layout, "fine target", fine_structure_report);
    const bool times_match = clock_matches_exact(coarse.spectrum_clock,
                                                        fine_bin_target.spectrum_clock);
    const bool local_structure_valid = ratio_valid && has_coarse_index && coarse_structure_valid &&
                                    fine_structure_valid && times_match;
    const std::string structure_report =
        !ratio_valid ? ratio_report
        : !has_coarse_index ? "prolongation fine level must be greater than zero"
        : !coarse_structure_valid ? coarse_structure_report
        : !fine_structure_valid ? fine_structure_report
        : !times_match ? "prolongation requires same-time source and target tuples"
                     : std::string{};
    if (!all_ranks_agree(
            local_structure_valid, structure_report,
            "SBM prolongation input tuple is invalid on another MPI rank",
            diagnostic)) {
        return false;
    }

    const bool candidate_shape_valid =
        fine_trial.nComp() == layout.ncomp() &&
        atmsim_ancillary::SameBoxLayout(fine_trial, *fine_bin_target.spectrum);
    const bool disjoint_from_coarse = candidate_is_disjoint(fine_trial, coarse);
    const bool disjoint_from_fine_target =
        candidate_is_disjoint(fine_trial, fine_bin_target);
    bool local_candidate_valid = candidate_shape_valid && disjoint_from_coarse &&
                              disjoint_from_fine_target;
    std::string local_candidate_report =
        "prolongation candidate must be separate from both input tuples and match the fine SBM layout";
    if (local_candidate_valid) {
        for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
            if (parent_geometry.isPeriodic(direction) !=
                fine_grid.isPeriodic(direction)) {
                local_candidate_valid = false;
                local_candidate_report =
                    "carrier_fields-relative prolongation requires matching coarse and "
                    "fine periodicity";
                break;
            }
        }
    }
    if (local_candidate_valid) {
        amrex::Box coarse_domain_at_fine_res = parent_geometry.Domain();
        coarse_domain_at_fine_res.refine(ratio);
        if (coarse_domain_at_fine_res != fine_grid.Domain()) {
            local_candidate_valid = false;
            local_candidate_report =
                "prolongation refinement ratio does not map the coarse domain "
                "to the fine domain";
        }
    }
    if (!all_ranks_agree(
            local_candidate_valid, local_candidate_report,
            "SBM prolongation candidate or geometry is invalid on another MPI rank",
            diagnostic)) {
        return false;
    }

    std::string coarse_carrier_report;
    std::string fine_carrier_report;
    const bool coarse_carriers_valid = check_view_carriers(
        coarse, "coarse", coarse_carrier_report);
    const bool fine_carriers_valid = check_view_carriers(
        fine_bin_target, "fine target", fine_carrier_report);
    std::string coarse_spectrum_report;
    const bool coarse_spectrum_valid = check_view_spectrum(
        coarse, layout, fine_level - 1, intake_gate, "coarse",
        coarse_spectrum_report);
    const bool local_sources_valid = coarse_carriers_valid && fine_carriers_valid &&
                                  coarse_spectrum_valid;
    const std::string source_report =
        !coarse_carriers_valid ? coarse_carrier_report
        : !fine_carriers_valid ? fine_carrier_report
        : !coarse_spectrum_valid ? coarse_spectrum_report
                              : std::string{};
    if (!all_ranks_agree(
            local_sources_valid, source_report,
            "SBM prolongation source is inadmissible on another MPI rank",
            diagnostic)) {
        return false;
    }

    if (!check_mapped_carrier_inventory(coarse, fine_bin_target, ratio,
                                           memory_ledger,
                                           diagnostic)) {
        return false;
    }

    MultiFab private_trial;
    MultiFab* work = &fine_trial;
    if (!candidate_is_exclusive) {
        private_trial.define(fine_bin_target.spectrum->boxArray(),
                                 fine_bin_target.spectrum->DistributionMap(),
                                 layout.ncomp(), 0);
        work = &private_trial;
    }
    if (!refine_carrier_relative_chunks(
            layout, coarse, fine_bin_target, parent_geometry, fine_grid,
            ratio, *work, groups_per_chunk_cap, backward_chunk_order,
            memory_ledger, diagnostic)) {
        return false;
    }

    std::string candidate_admission_report;
    const bool candidate_accepted = intake_gate != nullptr
        ? intake_gate->is_feasible(*work, fine_level,
                                candidate_admission_report)
        : authoritative_state_acceptable(*work, layout, fine_level,
                                         &candidate_admission_report);
    const bool local_candidate_accepted = candidate_accepted;
    const std::string candidate_report = !candidate_accepted
        ? "prolong_count SBM candidate is inadmissible: " +
              candidate_admission_report
        : std::string{};
    if (!all_ranks_agree(
            local_candidate_accepted, candidate_report,
            "prolong_count SBM candidate is inadmissible on another MPI rank",
            diagnostic)) {
        return false;
    }
    if (!candidate_is_exclusive) {
        MultiFab::Copy(fine_trial, *work, 0, 0, layout.ncomp(), 0);
    }
    return true;
}

bool RefineCarrierRelativeSpectrum (const SBMSchema& layout,
                                     const SBMAMRLevelView& coarse,
                                     const SBMAMRLevelView& fine_bin_target,
                                     const amrex::Geometry& parent_geometry,
                                     const amrex::Geometry& fine_grid,
                                     const amrex::IntVect& ratio,
                                     const int fine_level,
                                     MultiFab& fine_trial,
                                     std::string& diagnostic,
                                     const int groups_per_chunk_cap,
                                     const bool backward_chunk_order,
                                     const SBMStateValidator* intake_gate,
                                     SBMTransferMemoryLedger* memory_ledger)
{
    return refine_carrier_relative_spectrum_impl(
        layout, coarse, fine_bin_target, parent_geometry, fine_grid, ratio,
        fine_level, fine_trial, false, groups_per_chunk_cap,
        backward_chunk_order, intake_gate, memory_ledger, diagnostic);
}

bool RefineCarrierRelativeSpectrumExclusive (
    const SBMSchema& layout, const SBMAMRLevelView& coarse,
    const SBMAMRLevelView& fine_bin_target,
    const amrex::Geometry& parent_geometry,
    const amrex::Geometry& fine_grid,
    const amrex::IntVect& ratio, const int fine_level,
    MultiFab& private_trial, std::string& diagnostic,
    const int groups_per_chunk_cap, const bool backward_chunk_order,
    const SBMStateValidator* intake_gate,
    SBMTransferMemoryLedger* memory_ledger)
{
    return refine_carrier_relative_spectrum_impl(
        layout, coarse, fine_bin_target, parent_geometry, fine_grid, ratio,
        fine_level, private_trial, true, groups_per_chunk_cap,
        backward_chunk_order, intake_gate, memory_ledger, diagnostic);
}

SBMRegridTally TallyReboxCells (const amrex::BoxArray& prior_grids,
                                      const amrex::BoxArray& new_grids)
{
    SBMRegridTally counts;
    counts.cells = new_grids.numPts();
    for (int box = 0; !prior_grids.empty() && box < new_grids.size(); ++box) {
        for (const auto& overlap : prior_grids.intersections(new_grids[box])) {
            counts.retained += overlap.second.numPts();
        }
    }
    counts.prolong_count = counts.cells - counts.retained;
    counts.released = prior_grids.numPts() - counts.retained;
    return counts;
}

bool RemapReboxedSpectrumExclusive (
    const SBMSchema& layout, const SBMAMRLevelView& coarse,
    const MultiFab& kept_spectrum,
    const MultiFab& fine_dry_rho, const int density_index,
    const MultiFab& fine_cell_weight, const int weight_component,
    const double logical_stamp,
    const amrex::Geometry& parent_geometry,
    const amrex::Geometry& fine_grid,
    const amrex::IntVect& ratio, const int fine_level,
    MultiFab& private_trial, std::string& diagnostic,
    const int groups_per_chunk_cap,
    const SBMStateValidator* coarse_gate,
    const SBMStateValidator* fine_gate,
    SBMTransferMemoryLedger* memory_ledger)
{
    diagnostic.clear();
    if (memory_ledger != nullptr) memory_ledger->begin();
    const SBMAMRLevelView fine_bin_target{
        &private_trial, logical_stamp, &fine_dry_rho, density_index,
        logical_stamp, &fine_cell_weight, weight_component, logical_stamp};
    const SBMAMRLevelView retained{
        &kept_spectrum, logical_stamp, &fine_dry_rho, density_index,
        logical_stamp, &fine_cell_weight, weight_component, logical_stamp};

    std::string ratio_report;
    const bool ratio_valid = ratio_is_usable(ratio, ratio_report);
    const bool has_coarse_index = fine_level > 0;
    std::string coarse_structure_report;
    std::string fine_structure_report;
    const bool coarse_structure_valid = check_view_structure(
        coarse, layout, "coarse", coarse_structure_report);
    const bool fine_structure_valid = check_view_structure(
        fine_bin_target, layout, "regrid target", fine_structure_report);
    const bool times_match = clock_matches_exact(coarse.spectrum_clock,
                                                        logical_stamp);
    const bool kept_spectrum_valid = kept_spectrum.ok() &&
                             kept_spectrum.nComp() == layout.ncomp();
    const bool local_structure_valid = ratio_valid && has_coarse_index && coarse_structure_valid &&
                                    fine_structure_valid && times_match && kept_spectrum_valid;
    const std::string structure_report =
        !ratio_valid ? ratio_report
        : !has_coarse_index ? "regrid fine level must be greater than zero"
        : !coarse_structure_valid ? coarse_structure_report
        : !fine_structure_valid ? fine_structure_report
        : !times_match ? "regrid requires same-time coarse and fine tuples"
        : !kept_spectrum_valid ? "retained regrid spectrum does not match the SBM layout"
                       : std::string{};
    if (!all_ranks_agree(
            local_structure_valid, structure_report,
            "SBM regrid input tuple is invalid on another MPI rank",
            diagnostic)) {
        return false;
    }

    bool local_candidate_valid = candidate_is_disjoint(private_trial, coarse) &&
                              candidate_is_disjoint(private_trial, retained);
    std::string local_candidate_report =
        "regrid candidate must be separate from the coarse, retained, and carrier_fields inputs";
    if (local_candidate_valid) {
        for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
            if (parent_geometry.isPeriodic(direction) !=
                fine_grid.isPeriodic(direction)) {
                local_candidate_valid = false;
                local_candidate_report =
                    "carrier_fields-relative regrid requires matching coarse and fine "
                    "periodicity";
                break;
            }
        }
    }
    if (local_candidate_valid) {
        amrex::Box coarse_domain_at_fine_res = parent_geometry.Domain();
        coarse_domain_at_fine_res.refine(ratio);
        if (coarse_domain_at_fine_res != fine_grid.Domain() ||
            (!kept_spectrum.boxArray().empty() &&
             !fine_grid.Domain().contains(
                 kept_spectrum.boxArray().minimalBox()))) {
            local_candidate_valid = false;
            local_candidate_report =
                "regrid refinement ratio or retained grids do not match the fine domain";
        }
    }
    if (!all_ranks_agree(
            local_candidate_valid, local_candidate_report,
            "SBM regrid candidate or geometry is invalid on another MPI rank",
            diagnostic)) {
        return false;
    }

    std::string coarse_carrier_report;
    std::string fine_carrier_report;
    const bool coarse_carriers_valid = check_view_carriers(
        coarse, "coarse", coarse_carrier_report);
    const bool fine_carriers_valid = check_view_carriers(
        fine_bin_target, "regrid target", fine_carrier_report);
    std::string coarse_spectrum_report;
    const bool coarse_spectrum_valid = check_view_spectrum(
        coarse, layout, fine_level - 1, coarse_gate, "coarse",
        coarse_spectrum_report);
    const bool local_sources_valid = coarse_carriers_valid && fine_carriers_valid &&
                                  coarse_spectrum_valid;
    const std::string source_report =
        !coarse_carriers_valid ? coarse_carrier_report
        : !fine_carriers_valid ? fine_carrier_report
        : !coarse_spectrum_valid ? coarse_spectrum_report
                              : std::string{};
    if (!all_ranks_agree(
            local_sources_valid, source_report,
            "SBM regrid source is inadmissible on another MPI rank",
            diagnostic)) {
        return false;
    }

    MultiFab refined_mask(private_trial.boxArray(),
                            private_trial.DistributionMap(), 1, 0);
    refined_mask.setVal(Real(1.0));
    const amrex::BoxArray& kept_grids = kept_spectrum.boxArray();
    if (!kept_grids.empty()) {
        for (amrex::MFIter mfi(refined_mask); mfi.isValid(); ++mfi) {
            const auto mask = refined_mask.array(mfi);
            for (const auto& overlap : kept_grids.intersections(mfi.validbox())) {
                amrex::ParallelFor(overlap.second,
                    [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                        mask(i, j, k, 0) = Real(0.0);
                    });
            }
        }
    }
    if (!check_mapped_carrier_inventory(coarse, fine_bin_target, ratio,
                                           memory_ledger, diagnostic,
                                           &refined_mask)) {
        return false;
    }
    if (!refine_carrier_relative_chunks(
            layout, coarse, fine_bin_target, parent_geometry, fine_grid,
            ratio, private_trial, groups_per_chunk_cap, false,
            memory_ledger, diagnostic, &refined_mask)) {
        return false;
    }
    private_trial.ParallelCopy(kept_spectrum, 0, 0, layout.ncomp());

    std::string candidate_admission_report;
    const bool candidate_accepted = fine_gate != nullptr
        ? fine_gate->is_feasible(private_trial, fine_level,
                                     candidate_admission_report)
        : authoritative_state_acceptable(private_trial, layout, fine_level,
                                         &candidate_admission_report);
    return all_ranks_agree(
        candidate_accepted,
        candidate_accepted ? std::string{}
            : "regridded SBM candidate is inadmissible: " +
                  candidate_admission_report,
        "regridded SBM candidate is inadmissible on another MPI rank",
        diagnostic);
}

}
