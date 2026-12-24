#include "ATMSIM_SBMRestart.H"

#include "ATMSIM_SBMConstraintBundles.H"
#include "ATMSIM_SBMRebin.H"
#include <AMReX_Arena.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_FArrayBox.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>

namespace atmsim_sbm {

struct SBMStateValidator::Impl {
    explicit Impl (const SBMSchema& layout)
        : layout(layout), ncomp(layout.ncomp()), groups(make_constraint_bundles(layout)),
          flattened(make_constraint_slot_descriptors(layout))
    {
        constraints.resize(flattened.constraints.size());
        terms.resize(flattened.terms.size());
        if (!flattened.constraints.empty()) {
            amrex::Gpu::copy(amrex::Gpu::hostToDevice,
                             flattened.constraints.begin(),
                             flattened.constraints.end(), constraints.begin());
        }
        if (!flattened.terms.empty()) {
            amrex::Gpu::copy(amrex::Gpu::hostToDevice,
                             flattened.terms.begin(), flattened.terms.end(),
                             terms.begin());
        }

        std::vector<amrex::Real> host_edge_values;
        std::vector<amrex::Real> host_pivot_values;
        std::vector<int> host_property_table;
        std::vector<int> edge_begin_indices, pivot_begin_indices, property_begin_indices;
        for (const auto& spectral_group : layout.pop_list()) {
            edge_begin_indices.push_back(static_cast<int>(host_edge_values.size()));
            host_edge_values.insert(host_edge_values.end(), spectral_group.grid.edges().begin(),
                              spectral_group.grid.edges().end());
            pivot_begin_indices.push_back(static_cast<int>(host_pivot_values.size()));
            host_pivot_values.insert(host_pivot_values.end(), spectral_group.grid.bin_anchors().begin(),
                               spectral_group.grid.bin_anchors().end());
            property_begin_indices.push_back(static_cast<int>(host_property_table.size()));
            host_property_table.insert(host_property_table.end(),
                spectral_group.property_state_starts.begin(),
                spectral_group.property_state_starts.end());
        }
        edges.resize(host_edge_values.size());
        bin_anchors.resize(host_pivot_values.size());
        properties.resize(host_property_table.size());
        if (!host_edge_values.empty()) {
            amrex::Gpu::copy(amrex::Gpu::hostToDevice, host_edge_values.begin(),
                             host_edge_values.end(), edges.begin());
        }
        if (!host_pivot_values.empty()) {
            amrex::Gpu::copy(amrex::Gpu::hostToDevice, host_pivot_values.begin(),
                             host_pivot_values.end(), bin_anchors.begin());
        }
        if (!host_property_table.empty()) {
            amrex::Gpu::copy(amrex::Gpu::hostToDevice, host_property_table.begin(),
                             host_property_table.end(), properties.begin());
        }

        std::vector<PopulationRebinView> views;
        views.reserve(layout.pop_list().size());
        for (std::size_t p = 0; p < layout.pop_list().size(); ++p) {
            auto view = select_population_view(
                layout, layout.pop_list()[p].distribution_id);
            view.edges = edges.data() + edge_begin_indices[p];
            view.bin_anchors = layout.pop_list()[p].grid.bin_anchors().empty()
                ? nullptr : bin_anchors.data() + pivot_begin_indices[p];
            view.property_state_starts =
                layout.pop_list()[p].property_state_starts.empty()
                ? nullptr : properties.data() + property_begin_indices[p];
            views.push_back(view);
        }
        pop_list.resize(views.size());
        if (!views.empty()) {
            amrex::Gpu::copy(amrex::Gpu::hostToDevice, views.begin(),
                             views.end(), pop_list.begin());
        }
    }

    SBMSchema layout;
    int ncomp{0};
    std::vector<ConstraintBundle> groups;
    PackedConstraintSet flattened;
    amrex::Gpu::DeviceVector<ConstraintSlotDescriptor> constraints;
    amrex::Gpu::DeviceVector<ConstraintWeight> terms;
    amrex::Gpu::DeviceVector<PopulationRebinView> pop_list;
    amrex::Gpu::DeviceVector<amrex::Real> edges;
    amrex::Gpu::DeviceVector<amrex::Real> bin_anchors;
    amrex::Gpu::DeviceVector<int> properties;
    std::vector<std::unique_ptr<amrex::MultiFab>> invalid;
    mutable Counters counts;
};

SBMStateValidator::SBMStateValidator (const SBMSchema& layout)
    : m_impl(std::make_unique<Impl>(layout)) {}

SBMStateValidator::~SBMStateValidator () = default;

void SBMStateValidator::allocate_level_flags (
    const int level, const amrex::BoxArray& grids,
    const amrex::DistributionMapping& mapping)
{
    if (level < 0) throw std::invalid_argument("SBM intake_gate level is negative");
    if (m_impl->invalid.size() <= static_cast<std::size_t>(level)) {
        m_impl->invalid.resize(static_cast<std::size_t>(level) + 1U);
    }
    if (m_impl->invalid[static_cast<std::size_t>(level)]) {
        throw std::logic_error("SBM intake_gate level is already defined");
    }
    m_impl->invalid[static_cast<std::size_t>(level)] =
        std::make_unique<amrex::MultiFab>(grids, mapping, 1, 0);
}

void SBMStateValidator::release_level_flags (const int level)
{
    if (level >= 0 && static_cast<std::size_t>(level) < m_impl->invalid.size()) {
        m_impl->invalid[static_cast<std::size_t>(level)].reset();
    }
}

bool SBMStateValidator::is_feasible (const amrex::MultiFab& spectrum,
                                    const int level,
                                    std::string& diagnostic) const
{
    diagnostic.clear();
    const bool level_allocated = level >= 0 &&
        static_cast<std::size_t>(level) < m_impl->invalid.size() &&
        m_impl->invalid[static_cast<std::size_t>(level)] != nullptr;
    const bool local_shape_valid = level_allocated &&
        spectrum.nComp() == m_impl->ncomp &&
        spectrum.boxArray() == m_impl->invalid[static_cast<std::size_t>(level)]->boxArray() &&
        spectrum.DistributionMap() ==
            m_impl->invalid[static_cast<std::size_t>(level)]->DistributionMap();
    int any_rank_layout_fail = local_shape_valid ? 0 : 1;
    ++m_impl->counts.reduction_call_count;
    amrex::ParallelDescriptor::ReduceIntMax(any_rank_layout_fail);
    if (any_rank_layout_fail != 0) {
        diagnostic = "SBM device intake_gate candidate does not match a defined level layout";
        return false;
    }
    ++m_impl->counts.device_validation_count;
    auto& invalid = *m_impl->invalid[static_cast<std::size_t>(level)];
    invalid.setVal(amrex::Real(0.0));
    const auto* descriptors = m_impl->constraints.data();
    const auto* terms = m_impl->terms.data();
    const auto* pop_list = m_impl->pop_list.data();
    const int constraint_count = static_cast<int>(m_impl->flattened.constraints.size());
    const int num_populations = static_cast<int>(m_impl->pop_list.size());
    for (amrex::MFIter mfi(spectrum, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box box = mfi.tilebox();
        const auto state = spectrum.const_array(mfi);
        const auto bad = invalid.array(mfi);
        const int ncomp = m_impl->ncomp;
        amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            int rejected = 0;
            for (int component = 0; component < ncomp; ++component) {
                if (!amrex::Math::isfinite(state(i, j, k, component))) rejected = 1;
            }
            const amrex::Real roundoff = amrex::Real(128.0) *
                std::numeric_limits<amrex::Real>::epsilon();
            for (int ci = 0; ci < constraint_count; ++ci) {
                const auto& descriptor = descriptors[ci];
                amrex::Real margin = amrex::Real(0.0);
                amrex::Real scale = amrex::Real(0.0);
                for (int t = 0; t < descriptor.weight_count; ++t) {
                    const auto& term = terms[descriptor.weight_start + t];
                    const amrex::Real value = state(i, j, k, term.component);
                    margin = std::fma(term.coefficient, value, margin);
                    scale += amrex::Math::abs(term.coefficient * value);
                }
                if (!amrex::Math::isfinite(margin) || margin < -roundoff * scale) {
                    rejected = 1;
                }
            }
            const rebin_detail::RebinCellStateView cell_spectrum_view{state, i, j, k};
            for (int p = 0; p < num_populations; ++p) {
                const auto& spectral_group = pop_list[p];
                for (int bin = 0; bin < spectral_group.nbins; ++bin) {
                    if (!rebin_detail::well_formed_persisted_bin_state(
                            spectral_group, bin, cell_spectrum_view, ncomp)) rejected = 1;
                }
            }
            bad(i, j, k, 0) = static_cast<amrex::Real>(rejected);
        });
    }

    int any_rank_device_fail = invalid.max(0, 0, true) > amrex::Real(0.0) ? 1 : 0;
    ++m_impl->counts.reduction_call_count;
    amrex::ParallelDescriptor::ReduceIntMax(any_rank_device_fail);
    const bool device_acceptable = any_rank_device_fail == 0;
    if (device_acceptable) {
        ++m_impl->counts.passed_validation_count;
        return true;
    }

    ++m_impl->counts.host_scan_count;
    std::uint64_t fab_byte_sum = 0;
    std::uint64_t transfer_bytes = 0;
    for (amrex::MFIter mfi(spectrum); mfi.isValid(); ++mfi) {
        const auto bytes = static_cast<std::uint64_t>(spectrum[mfi].size()) *
                           sizeof(amrex::Real);
        fab_byte_sum += bytes;
#ifdef AMREX_USE_GPU
        if (spectrum[mfi].arena()->isManaged() ||
            spectrum[mfi].arena()->isDevice()) transfer_bytes += bytes;
#endif
    }
    m_impl->counts.host_scan_byte_sum += fab_byte_sum;
    m_impl->counts.host_transfer_bytes += transfer_bytes;
    std::string host_failure_message;
    const bool local_host_acceptable = authoritative_state_acceptable(
        spectrum, m_impl->layout, level, &host_failure_message);
    int any_rank_host_fail = local_host_acceptable ? 0 : 1;
    ++m_impl->counts.reduction_call_count;
    amrex::ParallelDescriptor::ReduceIntMax(any_rank_host_fail);
    const bool host_acceptable = any_rank_host_fail == 0;
    if (device_acceptable != host_acceptable) {
        diagnostic = "SBM device and detailed host candidate-intake_gate decisions disagree";
        return false;
    }
    diagnostic = host_failure_message.empty()
        ? "SBM full candidate failed device canonical/group intake_gate on another rank"
        : std::move(host_failure_message);
    return false;
}

SBMStateValidator::Counters SBMStateValidator::counters () const noexcept
{
    return m_impl->counts;
}

std::string restart_manifest (const SBMSchema& layout,
                            const std::string& boundary_tag,
                            const std::string& mixing_tag)
{
    std::ostringstream schema;
    schema << "ATMSIM-SBM-RESTART-v2\n"
           << "layout=" << layout.schema_signature() << '\n'
           << "constraint-policy=linear-groups-plus-canonical-persisted-v1\n"
           << "projection=liquid_distribution-mass-sum-to-qc-qr-v1\n"
           << "transport=sbm-m3-mapped-group-fct-v1\n"
           << "high-order=endpoint-number-wenoz3-v1\n"
           << "lifecycle=accepted-current-state-per-level-v1\n"
           << "restriction=mapped-amount-average-v1\n"
           << "prolongation=carrier_fields-relative-piecewise-constant-v1\n"
           << "reflux=accepted-stage-rate-flux-register-v1\n"
           << "synchronization=private-candidate-canonical-intake_gate-v1\n"
           << "regrid=retained-copy-plus-carrier_fields-relative-prolongation-v1\n"
           << boundary_tag << '\n';
    if (!mixing_tag.empty()) {
        schema << mixing_tag << '\n';
    }
    return schema.str();
}

bool restart_manifest_matches (const SBMSchema& layout, const std::string& persisted,
                             const std::string& boundary_tag,
                             const std::string& mixing_tag)
{
    return restart_manifest(layout, boundary_tag, mixing_tag) == persisted;
}

bool authoritative_state_acceptable (const amrex::MultiFab& spectrum,
                                     const SBMSchema& layout,
                                     const int level,
                                     std::string* diagnostic)
{
    auto reject = [diagnostic](std::string message) {
        if (diagnostic) *diagnostic = std::move(message);
        return false;
    };
    if (diagnostic) diagnostic->clear();
    if (level < 0) return reject("SBM authoritative restart state has an invalid level");
    if (spectrum.nComp() != layout.ncomp()) {
        return reject("SBM authoritative restart state component count does not match its layout");
    }

    const auto groups = make_constraint_bundles(layout);
    std::vector<PopulationRebinView> population_views;
    population_views.reserve(layout.pop_list().size());
    for (const auto& spectral_group : layout.pop_list()) {
        population_views.push_back(select_population_view(layout, spectral_group.distribution_id));
    }
    std::vector<amrex::Real> state(static_cast<std::size_t>(layout.ncomp()));
    const int precision = std::numeric_limits<amrex::Real>::max_digits10;

    for (amrex::MFIter mfi(spectrum); mfi.isValid(); ++mfi) {
        const amrex::FArrayBox& src_region = spectrum[mfi];
        const amrex::FArrayBox* host_readable_fab = &src_region;
        std::unique_ptr<amrex::FArrayBox> host_fab;
#ifdef AMREX_USE_GPU
        if (src_region.arena()->isManaged() || src_region.arena()->isDevice()) {
            host_fab = std::make_unique<amrex::FArrayBox>(
                src_region.box(), src_region.nComp(), amrex::The_Pinned_Arena());
            amrex::Gpu::dtoh_memcpy_async(
                host_fab->dataPtr(), src_region.dataPtr(),
                static_cast<std::size_t>(src_region.size()) * sizeof(amrex::Real));
            amrex::Gpu::streamSynchronize();
            host_readable_fab = host_fab.get();
        }
#endif
        const auto values = host_readable_fab->const_array();
        for (amrex::BoxIterator iterator(mfi.validbox()); iterator.ok(); ++iterator) {
            const amrex::IntVect cell = iterator();
            for (int component = 0; component < layout.ncomp(); ++component) {
                const amrex::Real value = values(cell, component);
                if (!std::isfinite(value)) {
                    std::ostringstream message;
                    message << "SBM authoritative restart state is inadmissible"
                            << ": level=" << level << ", cell=(";
                    for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
                        if (direction != 0) message << ',';
                        message << cell[direction];
                    }
                    message << "), component=" << component
                            << ", constraint=finite, value="
                            << std::setprecision(precision) << value;
                    const auto group = std::find_if(groups.begin(), groups.end(),
                        [component](const ConstraintBundle& candidate) {
                            return candidate.contains(component);
                        });
                    if (group != groups.end()) {
                        message << ", spectral_group=" << group->distribution_id
                                << " (" << group->meaning_key << ")"
                                << ", bin=" << group->bin;
                    }
                    return reject(message.str());
                }
                state[static_cast<std::size_t>(component)] = value;
            }

            for (std::size_t population_slot = 0;
                 population_slot < population_views.size(); ++population_slot) {
                const auto& view = population_views[population_slot];
                if (view.moment_scheme != MomentDegree::DoubleMoment) continue;
                for (int bin = 0; bin < view.nbins; ++bin) {
                    if (rebin_detail::well_formed_two_moment_bin_state(
                            view, bin, state.data(), static_cast<int>(state.size()))) continue;
                    std::ostringstream message;
                    message << "SBM authoritative restart state is inadmissible"
                            << ": level=" << level << ", cell=(";
                    for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
                        if (direction != 0) message << ',';
                        message << cell[direction];
                    }
                    message << "), spectral_group=" << view.distribution_id
                            << ", bin=" << bin
                            << ", constraint=canonical-two-moment-bin-state";
                    return reject(message.str());
                }
            }

            for (const auto& group : groups) {
                amrex::Real margin = amrex::Real(0.0);
                std::string violated_constraint;
                if (group.is_feasible(state, &margin, &violated_constraint)) continue;

                std::ostringstream message;
                message << "SBM authoritative restart state is inadmissible"
                        << ": level=" << level << ", cell=(";
                for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
                    if (direction != 0) message << ',';
                    message << cell[direction];
                }
                message << "), spectral_group=" << group.distribution_id
                        << " (" << group.meaning_key << ")"
                        << ", bin=" << group.bin
                        << ", constraint=" << violated_constraint
                        << ", margin=" << std::setprecision(precision) << margin
                        << ", components={";
                for (std::size_t member = 0; member < group.members.size(); ++member) {
                    if (member != 0) message << ',';
                    const int component = group.members[member];
                    message << component << ':'
                            << std::setprecision(precision)
                            << state[static_cast<std::size_t>(component)];
                }
                message << '}';
                return reject(message.str());
            }

            for (std::size_t population_slot = 0;
                 population_slot < population_views.size(); ++population_slot) {
                const auto& view = population_views[population_slot];
                if (view.moment_scheme != MomentDegree::SingleMoment) continue;
                for (int bin = 0; bin < view.nbins; ++bin) {
                    if (rebin_detail::well_formed_persisted_bin_state(
                            view, bin, state.data(), static_cast<int>(state.size()))) continue;
                    std::ostringstream message;
                    message << "SBM authoritative restart state is inadmissible"
                            << ": level=" << level << ", cell=(";
                    for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
                        if (direction != 0) message << ',';
                        message << cell[direction];
                    }
                    message << "), spectral_group=" << view.distribution_id
                            << ", bin=" << bin
                            << ", constraint=canonical-one-moment-bin-state";
                    return reject(message.str());
                }
            }
        }
    }
    return true;
}

bool restart_core_agrees (const amrex::MultiFab& spectrum,
                                 const amrex::MultiFab& stored_core,
                                 const SBMCloudRainSplit& projection,
                                 const int cloud_state_index, const int rain_state_index,
                                 const amrex::Real tolerance_factor)
{
    if (spectrum.boxArray() != stored_core.boxArray() ||
        spectrum.DistributionMap() != stored_core.DistributionMap() ||
        cloud_state_index < 0 || rain_state_index < 0 ||
        cloud_state_index >= stored_core.nComp() || rain_state_index >= stored_core.nComp() ||
        !std::isfinite(tolerance_factor) || !(tolerance_factor >= amrex::Real(0.0)) ||
        !spectrum.is_finite(0, spectrum.nComp(), 0) ||
        !stored_core.is_finite(cloud_state_index, 1, 0) ||
        !stored_core.is_finite(rain_state_index, 1, 0)) {
        return false;
    }

    amrex::MultiFab expected(stored_core.boxArray(), stored_core.DistributionMap(), 2, 0);
    amrex::MultiFab stored(stored_core.boxArray(), stored_core.DistributionMap(), 2, 0);
    expected.setVal(amrex::Real(0.0));
    for (amrex::MFIter mfi(expected); mfi.isValid(); ++mfi) {
        projection.split_into_core(mfi.validbox(), spectrum.const_array(mfi),
                                 expected.array(mfi), 0, 1);
    }
    if (!expected.is_finite(0, 2, 0)) return false;
    amrex::MultiFab::Copy(stored, stored_core, cloud_state_index, 0, 1, 0);
    amrex::MultiFab::Copy(stored, stored_core, rain_state_index, 1, 1, 0);
    if (!stored.is_finite(0, 2, 0)) return false;

    const amrex::Real scale = std::max({expected.norm0(0), expected.norm0(1),
                                        stored.norm0(0), stored.norm0(1)});
    amrex::MultiFab::Subtract(expected, stored, 0, 0, 2, 0);
    if (!expected.is_finite(0, 2, 0)) return false;
    const amrex::Real difference = std::max(expected.norm0(0), expected.norm0(1));
    const amrex::Real tolerance = tolerance_factor *
        std::numeric_limits<amrex::Real>::epsilon() *
        std::max(scale, std::numeric_limits<amrex::Real>::min());
    return std::isfinite(scale) && std::isfinite(difference) &&
           std::isfinite(tolerance) && difference <= tolerance;
}

}
