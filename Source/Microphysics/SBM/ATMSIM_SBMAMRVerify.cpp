#include "ATMSIM_SBMAMRVerify.H"

#include "ATMSIM.H"
#include "AtmSim_IndexMap.H"
#include "ATMSIM_SBMInventory.H"
#include "ATMSIM_SBMSchema.H"
#include "ATMSIM_SBMStateManager.H"
#include "ATMSIM_SBMSpectralDriver.H"

#include <AMReX_BoxIterator.H>
#include <AMReX_Gpu.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace amrex;

namespace {

struct SplitHaloSample
{
    bool from_coarse_level{false};
    int depth{0};
    int outside_axis_count{0};
    int fine_box_index{-1};
    int target_rank{-1};
    IntVect ghost{0};
    int provider_box{-1};
    int provider_rank{-1};
    IntVect provider_cell{0};
    int neighbor_box{-1};
    IntVect contrast_cell{0};
};

IntVect
fold_periodic_cell (IntVect cell, const Geometry& geometry)
{
    const auto domain = geometry.Domain();
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        if (!geometry.isPeriodic(dir)) continue;
        const int length = domain.length(dir);
        while (cell[dir] < domain.smallEnd(dir)) cell[dir] += length;
        while (cell[dir] > domain.bigEnd(dir)) cell[dir] -= length;
    }
    return cell;
}

int
box_holding_cell (const BoxArray& boxes, const IntVect& cell)
{
    for (int index = 0; index < boxes.size(); ++index) {
        if (boxes[index].contains(cell)) return index;
    }
    return -1;
}

std::pair<int, IntVect>
neighbor_valid_cell (const IntVect& source, const BoxArray& boxes)
{
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        for (int sign : {1, -1}) {
            IntVect candidate = source;
            candidate[dir] += sign;
            const int holder_box = box_holding_cell(boxes, candidate);
            if (holder_box >= 0) return {holder_box, candidate};
        }
    }
    return {-1, IntVect(0)};
}

std::vector<SplitHaloSample>
select_split_halo_probes (const BoxArray& parent_grids,
                                  const DistributionMapping& coarse_mapping,
                                  const Geometry& fine_grid,
                                  const BoxArray& fine_ba,
                                  const DistributionMapping& fine_dm,
                                  const IntVect& refinement_ratio)
{
    std::array<std::array<std::array<bool, 4>, 2>, 2> found{};
    std::vector<SplitHaloSample> samples;
    for (int fine_box_index = 0; fine_box_index < fine_ba.size();
         ++fine_box_index) {
        const auto valid = fine_ba[fine_box_index];
        auto grown = valid;
        grown.grow(2);
        const int target_rank = fine_dm[fine_box_index];
        for (BoxIterator bit(grown); bit.ok(); ++bit) {
            const auto ghost = bit();
            if (valid.contains(ghost)) continue;
            int depth = 0;
            int outside_axis_count = 0;
            for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
                int outside = 0;
                if (ghost[dir] < valid.smallEnd(dir)) {
                    outside = valid.smallEnd(dir) - ghost[dir];
                } else if (ghost[dir] > valid.bigEnd(dir)) {
                    outside = ghost[dir] - valid.bigEnd(dir);
                }
                if (outside > 0) {
                    ++outside_axis_count;
                    depth = std::max(depth, outside);
                }
            }
            if (depth < 1 || depth > 2 || outside_axis_count < 1 ||
                outside_axis_count > AMREX_SPACEDIM) {
                continue;
            }
            const auto wrapped = fold_periodic_cell(ghost, fine_grid);
            const int fine_provider = box_holding_cell(fine_ba, wrapped);
            const bool off_rank_fine = fine_provider >= 0 &&
                fine_provider != fine_box_index &&
                fine_dm[fine_provider] != target_rank;
            IntVect provider_cell = wrapped;
            int provider_box = fine_provider;
            bool from_coarse_level = false;
            int provider_rank = off_rank_fine ? fine_dm[fine_provider] : -1;
            if (fine_provider < 0) {
                auto cover_cell = wrapped;
                cover_cell.coarsen(refinement_ratio);
                const int cover_box = box_holding_cell(parent_grids, cover_cell);
                if (cover_box < 0 || coarse_mapping[cover_box] == target_rank) {
                    continue;
                }
                from_coarse_level = true;
                provider_cell = cover_cell;
                provider_box = cover_box;
                provider_rank = coarse_mapping[cover_box];
            } else if (!off_rank_fine) {
                continue;
            }
            const int type = from_coarse_level ? 0 : 1;
            if (found[type][depth - 1][outside_axis_count]) continue;
            const auto comparison = neighbor_valid_cell(
                provider_cell, from_coarse_level ? parent_grids : fine_ba);
            if (comparison.first < 0) continue;
            SplitHaloSample sample;
            sample.from_coarse_level = from_coarse_level;
            sample.depth = depth;
            sample.outside_axis_count = outside_axis_count;
            sample.fine_box_index = fine_box_index;
            sample.target_rank = target_rank;
            sample.ghost = ghost;
            sample.provider_box = provider_box;
            sample.provider_rank = provider_rank;
            sample.provider_cell = provider_cell;
            sample.neighbor_box = comparison.first;
            sample.contrast_cell = comparison.second;
            samples.push_back(sample);
            found[type][depth - 1][outside_axis_count] = true;
        }
    }
    for (int type = 0; type < 2; ++type) {
        for (int depth = 1; depth <= 2; ++depth) {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                found[type][depth - 1][1],
                type == 0
                    ? "split SBM sbm_qual_checks lacks a remote coarse-parent face ghost at a required depth"
                    : "split SBM sbm_qual_checks lacks a remote fine-fine face ghost at a required depth");
        }
    }
    return samples;
}

Real
fetch_fab_value (const MultiFab& field, const int box_index,
                const IntVect& cell, const int component)
{
    for (MFIter mfi(field, false); mfi.isValid(); ++mfi) {
        if (mfi.index() != box_index) continue;
        const auto values = field.const_array(mfi);
        Real result = Real(0.0);
        Gpu::copy(Gpu::deviceToHost, values.ptr(cell, component),
                  values.ptr(cell, component) + 1, &result);
        Gpu::streamSynchronize();
        return result;
    }
    return Real(0.0);
}

void
check_split_layout (const BoxArray& parent_grids,
                       const DistributionMapping& coarse_mapping,
                       const BoxArray& fine_ba,
                       const DistributionMapping& fine_dm,
                       const Geometry& fine_geom,
                       const IntVect& refinement_ratio)
{
    const int ranks = ParallelDescriptor::NProcs();
    std::vector<int> coarse_box_group(static_cast<std::size_t>(ranks), 0);
    std::vector<int> fine_boxes(static_cast<std::size_t>(ranks), 0);
    std::vector<Long> coarse_zone_count(static_cast<std::size_t>(ranks), 0);
    std::vector<Long> fine_cells(static_cast<std::size_t>(ranks), 0);
    for (int box = 0; box < parent_grids.size(); ++box) {
        const int owner = coarse_mapping[box];
        ++coarse_box_group[static_cast<std::size_t>(owner)];
        coarse_zone_count[static_cast<std::size_t>(owner)] += parent_grids[box].numPts();
    }
    for (int box = 0; box < fine_ba.size(); ++box) {
        const int owner = fine_dm[box];
        ++fine_boxes[static_cast<std::size_t>(owner)];
        fine_cells[static_cast<std::size_t>(owner)] += fine_ba[box].numPts();
    }
    int coarse_rank_tally = 0;
    int fine_rank_tally = 0;
    for (int rank = 0; rank < ranks; ++rank) {
        coarse_rank_tally += coarse_box_group[static_cast<std::size_t>(rank)] > 0;
        fine_rank_tally += fine_boxes[static_cast<std::size_t>(rank)] > 0;
        std::ostringstream line;
        line << "SBM_AMR_QUAL_OWNER rank=" << rank
             << " coarse_box_group=" << coarse_box_group[static_cast<std::size_t>(rank)]
             << " coarse_zone_count=" << coarse_zone_count[static_cast<std::size_t>(rank)]
             << " fine_boxes=" << fine_boxes[static_cast<std::size_t>(rank)]
             << " fine_cells=" << fine_cells[static_cast<std::size_t>(rank)];
        AllPrint() << line.str() << '\n';
    }

    bool found_remote_cover = false;
    bool found_remote_fine_provider = false;
    std::ostringstream cover_probe_log;
    std::ostringstream fine_probe_log;
    for (int fine_box_index = 0;
         fine_box_index < fine_ba.size() &&
             (!found_remote_cover || !found_remote_fine_provider);
         ++fine_box_index) {
        const int target_rank = fine_dm[fine_box_index];
        const Box valid = fine_ba[fine_box_index];
        Box grown = valid;
        grown.grow(2);
        for (BoxIterator bit(grown);
             bit.ok() && (!found_remote_cover || !found_remote_fine_provider);
             ++bit) {
            const IntVect unwrapped_halo = bit();
            if (valid.contains(unwrapped_halo)) continue;
            const IntVect wrapped = fold_periodic_cell(unwrapped_halo, fine_geom);
            const int fine_provider = box_holding_cell(fine_ba, wrapped);
            if (!found_remote_fine_provider && fine_provider >= 0 &&
                fine_provider != fine_box_index &&
                fine_dm[fine_provider] != target_rank) {
                found_remote_fine_provider = true;
                fine_probe_log << "dest_fine_box=" << fine_box_index
                            << " dest_rank=" << target_rank
                            << " ghost=" << unwrapped_halo
                            << " donor_fine_box=" << fine_provider
                            << " provider_rank=" << fine_dm[fine_provider]
                            << " provider_cell=" << wrapped;
            }
            if (!found_remote_cover && fine_provider < 0) {
                IntVect parent = wrapped;
                parent.coarsen(refinement_ratio);
                const int cover_box = box_holding_cell(parent_grids, parent);
                if (cover_box >= 0 && coarse_mapping[cover_box] != target_rank) {
                    found_remote_cover = true;
                    cover_probe_log << "dest_fine_box=" << fine_box_index
                                  << " dest_rank=" << target_rank
                                  << " ghost=" << unwrapped_halo
                                  << " cover_cell=" << parent
                                  << " source_coarse_box=" << cover_box
                                  << " source_rank=" << coarse_mapping[cover_box];
                }
            }
        }
    }

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        ranks >= 2 && coarse_rank_tally >= 2 && fine_rank_tally >= 2,
        "split SBM sbm_qual_checks must place coarse and fine valid cells on "
        "at least two ranks");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        found_remote_cover,
        "split SBM sbm_qual_checks found no remote coarse parent ghost upwind_value");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        found_remote_fine_provider,
        "split SBM sbm_qual_checks found no remote same-level fine-fine ghost upwind_value");
    Print() << "SBM_AMR_QUAL_SPLIT_LAYOUT coarse_ranks="
            << coarse_rank_tally << " fine_ranks=" << fine_rank_tally
            << " remote_parent=true off_rank_fine=true\n"
            << "SBM_AMR_QUAL_GHOST_SAMPLE type=from_coarse_level "
            << cover_probe_log.str() << '\n'
            << "SBM_AMR_QUAL_GHOST_SAMPLE type=fine_fine "
            << fine_probe_log.str() << '\n';
}

void
check_idle_fine_rank_layout (const BoxArray& fine_ba,
                                 const DistributionMapping& fine_dm)
{
    const int ranks = ParallelDescriptor::NProcs();
    std::vector<int> fine_boxes(static_cast<std::size_t>(ranks), 0);
    std::vector<Long> fine_cells(static_cast<std::size_t>(ranks), 0);
    for (int box = 0; box < fine_ba.size(); ++box) {
        const int owner = fine_dm[box];
        ++fine_boxes[static_cast<std::size_t>(owner)];
        fine_cells[static_cast<std::size_t>(owner)] += fine_ba[box].numPts();
    }
    int idle_ranks = 0;
    for (int rank = 0; rank < ranks; ++rank) {
        if (fine_boxes[static_cast<std::size_t>(rank)] == 0) ++idle_ranks;
        std::ostringstream line;
        line << "SBM_AMR_QUAL_EMPTY_OWNER rank=" << rank
             << " fine_boxes=" << fine_boxes[static_cast<std::size_t>(rank)]
             << " fine_cells=" << fine_cells[static_cast<std::size_t>(rank)];
        AllPrint() << line.str() << '\n';
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        ranks >= 2 && idle_ranks > 0,
        "empty-fine-rank SBM sbm_qual_checks did not leave a rank without fine cells");
    Print() << "SBM_AMR_QUAL_EMPTY_FINE_RANK idle_ranks=" << idle_ranks << '\n';
}

}

using atmsim_sbm::composite_mass_tolerance;

namespace atmsim_sbm::sbm_qual_checks {

void
check_run_config (const SolverSettings& choice, const int max_level)
{
    if (max_level == 0) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            !choice.sbm_amr_check_enable &&
            !choice.sbm_amr_check_expect_zero_flow &&
            !choice.sbm_amr_check_expect_split &&
            !choice.sbm_amr_check_expect_empty_fine_rank &&
            !choice.sbm_amr_check_unique_profile &&
            !choice.sbm_amr_check_parent_store_fault &&
            !choice.sbm_amr_check_regrid &&
            !choice.sbm_amr_check_regrid_reject_fault &&
            !choice.sbm_amr_check_uniform_ratio,
            "the internal SBM AMR sbm_qual_checks flag requires amr.max_level=1");
        return;
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(max_level == 1 &&
                                     choice.sbm_amr_check_enable,
        "the isolated SBM AMR sbm_qual_checks build permits only its "
        "explicit fixed two-level test deck");
    ParmParse pp_atmsim("sim");
    int regrid_period = -1;
    pp_atmsim.query("regrid_int", regrid_period);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        choice.sbm_amr_check_regrid ? regrid_period > 0
                                            : regrid_period == 0,
        "SBM AMR sbm_qual_checks requires sim.regrid_int>0 with "
        "sim.sbm_amr_check_regrid and sim.regrid_int=0 otherwise");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !choice.sbm_amr_check_regrid_reject_fault ||
        choice.sbm_amr_check_regrid,
        "the SBM regrid rejection fault requires sim.sbm_amr_check_regrid");
    const bool every_level_anelastic_rk2 =
        !choice.compressibility_mode.empty() &&
        std::all_of(choice.compressibility_mode.begin(),
                    choice.compressibility_mode.end(),
                    [] (CompressionMode type) {
                        return type == CompressionMode::BaseDensityWeighted;
                    }) &&
        std::all_of(choice.stepping_scheme.begin(),
                    choice.stepping_scheme.end(),
                    [] (IntegratorKind type) {
                        return type == IntegratorKind::RK2;
                    });
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !choice.sbm_amr_check_expect_zero_flow ||
        every_level_anelastic_rk2,
        "SBM zero-flow AMR sbm_qual_checks requires the exact-zero "
        "basedensityweighted RK2 carrier_fields on every level");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !choice.sbm_amr_check_uniform_ratio ||
        (!choice.sbm_amr_check_unique_profile &&
         !choice.sbm_amr_check_expect_zero_flow),
        "SBM uniform-ratio AMR sbm_qual_checks excludes the unique and "
        "zero-flow profiles");
}

void
augment_layout_spec (SBMSchemaSpec& spec, const SolverSettings& choice)
{
    if (!choice.sbm_amr_check_enable || choice.sbm_moment_order != 2) {
        return;
    }
    CompanionPropertyDescriptor property;
    property.name = "qualification_number_tracer";
    property.meaning_key = "qualification_number_tracer";
    property.units = "m^-3";
    property.carrier_distribution = 0;
    property.kind = PropertyCategory::TallyCarried;
    property.support = SupportNeed::PositiveTally;
    property.supp_lo_val = Real(0.0);
    spec.companion_properties.push_back(std::move(property));
}

void
audit_split_ghost_pads (const MultiFab& destination,
                           const MultiFab& fine_source_bins,
                           const MultiFab& fine_source_totals,
                           const MultiFab& coarse_bin_prev,
                           const MultiFab& coarse_bin_next,
                           const SBMAMRCoarseSnapshot& parent,
                           const Geometry& fine_grid,
                           const double pottemp,
                           const int stage,
                           const double target_clock)
{
    const auto samples = select_split_halo_probes(
        coarse_bin_prev.boxArray(), coarse_bin_prev.DistributionMap(),
        fine_grid, destination.boxArray(), destination.DistributionMap(),
        parent.refinement_ratio);
    const std::array<int, 2> components{0, destination.nComp() - 1};
    const Real tolerance = Real(512.0) * std::numeric_limits<Real>::epsilon();
    const int this_rank = ParallelDescriptor::MyProc();
    for (const auto& sample : samples) {
        for (const int component : components) {
            std::array<Real, 9> values{};
            Real actual = Real(0.0);
            if (this_rank == sample.target_rank) {
                actual = fetch_fab_value(destination, sample.fine_box_index,
                                        sample.ghost, component);
            }
            if (sample.from_coarse_level) {
                if (this_rank == sample.provider_rank) {
                    values[0] = fetch_fab_value(coarse_bin_prev, sample.provider_box,
                                               sample.provider_cell, component);
                    values[1] = fetch_fab_value(coarse_bin_next, sample.provider_box,
                                               sample.provider_cell, component);
                    values[2] = fetch_fab_value(*parent.coarse_cons_old, sample.provider_box,
                                               sample.provider_cell, ConsDensity_comp);
                    values[3] = fetch_fab_value(*parent.parent_state_new, sample.provider_box,
                                               sample.provider_cell, ConsDensity_comp);
                }
                if (this_rank ==
                    coarse_bin_prev.DistributionMap()[sample.neighbor_box]) {
                    values[4] = fetch_fab_value(coarse_bin_prev, sample.neighbor_box,
                                               sample.contrast_cell, component);
                    values[5] = fetch_fab_value(coarse_bin_next, sample.neighbor_box,
                                               sample.contrast_cell, component);
                    values[6] = fetch_fab_value(*parent.coarse_cons_old, sample.neighbor_box,
                                               sample.contrast_cell, ConsDensity_comp);
                    values[7] = fetch_fab_value(*parent.parent_state_new, sample.neighbor_box,
                                               sample.contrast_cell, ConsDensity_comp);
                }
                values[8] = actual;
                ParallelDescriptor::ReduceRealSum(values.data(),
                                                  static_cast<int>(values.size()));
                const Real blend_weight_real = static_cast<Real>(pottemp);
                const Real rho = (Real(1.0) - blend_weight_real) * values[2] +
                                 blend_weight_real * values[3];
                const Real expected =
                    ((Real(1.0) - blend_weight_real) * values[2] * values[0] +
                     blend_weight_real * values[3] * values[1]) / rho;
                const Real neighbor_rho =
                    (Real(1.0) - blend_weight_real) * values[6] + blend_weight_real * values[7];
                const Real contrast_expected =
                    ((Real(1.0) - blend_weight_real) * values[6] * values[4] +
                     blend_weight_real * values[7] * values[5]) / neighbor_rho;
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                    std::isfinite(values[8]) &&
                        std::abs(values[8] - expected) <=
                            tolerance * std::max(Real(1.0), std::abs(expected)),
                    "split SBM coarse-parent received value differs from independently reconstructed U(t)/rho(t)");
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                    std::abs(expected - contrast_expected) >
                        Real(100.0) * tolerance *
                            std::max(Real(1.0), std::abs(expected)),
                    "split SBM coarse-parent spatial fixture did not distinguish adjacent donors");
                Print() << std::setprecision(17)
                        << "SBM_AMR_QUAL_GHOST_VALUE type=from_coarse_level"
                        << " depth=" << sample.depth
                        << " codim=" << sample.outside_axis_count
                        << " component=" << component
                        << " dest_rank=" << sample.target_rank
                        << " dest_box=" << sample.fine_box_index
                        << " ghost=" << sample.ghost
                        << " provider_rank=" << sample.provider_rank
                        << " provider_box=" << sample.provider_box
                        << " provider_cell=" << sample.provider_cell
                        << " target_clock=" << target_clock
                        << " received=" << values[8]
                        << " expected=" << expected
                        << " neighbor_expected=" << contrast_expected
                        << " contrast=" << std::abs(expected - contrast_expected)
                        << '\n';
            } else {
                if (this_rank == sample.provider_rank) {
                    values[0] = fetch_fab_value(fine_source_bins, sample.provider_box,
                                               sample.provider_cell, component);
                    values[1] = fetch_fab_value(fine_source_totals, sample.provider_box,
                                               sample.provider_cell, ConsDensity_comp);
                }
                if (this_rank ==
                    fine_source_bins.DistributionMap()[sample.neighbor_box]) {
                    values[2] = fetch_fab_value(fine_source_bins, sample.neighbor_box,
                                               sample.contrast_cell, component);
                    values[3] = fetch_fab_value(fine_source_totals, sample.neighbor_box,
                                               sample.contrast_cell, ConsDensity_comp);
                }
                values[4] = actual;
                ParallelDescriptor::ReduceRealSum(values.data(),
                                                  static_cast<int>(values.size()));
                const Real expected = values[0] / values[1];
                const Real contrast_expected = values[2] / values[3];
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                    std::isfinite(values[4]) &&
                        std::abs(values[4] - expected) <=
                            tolerance * std::max(Real(1.0), std::abs(expected)),
                    "split SBM fine-fine received value differs from its remote valid-source intensive value");
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                    std::abs(expected - contrast_expected) >
                        Real(100.0) * tolerance *
                            std::max(Real(1.0), std::abs(expected)),
                    "split SBM fine-fine spatial fixture did not distinguish adjacent donors");
                Print() << std::setprecision(17)
                        << "SBM_AMR_QUAL_GHOST_VALUE type=fine_fine"
                        << " depth=" << sample.depth
                        << " codim=" << sample.outside_axis_count
                        << " component=" << component
                        << " dest_rank=" << sample.target_rank
                        << " dest_box=" << sample.fine_box_index
                        << " ghost=" << sample.ghost
                        << " provider_rank=" << sample.provider_rank
                        << " provider_box=" << sample.provider_box
                        << " provider_cell=" << sample.provider_cell
                        << " target_clock=" << target_clock
                        << " received=" << values[4]
                        << " expected=" << expected
                        << " neighbor_expected=" << contrast_expected
                        << " contrast=" << std::abs(expected - contrast_expected)
                        << '\n';
            }
        }
    }
    Print() << "SBM_AMR_QUAL_GHOST_VALUE_COMPLETE stage=" << stage
            << " target_clock=" << target_clock
            << " pottemp=" << pottemp
            << " samples=" << samples.size() << '\n';
}

IntVect
first_coarse_only_pad (const MultiFab& mask)
{
    for (MFIter mfi(mask, false); mfi.isValid(); ++mfi) {
        const Box fab_box = mfi.fabbox();
        const auto npts = static_cast<std::size_t>(fab_box.numPts());
        std::vector<Real> host(npts);
        const Real* device = mask[mfi].dataPtr(0);
        Gpu::copy(Gpu::deviceToHost, device, device + npts, host.begin());
        Gpu::streamSynchronize();
        for (std::size_t offset = 0; offset < npts; ++offset) {
            if (host[offset] == Real(1.0)) {
                return fab_box.atOffset(static_cast<Long>(offset));
            }
        }
    }
    return IntVect(std::numeric_limits<int>::min());
}

}

void
ATMSIM::sbm_qual_seed_profile (int lev)
{
    if (!solveConfig.sbm_amr_check_enable) return;
    auto& spectrum = sbm_state_mgr->writable_init_state(lev);
    const int ncomp = spectrum.nComp();
    if (solveConfig.sbm_amr_check_unique_profile) {
        const Box domain = geom[lev].Domain();
        const Long nx = domain.length(0);
        const Long ny = domain.length(1);
        const Long nz = domain.length(2);
        const Long cells = nx * ny * nz;
        for (MFIter mfi(spectrum, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const Box bx = mfi.tilebox();
            const auto values = spectrum.array(mfi);
            ParallelFor(bx, ncomp,
                [=] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept {
                    const Long ii = static_cast<Long>(i - domain.smallEnd(0));
                    const Long jj = static_cast<Long>(j - domain.smallEnd(1));
                    const Long kk = static_cast<Long>(k - domain.smallEnd(2));
                    const Long index = ii + nx * (jj + ny * kk);
                    const Real factor = Real(0.5) + Real(0.5) *
                        static_cast<Real>(index) / static_cast<Real>(cells);
                    values(i, j, k, n) *= factor;
                });
        }
    } else if (lev == 0 && !solveConfig.sbm_amr_check_expect_zero_flow &&
               !solveConfig.sbm_amr_check_uniform_ratio) {
        const int cut_x = geom[lev].Domain().smallEnd(0) +
                           geom[lev].Domain().length(0) / 4;
        for (MFIter mfi(spectrum, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const Box bx = mfi.tilebox();
            const auto values = spectrum.array(mfi);
            ParallelFor(bx, ncomp,
                [=] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept {
                    const Real factor = i < cut_x ? Real(0.1) : Real(1.0);
                    values(i, j, k, n) *= factor;
                });
        }
    }
}

std::vector<Real>
ATMSIM::sbm_qual_total_inventory () const
{
    return sbm_total_inventory();
}

void
ATMSIM::sbm_qual_log_inventory ()
{
    if (!solveConfig.sbm_amr_check_enable) return;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(geom[0].isAllPeriodic(),
        "SBM AMR sbm_qual_checks decks are triply periodic; check nonperiodic "
        "budgets with sim.sbm_budget_audit");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        finest_level == 1 ||
        (finest_level == 0 && solveConfig.sbm_amr_check_regrid),
        "SBM AMR sbm_qual_checks did not create its fixed fine level");
    sbm_qual_init_inventory = sbm_qual_total_inventory();
    Print() << "SBM_AMR_QUAL_INIT levels=" << finest_level + 1
            << " ncomp=" << sbm_state_mgr->layout().ncomp() << '\n';
    for (std::size_t component = 0;
         component < sbm_qual_init_inventory.size(); ++component) {
        Print().SetPrecision(17)
            << "SBM_AMR_QUAL_INITIAL_INVENTORY component=" << component
            << " value=" << sbm_qual_init_inventory[component]
            << '\n';
    }
}

void
ATMSIM::sbm_qual_verify_step (int nstep, Real max_abs_correction,
                                   std::uint64_t fixup_calls,
                                   std::uint64_t fixup_syncs)
{
    if (!solveConfig.sbm_amr_check_enable) return;
    const bool has_refined_level = finest_level == 1;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        has_refined_level ||
        (finest_level == 0 && solveConfig.sbm_amr_check_regrid),
        "SBM AMR sbm_qual_checks lost its fine level outside a regrid deck");
    if (solveConfig.sbm_amr_check_expect_split && nstep == 0) {
        check_split_layout(grids[0], dmap[0], grids[1], dmap[1], geom[1],
                              ref_ratio[0]);
    } else if (solveConfig.sbm_amr_check_expect_empty_fine_rank &&
               nstep == 0) {
        check_idle_fine_rank_layout(grids[1], dmap[1]);
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !has_refined_level || (fixup_calls > 0 && fixup_syncs > 0),
        "SBM AMR sbm_qual_checks did not exercise and synchronize its YA register");
    const bool limiter_altered_rate = sbm_transport_obj->window_limiter_altered_rate();
    const auto coarse_zone_count = static_cast<std::uint64_t>(grids[0].numPts());
    const auto fine_cells = has_refined_level
        ? static_cast<std::uint64_t>(grids[1].numPts()) : std::uint64_t(0);
    const auto roundoff = composite_mass_tolerance(
        coarse_zone_count, fine_cells, ref_ratio[0], false);
    const std::uint64_t leaf_term_count = roundoff.leaf_term_count;
    const std::uint64_t amount_op_count = roundoff.operation_tally;
    const int sum_tree_depth = roundoff.sum_tree_depth;
    const Real roundoff_multiplier = roundoff.roundoff_multiplier;
    const bool stagnant_flow = solveConfig.sbm_amr_check_expect_zero_flow;
    Real stagnant_correction_tolerance = Real(0.0);
    if (stagnant_flow) {
        const Real largest_carrier = sbm_transport_obj->window_carrier_linf();
        const Real largest_accepted_rate = sbm_transport_obj->window_accepted_rate_linf();
        Real amount_scale = std::numeric_limits<Real>::min();
        for (const Real value : sbm_qual_init_inventory) {
            amount_scale = std::max(amount_scale, std::abs(value));
        }
        stagnant_correction_tolerance = roundoff_multiplier * amount_scale;
        Print() << "SBM_AMR_QUAL_ZERO_FLOW_CHECK max_abs_correction=" << max_abs_correction
                << " tolerance=" << stagnant_correction_tolerance
                << " largest_carrier=" << largest_carrier
                << " largest_accepted_rate=" << largest_accepted_rate
                << " limiter_altered_rate=" << (limiter_altered_rate ? "true" : "false")
                << " operation_tally=" << amount_op_count
                << " sum_tree_depth=" << sum_tree_depth << '\n';
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(largest_carrier == Real(0.0),
            "zero-flow SBM AMR sbm_qual_checks has a nonzero mass carrier_fields");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(largest_accepted_rate == Real(0.0),
            "zero-flow SBM AMR sbm_qual_checks has a nonzero accepted face rate");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!limiter_altered_rate,
            "zero-flow SBM AMR sbm_qual_checks changed an accepted face rate");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            max_abs_correction <= stagnant_correction_tolerance,
            "zero-flow SBM AMR sbm_qual_checks produced a correction beyond "
            "its operation-count roundoff bound");
    } else if (solveConfig.sbm_amr_check_uniform_ratio) {
        const auto relative_range = [&] (auto&& level_field_accessor, int component) {
            Real quotient_min = std::numeric_limits<Real>::max();
            Real ratio_max = std::numeric_limits<Real>::lowest();
            for (int lev = 0; lev <= finest_level; ++lev) {
                const MultiFab& field = level_field_accessor(lev);
                MultiFab ratio(field.boxArray(), field.DistributionMap(), 1, 0);
                MultiFab::Copy(ratio, field, component, 0, 1, 0);
                MultiFab::Divide(ratio, vars_next[lev][Vars::cons], ConsDensity_comp, 0, 1, 0);
                quotient_min = std::min(quotient_min, ratio.min(0));
                ratio_max = std::max(ratio_max, ratio.max(0));
            }
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(quotient_min > Real(0.0),
                "SBM uniform-ratio AMR sbm_qual_checks needs a positive uniform "
                "spectrum and host scalar (prob.radius_frac covering the domain)");
            return (ratio_max - quotient_min) / ratio_max;
        };
        const Real background_spread = relative_range(
            [&] (int lev) -> const MultiFab& { return vars_next[lev][Vars::cons]; },
            RhoTracer_comp);
        const bool background_uniform = background_spread <= roundoff_multiplier;
        const Real bound = background_uniform
            ? roundoff_multiplier
            : Real(1.01) * background_spread + roundoff_multiplier;
        Real largest_spread = Real(0.0);
        for (int component = 0; component < sbm_state_mgr->layout().ncomp();
             ++component) {
            const Real spread = relative_range(
                [&] (int lev) -> const MultiFab& {
                    return sbm_state_mgr->new_state(lev);
                }, component);
            largest_spread = std::max(largest_spread, spread);
            Print().SetPrecision(17)
                << "SBM_AMR_QUAL_UNIFORM_RATIO step=" << nstep + 1
                << " component=" << component << " relative_range=" << spread
                << " host_scalar_relative_spread=" << background_spread
                << " background_uniform=" << (background_uniform ? "true" : "false")
                << " bound=" << bound << '\n';
        }
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            largest_spread <= bound,
            "SBM AMR sbm_qual_checks did not keep a uniform dry-air-relative "
            "spectrum as uniform as the host's own scalar");
    } else {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!has_refined_level || max_abs_correction > Real(0.0),
            "SBM AMR sbm_qual_checks saw no nonzero accepted YA correction");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            sbm_transport_obj->window_limiter_active_groups() > 0 &&
            limiter_altered_rate,
            "SBM AMR sbm_qual_checks did not observe an active limiter changing an accepted rate");
    }
    const auto inventory = sbm_qual_total_inventory();
    AMREX_ALWAYS_ASSERT(inventory.size() == sbm_qual_init_inventory.size());
    Print() << "SBM_AMR_QUAL step=" << nstep + 1
            << " levels=" << finest_level + 1
            << " fine_substeps=" << (has_refined_level ? nsubsteps[1] : 0)
            << " leaf_term_count=" << leaf_term_count
            << " operation_tally=" << amount_op_count
            << " sum_tree_depth=" << sum_tree_depth
            << " fixup_calls=" << fixup_calls
            << " fixup_syncs=" << fixup_syncs
            << " nonzero_reflux_linf=" << max_abs_correction
            << " limiter_active_groups="
            << sbm_transport_obj->window_limiter_active_groups()
            << " limiter_altered_rate=" << (limiter_altered_rate ? "true" : "false")
            << " stagnant_flow=" << (stagnant_flow ? "true" : "false");
    if (stagnant_flow) {
        Print() << " zero_flow_tolerance=" << stagnant_correction_tolerance
                << " largest_carrier=" << sbm_transport_obj->window_carrier_linf()
                << " largest_accepted_rate=" << sbm_transport_obj->window_accepted_rate_linf();
    }
    Print() << '\n';
    for (std::size_t component = 0; component < inventory.size(); ++component) {
        const Real initial = sbm_qual_init_inventory[component];
        const Real final = inventory[component];
        const Real tolerance = roundoff_multiplier * std::max(
            std::abs(initial) + std::abs(final), std::numeric_limits<Real>::min());
        const Real error = std::abs(final - initial);
        const Real scale = std::abs(initial) + std::abs(final);
        Print().SetPrecision(17)
            << "SBM_AMR_QUAL_INVENTORY component=" << component
            << " initial=" << initial << " final=" << final
            << " abs_error=" << error
            << " magnitude_scale=" << scale
            << " relative_error=" << (scale > Real(0.0) ? error / scale : Real(0.0))
            << " tolerance=" << tolerance
            << " leaf_term_count=" << leaf_term_count
            << " operation_tally=" << amount_op_count
            << " sum_tree_depth=" << sum_tree_depth << '\n';
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(error <= tolerance,
            "SBM AMR sbm_qual_checks composite leaf inventory changed beyond its roundoff bound");
    }
}

void
ATMSIM::sbm_qual_verify_regrid (int lev, Long cells, Long retained,
                                     Long prolong_count, Long released,
                                     const std::vector<Real>& pre_regrid_totals,
                                     const std::vector<std::uint64_t>& memory_by_phase)
{
    if (!solveConfig.sbm_amr_check_enable) return;
    AMREX_ALWAYS_ASSERT(memory_by_phase.size() == 4);
    const auto amount_after = sbm_qual_total_inventory();
    AMREX_ALWAYS_ASSERT(amount_after.size() == pre_regrid_totals.size());

    const auto coarse_zone_count =
        static_cast<std::uint64_t>(sbm_state_mgr->new_state(0).boxArray().numPts());
    const auto fine_cells = finest_level == 1
        ? static_cast<std::uint64_t>(sbm_state_mgr->new_state(1).boxArray().numPts())
        : std::uint64_t(0);
    const auto roundoff = composite_mass_tolerance(
        coarse_zone_count, fine_cells, ref_ratio[0], true);
    const std::uint64_t leaf_term_count = roundoff.leaf_term_count;
    const Real roundoff_multiplier = roundoff.roundoff_multiplier;
    Real max_error = Real(0.0);
    Real largest_error_over_bound = Real(0.0);
    for (std::size_t component = 0; component < amount_after.size(); ++component) {
        const Real before = pre_regrid_totals[component];
        const Real after = amount_after[component];
        const Real bound = roundoff_multiplier * std::max(
            std::abs(before) + std::abs(after), std::numeric_limits<Real>::min());
        const Real error = std::abs(after - before);
        max_error = std::max(max_error, error);
        largest_error_over_bound = std::max(largest_error_over_bound, error / bound);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(error <= bound,
            "SBM regrid changed the composite leaf inventory beyond its roundoff bound");
    }
    Print().SetPrecision(17)
        << "SBM_AMR_QUAL_REGRID level=" << lev << " step=" << istep[0]
        << " levels=" << finest_level + 1
        << " cells=" << cells << " retained=" << retained
        << " prolong_count=" << prolong_count << " released=" << released
        << " leaf_term_count=" << leaf_term_count
        << " max_inventory_abs_error=" << max_error
        << " max_inventory_error_over_bound=" << largest_error_over_bound << '\n';
    AllPrint() << "SBM_AMR_QUAL_REGRID_MEMORY rank=" << ParallelDescriptor::MyProc()
               << " level=" << lev << " step=" << istep[0]
               << " baseline_fab_bytes=" << memory_by_phase[0]
               << " validation_peak_fab_bytes=" << memory_by_phase[1]
               << " before_commit_fab_bytes=" << memory_by_phase[2]
               << " after_commit_fab_bytes=" << memory_by_phase[3]
               << " fab_bytes_high_water=" << TotalBytesAllocatedInFabsHWM() << '\n';
}
