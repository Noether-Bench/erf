#include "ATMSIM_SBMAMRSeamLedger.H"
#include "ATMSIM_SBMAMRTime.H"

#include <AMReX_Gpu.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace atmsim_sbm {
namespace {

}

void
SBMAMRSeamLedger::clear_edge (SeamSide& side) const
{
    side = {};
    side.comp_touched.assign(static_cast<std::size_t>(m_ncomp), 0);
}

void
SBMAMRSeamLedger::define (const amrex::BoxArray& fine_ba,
                            const amrex::BoxArray& parent_grids,
                            const amrex::DistributionMapping& fine_dm,
                            const amrex::DistributionMapping& coarse_mapping,
                            const amrex::Geometry& fine_geom,
                            const amrex::Geometry& parent_geom,
                            const amrex::IntVect& ratio,
                            const int fine_level,
                            const int ncomp)
{
    clear();
    AMREX_ALWAYS_ASSERT(fine_level > 0 && ncomp > 0);
    m_fine_ba = fine_ba;
    m_coarse_boxes = parent_grids;
    m_fine_dm = fine_dm;
    m_coarse_mapping = coarse_mapping;
    m_fine_geom = fine_geom;
    m_coarse_grid = parent_geom;
    m_ratio = ratio;
    m_fine_level = fine_level;
    m_ncomp = ncomp;
    m_comp_touched.assign(static_cast<std::size_t>(m_ncomp), 0);
    m_ya_ledger = std::make_unique<amrex::YAFluxRegister>(
        m_fine_ba, m_coarse_boxes, m_fine_dm, m_coarse_mapping, m_fine_geom,
        m_coarse_grid, m_ratio, m_fine_level, m_ncomp);
    amrex::MultiFab fine_cover_mask(m_fine_ba, m_fine_dm, 1, 0);
    m_parent_shadow.define(m_coarse_boxes, m_coarse_mapping, 1, 1);
    fine_cover_mask.setVal(amrex::Real(1.0));
    m_parent_shadow.setVal(amrex::Real(0.0));
    amrex::average_down(fine_cover_mask, m_parent_shadow, 0, 1, m_ratio);
    m_parent_shadow.FillBoundary(m_coarse_grid.periodicity());
    clear_edge(m_coarse_seam);
    clear_edge(m_fine_seam);
}

void
SBMAMRSeamLedger::clear ()
{
    if (m_ya_ledger) { m_ya_ledger->clear(); }
    m_ya_ledger.reset();
    m_parent_shadow.clear();
    m_fine_ba.clear();
    m_coarse_boxes.clear();
    m_fine_dm = amrex::DistributionMapping();
    m_coarse_mapping = amrex::DistributionMapping();
    m_fine_geom = amrex::Geometry();
    m_coarse_grid = amrex::Geometry();
    m_ratio = amrex::IntVect(1);
    m_fine_level = 0;
    m_ncomp = 0;
    m_window_open = false;
    m_coarse_step_committed = false;
    m_flux_applied = false;
    m_comp_touched.clear();
    m_mcoef_drained = true;
    m_window_start = 0.0;
    m_window_stop = 0.0;
    m_smallest_fine_step = 0.0;
    m_planned_substeps = 0;
    m_substeps_done = 0;
    m_flux_call_tally = 0;
    m_flux_sync_tally = 0;
    m_coarse_seam = {};
    m_fine_seam = {};
}

int
SBMAMRSeamLedger::stage_total (
    const atmsim_ancillary::HostTimeScheme method) const noexcept
{
    return atmsim_ancillary::HostSchemeStageCount(method);
}

bool
SBMAMRSeamLedger::all_ranks_verdict (
    const bool rank_ok, const std::string& local_failure_text,
    const char* peer_failure_text, std::string& diagnostic) const
{
    int vote = rank_ok ? 1 : 0;
    amrex::ParallelDescriptor::ReduceIntMin(vote);
    if (vote != 0) {
        diagnostic.clear();
        return true;
    }
    diagnostic = rank_ok ? peer_failure_text : local_failure_text;
    return false;
}

bool
SBMAMRSeamLedger::open_window (const double coarse_start_time,
                                    const double coarse_stop_time,
                                    const int planned_fine_substeps,
                                    std::string& diagnostic)
{
    diagnostic.clear();
    const bool rank_ok = m_ya_ledger != nullptr && !m_window_open &&
        m_mcoef_drained && std::isfinite(coarse_start_time) &&
        std::isfinite(coarse_stop_time) && coarse_stop_time > coarse_start_time &&
        std::isfinite(coarse_stop_time - coarse_start_time) && planned_fine_substeps > 0 &&
        std::isfinite((coarse_stop_time - coarse_start_time) /
                      static_cast<double>(planned_fine_substeps)) &&
        (coarse_stop_time - coarse_start_time) / static_cast<double>(planned_fine_substeps) > 0.0;
    const std::string local_failure_text = m_ya_ledger == nullptr
        ? "SBM interface register is undefined"
        : m_window_open || !m_mcoef_drained
            ? "SBM interface register still owns an unconsumed interval"
            : "SBM interface interval has invalid times or fine-substep count";
    if (!all_ranks_verdict(rank_ok, local_failure_text,
                          "SBM interface interval is invalid on another MPI rank",
                          diagnostic)) {
        return false;
    }
    m_ya_ledger->reset();
    m_window_start = coarse_start_time;
    m_window_stop = coarse_stop_time;
    m_planned_substeps = planned_fine_substeps;
    m_smallest_fine_step = (coarse_stop_time - coarse_start_time) /
                    static_cast<double>(planned_fine_substeps);
    m_flux_call_tally = 0;
    m_flux_sync_tally = 0;
    m_substeps_done = 0;
    m_coarse_step_committed = false;
    m_flux_applied = false;
    std::fill(m_comp_touched.begin(),
              m_comp_touched.end(), 0);
    m_window_open = true;
    m_mcoef_drained = false;
    clear_edge(m_coarse_seam);
    clear_edge(m_fine_seam);
    return true;
}

bool
SBMAMRSeamLedger::open_level_step (const bool on_coarse_side,
                                      const double step_t_begin,
                                      const double step_stop_time,
                                      std::string& diagnostic)
{
    diagnostic.clear();
    SeamSide& side = on_coarse_side ? m_coarse_seam : m_fine_seam;
    bool rank_ok = m_window_open && !m_mcoef_drained && !side.step_in_progress &&
        std::isfinite(step_t_begin) && std::isfinite(step_stop_time) &&
        step_stop_time > step_t_begin;
    std::string local_failure_text = !m_window_open || m_mcoef_drained
        ? "SBM level step arrived outside an active interface interval"
        : side.step_in_progress ? "SBM interface level step is already active"
                           : "SBM interface level step has invalid times";
    if (rank_ok && on_coarse_side) {
        rank_ok = !m_coarse_step_committed &&
                   sem_time_match(step_t_begin, m_window_start,
                                         m_smallest_fine_step) &&
                   sem_time_match(step_stop_time, m_window_stop,
                                         m_smallest_fine_step);
        if (!rank_ok) {
            local_failure_text = "coarse SBM step does not match its interface interval";
        }
    } else if (rank_ok) {
        const double fine_substep_dt = (m_window_stop - m_window_start) /
                               static_cast<double>(m_planned_substeps);
        const double planned_begin = m_window_start +
            static_cast<double>(m_substeps_done) * fine_substep_dt;
        const double planned_end = planned_begin + fine_substep_dt;
        rank_ok = m_coarse_step_committed &&
            m_substeps_done < m_planned_substeps &&
            sem_time_match(step_t_begin, planned_begin, m_smallest_fine_step) &&
            sem_time_match(step_stop_time, planned_end, m_smallest_fine_step);
        if (!rank_ok) {
            local_failure_text = "fine SBM substep is missing, duplicated, or outside the coarse interval";
        }
    }
    if (!all_ranks_verdict(rank_ok, local_failure_text,
                          "SBM interface level step is invalid on another MPI rank",
                          diagnostic)) {
        return false;
    }
    side.step_in_progress = true;
    side.stage_open = false;
    side.step_committed = false;
    side.step_t_begin = step_t_begin;
    side.step_stop_time = step_stop_time;
    side.stage_clock = step_t_begin;
    side.pending_stage = 0;
    side.comp_touched.assign(static_cast<std::size_t>(m_ncomp), 0);
    return true;
}

bool
SBMAMRSeamLedger::enter_stage (
    const bool on_coarse_side, const atmsim_ancillary::HostTimeScheme method,
    const int stage, const double step_t_begin, std::string& diagnostic)
{
    diagnostic.clear();
    SeamSide& side = on_coarse_side ? m_coarse_seam : m_fine_seam;
    const int count = stage_total(method);
    const bool rank_ok = m_window_open && side.step_in_progress &&
        !side.stage_open && stage == side.pending_stage && count > 0 &&
        stage < count && sem_time_match(side.step_t_begin, step_t_begin,
                                               m_smallest_fine_step) &&
        (stage == 0 || side.method == method);
    std::string local_failure_text = !m_window_open || !side.step_in_progress
        ? "SBM interface stage arrived without an active physical step"
        : side.stage_open ? "SBM interface stage is already active"
        : count == 0 ? "SBM interface does not support this host integrator"
        : stage != side.pending_stage
            ? "SBM interface stage is duplicate, skipped, or out of order"
                : !sem_time_match(side.step_t_begin, step_t_begin,
                                         m_smallest_fine_step)
                ? "SBM interface stage changed its physical-step start time"
                : "SBM interface host integrator changed during a step";
    if (!all_ranks_verdict(rank_ok, local_failure_text,
                          "SBM interface stage is invalid on another MPI rank",
                          diagnostic)) {
        return false;
    }
    if (stage == 0) { side.method = method; }
    side.stage_open = true;
    side.comp_touched.assign(static_cast<std::size_t>(m_ncomp), 0);
    return true;
}

bool
SBMAMRSeamLedger::fold_stage_rates (
    const bool on_coarse_side,
    const atmsim_ancillary::FaceFluxRate& committed_rate,
    const std::vector<int>& chunk_comp_ids,
    const double ledger_time_weight,
    std::string& diagnostic)
{
    diagnostic.clear();
    SeamSide& side = on_coarse_side ? m_coarse_seam : m_fine_seam;
    bool rank_ok = m_ya_ledger != nullptr && side.stage_open &&
        std::isfinite(ledger_time_weight) && ledger_time_weight >= 0.0 &&
        atmsim_ancillary::FaceLayoutMatchesCells(
            committed_rate, on_coarse_side ? m_coarse_boxes : m_fine_ba,
            on_coarse_side ? m_coarse_mapping : m_fine_dm);
    std::string local_failure_text = m_ya_ledger == nullptr
        ? "SBM interface register is undefined"
        : !side.stage_open ? "accepted SBM face rates arrived outside a stage"
        : !std::isfinite(ledger_time_weight) || ledger_time_weight < 0.0
            ? "SBM accepted face rates have an invalid completed-step coefficient"
            : "accepted SBM face-rate layout does not match the interface grid";
    if (rank_ok && (chunk_comp_ids.empty() || chunk_comp_ids.size() >
            static_cast<std::size_t>(committed_rate.nComp()))) {
        rank_ok = false;
        local_failure_text = "SBM chunk component map does not match its accepted-rate FAB";
    }
    if (rank_ok) {
        std::vector<unsigned char> local_comp_flags(static_cast<std::size_t>(m_ncomp), 0);
        for (const int component : chunk_comp_ids) {
            if (component < 0 || component >= m_ncomp ||
                side.comp_touched[static_cast<std::size_t>(component)] != 0 ||
                local_comp_flags[static_cast<std::size_t>(component)] != 0) {
                rank_ok = false;
                local_failure_text = "SBM chunk contains an invalid or duplicate global component";
                break;
            }
            local_comp_flags[static_cast<std::size_t>(component)] = 1;
        }
    }
    if (!all_ranks_verdict(rank_ok, local_failure_text,
                          "accepted SBM face-rate chunk is invalid on another MPI rank",
                          diagnostic)) {
        return false;
    }

    if (ledger_time_weight != 0.0) {
        const auto& grids = on_coarse_side ? m_coarse_boxes : m_fine_ba;
        const auto& mapping = on_coarse_side ? m_coarse_mapping : m_fine_dm;
        amrex::MultiFab cell_scratch(grids, mapping, 1, 0,
                                    amrex::MFInfo().SetAlloc(false));
        const auto dx = (on_coarse_side ? m_coarse_grid : m_fine_geom).CellSizeArray();
        const amrex::RunOn run_on = amrex::Gpu::inLaunchRegion()
            ? amrex::RunOn::Gpu : amrex::RunOn::Host;
        for (amrex::MFIter mfi(cell_scratch, amrex::TilingIfNotGPU());
             mfi.isValid(); ++mfi) {
            std::array<amrex::FArrayBox const*, AMREX_SPACEDIM> fluxes{};
            for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
                fluxes[static_cast<std::size_t>(dir)] =
                    &committed_rate.dir(dir)[mfi];
            }
            for (std::size_t first = 0; first < chunk_comp_ids.size();) {
                std::size_t end = first + 1U;
                while (end < chunk_comp_ids.size() &&
                       chunk_comp_ids[end] ==
                           chunk_comp_ids[end - 1U] + 1) {
                    ++end;
                }
                const int local = static_cast<int>(first);
                const int global_comp_id = chunk_comp_ids[first];
                const int count = static_cast<int>(end - first);
                if (on_coarse_side) {
                    m_ya_ledger->CrseAdd(mfi, fluxes, dx.data(),
                        static_cast<amrex::Real>(ledger_time_weight),
                        local, global_comp_id, count, run_on);
                } else {
                    m_ya_ledger->FineAdd(mfi, fluxes, dx.data(),
                        static_cast<amrex::Real>(ledger_time_weight),
                        local, global_comp_id, count, run_on);
                }
                first = end;
            }
        }
        amrex::Gpu::streamSynchronize();
    }
    for (const int component : chunk_comp_ids) {
        side.comp_touched[static_cast<std::size_t>(component)] = 1;
    }
    return true;
}

bool
SBMAMRSeamLedger::close_stage (const bool on_coarse_side,
                                  std::string& diagnostic)
{
    diagnostic.clear();
    SeamSide& side = on_coarse_side ? m_coarse_seam : m_fine_seam;
    const bool every_component_logged = std::all_of(
        side.comp_touched.begin(), side.comp_touched.end(),
        [](const unsigned char seen) { return seen != 0; });
    const bool rank_ok = side.stage_open && every_component_logged;
    const std::string local_failure_text = !side.stage_open
        ? "SBM interface stage finish requires an open stage"
        : "SBM interface stage omitted one or more global spectral components";
    if (!all_ranks_verdict(rank_ok, local_failure_text,
                          "SBM interface stage is incomplete on another MPI rank",
                          diagnostic)) {
        return false;
    }
    side.stage_open = false;
    ++side.pending_stage;
    return true;
}

bool
SBMAMRSeamLedger::commit_level_step (const bool on_coarse_side,
                                       const double step_t_begin,
                                       const double step_stop_time,
                                       std::string& diagnostic)
{
    diagnostic.clear();
    SeamSide& side = on_coarse_side ? m_coarse_seam : m_fine_seam;
    const bool all_stages_done = side.pending_stage == stage_total(side.method);
    bool rank_ok = side.step_in_progress && !side.stage_open && all_stages_done &&
        sem_time_match(step_t_begin, side.step_t_begin, m_smallest_fine_step) &&
        sem_time_match(step_stop_time, side.step_stop_time, m_smallest_fine_step);
    std::string local_failure_text = !side.step_in_progress
        ? "SBM interface level-step acceptance has no active step"
        : side.stage_open ? "SBM interface level-step acceptance found an open stage"
        : !all_stages_done ? "SBM interface level step omitted one or more host stages"
        : "SBM interface level-step acceptance changed its semantic times";
    if (rank_ok && on_coarse_side) {
        rank_ok = sem_time_match(step_t_begin, m_window_start,
                                         m_smallest_fine_step) &&
                   sem_time_match(step_stop_time, m_window_stop,
                                         m_smallest_fine_step) &&
                   !m_coarse_step_committed;
        if (!rank_ok) {
            local_failure_text = "accepted coarse SBM step does not match its interval";
        }
    } else if (rank_ok) {
        const double fine_substep_dt = (m_window_stop - m_window_start) /
                               static_cast<double>(m_planned_substeps);
        const double planned_begin = m_window_start +
            static_cast<double>(m_substeps_done) * fine_substep_dt;
        rank_ok = m_coarse_step_committed &&
            sem_time_match(step_t_begin, planned_begin, m_smallest_fine_step) &&
            sem_time_match(step_stop_time, planned_begin + fine_substep_dt,
                                  m_smallest_fine_step) &&
            m_substeps_done < m_planned_substeps;
        if (!rank_ok) {
            local_failure_text = "accepted fine SBM step is missing, duplicated, or out of order";
        }
    }
    if (!all_ranks_verdict(rank_ok, local_failure_text,
                          "SBM interface level step was rejected on another MPI rank",
                          diagnostic)) {
        return false;
    }
    side.step_in_progress = false;
    side.step_committed = true;
    if (on_coarse_side) {
        m_coarse_step_committed = true;
    } else {
        ++m_substeps_done;
    }
    return true;
}

bool
SBMAMRSeamLedger::flux_ready () const noexcept
{
    return m_window_open && !m_mcoef_drained && m_coarse_step_committed &&
        m_substeps_done == m_planned_substeps &&
        !m_coarse_seam.step_in_progress && !m_fine_seam.step_in_progress &&
        !m_coarse_seam.stage_open && !m_fine_seam.stage_open;
}

bool
SBMAMRSeamLedger::has_unsettled_amount () const noexcept
{
    return m_window_open && !m_mcoef_drained;
}

bool
SBMAMRSeamLedger::reflux (amrex::MultiFab& mapped_trial,
                            std::string& diagnostic)
{
    diagnostic.clear();
    const bool trial_matches = m_ya_ledger != nullptr &&
        mapped_trial.nComp() == m_ncomp &&
        mapped_trial.boxArray() == m_coarse_boxes &&
        mapped_trial.DistributionMap() == m_coarse_mapping;
    const bool no_comp_flushed = std::none_of(
        m_comp_touched.begin(), m_comp_touched.end(),
        [] (const unsigned char seen) { return seen != 0; });
    const bool rank_ok = flux_ready() && !m_flux_applied &&
                          trial_matches && no_comp_flushed;
    const std::string local_failure_text = !flux_ready()
        ? "SBM YA reflux requires one accepted coarse step and every accepted fine substep"
        : m_flux_applied || !no_comp_flushed
            ? "SBM YA reflux candidate was already applied for this pending interval"
        : "SBM YA reflux candidate does not match the coarse full-component layout";
    if (!all_ranks_verdict(rank_ok, local_failure_text,
                          "SBM YA reflux preflight failed on another MPI rank",
                          diagnostic)) {
        return false;
    }
    m_ya_ledger->Reflux(mapped_trial, 0, 0, m_ncomp);
    amrex::Gpu::streamSynchronize();
    std::fill(m_comp_touched.begin(),
              m_comp_touched.end(), 1);
    m_flux_applied = true;
    return true;
}

bool SBMAMRSeamLedger::flush_components (
    amrex::MultiFab& reflux_increment,
    const std::vector<int>& global_comp_ids,
    std::string& diagnostic)
{
    diagnostic.clear();
    bool mapping_valid = m_ya_ledger != nullptr && !global_comp_ids.empty() &&
        reflux_increment.nComp() >= static_cast<int>(global_comp_ids.size()) &&
        reflux_increment.boxArray() == m_coarse_boxes &&
        reflux_increment.DistributionMap() == m_coarse_mapping &&
        m_comp_touched.size() == static_cast<std::size_t>(m_ncomp);
    std::vector<int> comps_now(static_cast<std::size_t>(m_ncomp), 0);
    for (const int component : global_comp_ids) {
        if (component < 0 || component >= m_ncomp ||
            (component >= 0 && component < m_ncomp &&
             (m_comp_touched[static_cast<std::size_t>(component)] != 0 ||
              comps_now[static_cast<std::size_t>(component)] != 0))) {
            mapping_valid = false;
        } else {
            comps_now[static_cast<std::size_t>(component)] = 1;
        }
    }
    const bool rank_ok = flux_ready() && !m_flux_applied && mapping_valid;
    const std::string local_failure_text = !flux_ready()
        ? "SBM YA reflux requires one accepted coarse step and every accepted fine substep"
        : m_flux_applied
            ? "SBM YA reflux candidate was already applied for this pending interval"
        : "SBM YA correction chunk has an invalid layout or repeated component mapping";
    if (!all_ranks_verdict(rank_ok, local_failure_text,
                          "SBM YA reflux preflight failed on another MPI rank",
                          diagnostic)) {
        return false;
    }

    std::size_t first = 0;
    while (first < global_comp_ids.size()) {
        std::size_t end = first + 1U;
        while (end < global_comp_ids.size() &&
               global_comp_ids[end] == global_comp_ids[end - 1U] + 1) {
            ++end;
        }
        const int source_slot = global_comp_ids[first];
        const int target_comp = static_cast<int>(first);
        const int count = static_cast<int>(end - first);
        m_ya_ledger->Reflux(reflux_increment, source_slot,
                           target_comp, count);
        ++m_flux_call_tally;
        amrex::Gpu::streamSynchronize();
        ++m_flux_sync_tally;
        for (std::size_t index = first; index < end; ++index) {
            m_comp_touched[static_cast<std::size_t>(
                global_comp_ids[index])] = 1;
        }
        first = end;
    }
    m_flux_applied = std::all_of(m_comp_touched.begin(),
                                   m_comp_touched.end(),
                                   [] (const unsigned char seen) { return seen != 0; });
    return true;
}

bool
SBMAMRSeamLedger::drop_pending_window (std::string& diagnostic)
{
    diagnostic.clear();
    const bool rank_ok = m_ya_ledger != nullptr && m_window_open &&
                          !m_mcoef_drained;
    const std::string local_failure_text = m_ya_ledger == nullptr
        ? "SBM interface register is undefined"
        : "SBM interface interval has no pending amount to discard";
    if (!all_ranks_verdict(rank_ok, local_failure_text,
                          "SBM rejected interface interval is invalid on another MPI rank",
                          diagnostic)) {
        return false;
    }
    m_ya_ledger->reset();
    m_window_open = false;
    m_mcoef_drained = true;
    m_flux_applied = false;
    m_coarse_step_committed = false;
    m_smallest_fine_step = 0.0;
    m_substeps_done = 0;
    std::fill(m_comp_touched.begin(),
              m_comp_touched.end(), 0);
    clear_edge(m_coarse_seam);
    clear_edge(m_fine_seam);
    return true;
}

bool
SBMAMRSeamLedger::probe_commit_pending (std::string& diagnostic) const
{
    diagnostic.clear();
    const bool all_comps_flushed = std::all_of(
        m_comp_touched.begin(), m_comp_touched.end(),
        [] (const unsigned char seen) { return seen != 0; });
    const bool rank_ok = flux_ready() && m_flux_applied &&
                          all_comps_flushed;
    const std::string local_failure_text = !flux_ready()
        ? "SBM YA amount cannot be consumed before all level steps are accepted"
        : "SBM YA amount cannot be consumed before a reflux candidate was formed";
    return all_ranks_verdict(rank_ok, local_failure_text,
                            "SBM YA amount consumption was rejected on another MPI rank",
                            diagnostic);
}

bool
SBMAMRSeamLedger::commit_pending_amount (std::string& diagnostic)
{
    if (!probe_commit_pending(diagnostic)) { return false; }
    m_ya_ledger->reset();
    m_mcoef_drained = true;
    m_window_open = false;
    m_flux_applied = false;
    m_coarse_step_committed = false;
    m_smallest_fine_step = 0.0;
    m_substeps_done = 0;
    std::fill(m_comp_touched.begin(),
              m_comp_touched.end(), 0);
    clear_edge(m_coarse_seam);
    clear_edge(m_fine_seam);
    return true;
}

}
