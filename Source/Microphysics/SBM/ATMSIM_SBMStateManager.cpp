#include "ATMSIM_SBMStateManager.H"
#include "ATMSIM_SBMAMRTime.H"
#include "AncillaryState/ATMSIM_AuxiliaryMappedTransport.H"

#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <utility>

namespace atmsim_sbm {

SBMLevelStore::SBMLevelStore (SBMSchema layout, const int nlevels)
    : m_state_plan(std::move(layout)), m_auxiliary_mapping(m_state_plan)
{
    if (nlevels <= 0) throw std::invalid_argument("SBM state manager needs at least one level");
    m_levels.resize(static_cast<std::size_t>(nlevels));
}

SBMLevelStore::TimedStatePair& SBMLevelStore::level (const int lev)
{
    if (lev < 0 || lev >= nlevels()) throw std::out_of_range("SBM level is outside the manager");
    return m_levels[static_cast<std::size_t>(lev)];
}

const SBMLevelStore::TimedStatePair& SBMLevelStore::level (const int lev) const
{
    if (lev < 0 || lev >= nlevels()) throw std::out_of_range("SBM level is outside the manager");
    return m_levels[static_cast<std::size_t>(lev)];
}

bool SBMLevelStore::is_defined (const int lev) const
{
    const auto& state = level(lev);
    return state.old_state != nullptr && state.new_state != nullptr;
}

void SBMLevelStore::define (const int lev, const amrex::BoxArray& grids,
                              const amrex::DistributionMapping& mapping,
                              const double current_time, const int ngrow)
{
    if (ngrow < 0) throw std::invalid_argument("SBM ghost width cannot be negative");
    if (!std::isfinite(current_time)) {
        throw std::invalid_argument("SBM current semantic time must be finite");
    }
    auto& state = level(lev);
    if (state.old_state || state.new_state) {
        throw std::logic_error("SBM level state is already defined");
    }

    state.old_state = std::make_unique<amrex::MultiFab>(
        grids, mapping, m_state_plan.ncomp(), ngrow);
    state.new_state = std::make_unique<amrex::MultiFab>(
        grids, mapping, m_state_plan.ncomp(), ngrow);
    state.old_state->setVal(amrex::Real(0.0));
    state.new_state->setVal(amrex::Real(0.0));
    state.old_is_ready = false;
    state.new_is_ready = true;
    state.old_time = 0.0;
    state.new_time = current_time;
    state.step_in_progress = false;
}

void SBMLevelStore::destroy (const int lev)
{
    level(lev) = TimedStatePair{};
}

const amrex::MultiFab& SBMLevelStore::old_state (const int lev) const
{
    const auto& state = level(lev);
    if (!state.old_state || !state.old_is_ready) {
        throw std::logic_error("SBM old spectral view is invalid at this lifecycle point");
    }
    return *state.old_state;
}

double SBMLevelStore::old_time (const int lev) const
{
    static_cast<void>(old_state(lev));
    return level(lev).old_time;
}

bool SBMLevelStore::old_is_ready (const int lev) const
{
    return level(lev).old_state != nullptr && level(lev).old_is_ready;
}

const amrex::MultiFab& SBMLevelStore::new_state (const int lev) const
{
    const auto& state = level(lev);
    if (!state.new_state || !state.new_is_ready) {
        throw std::logic_error("SBM new spectral view is invalid until a stage is accepted");
    }
    return *state.new_state;
}

double SBMLevelStore::new_time (const int lev) const
{
    static_cast<void>(new_state(lev));
    return level(lev).new_time;
}

bool SBMLevelStore::new_is_ready (const int lev) const
{
    return level(lev).new_state != nullptr && level(lev).new_is_ready;
}

amrex::MultiFab& SBMLevelStore::writable_init_state (const int lev)
{
    auto& state = level(lev);
    if (!state.new_state || !state.new_is_ready || state.old_is_ready || state.step_in_progress) {
        throw std::logic_error(
            "SBM accepted new state can be edited only before the first physical step");
    }
    return *state.new_state;
}

amrex::MultiFab& SBMLevelStore::stage_target_storage (const int lev)
{
    auto& state = level(lev);
    if (!state.new_state || !state.step_in_progress) {
        throw std::logic_error("SBM new target storage requires an active physical step");
    }
    return *state.new_state;
}

bool SBMLevelStore::open_step (const int lev, const double step_t_before,
                                  std::string& diagnostic,
                                  const std::optional<double> dt_min)
{
    diagnostic.clear();
    auto& state = level(lev);
    if (!state.old_state || !state.new_state) {
        diagnostic = "SBM begin-step requested for an undefined level";
        return false;
    }
    if (!std::isfinite(step_t_before)) {
        diagnostic = "SBM begin-step time is nonfinite";
        return false;
    }
    if (state.step_in_progress) {
        diagnostic = "SBM begin-step requested while the prior physical step is active";
        return false;
    }
    if (!state.new_is_ready) {
        diagnostic = "SBM begin-step has no accepted current/new spectrum";
        return false;
    }
    const bool times_match = dt_min.has_value()
        ? sem_time_match(state.new_time, step_t_before, *dt_min)
        : clock_matches_exact(state.new_time, step_t_before);
    if (!times_match) {
        std::ostringstream message;
        message.precision(17);
        message << "SBM begin-step time mismatch at level " << lev
                << ": expected host step-old time " << step_t_before
                << ", accepted spectral time " << state.new_time
                << ", lifecycle=accepted new state, step inactive";
        diagnostic = message.str();
        return false;
    }

    std::swap(state.old_state, state.new_state);
    state.old_time = step_t_before;
    state.old_is_ready = true;
    state.new_is_ready = false;
    state.step_in_progress = true;
    return true;
}

bool SBMLevelStore::commit_stage_target (const int lev, const double stage_out_time,
                                          const bool closes_time_step,
                                          std::string& diagnostic)
{
    diagnostic.clear();
    auto& state = level(lev);
    if (!state.old_state || !state.new_state || !state.step_in_progress || !state.old_is_ready) {
        diagnostic = "SBM stage target cannot be accepted without an active old/new lifecycle";
        return false;
    }
    if (!std::isfinite(stage_out_time)) {
        diagnostic = "SBM stage target semantic time is nonfinite";
        return false;
    }
    state.new_time = stage_out_time;
    state.new_is_ready = true;
    if (closes_time_step) state.step_in_progress = false;
    return true;
}

bool SBMLevelStore::commit_synced_state (
    const int lev, const amrex::MultiFab& candidate,
    const double logical_stamp, std::string& diagnostic)
{
    if (!can_commit_synced_state(lev, candidate, logical_stamp,
                                       diagnostic)) {
        return false;
    }
    publish_synced_state(lev, candidate);
    return true;
}

bool SBMLevelStore::can_commit_synced_state (
    const int lev, const amrex::MultiFab& candidate,
    const double logical_stamp, std::string& diagnostic) const
{
    diagnostic.clear();
    const auto& state = level(lev);
    const double scale = std::max({1.0, std::abs(logical_stamp),
                                   std::abs(state.new_time)});
    const bool time_agree_ok = std::isfinite(logical_stamp) &&
        std::abs(logical_stamp - state.new_time) <=
            64.0 * std::numeric_limits<double>::epsilon() * scale;
    const bool rank_ok = state.new_state != nullptr && state.new_is_ready &&
        !state.step_in_progress && time_agree_ok &&
        candidate.nComp() == m_state_plan.ncomp() &&
        atmsim_ancillary::SameBoxLayout(candidate, *state.new_state);
    int vote = rank_ok ? 1 : 0;
    amrex::ParallelDescriptor::ReduceIntMin(vote);
    if (vote == 0) {
        diagnostic = rank_ok
            ? "SBM synchronized candidate is invalid on another MPI rank"
            : "SBM synchronized candidate must match the accepted level layout and time";
        return false;
    }
    return true;
}

void SBMLevelStore::publish_synced_state (
    const int lev, const amrex::MultiFab& candidate)
{
    auto& state = level(lev);
    AMREX_ALWAYS_ASSERT(state.new_state != nullptr && state.new_is_ready &&
                        !state.step_in_progress &&
                        candidate.nComp() == m_state_plan.ncomp() &&
                        atmsim_ancillary::SameBoxLayout(candidate,
                                                      *state.new_state));
    amrex::MultiFab::Copy(*state.new_state, candidate, 0, 0,
                          m_state_plan.ncomp(), 0);
}

bool SBMLevelStore::can_swap_level (
    const int lev, const amrex::MultiFab& candidate,
    const double logical_stamp, std::string& diagnostic) const
{
    diagnostic.clear();
    const auto& state = level(lev);
    const double scale = std::max({1.0, std::abs(logical_stamp),
                                   std::abs(state.new_time)});
    const bool time_agree_ok = std::isfinite(logical_stamp) &&
        std::abs(logical_stamp - state.new_time) <=
            64.0 * std::numeric_limits<double>::epsilon() * scale;
    const bool rank_ok = state.old_state != nullptr &&
        state.new_state != nullptr && state.new_is_ready && !state.step_in_progress &&
        time_agree_ok && candidate.ok() &&
        candidate.nComp() == m_state_plan.ncomp() &&
        candidate.nGrowVect() == state.new_state->nGrowVect();
    int vote = rank_ok ? 1 : 0;
    amrex::ParallelDescriptor::ReduceIntMin(vote);
    if (vote == 0) {
        diagnostic = rank_ok
            ? "SBM regrid candidate is invalid on another MPI rank"
            : "SBM regrid candidate must replace a synchronized accepted level "
              "with the same components, ghost width, and semantic time";
        return false;
    }
    return true;
}

void SBMLevelStore::swap_level (const int lev,
                                     amrex::MultiFab&& candidate,
                                     const double logical_stamp)
{
    auto& state = level(lev);
    AMREX_ALWAYS_ASSERT(state.old_state != nullptr &&
                        state.new_state != nullptr && state.new_is_ready &&
                        !state.step_in_progress && candidate.ok() &&
                        candidate.nComp() == m_state_plan.ncomp() &&
                        candidate.nGrowVect() == state.new_state->nGrowVect() &&
                        std::isfinite(logical_stamp));
    state.old_state.reset();
    state.new_state = std::make_unique<amrex::MultiFab>(std::move(candidate));
    state.old_state = std::make_unique<amrex::MultiFab>(
        state.new_state->boxArray(), state.new_state->DistributionMap(),
        m_state_plan.ncomp(), state.new_state->nGrowVect());
    state.old_state->setVal(amrex::Real(0.0));
    state.old_is_ready = false;
    state.old_time = 0.0;
    state.new_is_ready = true;
    state.new_time = logical_stamp;
    state.step_in_progress = false;
}

bool SBMLevelStore::step_in_progress (const int lev) const
{
    return level(lev).step_in_progress;
}

void SBMLevelStore::fill_core_from_state (const int lev, amrex::MultiFab& core,
                                       const int cloud_state_index,
                                       const int rain_state_index) const
{
    const auto& spectrum = new_state(lev);
    if (cloud_state_index < 0 || rain_state_index < 0 ||
        cloud_state_index >= core.nComp() || rain_state_index >= core.nComp()) {
        throw std::invalid_argument("SBM compact projection target is outside core state");
    }
    if (!(spectrum.boxArray() == core.boxArray()) ||
        !(spectrum.DistributionMap() == core.DistributionMap())) {
        throw std::invalid_argument("SBM spectrum and core state must share a level layout");
    }
    for (amrex::MFIter mfi(core); mfi.isValid(); ++mfi) {
        m_auxiliary_mapping.split_into_core(mfi.validbox(), spectrum.const_array(mfi),
                                   core.array(mfi), cloud_state_index, rain_state_index);
    }
}

}
