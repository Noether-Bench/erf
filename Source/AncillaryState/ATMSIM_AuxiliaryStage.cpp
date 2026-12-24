#include "ATMSIM_AuxiliaryStage.H"

#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace atmsim_ancillary {
namespace {

bool is_time_matched_view (const TimedReadView& view,
                       const double required_time) noexcept
{
    return view.field != nullptr && view.component >= 0 &&
           view.component < view.field->nComp() &&
           std::isfinite(view.time) && view.time == required_time;
}

bool buffers_alias (const amrex::MultiFab& lhs, const amrex::MultiFab& rhs)
{
    if (&lhs == &rhs) { return true; }
    if (!SameBoxLayout(lhs, rhs)) { return false; }
    for (amrex::MFIter mfi(lhs); mfi.isValid(); ++mfi) {
        const auto& lhs_tile = lhs[mfi];
        const auto& rhs_tile = rhs[mfi];
        const auto lhs_data_start = reinterpret_cast<std::uintptr_t>(lhs_tile.dataPtr());
        const auto rhs_data_start = reinterpret_cast<std::uintptr_t>(rhs_tile.dataPtr());
        const auto lhs_byte_span = static_cast<std::uintptr_t>(lhs_tile.box().numPts()) *
                              static_cast<std::uintptr_t>(lhs_tile.nComp()) * sizeof(amrex::Real);
        const auto rhs_byte_span = static_cast<std::uintptr_t>(rhs_tile.box().numPts()) *
                              static_cast<std::uintptr_t>(rhs_tile.nComp()) * sizeof(amrex::Real);
        if (lhs_data_start < rhs_data_start + rhs_byte_span && rhs_data_start < lhs_data_start + lhs_byte_span) {
            return true;
        }
    }
    return false;
}

}

int HostSchemeStageCount (const HostTimeScheme method) noexcept
{
    switch (method) {
    case HostTimeScheme::CompressibleThreeStage: return 3;
    case HostTimeScheme::AnelasticTwoStage: return 2;
    case HostTimeScheme::AnelasticHalfStep: return 2;
    }
    return 0;
}

const char* HostSchemeName (const HostTimeScheme method) noexcept
{
    switch (method) {
    case HostTimeScheme::CompressibleThreeStage: return "CompressibleThreeStage";
    case HostTimeScheme::AnelasticTwoStage: return "AnelasticTwoStage";
    case HostTimeScheme::AnelasticHalfStep: return "AnelasticHalfStep";
    }
    return "Unknown";
}

bool MakeAncillaryStageRecipe (const HostTimeScheme method,
                               const int stage,
                               const double host_stage_dt,
                               StageRecurrence& recipe,
                               std::string& diagnostic)
{
    diagnostic.clear();
    recipe = {};
    if (!std::isfinite(host_stage_dt) || !(host_stage_dt > 0.0)) {
        diagnostic = "host stage interval must be finite and positive";
        return false;
    }
    if (stage < 0 || stage >= HostSchemeStageCount(method)) {
        diagnostic = "stage index is outside the selected host integrator sequence";
        return false;
    }

    if (method == HostTimeScheme::CompressibleThreeStage ||
        method == HostTimeScheme::AnelasticHalfStep) {
        recipe.limiter_base_state = LimiterBaseState::StepStart;
        recipe.anchor_coef = 1.0;
        recipe.limiter_dt = host_stage_dt;
        recipe.face_rate_time_factor = host_stage_dt;
        if (stage + 1 == HostSchemeStageCount(method)) {
            recipe.ledger_time_weight = host_stage_dt;
        }
    } else if (method == HostTimeScheme::AnelasticTwoStage) {
        if (stage == 0) {
            recipe.limiter_base_state = LimiterBaseState::StepStart;
            recipe.anchor_coef = 1.0;
            recipe.limiter_dt = host_stage_dt;
            recipe.face_rate_time_factor = host_stage_dt;
            recipe.ledger_time_weight = 0.5 * host_stage_dt;
        } else {
            recipe.limiter_base_state = LimiterBaseState::Input;
            recipe.anchor_coef = 0.5;
            recipe.input_coef = 0.5;
            recipe.limiter_dt = host_stage_dt;
            recipe.face_rate_time_factor = 0.5 * host_stage_dt;
            recipe.ledger_time_weight = 0.5 * host_stage_dt;
        }
    }
    return true;
}

bool DeriveIntensiveFields (const TimedReadView& input_state_view,
                                   const TimedReadView& input_density_view,
                                   const double stage_in_time,
                                   amrex::MultiFab& intensive,
                                   const FieldCheckPolicy validation,
                                   std::string& diagnostic)
{
    diagnostic.clear();
    if (!std::isfinite(stage_in_time) ||
        !is_time_matched_view(input_state_view, stage_in_time) ||
        !is_time_matched_view(input_density_view, stage_in_time)) {
        diagnostic = "auxiliary intensive state requires state and density views at stage_in_time";
        return false;
    }
    if (!SameBoxLayout(intensive, *input_state_view.field) ||
        !SameBoxLayout(intensive, *input_density_view.field) ||
        intensive.nComp() < 1) {
        diagnostic = "auxiliary intensive state fields must share a cell layout";
        return false;
    }
    if (validation == FieldCheckPolicy::Global) {
        if (!CheckPositiveFiniteComponent(*input_density_view.field, input_density_view.component, diagnostic)) {
            return false;
        }
    } else if (validation != FieldCheckPolicy::SkipValidation) {
        diagnostic = "auxiliary intensive state received an unknown validation policy";
        return false;
    }
    for (amrex::MFIter mfi(intensive, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box bx = mfi.tilebox();
        const auto state = input_state_view.field->const_array(mfi);
        const auto rho = input_density_view.field->const_array(mfi);
        const auto out = intensive.array(mfi);
        const int state_comp = input_state_view.component;
        const int density_comp = input_density_view.component;
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            out(i, j, k, 0) = state(i, j, k, state_comp) / rho(i, j, k, density_comp);
        });
    }
    if (validation == FieldCheckPolicy::Global) {
        if (!CheckFiniteComponent(intensive, 0, diagnostic)) {
            return false;
        }
    }
    return true;
}

bool TargetStorageIsSeparate (const StageParams& context)
{
    return context.target_state_view.field != nullptr &&
           (context.anchor_state_view.field == nullptr ||
            !buffers_alias(*context.target_state_view.field, *context.anchor_state_view.field)) &&
           (context.input_state_view.field == nullptr ||
            !buffers_alias(*context.target_state_view.field, *context.input_state_view.field));
}

void ApplyFaceRateBlend (const StageParams& context,
                                const FaceFluxRate& rate,
                                const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& inv_cell_size,
                                const int rate_slot)
{
    AMREX_ALWAYS_ASSERT(context.level >= 0 && context.stage >= 0);
    AMREX_ALWAYS_ASSERT(std::isfinite(context.step_t_before));
    AMREX_ALWAYS_ASSERT(std::isfinite(context.stage_in_time));
    AMREX_ALWAYS_ASSERT(std::isfinite(context.stage_out_time));
    AMREX_ALWAYS_ASSERT(is_time_matched_view(context.anchor_state_view, context.step_t_before));
    AMREX_ALWAYS_ASSERT(is_time_matched_view(context.input_state_view, context.stage_in_time));
    AMREX_ALWAYS_ASSERT(context.target_state_view.field != nullptr);
    AMREX_ALWAYS_ASSERT(context.target_state_view.component >= 0 &&
                        context.target_state_view.component < context.target_state_view.field->nComp());
    AMREX_ALWAYS_ASSERT(std::isfinite(context.target_state_view.time) &&
                        context.target_state_view.time == context.stage_out_time);
    AMREX_ALWAYS_ASSERT(is_time_matched_view(context.anchor_density_view, context.step_t_before));
    AMREX_ALWAYS_ASSERT(is_time_matched_view(context.input_density_view, context.stage_in_time));
    AMREX_ALWAYS_ASSERT(is_time_matched_view(context.target_density_view, context.stage_out_time));
    AMREX_ALWAYS_ASSERT(is_time_matched_view(context.anchor_measure_view, context.step_t_before));
    AMREX_ALWAYS_ASSERT(is_time_matched_view(context.input_measure_view, context.stage_in_time));
    AMREX_ALWAYS_ASSERT(is_time_matched_view(context.target_measure_view, context.stage_out_time));
    AMREX_ALWAYS_ASSERT(context.carrier_fields.x != nullptr && context.carrier_fields.y != nullptr &&
                        context.carrier_fields.z != nullptr);
    AMREX_ALWAYS_ASSERT(rate.is_defined() && rate_slot >= 0 &&
                        rate_slot < rate.nComp());
    AMREX_ALWAYS_ASSERT(TargetStorageIsSeparate(context));

    const auto& target = *context.target_state_view.field;
    const auto& anchor = *context.anchor_state_view.field;
    const auto& input = *context.input_state_view.field;
    const auto& anchor_measure = *context.anchor_measure_view.field;
    const auto& input_measure = *context.input_measure_view.field;
    const auto& target_measure = *context.target_measure_view.field;
    AMREX_ALWAYS_ASSERT(SameBoxLayout(target, anchor));
    AMREX_ALWAYS_ASSERT(SameBoxLayout(target, input));
    AMREX_ALWAYS_ASSERT(SameBoxLayout(target, *context.anchor_density_view.field));
    AMREX_ALWAYS_ASSERT(SameBoxLayout(target, *context.input_density_view.field));
    AMREX_ALWAYS_ASSERT(SameBoxLayout(target, *context.target_density_view.field));
    AMREX_ALWAYS_ASSERT(SameBoxLayout(target, anchor_measure));
    AMREX_ALWAYS_ASSERT(SameBoxLayout(target, input_measure));
    AMREX_ALWAYS_ASSERT(SameBoxLayout(target, target_measure));
    AMREX_ALWAYS_ASSERT(FaceLayoutMatchesCells(rate, target));

    const amrex::Real anchor_coef = static_cast<amrex::Real>(context.recurrence.anchor_coef);
    const amrex::Real input_coef = static_cast<amrex::Real>(context.recurrence.input_coef);
    const amrex::Real face_rate_coef =
        static_cast<amrex::Real>(context.recurrence.face_rate_time_factor);
    const amrex::Real dx = inv_cell_size[0];
    const amrex::Real dy = inv_cell_size[1];
    const amrex::Real dz = inv_cell_size[2];

    for (amrex::MFIter mfi(target, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box bx = mfi.tilebox();
        const auto ua = anchor.const_array(mfi);
        const auto ui = input.const_array(mfi);
        const auto ut = context.target_state_view.field->array(mfi);
        const auto oa = anchor_measure.const_array(mfi);
        const auto oi = input_measure.const_array(mfi);
        const auto target_measure_arr = target_measure.const_array(mfi);
        const auto fx = rate.dir(0).const_array(mfi);
        const auto fy = rate.dir(1).const_array(mfi);
        const auto fz = rate.dir(2).const_array(mfi);
        const int anchor_state_comp = context.anchor_state_view.component;
        const int input_state_comp = context.input_state_view.component;
        const int target_state_comp = context.target_state_view.component;
        const int anchor_measure_comp = context.anchor_measure_view.component;
        const int input_measure_comp = context.input_measure_view.component;
        const int target_measure_comp = context.target_measure_view.component;
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const amrex::Real div = FaceFluxDivergence(
                fx(i + 1, j, k, rate_slot), fx(i, j, k, rate_slot),
                fy(i, j + 1, k, rate_slot), fy(i, j, k, rate_slot),
                fz(i, j, k + 1, rate_slot), fz(i, j, k, rate_slot),
                dx, dy, dz);
            const amrex::Real weighted_target_sum =
                anchor_coef * oa(i, j, k, anchor_measure_comp) * ua(i, j, k, anchor_state_comp) +
                input_coef * oi(i, j, k, input_measure_comp) * ui(i, j, k, input_state_comp) -
                face_rate_coef * div;
            ut(i, j, k, target_state_comp) = weighted_target_sum /
                target_measure_arr(i, j, k, target_measure_comp);
        });
    }
}

void StepFluxAccumulator::define (const amrex::BoxArray& cell_grids,
                                    const amrex::DistributionMapping& dm,
                                    const int ncomp)
{
    m_integral.define(cell_grids, dm, ncomp, 0);
    m_integral.setVal(amrex::Real(0.0));
    m_step_running = false;
    m_step_finished = false;
    m_stage_in_progress = false;
    m_upcoming_stage = 0;
    m_active_stage = -1;
    m_active_stage_coef = amrex::Real(0.0);
    m_step_start_time = 0.0;
    m_slot_written.assign(static_cast<std::size_t>(ncomp), 0);
    m_stage_error_text.clear();
}

void StepFluxAccumulator::keep_first_failure (
    const std::string& diagnostic)
{
    if (m_stage_error_text.empty()) {
        m_stage_error_text = diagnostic.empty()
                                         ? "completed-step flux_tally stage operation failed"
                                         : diagnostic;
    }
}

void StepFluxAccumulator::reset_step_ledger ()
{
    if (m_integral.is_defined()) {
        m_integral.setVal(amrex::Real(0.0));
    }
    m_step_running = false;
    m_step_finished = false;
    m_stage_in_progress = false;
    m_upcoming_stage = 0;
    m_active_stage = -1;
    m_active_stage_coef = amrex::Real(0.0);
    m_step_start_time = 0.0;
    std::fill(m_slot_written.begin(), m_slot_written.end(), 0);
    m_stage_error_text.clear();
}

bool StepFluxAccumulator::admit_stage_rate (const HostTimeScheme method,
                                            const int stage,
                                            const double step_t_before,
                                            const StageRecurrence& recipe,
                                            const FaceFluxRate& rate,
                                            std::string& diagnostic)
{
    diagnostic.clear();
    bool local_stage_passed = true;
    if (!is_defined() || !rate.is_defined() || rate.nComp() != m_integral.nComp()) {
        diagnostic = "completed-step flux_tally and face-rate layouts are not defined compatibly";
        keep_first_failure(diagnostic);
        local_stage_passed = false;
    } else if (!SameFaceLayout(m_integral, rate)) {
        diagnostic = "completed-step flux_tally and face-rate BoxArray/DistributionMapping do not match";
        keep_first_failure(diagnostic);
        local_stage_passed = false;
    }
    if (local_stage_passed) {
        local_stage_passed = enter_stage(method, stage, step_t_before, recipe, diagnostic);
    }
    if (local_stage_passed) {
        for (int component = 0; component < rate.nComp(); ++component) {
            if (!add_weighted_component(rate, component, component, diagnostic)) {
                local_stage_passed = false;
                break;
            }
        }
    }
    const bool accepted = close_stage(diagnostic);
    return local_stage_passed && accepted;
}

namespace {

bool is_finite_nonneg (const double value) noexcept
{
    return std::isfinite(value) && value >= 0.0;
}

}

bool StepFluxAccumulator::enter_stage (const HostTimeScheme method,
                                           const int stage,
                                           const double step_t_before,
                                           const StageRecurrence& recipe,
                                           std::string& diagnostic)
{
    diagnostic.clear();
    if (!m_stage_error_text.empty()) {
        diagnostic = m_stage_error_text;
        return false;
    }
    if (!is_defined()) {
        diagnostic = "completed-step flux_tally storage is not defined";
        keep_first_failure(diagnostic);
        return false;
    }
    if (stage < 0 || stage >= HostSchemeStageCount(method)) {
        diagnostic = "stage index is outside the completed-step flux_tally sequence";
        keep_first_failure(diagnostic);
        return false;
    }
    if (!std::isfinite(step_t_before) ||
        !is_finite_nonneg(recipe.anchor_coef) ||
        !is_finite_nonneg(recipe.input_coef) ||
        !std::isfinite(recipe.limiter_dt) || recipe.limiter_dt <= 0.0 ||
        !std::isfinite(recipe.face_rate_time_factor) || recipe.face_rate_time_factor <= 0.0 ||
        !is_finite_nonneg(recipe.ledger_time_weight)) {
        diagnostic = "completed-step flux_tally received an invalid temporal coefficient";
        keep_first_failure(diagnostic);
        return false;
    }
    const amrex::Real stage_time_weight =
        static_cast<amrex::Real>(recipe.ledger_time_weight);
    if (!amrex::Math::isfinite(stage_time_weight) || stage_time_weight < amrex::Real(0.0)) {
        diagnostic = "completed-step flux_tally weight is not representable in amrex::Real";
        keep_first_failure(diagnostic);
        return false;
    }
    if (m_stage_in_progress) {
        diagnostic = "a completed-step flux_tally stage transaction is already open";
        keep_first_failure(diagnostic);
        return false;
    }

    if (stage == 0) {
        if (m_step_running) {
            diagnostic = "stage 0 arrived while the previous auxiliary step was unfinished";
            keep_first_failure(diagnostic);
            return false;
        }
        m_integral.setVal(amrex::Real(0.0));
        m_step_running = true;
        m_step_finished = false;
        m_time_scheme = method;
        m_step_start_time = step_t_before;
        m_upcoming_stage = 0;
    } else {
        if (!m_step_running) {
            diagnostic = "auxiliary stage arrived before stage 0";
            keep_first_failure(diagnostic);
            return false;
        }
        if (method != m_time_scheme) {
            diagnostic = "host integrator changed during an auxiliary timestep";
            keep_first_failure(diagnostic);
            return false;
        }
        if (step_t_before != m_step_start_time) {
            diagnostic = "step-old time changed during an auxiliary timestep";
            keep_first_failure(diagnostic);
            return false;
        }
    }
    if (stage != m_upcoming_stage) {
        diagnostic = "duplicate, skipped, or out-of-order auxiliary stage";
        keep_first_failure(diagnostic);
        return false;
    }

    std::fill(m_slot_written.begin(), m_slot_written.end(), 0);
    m_stage_in_progress = true;
    m_active_stage = stage;
    m_active_stage_coef = stage_time_weight;
    return true;
}

bool StepFluxAccumulator::add_weighted_component (
    const FaceFluxRate& rate, const int source_slot,
    const int ledger_slot, std::string& diagnostic)
{
    diagnostic.clear();
    const auto fail = [this, &diagnostic] () {
        keep_first_failure(diagnostic);
        return false;
    };
    if (!m_stage_in_progress || !m_step_running || m_active_stage != m_upcoming_stage) {
        diagnostic = "spectral component accumulation requires an open host stage";
        return fail();
    }
    if (!rate.is_defined() || !SameFaceLayout(m_integral, rate)) {
        diagnostic = "completed-step flux_tally and chunk face-rate layouts do not match";
        return fail();
    }
    if (source_slot < 0 || source_slot >= rate.nComp() ||
        ledger_slot < 0 || ledger_slot >= m_integral.nComp()) {
        diagnostic = "completed-step chunk component is outside its source or destination";
        return fail();
    }
    auto& seen = m_slot_written[static_cast<std::size_t>(ledger_slot)];
    if (seen != 0) {
        diagnostic = "completed-step stage contains a duplicate destination component";
        return fail();
    }

    if (m_active_stage_coef != amrex::Real(0.0)) {
        for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
            amrex::MultiFab::Saxpy(m_integral.dir(dir), m_active_stage_coef,
                                   rate.dir(dir), source_slot,
                                   ledger_slot, 1, 0);
        }
    }
    seen = 1;
    return true;
}

bool StepFluxAccumulator::close_stage (std::string& diagnostic)
{
    diagnostic.clear();
    if (!m_stage_error_text.empty()) {
        diagnostic = m_stage_error_text;
    }
    const bool local_stage_consistent =
        m_stage_error_text.empty() && m_stage_in_progress && m_step_running &&
        m_active_stage == m_upcoming_stage &&
        m_active_stage >= 0 && m_active_stage < HostSchemeStageCount(m_time_scheme);
    if (!local_stage_consistent && diagnostic.empty()) {
        diagnostic = "completed-step stage finish requires an open host stage";
    }

    bool every_component_logged = true;
    for (std::size_t component = 0; component < m_slot_written.size(); ++component) {
        if (m_slot_written[component] == 0) {
            every_component_logged = false;
            if (diagnostic.empty()) {
                diagnostic =
                    "completed-step stage omitted destination component " +
                    std::to_string(component);
            }
        }
    }

    int local_stage_tag = 0;
    if (local_stage_consistent && every_component_logged) {
        switch (m_time_scheme) {
        case HostTimeScheme::CompressibleThreeStage:
            local_stage_tag = 1 + m_active_stage;
            break;
        case HostTimeScheme::AnelasticTwoStage:
            local_stage_tag = 4 + m_active_stage;
            break;
        case HostTimeScheme::AnelasticHalfStep:
            local_stage_tag = 7 + m_active_stage;
            break;
        }
    }
    const bool is_final_stage = local_stage_tag != 0 &&
                                m_upcoming_stage + 1 == HostSchemeStageCount(m_time_scheme);
    bool local_result_finite = true;
    if (is_final_stage) {
        for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
            local_result_finite =
                m_integral.dir(dir).is_finite(0, m_integral.nComp(), 0, true) &&
                local_result_finite;
        }
    }
    const int prior_step_quiescent =
        m_step_finished && !m_step_running && !m_stage_in_progress ? 1 : 0;
    int vote[4] = {local_stage_tag, -local_stage_tag, local_result_finite ? 0 : -1,
                   prior_step_quiescent};
    amrex::ParallelDescriptor::ReduceIntMin(vote, 4);
    const bool stage_consensus = vote[0] != 0 && vote[0] == -vote[1];
    const bool all_ranks_finite = vote[2] == 0;
    const bool all_prior_step_quiescent = vote[3] == 1;
    if (!stage_consensus || !all_ranks_finite) {
        if (!stage_consensus && diagnostic.empty()) {
            diagnostic = vote[0] == 0
                             ? "completed-step stage is invalid or incomplete on another MPI rank"
                             : "completed-step stage identity differs across MPI ranks";
        } else if (stage_consensus && !all_ranks_finite && diagnostic.empty()) {
            diagnostic = local_result_finite
                             ? "completed-step integrated face transfer is nonfinite on another MPI rank"
                             : "completed-step integrated face transfer is nonfinite";
        }
        if (all_prior_step_quiescent) {
            m_stage_error_text.clear();
        } else {
            reset_step_ledger();
        }
        return false;
    }

    m_stage_in_progress = false;
    m_active_stage = -1;
    m_active_stage_coef = amrex::Real(0.0);
    ++m_upcoming_stage;
    if (is_final_stage) {
        m_step_running = false;
        m_step_finished = true;
    }
    m_stage_error_text.clear();
    return true;
}

}
