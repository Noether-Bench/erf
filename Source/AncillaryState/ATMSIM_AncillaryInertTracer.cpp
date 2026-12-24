#include "ATMSIM_AncillaryInertTracer.H"

#include "ATMSIM_AuxiliaryMappedTransport.H"
#include "ATMSIM_AuxiliaryStage.H"
#include "AtmSim_IndexMap.H"
#include "Advection/AtmSim_AdvectionSrcForScalars.H"

#include <AMReX_Math.H>
#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <utility>

namespace atmsim_ancillary {

struct AncillaryInertTracer::LevelBuffers {
    amrex::MultiFab state;
    amrex::MultiFab target;
    amrex::MultiFab anchor;
    amrex::MultiFab intensive;
    amrex::MultiFab measure;
    FaceFluxRate rate;
    FaceFluxRate prior_face_rate;
    StepFluxAccumulator flux_tally;
    bool prior_rate_recorded{false};
    bool measure_built{false};
    amrex::Real peak_stage_rate_change{0.0};
};

AncillaryInertTracer::~AncillaryInertTracer () = default;

AncillaryInertTracer::AncillaryInertTracer (const int level_total)
    : m_levels(static_cast<std::size_t>(level_total))
{
    AMREX_ALWAYS_ASSERT(level_total > 0);
}

const AncillaryStateLayout& AncillaryInertTracer::layout ()
{
    static const AncillaryStateLayout value(
        "atmsim-auxiliary-inert-tracer-m2-v1",
        {{"inert_tracer", "generic.inert.tracer", "kg m^-3"}});
    return value;
}

void AncillaryInertTracer::define (const int level,
                                 const amrex::BoxArray& cell_grids,
                                 const amrex::DistributionMapping& dm)
{
    AMREX_ALWAYS_ASSERT(level >= 0 && level < static_cast<int>(m_levels.size()));
    AMREX_ALWAYS_ASSERT(level == 0);
    AMREX_ALWAYS_ASSERT(m_levels[static_cast<std::size_t>(level)] == nullptr);
    auto data = std::make_unique<LevelBuffers>();
    data->state.define(cell_grids, dm, 1, 0);
    data->target.define(cell_grids, dm, 1, 0);
    data->anchor.define(cell_grids, dm, 1, 0);
    data->intensive.define(cell_grids, dm, 1, 1);
    data->measure.define(cell_grids, dm, 1, 0);
    data->rate.define(cell_grids, dm, 1, 0);
    data->prior_face_rate.define(cell_grids, dm, 1, 0);
    data->flux_tally.define(cell_grids, dm, 1);
    data->state.setVal(amrex::Real(0.0));
    data->target.setVal(amrex::Real(0.0));
    data->anchor.setVal(amrex::Real(0.0));
    data->intensive.setVal(amrex::Real(0.0));
    data->rate.setVal(amrex::Real(0.0));
    data->prior_face_rate.setVal(amrex::Real(0.0));

    m_levels[static_cast<std::size_t>(level)] = std::move(data);
}

bool AncillaryInertTracer::recompute_level_measure (const int level,
                                                   const amrex::MultiFab& detJ,
                                                   const amrex::MultiFab& mx,
                                                   const amrex::MultiFab& my,
                                                   std::string& diagnostic)
{
    diagnostic.clear();
    if (level < 0 || level >= static_cast<int>(m_levels.size()) ||
        m_levels[static_cast<std::size_t>(level)] == nullptr) {
        diagnostic = "static mapped measure requires a defined auxiliary level";
        return false;
    }
    auto& data = *m_levels[static_cast<std::size_t>(level)];
    data.measure_built = false;
    if (!BuildCellMeasure(data.measure, detJ, mx, my, diagnostic)) {
        return false;
    }
    data.measure_built = true;
    return true;
}

void AncillaryInertTracer::initialize (const int level,
                                     const amrex::MultiFab& conserved,
                                     const amrex::Geometry& geometry)
{
    AMREX_ALWAYS_ASSERT(is_defined(level));
    auto& data = *m_levels[static_cast<std::size_t>(level)];
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(data.measure_built,
        "M2 auxiliary inert tracer cannot initialize before its static measure is built");
    std::string diagnostic;
    if (!CheckPositiveFiniteComponent(conserved, ConsDensity_comp, diagnostic)) {
        amrex::Abort("M2 auxiliary inert tracer initialization: " + diagnostic);
    }

    const auto prob_lo = geometry.ProbLoArray();
    const auto prob_hi = geometry.ProbHiArray();
    const auto cell_size = geometry.CellSizeArray();
    for (amrex::MFIter mfi(data.state, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box bx = mfi.tilebox();
        const auto rho = conserved.const_array(mfi);
        const auto out = data.state.array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const amrex::Real x = prob_lo[0] + (i + amrex::Real(0.5)) * cell_size[0];
            const amrex::Real y = prob_lo[1] + (j + amrex::Real(0.5)) * cell_size[1];
            const amrex::Real z = prob_lo[2] + (k + amrex::Real(0.5)) * cell_size[2];
            const amrex::Real lx = prob_hi[0] - prob_lo[0];
            const amrex::Real ly = prob_hi[1] - prob_lo[1];
            const amrex::Real lz = prob_hi[2] - prob_lo[2];
            const amrex::Real ratio = amrex::Real(1.0) + amrex::Real(0.10) *
                std::sin(amrex::Real(2.0) * amrex::Real(PI) * (x - prob_lo[0]) / lx) +
                amrex::Real(0.07) * std::sin(amrex::Real(2.0) * amrex::Real(PI) * (y - prob_lo[1]) / ly) +
                amrex::Real(0.05) * std::sin(amrex::Real(2.0) * amrex::Real(PI) * (z - prob_lo[2]) / lz);
            out(i, j, k, 0) = rho(i, j, k, ConsDensity_comp) * ratio;
        });
    }
    amrex::MultiFab::Copy(data.anchor, data.state, 0, 0, 1, 0);
    if (!CheckFiniteComponent(data.state, 0, diagnostic)) {
        amrex::Abort("M2 auxiliary inert tracer initialization: " + diagnostic);
    }
    amrex::Print() << "AUX_M2_INITIALIZED schema=" << layout().layout_tag()
                   << " components=" << layout().ncomp() << std::endl;
}

void AncillaryInertTracer::run_stage_update (
    const int level,
    const HostTimeScheme method,
    const int stage,
    const double step_t_before,
    const double stage_in_time,
    const double stage_out_time,
    const double host_stage_dt,
    const amrex::MultiFab& conserved_base,
    const amrex::MultiFab& conserved_stage_in,
    const amrex::MultiFab& conserved_stage_out,
    const amrex::MultiFab& mean_xmom,
    const amrex::MultiFab& mean_ymom,
    const amrex::MultiFab& mean_zmom,
    const AdvectionOptions& advection,
    const amrex::Geometry& geometry)
{
    AMREX_ALWAYS_ASSERT(is_defined(level));
    auto& data = *m_levels[static_cast<std::size_t>(level)];
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(data.measure_built,
        "M2 auxiliary inert tracer cannot advance before its static measure is built");
    StageRecurrence recipe;
    std::string diagnostic;
    if (!MakeAncillaryStageRecipe(method, stage, host_stage_dt, recipe, diagnostic)) {
        amrex::Abort("M2 auxiliary inert tracer stage recipe: " + diagnostic);
    }
    if (!std::isfinite(step_t_before) || !std::isfinite(stage_in_time) ||
        !std::isfinite(stage_out_time)) {
        amrex::Abort("M2 auxiliary inert tracer received a nonfinite semantic time");
    }
    if (!data.flux_tally.is_defined()) {
        amrex::Abort("M2 auxiliary inert tracer flux_tally is not defined");
    }
    if (stage == 0 && data.flux_tally.step_in_progress()) {
        amrex::Abort("M2 auxiliary inert tracer received stage 0 before the prior step completed");
    }

    if (!CheckPositiveFiniteComponent(conserved_base, ConsDensity_comp, diagnostic)) {
        amrex::Abort("M2 auxiliary inert tracer anchor density: " + diagnostic);
    }
    if (!CheckPositiveFiniteComponent(conserved_stage_out, ConsDensity_comp, diagnostic)) {
        amrex::Abort("M2 auxiliary inert tracer target density: " + diagnostic);
    }

    if (stage == 0) {
        amrex::MultiFab::Copy(data.anchor, data.state, 0, 0, 1, 0);
        data.prior_rate_recorded = false;
        data.peak_stage_rate_change = amrex::Real(0.0);
    }

    const TimedReadView input_state_view{&data.state, 0, stage_in_time};
    const TimedReadView input_density_view{&conserved_stage_in, ConsDensity_comp, stage_in_time};
    if (!DeriveIntensiveFields(input_state_view, input_density_view, stage_in_time,
                                      data.intensive,
                                      FieldCheckPolicy::Global,
                                      diagnostic)) {
        amrex::Abort("M2 auxiliary inert tracer intensive state: " + diagnostic);
    }
    data.intensive.FillBoundary(geometry.periodicity());

    AMREX_ALWAYS_ASSERT(advection.dry_scalar_horizontal_scheme == AdvectionMethod::Symmetric_2nd);
    AMREX_ALWAYS_ASSERT(advection.dry_scalar_vertical_scheme == AdvectionMethod::Symmetric_2nd);
    data.rate.setVal(amrex::Real(0.0));
    for (amrex::MFIter mfi(data.intensive, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box bx = mfi.tilebox();
        amrex::GpuArray<const amrex::Array4<amrex::Real>, AMREX_SPACEDIM> rate_face_arrs{
            data.rate.dir(0).array(mfi), data.rate.dir(1).array(mfi),
            data.rate.dir(2).array(mfi)};
        MakeScalarFluxes(
            bx, data.intensive.const_array(mfi), 0, rate_face_arrs, 0,
            mean_xmom.const_array(mfi), mean_ymom.const_array(mfi), mean_zmom.const_array(mfi),
            advection.dry_scalar_horizontal_scheme, advection.dry_scalar_vertical_scheme,
            advection.dry_scalar_horizontal_upwind_fraction, advection.dry_scalar_vertical_upwind_fraction);
    }

    const amrex::Real max_momentum_norm = amrex::max(
        amrex::max(mean_xmom.norm0(0), mean_ymom.norm0(0)), mean_zmom.norm0(0));
    const amrex::Real rate_max = amrex::max(
        amrex::max(data.rate.dir(0).norm0(0), data.rate.dir(1).norm0(0)),
        data.rate.dir(2).norm0(0));
    if (!(max_momentum_norm > amrex::Real(0.0))) {
        amrex::Abort("M2 auxiliary inert tracer fixture requires a nonzero native host carrier_fields");
    }

    const amrex::Real stage_rate_change = data.prior_rate_recorded ?
        MaxFaceDifference(data.rate, 0, data.prior_face_rate, 0) : amrex::Real(0.0);
    data.peak_stage_rate_change = amrex::max(data.peak_stage_rate_change, stage_rate_change);

    if (!data.flux_tally.admit_stage_rate(method, stage, step_t_before, recipe, data.rate, diagnostic)) {
        amrex::Abort("M2 auxiliary inert tracer stage sequence: " + diagnostic);
    }

    StageParams context;
    context.method = method;
    context.level = level;
    context.stage = stage;
    context.step_t_before = step_t_before;
    context.stage_in_time = stage_in_time;
    context.stage_out_time = stage_out_time;
    context.recurrence = recipe;
    context.anchor_state_view = {&data.anchor, 0, step_t_before};
    context.input_state_view = {&data.state, 0, stage_in_time};
    context.target_state_view = {&data.target, 0, stage_out_time};
    context.anchor_density_view = {&conserved_base, ConsDensity_comp, step_t_before};
    context.input_density_view = {&conserved_stage_in, ConsDensity_comp, stage_in_time};
    context.target_density_view = {&conserved_stage_out, ConsDensity_comp, stage_out_time};
    context.anchor_measure_view = {&data.measure, 0, step_t_before};
    context.input_measure_view = {&data.measure, 0, stage_in_time};
    context.target_measure_view = {&data.measure, 0, stage_out_time};
    context.carrier_fields = {&mean_xmom, &mean_ymom, &mean_zmom};
    ApplyFaceRateBlend(context, data.rate, geometry.InvCellSizeArray(), 0);

    if (!CheckFiniteComponent(data.target, 0, diagnostic)) {
        amrex::Abort("M2 auxiliary inert tracer produced a nonfinite state: " + diagnostic);
    }
    std::swap(data.state, data.target);

    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        amrex::MultiFab::Copy(data.prior_face_rate.dir(dir), data.rate.dir(dir), 0, 0, 1, 0);
    }
    data.prior_rate_recorded = true;

    amrex::Print() << "AUX_M2_STAGE method=" << HostSchemeName(method)
                   << " stage=" << stage
                   << " step_time=" << step_t_before
                   << " stage_in_time=" << stage_in_time
                   << " stage_out_time=" << stage_out_time
                   << " max_momentum_norm=" << max_momentum_norm
                   << " rate_max=" << rate_max
                   << " rate_stage_delta=" << stage_rate_change
                   << " finite_state=true"
                   << " ledger_weight=" << recipe.ledger_time_weight << std::endl;

    if (data.flux_tally.step_finished()) {
        if (!(data.peak_stage_rate_change > std::numeric_limits<amrex::Real>::epsilon() *
              amrex::max(amrex::Real(1.0), rate_max))) {
            amrex::Abort("M2 auxiliary inert tracer did not produce stage-varying mapped face rates");
        }

        amrex::MultiFab residual(data.state.boxArray(), data.state.DistributionMap(), 1, 0);
        amrex::MultiFab normalized_residual(data.state.boxArray(), data.state.DistributionMap(), 1, 0);
        const auto inv_cell_size = geometry.InvCellSizeArray();
        const amrex::Real scale_floor = std::numeric_limits<amrex::Real>::min();
        for (amrex::MFIter mfi(data.state, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const amrex::Box bx = mfi.tilebox();
            const auto new_state_arr = data.state.const_array(mfi);
            const auto old_state_arr = data.anchor.const_array(mfi);
            const auto omega = data.measure.const_array(mfi);
            const auto fx = data.flux_tally.accumulated_face_flux().dir(0).const_array(mfi);
            const auto fy = data.flux_tally.accumulated_face_flux().dir(1).const_array(mfi);
            const auto fz = data.flux_tally.accumulated_face_flux().dir(2).const_array(mfi);
            const auto out = residual.array(mfi);
            const auto scaled = normalized_residual.array(mfi);
            const auto dx = inv_cell_size[0];
            const auto dy = inv_cell_size[1];
            const auto dz = inv_cell_size[2];
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const amrex::Real new_weighted_state = omega(i, j, k, 0) * new_state_arr(i, j, k, 0);
                const amrex::Real old_weighted_state = omega(i, j, k, 0) * old_state_arr(i, j, k, 0);
                const amrex::Real div = FaceFluxDivergence(
                    fx(i + 1, j, k, 0), fx(i, j, k, 0),
                    fy(i, j + 1, k, 0), fy(i, j, k, 0),
                    fz(i, j, k + 1, 0), fz(i, j, k, 0), dx, dy, dz);
                const amrex::Real r = new_weighted_state - old_weighted_state + div;
                const amrex::Real scale = amrex::max(
                    amrex::max(amrex::Math::abs(new_weighted_state), amrex::Math::abs(old_weighted_state)),
                    amrex::max(amrex::Math::abs(div), scale_floor));
                out(i, j, k, 0) = r;
                scaled(i, j, k, 0) = amrex::Math::abs(r) / scale;
            });
        }
        const amrex::Real peak_abs_residual = residual.norm0(0);
        const amrex::Real max_normalized_residual = normalized_residual.norm0(0);
        const int rk_stage_total = HostSchemeStageCount(method);
        const amrex::Real tolerance = std::numeric_limits<amrex::Real>::epsilon() *
            amrex::Real(64.0 * (rk_stage_total + 1));
        amrex::Print() << "AUX_M2_LEDGER max_abs_residual=" << peak_abs_residual
                       << " max_scaled_residual=" << max_normalized_residual
                       << " roundoff_tolerance=" << tolerance
                       << " peak_stage_rate_change=" << data.peak_stage_rate_change << std::endl;
        if (!(max_normalized_residual <= tolerance)) {
            std::ostringstream message;
            message << "completed-step mapped flux flux_tally failed local closure: abs="
                    << peak_abs_residual << " scaled=" << max_normalized_residual
                    << " tolerance=" << tolerance;
            amrex::Abort(message.str());
        }
    }
}

void AncillaryInertTracer::destroy (const int level)
{
    AMREX_ALWAYS_ASSERT(level >= 0 && level < static_cast<int>(m_levels.size()));
    m_levels[static_cast<std::size_t>(level)].reset();
}

bool AncillaryInertTracer::is_defined (const int level) const
{
    return level >= 0 && level < static_cast<int>(m_levels.size()) &&
           m_levels[static_cast<std::size_t>(level)] != nullptr;
}

bool AncillaryInertTracer::is_measure_built (const int level) const
{
    return is_defined(level) && m_levels[static_cast<std::size_t>(level)]->measure_built;
}

const amrex::MultiFab& AncillaryInertTracer::level_cell_measure (const int level) const
{
    AMREX_ALWAYS_ASSERT(is_measure_built(level));
    return m_levels[static_cast<std::size_t>(level)]->measure;
}

const amrex::MultiFab& AncillaryInertTracer::state (const int level) const
{
    AMREX_ALWAYS_ASSERT(is_defined(level));
    return m_levels[static_cast<std::size_t>(level)]->state;
}

}
