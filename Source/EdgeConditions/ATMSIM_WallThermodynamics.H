#ifndef ATMSIM_WALL_THERMODYNAMICS_H_
#define ATMSIM_WALL_THERMODYNAMICS_H_

#include <AMReX_Array.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include "ATMSIM_SaturationUtils.H"

#include <type_traits>

namespace atmsim_wall_thermodynamics {

enum class HeatBoundaryMode : unsigned char {
    ClassicScheme,
    PrescribedTemperature,
    NoHeatFlux
};

enum class MoistureBoundaryMode : unsigned char {
    ClassicScheme,
    DryNoVaporFlux,
    SaturatedSurface
};

enum class MomentumScheme : unsigned char {
    GridNoSlip,
    BulkFormula,
    NeutralLogLaw
};

enum class ScalarScheme : unsigned char {
    GridMolecular,
    BulkFormula,
    NeutralLogLaw
};

enum class TransferCoefficientSource : unsigned char {
    None,
    Fixed,
    SIMILARITY
};

struct HeatBoundarySpec {
    HeatBoundaryMode mode = HeatBoundaryMode::ClassicScheme;
    amrex::Real wall_temp_K = amrex::Real(0.0);
};

struct TemperatureSegment {
    amrex::Real wall_temp_K;
    amrex::Real fraction;
};

struct TemperatureSpan {
    const int* offsets = nullptr;
    const TemperatureSegment* wall_patches = nullptr;
    int zbox_lo = 0;
};

using SidewallSpanSet = amrex::GpuArray<TemperatureSpan, 4>;
static_assert(std::is_trivially_copyable_v<TemperatureSpan>);

struct MomentumFluxSpec {
    MomentumScheme model = MomentumScheme::GridNoSlip;
    TransferCoefficientSource provider = TransferCoefficientSource::None;
    amrex::Real C_D = amrex::Real(0.0);
    amrex::Real roughness_m = amrex::Real(0.0);
    amrex::Real viscous_drag_speed = amrex::Real(0.0);
    amrex::Real wall_row_rate = amrex::Real(0.0);
};

struct ScalarFluxSpec {
    ScalarScheme model = ScalarScheme::GridMolecular;
    TransferCoefficientSource provider = TransferCoefficientSource::None;
    amrex::Real coefficient = amrex::Real(0.0);
    amrex::Real z0 = amrex::Real(0.0);
    amrex::Real viscous_drag_speed = amrex::Real(0.0);
    amrex::Real near_wall_speed = amrex::Real(0.0);
};

struct FaceSpec {
    HeatBoundarySpec thermal;
    MoistureBoundaryMode humidity_in = MoistureBoundaryMode::ClassicScheme;
    amrex::Real sat_wetness = amrex::Real(1.0);
    SaturationFormula saturation_formula = SaturationFormula::PolyFitVapor;
    MomentumFluxSpec momentum;
    ScalarFluxSpec heat;
    ScalarFluxSpec vap_transfer;
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> wall_motion{};

    AMREX_GPU_HOST_DEVICE constexpr bool heat_is_prescribed () const noexcept
    { return thermal.mode == HeatBoundaryMode::PrescribedTemperature; }

    AMREX_GPU_HOST_DEVICE constexpr bool vapor_is_saturated () const noexcept
    { return humidity_in == MoistureBoundaryMode::SaturatedSurface; }

    AMREX_GPU_HOST_DEVICE constexpr bool momentum_uses_similarity () const noexcept
    {
        return momentum.model == MomentumScheme::BulkFormula &&
               momentum.provider == TransferCoefficientSource::SIMILARITY;
    }

    AMREX_GPU_HOST_DEVICE constexpr bool heat_uses_similarity () const noexcept
    {
        return heat_is_prescribed() && heat.model == ScalarScheme::BulkFormula &&
               heat.provider == TransferCoefficientSource::SIMILARITY;
    }

    AMREX_GPU_HOST_DEVICE constexpr bool vapor_uses_similarity () const noexcept
    {
        return vapor_is_saturated() && vap_transfer.model == ScalarScheme::BulkFormula &&
               vap_transfer.provider == TransferCoefficientSource::SIMILARITY;
    }

    AMREX_GPU_HOST_DEVICE constexpr bool momentum_needs_wind () const noexcept
    { return momentum.model != MomentumScheme::GridNoSlip; }

    AMREX_GPU_HOST_DEVICE constexpr bool heat_needs_wind () const noexcept
    { return heat_is_prescribed() && heat.model != ScalarScheme::GridMolecular; }

    AMREX_GPU_HOST_DEVICE constexpr bool vapor_needs_wind () const noexcept
    { return vapor_is_saturated() && vap_transfer.model != ScalarScheme::GridMolecular; }

    AMREX_GPU_HOST_DEVICE constexpr bool has_wall_source_term () const noexcept
    { return momentum_needs_wind() || heat_needs_wind() || vapor_needs_wind(); }
};

using Boundary = amrex::GpuArray<FaceSpec, 2 * AMREX_SPACEDIM>;

static_assert(std::is_trivially_copyable_v<HeatBoundarySpec>);
static_assert(std::is_standard_layout_v<HeatBoundarySpec>);
static_assert(std::is_trivially_copyable_v<MomentumFluxSpec>);
static_assert(std::is_standard_layout_v<MomentumFluxSpec>);
static_assert(std::is_trivially_copyable_v<ScalarFluxSpec>);
static_assert(std::is_standard_layout_v<ScalarFluxSpec>);
static_assert(std::is_trivially_copyable_v<FaceSpec>);
static_assert(std::is_standard_layout_v<FaceSpec>);

}

#endif
