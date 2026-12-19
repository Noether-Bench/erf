#ifndef ATMSIM_ENCLOSURE_WALL_FLUX_H_
#define ATMSIM_ENCLOSURE_WALL_FLUX_H_

#include <AMReX_Array4.H>
#include <AMReX_Box.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_Math.H>
#include <AMReX_MultiFab.H>

#include "AtmSim_Constants.H"
#include "AtmSim_StateData.H"
#include "ATMSIM_STATE_LAW.H"
#include "AtmSim_IndexMap.H"
#include "ATMSIM_SaturationUtils.H"
#include "EdgeConditions/AtmSim_MOSTUtils.H"
#include "EdgeConditions/ATMSIM_WallThermodynamics.H"

#include <cmath>
#include <cstdlib>
#include <limits>
#include <type_traits>

namespace atmsim_enclosure_wall_flux {

enum OwnershipBits : unsigned char {
    OwnEmpty = 0,
    OwnStress = 1 << 0,
    OwnThermal = 1 << 1,
    OwnMoisture = 1 << 2,
    OwnLiquidWater = 1 << 3
};

struct FaceFluxes {
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> force_on_fluid{};
    amrex::Real rho_sensible_in = amrex::Real(0.0);
    amrex::Real rho_moisture_in = amrex::Real(0.0);
    amrex::Real rho_liquid_in = amrex::Real(0.0);
    unsigned char owned_mask = OwnEmpty;
};

struct FaceExchangeCoeffs {
    amrex::Real C_D = amrex::Real(0.0);
    amrex::Real C_H = amrex::Real(0.0);
    amrex::Real C_E = amrex::Real(0.0);
    amrex::Real u_scale = amrex::Real(0.0);
    amrex::Real zeta = amrex::Real(0.0);
    unsigned char valid = 0;
};

struct SimilarityStabilityResult {
    amrex::Real zeta = amrex::Real(0.0);
    int iterations = 0;
};

enum class ScalarKind : unsigned char {
    None,
    Heat,
    WaterVapor,
    LiquidWater
};

struct ScalarFaceSample {
    amrex::Real rho = amrex::Real(0.0);
    amrex::Real scalar_ambient = amrex::Real(0.0);
    amrex::Real hydrostatic_pressure = amrex::Real(0.0);
    amrex::Real U_t = amrex::Real(0.0);
    amrex::Real thermal_diffusivity = amrex::Real(0.0);
    amrex::Real scalar_diffusivity = amrex::Real(0.0);
    amrex::Real inv_cell_size = amrex::Real(0.0);
    amrex::Real rdOverCp = amrex::Real(0.0);
    amrex::Real height_to_face = amrex::Real(0.0);
    amrex::Real theta_ambient = amrex::Real(0.0);
    amrex::Real vapor_mix_air = amrex::Real(0.0);
    int buoyancy_sign = 0;
};

struct LogLawMomentumState {
    amrex::Real log_roughness_ratio = amrex::Real(0.0);
    amrex::Real C_D = amrex::Real(0.0);
    amrex::Real u_scale = amrex::Real(0.0);
};

struct MomentumFaceSample {
    amrex::Real rho = amrex::Real(0.0);
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> u_t{};
    amrex::Real U_t = amrex::Real(0.0);
    amrex::Real height_to_face = amrex::Real(0.0);
    amrex::Real theta_ambient = amrex::Real(0.0);
    amrex::Real vapor_mix_air = amrex::Real(0.0);
    amrex::Real hydrostatic_pressure = amrex::Real(0.0);
    amrex::Real rdOverCp = amrex::Real(0.0);
    int buoyancy_sign = 0;
};

struct ScalarFluxCorrection {
    amrex::Real grid_flux = amrex::Real(0.0);
    amrex::Real rhs_increment = amrex::Real(0.0);
};

static_assert(std::is_trivially_copyable_v<FaceFluxes>);
static_assert(std::is_standard_layout_v<FaceFluxes>);
static_assert(std::is_trivially_copyable_v<FaceExchangeCoeffs>);
static_assert(std::is_standard_layout_v<FaceExchangeCoeffs>);
static_assert(std::is_trivially_copyable_v<SimilarityStabilityResult>);
static_assert(std::is_standard_layout_v<SimilarityStabilityResult>);
static_assert(std::is_trivially_copyable_v<ScalarFaceSample>);
static_assert(std::is_standard_layout_v<ScalarFaceSample>);
static_assert(std::is_trivially_copyable_v<LogLawMomentumState>);
static_assert(std::is_standard_layout_v<LogLawMomentumState>);
static_assert(std::is_trivially_copyable_v<MomentumFaceSample>);
static_assert(std::is_standard_layout_v<MomentumFaceSample>);
static_assert(std::is_trivially_copyable_v<ScalarFluxCorrection>);
static_assert(std::is_standard_layout_v<ScalarFluxCorrection>);

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
bool
wall_uses_similarity_heat (const atmsim_wall_thermodynamics::FaceSpec& wall) noexcept
{
    return wall.heat_uses_similarity();
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
bool
wall_uses_similarity_vapor (const atmsim_wall_thermodynamics::FaceSpec& wall) noexcept
{
    return wall.vapor_uses_similarity();
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
bool
wall_uses_similarity (const atmsim_wall_thermodynamics::FaceSpec& wall) noexcept
{
    return wall.momentum_uses_similarity() || wall.heat_uses_similarity() || wall.vapor_uses_similarity();
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
ScalarKind
kind_from_component (int quantity) noexcept
{
    if (quantity == RhoPotTemp_comp) { return ScalarKind::Heat; }
    if (quantity == RhoMoist1_comp) { return ScalarKind::WaterVapor; }
    if (quantity == RhoMoist2_comp) { return ScalarKind::LiquidWater; }
    return ScalarKind::None;
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
int
component_of_primitive (ScalarKind channel) noexcept
{
    switch (channel) {
    case ScalarKind::Heat:
        return PrimPotTemp_comp;
    case ScalarKind::WaterVapor:
        return PrimMoist1_comp;
    case ScalarKind::LiquidWater:
        return PrimMoist2_comp;
    case ScalarKind::None:
        break;
    }
    return -1;
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
bool
face_owns_scalar (
    const atmsim_wall_thermodynamics::FaceSpec& wall,
    ScalarKind channel) noexcept
{
    using namespace atmsim_wall_thermodynamics;

    switch (channel) {
    case ScalarKind::Heat:
        return wall.thermal.mode != HeatBoundaryMode::ClassicScheme;
    case ScalarKind::WaterVapor:
    case ScalarKind::LiquidWater:
        return wall.humidity_in != MoistureBoundaryMode::ClassicScheme;
    case ScalarKind::None:
        return false;
    }

    return false;
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
unsigned char
kind_bit (ScalarKind channel) noexcept
{
    switch (channel) {
    case ScalarKind::Heat:
        return OwnThermal;
    case ScalarKind::WaterVapor:
        return OwnMoisture;
    case ScalarKind::LiquidWater:
        return OwnLiquidWater;
    case ScalarKind::None:
        return OwnEmpty;
    }

    return OwnEmpty;
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
bool
owns (const FaceFluxes& flux, ScalarKind channel) noexcept
{
    return (flux.owned_mask & kind_bit(channel)) != 0;
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
LogLawMomentumState
loglaw_momentum_state (amrex::Real U_t,
                           amrex::Real height_to_face,
                           amrex::Real roughness_m) noexcept
{
    const amrex::Real log_roughness_ratio = std::log(height_to_face / roughness_m);
    const amrex::Real kappa_per_log = VON_KARMAN / log_roughness_ratio;
    return {log_roughness_ratio, kappa_per_log * kappa_per_log, kappa_per_log * U_t};
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
loglaw_scalar_coeff (amrex::Real height_to_face,
                                amrex::Real roughness_m,
                                amrex::Real z0_tracer) noexcept
{
    const amrex::Real log_roughness_ratio = std::log(height_to_face / roughness_m);
    const amrex::Real log_scalar_ratio = std::log(height_to_face / z0_tracer);
    return (VON_KARMAN * VON_KARMAN) / (log_roughness_ratio * log_scalar_ratio);
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
void
similarity_require (bool condition, const char* message) noexcept
{
    if (!condition) {
        AMREX_IF_ON_DEVICE((AMREX_DEVICE_PRINTF("%s\n", message);))
#if defined(AMREX_USE_CUDA)
        AMREX_IF_ON_DEVICE((__trap();))
#else
        AMREX_IF_ON_DEVICE((__builtin_trap();))
#endif
        AMREX_IF_ON_HOST((amrex::Abort(message); std::abort();))
    }
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
SimilarityStabilityResult
similarity_stability_coord (amrex::Real Ri,
                           amrex::Real D_m,
                           amrex::Real D_s) noexcept
{
    stability_funcs stab_fns;
    constexpr amrex::Real tolerance = amrex::Real(1.0e-3);
    if (Ri > amrex::Real(0.0)) {
        int iterations = 0;
        const auto state =
            [=] AMREX_GPU_HOST_DEVICE(
                amrex::Real z) noexcept -> amrex::GpuArray<amrex::Real, 3> {
            const amrex::Real mom_psi = stab_fns.calc_mom_psi_alt(z);
            const amrex::Real psi_scalar = stab_fns.calc_heat_psi_alt(z);
            const amrex::Real A_m = amrex::max(D_m - mom_psi, amrex::Real(1.0));
            const amrex::Real A_s = amrex::max(D_s - psi_scalar, amrex::Real(1.0));
            const amrex::Real rhs = Ri * A_m * A_m / A_s;
            similarity_require(
                amrex::Math::isfinite(static_cast<double>(mom_psi)) &&
                    amrex::Math::isfinite(static_cast<double>(psi_scalar)) &&
                    amrex::Math::isfinite(static_cast<double>(A_m)) &&
                    amrex::Math::isfinite(static_cast<double>(A_s)) &&
                    amrex::Math::isfinite(static_cast<double>(rhs)) &&
                    amrex::Math::isfinite(static_cast<double>(z - rhs)),
                "CondenseVapor Chamber SIMILARITY produced a nonfinite stable residual");
            return {A_m, A_s, z - rhs};
        };
        similarity_require(
            amrex::Math::isfinite(static_cast<double>(Ri)) &&
                amrex::Math::isfinite(static_cast<double>(D_m)) &&
                amrex::Math::isfinite(static_cast<double>(D_s)) &&
                D_m > amrex::Real(0.0) && D_s > amrex::Real(0.0),
            "CondenseVapor Chamber SIMILARITY requires finite positive stable compute_resistances");

        const auto interpolate = [=] AMREX_GPU_HOST_DEVICE(
                                     amrex::Real a, amrex::Real b,
                                     amrex::Real fa, amrex::Real fb) noexcept {
            similarity_require(
                b > a && b - a <= tolerance && fa <= amrex::Real(0.0) &&
                    fb >= amrex::Real(0.0) && fb > fa &&
                    amrex::Math::isfinite(static_cast<double>(fb - fa)),
                "CondenseVapor Chamber SIMILARITY requires a certified stable root bracket");
            const amrex::Real z = a + (b - a) * (-fa / (fb - fa));
            similarity_require(
                amrex::Math::isfinite(static_cast<double>(z)) && z >= a &&
                    z <= b,
                "CondenseVapor Chamber SIMILARITY produced an invalid bracket interpolation");
            return z;
        };

        amrex::Real seed = amrex::Real(0.0);
        for (int iter = 0; iter < 100; ++iter) {
            const auto value = state(seed);
            ++iterations;
            if (value[2] == amrex::Real(0.0)) {
                return {seed, iterations};
            }
            const amrex::Real next = seed - amrex::Real(0.5) * value[2];
            similarity_require(
                amrex::Math::isfinite(static_cast<double>(next)),
                "CondenseVapor Chamber SIMILARITY produced a nonfinite stability coordinate");
            const bool small_step =
                std::abs(next - seed) <= amrex::Real(0.125) * tolerance;
            seed = next;
            if (small_step) {
                break;
            }
        }

        amrex::Real a = amrex::max(amrex::Real(0.0), seed - tolerance);
        amrex::Real b = seed + tolerance;
        auto va = state(a);
        auto vb = state(b);
        if (va[2] <= amrex::Real(0.0) && vb[2] >= amrex::Real(0.0)) {
            for (int iter = 0; iter < 64; ++iter) {
                ++iterations;
                if (va[2] == amrex::Real(0.0)) {
                    return {a, iterations};
                }
                if (vb[2] == amrex::Real(0.0)) {
                    return {b, iterations};
                }
                const amrex::Real mid = a + amrex::Real(0.5) * (b - a);
                if (b - a <= tolerance) {
                    return {interpolate(a, b, va[2], vb[2]), iterations};
                }
                similarity_require(
                    mid > a && mid < b,
                    "CondenseVapor Chamber SIMILARITY exhausted stable root precision");
                const auto vm = state(mid);
                if (vm[2] < amrex::Real(0.0)) {
                    a = mid;
                    va = vm;
                } else {
                    b = mid;
                    vb = vm;
                }
            }
        }

        constexpr int stack_capacity = 64;
        amrex::GpuArray<amrex::Real, stack_capacity> pending{};
        int depth = 0;
        amrex::Real unresolved = amrex::Real(-1.0);
        a = amrex::Real(0.0);
        b = amrex::max(amrex::Real(1.0), seed);
        va = state(a);
        vb = state(b);
        for (int search = 0; search < 8192; ++search) {
            ++iterations;
            similarity_require(
                amrex::Math::isfinite(static_cast<double>(a)) &&
                    amrex::Math::isfinite(static_cast<double>(b)) && b > a &&
                    va[2] <= amrex::Real(0.0),
                "CondenseVapor Chamber SIMILARITY exhausted stable bracket range");
            if (unresolved >= amrex::Real(0.0)) {
                const amrex::Real limit = unresolved + tolerance;
                similarity_require(
                    a < limit,
                    "CondenseVapor Chamber SIMILARITY cannot resolve the stable root branch");
                if (b > limit) {
                    b = limit;
                    vb = state(b);
                }
            }
            if (va[2] == amrex::Real(0.0)) {
                return {a, iterations};
            }
            const amrex::Real mid = a + amrex::Real(0.5) * (b - a);
            if (vb[2] >= amrex::Real(0.0) && b - a <= tolerance) {
                return {interpolate(a, b, va[2], vb[2]), iterations};
            }
            const amrex::Real lower_residual = Ri * va[0] * va[0] / vb[1];
            const amrex::Real roundoff =
                amrex::Real(16.0) *
                std::numeric_limits<amrex::Real>::epsilon() *
                amrex::max(b, lower_residual);
            if (vb[2] < amrex::Real(0.0) && b - lower_residual < -roundoff) {
                a = b;
                va = vb;
                b = depth > 0 ? pending[--depth] : amrex::Real(2.0) * b;
            } else if (depth < stack_capacity && mid > a && mid < b) {
                pending[depth++] = b;
                b = mid;
            } else {
                similarity_require(
                    b - a <= tolerance && vb[2] < amrex::Real(0.0),
                    "CondenseVapor Chamber SIMILARITY exhausted stable root precision");
                if (unresolved < amrex::Real(0.0)) {
                    unresolved = a;
                }
                a = b;
                va = vb;
                b = depth > 0 ? pending[--depth] : amrex::Real(2.0) * b;
            }
            similarity_require(
                amrex::Math::isfinite(static_cast<double>(b)) && b > a,
                "CondenseVapor Chamber SIMILARITY exhausted stable bracket range");
            vb = state(b);
        }
        similarity_require(
            false, "CondenseVapor Chamber SIMILARITY exhausted stable root search budget");
        return {std::numeric_limits<amrex::Real>::quiet_NaN(), -iterations};
    }

    amrex::Real zeta = amrex::Real(0.0);
    bool converged = false;
    int iterations = 0;
    constexpr int max_iters = 100;
    for (int iter = 0; iter < max_iters; ++iter) {
        const amrex::Real zeta_prev = zeta;
        const amrex::Real mom_psi = stab_fns.calc_mom_psi_alt(zeta_prev);
        const amrex::Real psi_scalar = stab_fns.calc_heat_psi_alt(zeta_prev);
        const amrex::Real A_m = amrex::max(D_m - mom_psi, amrex::Real(1.0));
        const amrex::Real A_s = amrex::max(D_s - psi_scalar, amrex::Real(1.0));
        const amrex::Real zeta_next = amrex::Real(0.5) * zeta_prev +
            amrex::Real(0.5) * Ri * A_m * A_m / A_s;
        similarity_require(
            amrex::Math::isfinite(static_cast<double>(zeta_next)),
            "CondenseVapor Chamber SIMILARITY produced a nonfinite stability coordinate");
        zeta = zeta_next;
        iterations = iter + 1;
        if (std::abs(zeta - zeta_prev) <= amrex::Real(1.0e-3)) {
            converged = true;
            break;
        }
    }
    similarity_require(
        converged, "CondenseVapor Chamber SIMILARITY fixed-point iteration did not converge");
    return {zeta, iterations};
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
wet_face_qv (const atmsim_wall_thermodynamics::FaceSpec& wall, amrex::Real hydrostatic_pressure) noexcept
{
    const amrex::Real e = wall.sat_wetness * atmsim_satvp_water(wall.thermal.wall_temp_K, wall.saturation_formula);
    return atmsim_satq_from_vp(e, hydrostatic_pressure * amrex::Real(0.01));
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
FaceExchangeCoeffs
similarity_face_coeffs (
    const atmsim_wall_thermodynamics::FaceSpec& wall,
    amrex::Real theta_ambient,
    amrex::Real vapor_mix_air,
    amrex::Real hydrostatic_pressure,
    amrex::Real rdOverCp,
    amrex::Real U_t,
    amrex::Real height_to_face,
    int buoyancy_sign) noexcept
{
    using namespace atmsim_wall_thermodynamics;
    FaceExchangeCoeffs result{};
    const bool similarity_momentum = wall.momentum_uses_similarity();
    const bool similarity_heat = wall_uses_similarity_heat(wall);
    const bool similarity_vapor = wall_uses_similarity_vapor(wall);
    if (!(similarity_momentum || similarity_heat || similarity_vapor)) {
        result.valid = 1;
        return result;
    }

    amrex::Real vap_wall_val = vapor_mix_air;
    if (wall.vapor_is_saturated()) {
        vap_wall_val = wet_face_qv(wall, hydrostatic_pressure);
    }
    const bool adiabatic = wall.thermal.mode == HeatBoundaryMode::NoHeatFlux;
    amrex::Real virtual_theta_gap;
    if (adiabatic) {
        virtual_theta_gap = theta_ambient * virtual_temp_coef * (vapor_mix_air - vap_wall_val);
    } else {
        const amrex::Real theta_wall_k = wall.thermal.wall_temp_K *
            std::pow(p_0 / hydrostatic_pressure, rdOverCp);
        const amrex::Real virtual_theta_ambient = theta_ambient * (amrex::Real(1.0) + virtual_temp_coef * vapor_mix_air);
        const amrex::Real thv_wall_val = theta_wall_k * (amrex::Real(1.0) + virtual_temp_coef * vap_wall_val);
        virtual_theta_gap = virtual_theta_ambient - thv_wall_val;
    }
    const amrex::Real U_clamped = amrex::max(U_t, amrex::Real(0.01));
    const amrex::Real bulk_richardson = buoyancy_sign == 0 ? amrex::Real(0.0) :
        amrex::Real(buoyancy_sign) * GRAVITY_ACCEL * height_to_face / theta_ambient *
        virtual_theta_gap / (U_clamped * U_clamped);
    const amrex::Real Ri = amrex::max(amrex::Real(-4.0),
        amrex::min(amrex::Real(4.0), bulk_richardson));

    const amrex::Real roughness_m = wall.momentum.roughness_m;
    const amrex::Real z0_vapor = wall.vap_transfer.z0 > amrex::Real(0.0) ?
        wall.vap_transfer.z0 : roughness_m;
    const amrex::Real D_m = std::log(height_to_face / roughness_m);
    const amrex::Real D_h = wall.heat_is_prescribed() && wall.heat.z0 > amrex::Real(0.0) ?
        std::log(height_to_face / wall.heat.z0) : D_m;
    const amrex::Real D_q = std::log(height_to_face / z0_vapor);

    const amrex::Real stability_depth = similarity_heat ? D_h : (similarity_vapor ? D_q : D_m);
    const auto stability = similarity_stability_coord(Ri, D_m, stability_depth);
    const amrex::Real zeta = stability.zeta;
    similarity_require(
        stability.iterations > 0 &&
            amrex::Math::isfinite(static_cast<double>(zeta)),
        "CondenseVapor Chamber SIMILARITY returned an uncertified stability coordinate");

    stability_funcs stab_fns;
    const amrex::Real mom_psi = stab_fns.calc_mom_psi_alt(zeta);
    const amrex::Real heat_psi = stab_fns.calc_heat_psi_alt(zeta);
    const amrex::Real A_m = amrex::max(D_m - mom_psi, amrex::Real(1.0));
    const amrex::Real A_h = amrex::max(D_h - heat_psi, amrex::Real(1.0));
    const amrex::Real A_q = amrex::max(D_q - heat_psi, amrex::Real(1.0));
    result.C_D = (VON_KARMAN / A_m) * (VON_KARMAN / A_m);
    result.C_H = VON_KARMAN * VON_KARMAN / (A_m * A_h);
    result.C_E = VON_KARMAN * VON_KARMAN / (A_m * A_q);
    result.u_scale = VON_KARMAN * U_clamped / A_m;
    result.zeta = zeta;
    result.valid = 1;
    similarity_require(
        amrex::Math::isfinite(static_cast<double>(result.C_D)) &&
            amrex::Math::isfinite(static_cast<double>(result.C_H)) &&
            amrex::Math::isfinite(static_cast<double>(result.C_E)),
        "CondenseVapor Chamber SIMILARITY produced nonfinite transfer coefficients");
    return result;
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>
loglaw_force_on_fluid (const MomentumFaceSample& sample,
                               const LogLawMomentumState& neutral) noexcept
{
    const amrex::Real factor =
        -sample.rho * neutral.C_D * sample.U_t;
    return {factor * sample.u_t[0],
            factor * sample.u_t[1],
            factor * sample.u_t[2]};
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
scalar_rate_from_coeff (amrex::Real coefficient,
                     amrex::Real U_t,
                     amrex::Real inv_cell_size) noexcept
{
    return coefficient * U_t * inv_cell_size;
}


AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
momentum_row_weight () noexcept
{
    return (amrex::Real(3.0) + std::sqrt(amrex::Real(2.0))) / amrex::Real(2.0);
}

struct AxisMomentumRate {
    amrex::Real subgrid_rate = 0;
    amrex::Real resolved = 0;
    bool combined = false;
};

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
row_momentum_total (int component, const amrex::GpuArray<AxisMomentumRate,
                       AMREX_SPACEDIM>& rates) noexcept
{
    amrex::Real subgrid_rate = 0, resolved = 0;
    bool combined = false;
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        if (dir != component) {
            subgrid_rate += rates[dir].subgrid_rate;
            resolved += rates[dir].resolved;
            combined |= rates[dir].combined;
        }
    }
    return combined ? subgrid_rate + resolved : subgrid_rate;
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
face_momentum_rate (
    const atmsim_wall_thermodynamics::FaceSpec& wall,
    amrex::Real U_t,
    amrex::Real inv_cell_size,
    const FaceExchangeCoeffs& runtime = FaceExchangeCoeffs{}) noexcept
{
    using namespace atmsim_wall_thermodynamics;
    amrex::Real C_D = amrex::Real(0.0);
    const amrex::Real height_to_face = amrex::Real(0.5) / inv_cell_size;
    if (wall.momentum.model !=
        MomentumScheme::GridNoSlip) {
        if (wall.momentum.model == MomentumScheme::NeutralLogLaw) {
            C_D = loglaw_momentum_state(
                U_t, height_to_face, wall.momentum.roughness_m).C_D;
        } else if (wall.momentum.model == MomentumScheme::BulkFormula) {
            if (wall.momentum.provider == TransferCoefficientSource::SIMILARITY) {
                AMREX_ALWAYS_ASSERT(runtime.valid != 0);
                C_D = runtime.C_D;
            } else {
                C_D = wall.momentum.C_D;
            }
        }
    }
    return momentum_row_weight() * C_D * U_t * inv_cell_size +
        wall.momentum.viscous_drag_speed * inv_cell_size;
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
bool
needs_tangent_speed (
    const atmsim_wall_thermodynamics::FaceSpec& wall,
    ScalarKind channel) noexcept
{
    switch (channel) {
    case ScalarKind::Heat:
        return wall.heat_needs_wind();
    case ScalarKind::WaterVapor:
        return wall.vapor_needs_wind();
    case ScalarKind::LiquidWater:
    case ScalarKind::None:
        return false;
    }

    return false;
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
bool
needs_tangent_momentum (
    const atmsim_wall_thermodynamics::FaceSpec& wall) noexcept
{
    return wall.momentum_needs_wind();
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
bool
wall_rate_needs_tangent_speed (
    const atmsim_wall_thermodynamics::FaceSpec& wall) noexcept
{
    return wall.has_wall_source_term();
}

struct CellRateAccumulator {
    amrex::Real peak_law_rate = 0;
    amrex::Real sum = 0;
    bool combined = false;

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    void add (const atmsim_wall_thermodynamics::ScalarFluxSpec& scalar,
              amrex::Real U_t, amrex::Real inv_cell_size, amrex::Real roughness_m,
              amrex::Real similarity_coeff) noexcept
    {
        using namespace atmsim_wall_thermodynamics;
        amrex::Real rate = 0;
        switch (scalar.model) {
        case ScalarScheme::GridMolecular:
            sum += scalar.near_wall_speed * inv_cell_size;
            return;
        case ScalarScheme::BulkFormula: {
            const auto C = scalar.provider == TransferCoefficientSource::SIMILARITY ?
                similarity_coeff : scalar.coefficient;
            rate = scalar_rate_from_coeff(C, U_t, inv_cell_size) + scalar.viscous_drag_speed * inv_cell_size;
            combined |= scalar.viscous_drag_speed > 0;
            break;
        }
        case ScalarScheme::NeutralLogLaw:
            rate = scalar_rate_from_coeff(loglaw_scalar_coeff(
                amrex::Real(0.5) / inv_cell_size, roughness_m, scalar.z0), U_t, inv_cell_size);
            break;
        }
        sum += rate;
        peak_law_rate = amrex::max(peak_law_rate, rate);
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real peak_rate () const noexcept
    {
        return combined ? sum : peak_law_rate;
    }
};

template <int DIR, bool UPPER_FACE>
AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
to_grid_flux (amrex::Real inward) noexcept
{
    amrex::ignore_unused(DIR);
    return UPPER_FACE ? -inward : inward;
}

template <int DIR, bool UPPER_FACE>
AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>
surface_force_from_local_inflow (amrex::Real normal_inflow,
                            amrex::Real tangent_first,
                            amrex::Real tangent_second) noexcept
{
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> result{};
    result[DIR] = to_grid_flux<DIR,UPPER_FACE>(normal_inflow);
    if constexpr (DIR == 0) {
        result[1] = tangent_first;
        result[2] = tangent_second;
    } else if constexpr (DIR == 1) {
        result[0] = tangent_first;
        result[2] = tangent_second;
    } else {
        result[0] = tangent_first;
        result[1] = tangent_second;
    }
    return result;
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
bulk_sensible_flux_in (amrex::Real rho,
                    amrex::Real C_H,
                    amrex::Real U_t,
                    amrex::Real face_temperature_K,
                    amrex::Real theta_ambient,
                    amrex::Real hydrostatic_pressure,
                    amrex::Real rdOverCp,
                    amrex::Real viscous_drag_speed = amrex::Real(0)) noexcept
{
    const amrex::Real theta_wall_k =
        face_temperature_K * std::pow(p_0 / hydrostatic_pressure, rdOverCp);
    return (rho * C_H * U_t + rho * viscous_drag_speed) * (theta_wall_k - theta_ambient);
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
bulk_moisture_flux_in (amrex::Real rho,
                    amrex::Real C_E,
                    amrex::Real U_t,
                    const atmsim_wall_thermodynamics::FaceSpec& wall,
                    amrex::Real vapor_mix_air,
                    amrex::Real hydrostatic_pressure,
                    amrex::Real viscous_drag_speed = amrex::Real(0)) noexcept
{
    const amrex::Real vap_wall_val = wet_face_qv(wall, hydrostatic_pressure);
    return (rho * C_E * U_t + rho * viscous_drag_speed) * (vap_wall_val - vapor_mix_air);
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>
wall_relative_tangent_vel (
    int dir, int i, int j, int k,
    const amrex::Array4<const amrex::Real>& u,
    const amrex::Array4<const amrex::Real>& v,
    const amrex::Array4<const amrex::Real>& w,
    const atmsim_wall_thermodynamics::FaceSpec& wall) noexcept
{
    const amrex::Real uc =
        amrex::Real(0.5) * (u(i,j,k) + u(i+1,j,k)) - wall.wall_motion[0];
    const amrex::Real vc =
        amrex::Real(0.5) * (v(i,j,k) + v(i,j+1,k)) - wall.wall_motion[1];
    const amrex::Real wc =
        amrex::Real(0.5) * (w(i,j,k) + w(i,j,k+1)) - wall.wall_motion[2];
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> result{uc, vc, wc};
    result[dir] = amrex::Real(0.0);
    return result;
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
tangent_norm (
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& u_t) noexcept
{
    return std::sqrt(u_t[0]*u_t[0] + u_t[1]*u_t[1] + u_t[2]*u_t[2]);
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
tangent_speed_at (int dir,
                  int i, int j, int k,
                  const amrex::Array4<const amrex::Real>& u,
                  const amrex::Array4<const amrex::Real>& v,
                  const amrex::Array4<const amrex::Real>& w,
                  const atmsim_wall_thermodynamics::FaceSpec& wall) noexcept
{
    return tangent_norm(
        wall_relative_tangent_vel(dir, i, j, k, u, v, w, wall));
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
tangent_speed_centered (int dir,
                                int i, int j, int k,
                                const amrex::Array4<const amrex::Real>& velocity,
                                const atmsim_wall_thermodynamics::FaceSpec& wall) noexcept
{
    const amrex::Real uc = velocity(i,j,k,0) - wall.wall_motion[0];
    const amrex::Real vc = velocity(i,j,k,1) - wall.wall_motion[1];
    const amrex::Real wc = velocity(i,j,k,2) - wall.wall_motion[2];
    const amrex::Real normal = (dir == 0) ? uc : ((dir == 1) ? vc : wc);
    const amrex::Real t0 = uc - ((dir == 0) ? normal : amrex::Real(0.0));
    const amrex::Real t1 = vc - ((dir == 1) ? normal : amrex::Real(0.0));
    const amrex::Real t2 = wc - ((dir == 2) ? normal : amrex::Real(0.0));
    return std::sqrt(t0*t0 + t1*t1 + t2*t2);
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
rate_for_cell_faces (int i, int j, int k, const amrex::Box& domain,
                    const atmsim_wall_thermodynamics::Boundary& walls,
                    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& inv_cell_size,
                    const amrex::Array4<const amrex::Real>& velocity) noexcept
{
    using namespace atmsim_wall_thermodynamics;
    const amrex::IntVect cell(i,j,k);
    amrex::GpuArray<AxisMomentumRate, AMREX_SPACEDIM> momentum{};
    CellRateAccumulator heat{}, vap_transfer{};
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        for (int side = 0; side < 2; ++side) {
            if (cell[dir] != (side ? domain.bigEnd(dir) : domain.smallEnd(dir))) { continue; }
            const auto& wall = walls[2*dir+side];
            const auto inv = inv_cell_size[dir];
            amrex::Real U_t = 0;
            FaceExchangeCoeffs runtime{};
            if (wall_rate_needs_tangent_speed(wall)) {
                U_t = tangent_speed_centered(dir, i, j, k, velocity, wall);
                if (wall_uses_similarity(wall)) {
                    runtime = similarity_face_coeffs(
                        wall, velocity(i,j,k,3), velocity(i,j,k,4), velocity(i,j,k,5),
                        velocity(i,j,k,6), U_t, amrex::Real(0.5) / inv, dir == 2 ? 1-2*side : 0);
                    AMREX_ALWAYS_ASSERT(runtime.valid != 0);
                }
            }
            if (needs_tangent_momentum(wall)) {
                momentum[dir].subgrid_rate += face_momentum_rate(wall, U_t, inv, runtime);
                momentum[dir].combined |= wall.momentum.viscous_drag_speed > 0;
            } else {
                momentum[dir].resolved += wall.momentum.wall_row_rate;
            }
            if (wall.heat_is_prescribed()) {
                heat.add(wall.heat, U_t, inv, wall.momentum.roughness_m, runtime.C_H);
            }
            if (wall.vapor_is_saturated()) {
                vap_transfer.add(wall.vap_transfer, U_t, inv, wall.momentum.roughness_m, runtime.C_E);
            }
        }
    }
    auto rate = amrex::max(heat.peak_rate(), vap_transfer.peak_rate());
    for (int component = 0; component < AMREX_SPACEDIM; ++component) {
        rate = amrex::max(rate, row_momentum_total(component, momentum));
    }
    return rate;
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
resolved_sensible_flux_in (
    amrex::Real rho,
    amrex::Real thermal_diffusivity,
    amrex::Real face_temperature_K,
    amrex::Real theta_ambient,
    amrex::Real hydrostatic_pressure,
    amrex::Real inv_cell_size,
    amrex::Real rdOverCp) noexcept
{
    const amrex::Real theta_wall_k =
        face_temperature_K * std::pow(p_0 / hydrostatic_pressure, rdOverCp);
    return rho * thermal_diffusivity * (theta_wall_k - theta_ambient) *
        amrex::Real(2.0) * inv_cell_size;
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
resolved_moisture_flux_in (
    amrex::Real rho,
    amrex::Real scalar_diffusivity,
    const atmsim_wall_thermodynamics::FaceSpec& wall,
    amrex::Real vapor_mix_air,
    amrex::Real hydrostatic_pressure,
    amrex::Real inv_cell_size) noexcept
{
    const amrex::Real vap_wall_val = wet_face_qv(wall, hydrostatic_pressure);
    return rho * scalar_diffusivity * (vap_wall_val - vapor_mix_air) *
        amrex::Real(2.0) * inv_cell_size;
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
FaceFluxes
compute_momentum_fluxes (
    const atmsim_wall_thermodynamics::FaceSpec& wall,
    const MomentumFaceSample& sample) noexcept
{
    using namespace atmsim_wall_thermodynamics;

    FaceFluxes result{};
    switch (wall.momentum.model) {
    case MomentumScheme::GridNoSlip:
        return result;
    case MomentumScheme::NeutralLogLaw: {
        result.owned_mask = OwnStress;
        const auto neutral = loglaw_momentum_state(
            sample.U_t, sample.height_to_face, wall.momentum.roughness_m);
        result.force_on_fluid =
            loglaw_force_on_fluid(sample, neutral);
        return result;
    }
    case MomentumScheme::BulkFormula: {
        result.owned_mask = OwnStress;
        if (sample.U_t == amrex::Real(0.0)) { return result; }
        amrex::Real C_D = wall.momentum.C_D;
        if (wall.momentum.provider == TransferCoefficientSource::SIMILARITY) {
            const auto runtime = similarity_face_coeffs(
                wall, sample.theta_ambient, sample.vapor_mix_air, sample.hydrostatic_pressure,
                sample.rdOverCp, sample.U_t, sample.height_to_face,
                sample.buoyancy_sign);
            AMREX_ALWAYS_ASSERT(runtime.valid != 0);
            C_D = runtime.C_D;
        }
        const amrex::Real factor = -sample.rho * C_D * sample.U_t - sample.rho * wall.momentum.viscous_drag_speed;
        result.force_on_fluid = {
            factor * sample.u_t[0], factor * sample.u_t[1], factor * sample.u_t[2]};
        return result;
    }
    }
    AMREX_ALWAYS_ASSERT(false);
    return result;
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
FaceFluxes
compute_scalar_inward (
    const atmsim_wall_thermodynamics::FaceSpec& wall,
    ScalarKind channel,
    const ScalarFaceSample& sample) noexcept
{
    using namespace atmsim_wall_thermodynamics;

    FaceFluxes result{};
    if (!face_owns_scalar(wall, channel)) {
        return result;
    }

    result.owned_mask = kind_bit(channel);

    switch (channel) {
    case ScalarKind::Heat:
        if (!wall.heat_is_prescribed()) { return result; }
        if (sample.U_t == amrex::Real(0.0) &&
            wall.heat.model != ScalarScheme::GridMolecular && wall.heat.viscous_drag_speed == 0) {
            return result;
        }
        switch (wall.heat.model) {
        case ScalarScheme::GridMolecular:
            result.rho_sensible_in = resolved_sensible_flux_in(
                sample.rho,
                sample.thermal_diffusivity,
                wall.thermal.wall_temp_K,
                sample.scalar_ambient,
                sample.hydrostatic_pressure,
                sample.inv_cell_size,
                sample.rdOverCp);
            return result;

        case ScalarScheme::BulkFormula: {
            amrex::Real C_H = wall.heat.coefficient;
            if (wall.heat.provider == TransferCoefficientSource::SIMILARITY) {
                const auto runtime = similarity_face_coeffs(
                    wall, sample.theta_ambient, sample.vapor_mix_air, sample.hydrostatic_pressure,
                    sample.rdOverCp, sample.U_t, sample.height_to_face,
                    sample.buoyancy_sign);
                AMREX_ALWAYS_ASSERT(runtime.valid != 0);
                C_H = runtime.C_H;
            }
            result.rho_sensible_in = bulk_sensible_flux_in(
                sample.rho,
                C_H,
                sample.U_t,
                wall.thermal.wall_temp_K,
                sample.scalar_ambient,
                sample.hydrostatic_pressure,
                sample.rdOverCp, wall.heat.viscous_drag_speed);
            return result;
        }
        case ScalarScheme::NeutralLogLaw:
            result.rho_sensible_in = bulk_sensible_flux_in(
                sample.rho,
                loglaw_scalar_coeff(
                    sample.height_to_face,
                    wall.momentum.roughness_m,
                    wall.heat.z0),
                sample.U_t,
                wall.thermal.wall_temp_K,
                sample.scalar_ambient,
                sample.hydrostatic_pressure,
                sample.rdOverCp);
            return result;
        }
        AMREX_ALWAYS_ASSERT(false);
        return result;

    case ScalarKind::WaterVapor:
        if (!wall.vapor_is_saturated()) { return result; }
        if (sample.U_t == amrex::Real(0.0) &&
            wall.vap_transfer.model != ScalarScheme::GridMolecular && wall.vap_transfer.viscous_drag_speed == 0) {
            return result;
        }
        switch (wall.vap_transfer.model) {
        case ScalarScheme::GridMolecular:
            result.rho_moisture_in = resolved_moisture_flux_in(
                sample.rho,
                sample.scalar_diffusivity,
                wall,
                sample.scalar_ambient,
                sample.hydrostatic_pressure,
                sample.inv_cell_size);
            return result;

        case ScalarScheme::BulkFormula: {
            amrex::Real C_E = wall.vap_transfer.coefficient;
            if (wall.vap_transfer.provider == TransferCoefficientSource::SIMILARITY) {
                const auto runtime = similarity_face_coeffs(
                    wall, sample.theta_ambient, sample.vapor_mix_air, sample.hydrostatic_pressure,
                    sample.rdOverCp, sample.U_t, sample.height_to_face,
                    sample.buoyancy_sign);
                AMREX_ALWAYS_ASSERT(runtime.valid != 0);
                C_E = runtime.C_E;
            }
            result.rho_moisture_in = bulk_moisture_flux_in(
                sample.rho,
                C_E,
                sample.U_t,
                wall,
                sample.scalar_ambient,
                sample.hydrostatic_pressure, wall.vap_transfer.viscous_drag_speed);
            return result;
        }
        case ScalarScheme::NeutralLogLaw:
            result.rho_moisture_in = bulk_moisture_flux_in(
                sample.rho,
                loglaw_scalar_coeff(
                    sample.height_to_face,
                    wall.momentum.roughness_m,
                    wall.vap_transfer.z0),
                sample.U_t,
                wall,
                sample.scalar_ambient,
                sample.hydrostatic_pressure);
            return result;
        }
        AMREX_ALWAYS_ASSERT(false);
        return result;

    case ScalarKind::LiquidWater:
        return result;

    case ScalarKind::None:
        return result;
    }

    return result;
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
select_scalar_inward (const FaceFluxes& flux, ScalarKind channel) noexcept
{
    switch (channel) {
    case ScalarKind::Heat:
        return flux.rho_sensible_in;
    case ScalarKind::WaterVapor:
        return flux.rho_moisture_in;
    case ScalarKind::LiquidWater:
        return flux.rho_liquid_in;
    case ScalarKind::None:
        return amrex::Real(0.0);
    }

    return amrex::Real(0.0);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real compute_face_scalar_inward (
    const atmsim_wall_thermodynamics::FaceSpec& wall, ScalarKind channel,
    const ScalarFaceSample& sample, const atmsim_wall_thermodynamics::TemperatureSpan& temp_zones,
    int k) noexcept
{
    const bool temp_coupled = (channel == ScalarKind::Heat && wall.heat_is_prescribed()) ||
                                  (channel == ScalarKind::WaterVapor && wall.vapor_is_saturated());
    if (!temp_zones.offsets || !temp_coupled) {
        return select_scalar_inward(compute_scalar_inward(wall, channel, sample), channel);
    }
    const int row = k - temp_zones.zbox_lo;
    auto panel_face = wall;
    amrex::Real inward = 0;
    for (int n = temp_zones.offsets[row]; n < temp_zones.offsets[row+1]; ++n) {
        const auto panel = temp_zones.wall_patches[n];
        panel_face.thermal.wall_temp_K = panel.wall_temp_K;
        inward += panel.fraction * select_scalar_inward(compute_scalar_inward(panel_face, channel, sample), channel);
    }
    return inward;
}

template <int DIR, bool UPPER_FACE>
AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
ScalarFluxCorrection
scalar_flux_correction (
    amrex::Real prior_flux,
    amrex::Real inflow_flux,
    amrex::Real inv_cell_size) noexcept
{
    const amrex::Real updated_flux =
        to_grid_flux<DIR,UPPER_FACE>(inflow_flux);
    const amrex::Real correction =
        (updated_flux - prior_flux) * inv_cell_size;
    return {
        updated_flux,
        UPPER_FACE ? -correction : correction
    };
}

template <int DIR, bool UPPER_FACE>
AMREX_FORCE_INLINE
void impose_face_boundary (const amrex::Box& bx,
                 const amrex::Box& domain,
                 const int quantity,
                 const int flux_evaluator,
                 const amrex::Array4<const amrex::Real>& state,
                 const amrex::Array4<const amrex::Real>& prim_state_view,
                 const amrex::Array4<const amrex::Real>& background_state,
                 const amrex::Array4<const amrex::Real>& u,
                 const amrex::Array4<const amrex::Real>& v,
                 const amrex::Array4<const amrex::Real>& w,
                 const amrex::Array4<amrex::Real>& rhs,
                 const amrex::Array4<amrex::Real>& xflux,
                 const amrex::Array4<amrex::Real>& yflux,
                 const amrex::Array4<amrex::Real>& zflux,
                 const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& inv_cell_size,
                 const atmsim_wall_thermodynamics::Boundary& walls,
                 const amrex::Real thermal_diffusivity,
                 const amrex::Real scalar_diffusivity,
                 const amrex::Real rdOverCp,
                 const bool condensate_present,
                 const atmsim_wall_thermodynamics::TemperatureSpan temp_zones = {})
{
    if constexpr (UPPER_FACE) {
        if (bx.bigEnd(DIR) != domain.bigEnd(DIR)) { return; }
    } else {
        if (bx.smallEnd(DIR) != domain.smallEnd(DIR)) { return; }
    }

    const ScalarKind channel =
        kind_from_component(quantity);
    if (channel == ScalarKind::None) { return; }

    const auto wall = walls[2*DIR + (UPPER_FACE ? 1 : 0)];
    if (!face_owns_scalar(wall, channel)) { return; }

    const int primitive_slot = component_of_primitive(channel);
    AMREX_ALWAYS_ASSERT(primitive_slot >= 0);

    const int face_cell_index = UPPER_FACE ? domain.bigEnd(DIR) : domain.smallEnd(DIR);
    amrex::Box boundary_slice_box = bx;
    boundary_slice_box.setSmall(DIR, face_cell_index);
    boundary_slice_box.setBig(DIR, face_cell_index);
    boundary_slice_box &= domain;
    if (boundary_slice_box.isEmpty()) { return; }
    AMREX_ALWAYS_ASSERT(bx.contains(boundary_slice_box));

    const bool speed_needed = needs_tangent_speed(wall, channel);
    const auto& flux =
        (DIR == 0) ? xflux : ((DIR == 1) ? yflux : zflux);

    amrex::ParallelFor(boundary_slice_box,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        const int fi = UPPER_FACE && DIR == 0 ? i + 1 : i;
        const int fj = UPPER_FACE && DIR == 1 ? j + 1 : j;
        const int fk = UPPER_FACE && DIR == 2 ? k + 1 : k;

        const amrex::Real prior_flux = flux(fi,fj,fk,flux_evaluator);
        const ScalarFaceSample sample{
            state(i,j,k,ConsDensity_comp),
            prim_state_view(i,j,k,primitive_slot),
            background_state(i,j,k,ReferenceProfile::pbase_comp),
            speed_needed ?
                tangent_speed_at(DIR, i, j, k, u, v, w, wall) :
                amrex::Real(0.0),
            thermal_diffusivity,
            scalar_diffusivity,
            inv_cell_size[DIR],
            rdOverCp,
            amrex::Real(0.5) / inv_cell_size[DIR],
            prim_state_view(i,j,k,PrimPotTemp_comp),
            condensate_present ? prim_state_view(i,j,k,PrimMoist1_comp) : amrex::Real(0.0),
            DIR == 2 ? (UPPER_FACE ? -1 : 1) : 0
        };

        const auto inward = compute_face_scalar_inward(wall, channel, sample, temp_zones, k);
        const ScalarFluxCorrection update =
            scalar_flux_correction<DIR,UPPER_FACE>(prior_flux, inward, inv_cell_size[DIR]);

        flux(fi,fj,fk,flux_evaluator) = update.grid_flux;
        rhs(i,j,k,quantity) += update.rhs_increment;
    });
}

inline void apply (const amrex::Box& bx, const amrex::Box& domain,
                   const int quantity, const int flux_evaluator,
                   const amrex::Array4<const amrex::Real>& state,
                   const amrex::Array4<const amrex::Real>& prim_state_view,
                   const amrex::Array4<const amrex::Real>& background_state,
                   const amrex::Array4<const amrex::Real>& u,
                   const amrex::Array4<const amrex::Real>& v,
                   const amrex::Array4<const amrex::Real>& w,
                   const amrex::Array4<amrex::Real>& rhs,
                   const amrex::Array4<amrex::Real>& xflux,
                   const amrex::Array4<amrex::Real>& yflux,
                   const amrex::Array4<amrex::Real>& zflux,
                   const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& inv_cell_size,
                   const atmsim_wall_thermodynamics::Boundary& walls,
                   const amrex::Real thermal_diffusivity, const amrex::Real scalar_diffusivity,
                   const amrex::Real rdOverCp,
                   const bool condensate_present = false,
                   const atmsim_wall_thermodynamics::SidewallSpanSet& temp_zones = {})
{
    impose_face_boundary<0,false>(bx,domain,quantity,flux_evaluator,state,prim_state_view,background_state,u,v,w,rhs,xflux,yflux,zflux,inv_cell_size,walls,thermal_diffusivity,scalar_diffusivity,rdOverCp,condensate_present,temp_zones[0]);
    impose_face_boundary<0,true >(bx,domain,quantity,flux_evaluator,state,prim_state_view,background_state,u,v,w,rhs,xflux,yflux,zflux,inv_cell_size,walls,thermal_diffusivity,scalar_diffusivity,rdOverCp,condensate_present,temp_zones[1]);
    impose_face_boundary<1,false>(bx,domain,quantity,flux_evaluator,state,prim_state_view,background_state,u,v,w,rhs,xflux,yflux,zflux,inv_cell_size,walls,thermal_diffusivity,scalar_diffusivity,rdOverCp,condensate_present,temp_zones[2]);
    impose_face_boundary<1,true >(bx,domain,quantity,flux_evaluator,state,prim_state_view,background_state,u,v,w,rhs,xflux,yflux,zflux,inv_cell_size,walls,thermal_diffusivity,scalar_diffusivity,rdOverCp,condensate_present,temp_zones[3]);
    impose_face_boundary<2,false>(bx,domain,quantity,flux_evaluator,state,prim_state_view,background_state,u,v,w,rhs,xflux,yflux,zflux,inv_cell_size,walls,thermal_diffusivity,scalar_diffusivity,rdOverCp,condensate_present);
    impose_face_boundary<2,true >(bx,domain,quantity,flux_evaluator,state,prim_state_view,background_state,u,v,w,rhs,xflux,yflux,zflux,inv_cell_size,walls,thermal_diffusivity,scalar_diffusivity,rdOverCp,condensate_present);
}

inline bool has_speed_dependent_face (
    const atmsim_wall_thermodynamics::Boundary& walls) noexcept
{
    for (const auto& wall : walls) {
        if (needs_tangent_speed(wall, ScalarKind::Heat) ||
            needs_tangent_speed(wall, ScalarKind::WaterVapor)) {
            return true;
        }
    }
    return false;
}

AMREX_FORCE_INLINE
amrex::Real
dt_from_peak_rate (amrex::Real peak_rate,
                       amrex::Real courant_number = amrex::Real(0.5)) noexcept
{
    return peak_rate > amrex::Real(0.0) ?
        courant_number / peak_rate : amrex::Real(1.0e30);
}

}

#endif
