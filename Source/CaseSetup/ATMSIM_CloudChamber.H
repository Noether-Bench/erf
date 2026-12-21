#ifndef ATMSIM_CLOUD_CHAMBER_H_
#define ATMSIM_CLOUD_CHAMBER_H_

#include <AMReX_Array.H>
#include <AMReX_Geometry.H>
#include <AMReX_ParmParse.H>
#include <AMReX_REAL.H>

#include "AtmSim_Constants.H"
#include "ATMSIM_CloudChamberTempProfile.H"
#include "AtmSim_StateData.H"
#include "ATMSIM_STATE_LAW.H"
#include "ATMSIM_SaturationUtils.H"
#include "EdgeConditions/ATMSIM_WallThermodynamics.H"
#include "Diffusion/ATMSIM_WallStencilWeights.H"

#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace atmsim_cloud_chamber {

enum class ChamberSide : unsigned char { XLo, XHi, YLo, YHi, ZLo, ZHi };

struct Initialization {
    bool active = false;
    bool vapor_on = false;
    bool phys_init_enabled = false;
    amrex::Real start_temperature_bottom = amrex::Real(0.0);
    amrex::Real start_temperature_top = amrex::Real(0.0);
    amrex::Real start_rel_humidity = amrex::Real(0.0);
    amrex::Real temp_perturb_scale = amrex::Real(0.0);
    amrex::Real pot_temp_bottom = amrex::Real(0.0);
    amrex::Real pot_temp_top = amrex::Real(0.0);
    amrex::Real pot_temp_perturb_scale = amrex::Real(0.0);
    amrex::Real vapor_mix_bottom = amrex::Real(0.0);
    amrex::Real vapor_mix_top = amrex::Real(0.0);
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> prob_lo = {};
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> prob_hi = {};
};

struct Config : Initialization {
    [[nodiscard]] const atmsim_wall_thermodynamics::Boundary& wall_boundary_set () const &
    {
        return m_wall_boundary.value();
    }
    const atmsim_wall_thermodynamics::Boundary& wall_boundary_set () const && = delete;

    [[nodiscard]] atmsim_wall_thermodynamics::SidewallSpanSet sidewall_band_views () const & noexcept
    {
        return {m_side_bands[0].view(), m_side_bands[1].view(), m_side_bands[2].view(), m_side_bands[3].view()};
    }
    atmsim_wall_thermodynamics::SidewallSpanSet sidewall_band_views () const && = delete;

    static bool bulk_transfer_on_any_wall (const atmsim_wall_thermodynamics::Boundary& walls) noexcept
    {
        using atmsim_wall_thermodynamics::ScalarScheme;
        for (const auto& wall : walls) {
            if ((wall.heat_is_prescribed() && wall.heat.model == ScalarScheme::BulkFormula) ||
                (wall.vapor_is_saturated() && wall.vap_transfer.model == ScalarScheme::BulkFormula)) {
                return true;
            }
        }
        return false;
    }

    bool has_wall_source_term () const
    {
        for (const auto& wall : wall_boundary_set()) {
            if (wall.has_wall_source_term()) { return true; }
        }
        return false;
    }

private:
    friend Config build_chamber_config (const amrex::Geometry&, MoistureScheme, const DiffusionSettings&);
    std::optional<atmsim_wall_thermodynamics::Boundary> m_wall_boundary;
    std::array<SidewallTempProfile, 4> m_side_bands;
};

enum class ThermoInitKind : unsigned char {
    TempAndRelHumidity,
    ThetaQvProfile
};

struct InitInputSpec {
    ThermoInitKind mode = ThermoInitKind::TempAndRelHumidity;
    bool vapor_on = false;
    bool rh_key_given = false;
    bool theta_qv_keys_given = false;
    bool temp_rh_keys_given = false;
};

inline std::string
init_spec_msg (const InitInputSpec& contract)
{
    switch (contract.mode) {
    case ThermoInitKind::TempAndRelHumidity:
        if (contract.vapor_on) {
            if (!contract.rh_key_given) {
                return "CondenseVapor Chamber: physical moisture_flag initialization requires prob.start_rel_humidity";
            }
        } else if (contract.rh_key_given) {
            return "CondenseVapor Chamber: prob.start_rel_humidity requires an active humidity_in model";
        }
        if (contract.theta_qv_keys_given) {
            return "CondenseVapor Chamber: physical_temperature_rh cannot be combined with legacy pottemp/qv profile keys";
        }
        break;
    case ThermoInitKind::ThetaQvProfile:
        if (contract.temp_rh_keys_given) {
            return "CondenseVapor Chamber: legacy_theta_qv cannot be combined with physical temperature/RH profile keys";
        }
        break;
    }

    return {};
}

inline bool
accepts_moisture_model (const MoistureScheme moist_physics_kind) noexcept
{
    switch (moist_physics_kind) {
    case MoistureScheme::None:
    case MoistureScheme::SaturationAdjust:
    case MoistureScheme::MoistVaporOnly:
    case MoistureScheme::WarmCloud:
    case MoistureScheme::WarmRain:
    case MoistureScheme::BULK_NoPrecip_NoIce:
    case MoistureScheme::BULK_NoIce:
    case MoistureScheme::SAM:
    case MoistureScheme::SNGLMOM6:
    case MoistureScheme::DBLMOM6:
    case MoistureScheme::TwoMomentNoIce:
    case MoistureScheme::TwoMomentMoist:
    case MoistureScheme::LagrangianDroplets:
        return true;
    case MoistureScheme::SBM:
        return false;
    }
    return false;
}

AMREX_FORCE_INLINE
AMREX_GPU_HOST_DEVICE
amrex::Real
lerp_profile (amrex::Real bottom, amrex::Real top,
                amrex::Real coordinate, amrex::Real lower,
                amrex::Real length) noexcept
{
    return bottom + (top - bottom) * (coordinate - lower) / length;
}

AMREX_FORCE_INLINE
AMREX_GPU_HOST_DEVICE
amrex::Real
sine_perturbation (amrex::Real x, amrex::Real y, amrex::Real z,
                            const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& lo,
                            const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& length,
                            amrex::Real bump_magnitude) noexcept
{
    constexpr amrex::Real pi = amrex::Real(3.1415926535897932384626433832795);
    const amrex::Real sx = std::sin(amrex::Real(2.0) * pi * (x - lo[0]) / length[0]);
    const amrex::Real sy = std::sin(amrex::Real(2.0) * pi * (y - lo[1]) / length[1]);
    const amrex::Real sz = std::sin(pi * (z - lo[2]) / length[2]);
    return bump_magnitude * sx * sy * sz;
}

AMREX_FORCE_INLINE
AMREX_GPU_HOST_DEVICE
amrex::Real
stagger_v_factor (amrex::Real lx, amrex::Real ly,
                            amrex::Real dx, amrex::Real dy,
                            int nx, int ny) noexcept
{
    if (nx <= 1 || ny <= 1) { return amrex::Real(0.0); }
    if (lx == ly && dx == dy) { return amrex::Real(1.0); }
    constexpr amrex::Real pi = amrex::Real(3.1415926535897932384626433832795);
    const amrex::Real disc_wavenum_x = std::sin(pi * dx / lx) / dx;
    const amrex::Real disc_wavenum_y = std::sin(pi * dy / ly) / dy;
    return disc_wavenum_y == amrex::Real(0.0) ? amrex::Real(0.0) : disc_wavenum_x / disc_wavenum_y;
}

AMREX_FORCE_INLINE
AMREX_GPU_HOST_DEVICE
amrex::Real
u_vel_perturb (
    amrex::Real x, amrex::Real y, amrex::Real z,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& lo,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& length,
    amrex::Real U_0, int nx, int ny) noexcept
{
    if (nx <= 1 || ny <= 1) { return amrex::Real(0.0); }
    constexpr amrex::Real pi = amrex::Real(3.1415926535897932384626433832795);
    const amrex::Real sx = std::sin(pi * (x - lo[0]) / length[0]);
    const amrex::Real sz = std::sin(pi * (z - lo[2]) / length[2]);
    return U_0 * sx * sx *
        std::sin(amrex::Real(2.0) * pi * (y - lo[1]) / length[1]) * sz * sz;
}

AMREX_FORCE_INLINE
AMREX_GPU_HOST_DEVICE
amrex::Real
v_vel_perturb (
    amrex::Real x, amrex::Real y, amrex::Real z,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& lo,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& length,
    amrex::Real U_0, amrex::Real v_pert_scale, int nx, int ny) noexcept
{
    if (nx <= 1 || ny <= 1) { return amrex::Real(0.0); }
    constexpr amrex::Real pi = amrex::Real(3.1415926535897932384626433832795);
    const amrex::Real sy = std::sin(pi * (y - lo[1]) / length[1]);
    const amrex::Real sz = std::sin(pi * (z - lo[2]) / length[2]);
    return -U_0 * v_pert_scale *
        std::sin(amrex::Real(2.0) * pi * (x - lo[0]) / length[0]) *
        sy * sy * sz * sz;
}

AMREX_FORCE_INLINE
AMREX_GPU_HOST_DEVICE
amrex::Real
w_vel_perturb () noexcept
{
    return amrex::Real(0.0);
}

AMREX_FORCE_INLINE
AMREX_GPU_HOST_DEVICE
amrex::Real
pot_temp_at (const Initialization& config, amrex::Real x, amrex::Real y,
          amrex::Real z) noexcept
{
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> length = {
        config.prob_hi[0] - config.prob_lo[0],
        config.prob_hi[1] - config.prob_lo[1],
        config.prob_hi[2] - config.prob_lo[2]};
    const amrex::Real bottom = config.phys_init_enabled ?
        config.start_temperature_bottom : config.pot_temp_bottom;
    const amrex::Real top = config.phys_init_enabled ?
        config.start_temperature_top : config.pot_temp_top;
    const amrex::Real bump_magnitude = config.phys_init_enabled ?
        config.temp_perturb_scale : config.pot_temp_perturb_scale;
    return lerp_profile(bottom, top, z,
                          config.prob_lo[2], length[2]) +
           sine_perturbation(x, y, z, config.prob_lo, length,
                                      bump_magnitude);
}

AMREX_FORCE_INLINE
AMREX_GPU_HOST_DEVICE
amrex::Real
vapor_mix_at (const Initialization& config, amrex::Real z) noexcept
{
    return lerp_profile(config.vapor_mix_bottom, config.vapor_mix_top, z,
                          config.prob_lo[2],
                          config.prob_hi[2] - config.prob_lo[2]);
}

AMREX_FORCE_INLINE
AMREX_GPU_HOST_DEVICE
amrex::Real
mix_ratio_from_rh (amrex::Real wall_temp_K,
                                           amrex::Real air_press_Pa,
                                           amrex::Real rh_frac,
                                           SaturationFormula saturation_formula = SaturationFormula::PolyFitVapor) noexcept
{
    const amrex::Real sat_vapor_Pa = atmsim_satvp_water(wall_temp_K, saturation_formula) * amrex::Real(100.0);
    const amrex::Real vapor_press_Pa = rh_frac * sat_vapor_Pa;
    return dry_over_vapor_r * vapor_press_Pa / (air_press_Pa - vapor_press_Pa);
}

inline bool finite (amrex::Real value) noexcept
{
    return std::isfinite(static_cast<double>(value));
}

inline void ensure_finite (const std::string& key, amrex::Real value)
{
    if (!finite(value)) {
        amrex::Error("CondenseVapor Chamber: " + key + " must be finite");
    }
}

inline std::string face_label (ChamberSide face)
{
    switch (face) {
    case ChamberSide::XLo: return "xlo";
    case ChamberSide::XHi: return "xhi";
    case ChamberSide::YLo: return "ylo";
    case ChamberSide::YHi: return "yhi";
    case ChamberSide::ZLo: return "zlo";
    case ChamberSide::ZHi: return "zhi";
    }
    return "unknown";
}

inline bool wetness_in_range (amrex::Real rh) noexcept
{
    return finite(rh) && rh >= amrex::Real(0.0) && rh <= amrex::Real(1.0);
}

inline std::string
read_wall_wetness (amrex::ParmParse& pp, const std::string& face,
                    atmsim_wall_thermodynamics::FaceSpec& wall)
{
    if (!pp.contains("sat_wetness")) { return {}; }
    if (wall.humidity_in != atmsim_wall_thermodynamics::MoistureBoundaryMode::SaturatedSurface) {
        return "CondenseVapor Chamber: " + face + ".sat_wetness is only valid on physical walls with humidity_in = wet";
    }
    amrex::Real rh;
    pp.get("sat_wetness", rh);
    if (!wetness_in_range(rh)) {
        return "CondenseVapor Chamber: " + face + ".sat_wetness must be a finite relative humidity fraction in [0,1]";
    }
    wall.sat_wetness = rh;
    return {};
}

struct FaceTransferSpec {
    bool agg_model_given = false;
    bool momentum_scheme_given = false;
    bool heat_scheme_given = false;
    bool vapor_scheme_given = false;
    bool coeff_origin_given = false;
    bool momentum_exch_factor_given = false;
    bool heat_exch_factor_given = false;
    bool vapor_exch_factor_given = false;
    bool rough_len_m_given = false;
    bool rough_len_h_given = false;
    bool rough_len_q_given = false;
    std::string momentum_scheme;
    std::string heat_scheme;
    std::string vapor_scheme;
    std::string coeff_origin;
    amrex::Real momentum_exch_factor = amrex::Real(0.0);
    amrex::Real heat_exch_factor = amrex::Real(0.0);
    amrex::Real vapor_exch_factor = amrex::Real(0.0);
    amrex::Real roughness_m = amrex::Real(0.0);
    amrex::Real rough_len_h = amrex::Real(0.0);
    amrex::Real z0_vapor = amrex::Real(0.0);
};

inline FaceTransferSpec read_face_transfer_spec (const amrex::ParmParse& pp,
                                                         const std::string& face)
{
    FaceTransferSpec contract;
    auto selector = [&](const char* key, std::string& value) {
        if (!pp.query(key, value)) { return false; }
        value = amrex::toLower(value);
        return true;
    };
    std::string aggregate;
    contract.agg_model_given = selector("wall_transfer_model", aggregate);
    if (contract.agg_model_given && aggregate != "resolved_molecular") {
        amrex::Error("CondenseVapor Chamber: " + face + ".wall_transfer_model only accepts "
                     "resolved_molecular; select other models with the per-channel keys");
    }
    contract.momentum_scheme_given = selector("momentum_transfer_model", contract.momentum_scheme);
    contract.heat_scheme_given = selector("heat_transfer_model", contract.heat_scheme);
    contract.vapor_scheme_given = selector("vapor_transfer_model", contract.vapor_scheme);
    contract.coeff_origin_given = selector("coeff_origin", contract.coeff_origin);
    auto coefficient = [&](const char* key, amrex::Real& value) {
        if (!pp.query(key, value)) { return false; }
        ensure_finite(face + "." + key, value);
        return true;
    };
    contract.momentum_exch_factor_given = coefficient("C_D", contract.momentum_exch_factor);
    contract.heat_exch_factor_given = coefficient("C_H", contract.heat_exch_factor);
    contract.vapor_exch_factor_given = coefficient("C_E", contract.vapor_exch_factor);
    contract.rough_len_m_given = coefficient("roughness_m", contract.roughness_m);
    contract.rough_len_h_given = coefficient("rough_len_h", contract.rough_len_h);
    contract.rough_len_q_given = coefficient("z0_vapor", contract.z0_vapor);
    return contract;
}

inline bool is_bulk_scheme (const std::string& model)
{
    return model == "bulk_aero" || model == "bulk_aero_plus_molecular";
}

inline std::string
face_transfer_spec_msg (const FaceTransferSpec& contract,
                              const std::string& face)
{
    const bool momentum_log_profile = contract.momentum_scheme_given &&
        (contract.momentum_scheme == "neutral_roughness_log" ||
         contract.momentum_scheme == "law_of_wall_momentum");
    const bool momentum_uses_bulk = contract.momentum_scheme_given &&
        is_bulk_scheme(contract.momentum_scheme);
    const bool heat_log_profile = contract.heat_scheme_given &&
        contract.heat_scheme == "neutral_roughness_log";
    const bool vapor_log_profile = contract.vapor_scheme_given &&
        contract.vapor_scheme == "neutral_roughness_log";
    const bool any_log_profile_model =
        momentum_log_profile || heat_log_profile || vapor_log_profile;

    const bool any_channel_given =
        contract.momentum_scheme_given ||
        contract.heat_scheme_given ||
        contract.vapor_scheme_given ||
        contract.coeff_origin_given ||
        contract.heat_exch_factor_given ||
        contract.vapor_exch_factor_given ||
        contract.momentum_exch_factor_given ||
        contract.rough_len_m_given ||
        contract.rough_len_h_given ||
        contract.rough_len_q_given;
    if (contract.agg_model_given && any_channel_given) {
        return "CondenseVapor Chamber: " + face +
            " cannot combine wall_transfer_model with per-channel wall model keys";
    }

    if (contract.momentum_scheme_given &&
        contract.momentum_scheme != "resolved_noslip" &&
        !momentum_uses_bulk && !momentum_log_profile) {
        return "CondenseVapor Chamber: " + face +
            ".momentum_transfer_model must be resolved_noslip, bulk_aero, bulk_aero_plus_molecular, "
            "neutral_roughness_log, or law_of_wall_momentum";
    }

    const bool heat_uses_bulk = contract.heat_scheme_given &&
        is_bulk_scheme(contract.heat_scheme);
    const bool vapor_uses_bulk = contract.vapor_scheme_given &&
        is_bulk_scheme(contract.vapor_scheme);
    if (contract.heat_scheme_given &&
        contract.heat_scheme != "resolved_molecular" && !heat_uses_bulk && !heat_log_profile) {
        return "CondenseVapor Chamber: " + face +
            ".heat_transfer_model must be resolved_molecular, bulk_aero, bulk_aero_plus_molecular, or neutral_roughness_log";
    }
    if (contract.vapor_scheme_given &&
        contract.vapor_scheme != "resolved_molecular" && !vapor_uses_bulk && !vapor_log_profile) {
        return "CondenseVapor Chamber: " + face +
            ".vapor_transfer_model must be resolved_molecular, bulk_aero, bulk_aero_plus_molecular, or neutral_roughness_log";
    }

    const bool any_bulk_model = heat_uses_bulk || vapor_uses_bulk || momentum_uses_bulk;
    if ((contract.momentum_scheme == "bulk_aero_plus_molecular" ||
         contract.heat_scheme == "bulk_aero_plus_molecular" ||
         contract.vapor_scheme == "bulk_aero_plus_molecular") && contract.coeff_origin != "fixed") {
        return "CondenseVapor Chamber: " + face + " bulk_aero_plus_molecular requires coeff_origin = fixed";
    }
    const bool coeff_from_most = contract.coeff_origin_given &&
        contract.coeff_origin == "most";
    if (coeff_from_most && !(face == "zlo" || face == "zhi")) {
        return "CondenseVapor Chamber: " + face +
            " supports coeff_origin = most only on zlo or zhi";
    }
    if ((any_log_profile_model || (any_bulk_model && coeff_from_most)) &&
        !contract.rough_len_m_given) {
        return "CondenseVapor Chamber: " + face +
            " requires roughness_m for the active neutral/SIMILARITY wall-transfer channels";
    }
    if ((heat_log_profile || (heat_uses_bulk && coeff_from_most)) &&
        !contract.rough_len_h_given) {
        return "CondenseVapor Chamber: " + face +
            " requires rough_len_h for neutral rough_len-log heat or SIMILARITY heat";
    }
    if ((vapor_log_profile || (vapor_uses_bulk && coeff_from_most)) &&
        !contract.rough_len_q_given) {
        return "CondenseVapor Chamber: " + face +
            " requires z0_vapor for neutral rough_len-log vap_transfer or SIMILARITY vap_transfer";
    }
    if (contract.rough_len_m_given &&
        !(any_log_profile_model || (any_bulk_model && coeff_from_most))) {
        return "CondenseVapor Chamber: " + face +
            ".roughness_m requires a neutral_roughness_log or SIMILARITY channel";
    }
    if (contract.rough_len_h_given &&
        !(heat_log_profile || (heat_uses_bulk && coeff_from_most))) {
        return "CondenseVapor Chamber: " + face +
            ".rough_len_h requires neutral_roughness_log heat or SIMILARITY heat";
    }
    if (contract.rough_len_q_given &&
        !(vapor_log_profile || (vapor_uses_bulk && coeff_from_most))) {
        return "CondenseVapor Chamber: " + face +
            ".z0_vapor requires neutral_roughness_log vap_transfer or SIMILARITY vap_transfer";
    }
    if ((contract.rough_len_m_given &&
         (!finite(contract.roughness_m) || contract.roughness_m <= amrex::Real(0.0))) ||
        (contract.rough_len_h_given &&
         (!finite(contract.rough_len_h) || contract.rough_len_h <= amrex::Real(0.0))) ||
        (contract.rough_len_q_given &&
         (!finite(contract.z0_vapor) || contract.z0_vapor <= amrex::Real(0.0)))) {
        return "CondenseVapor Chamber: " + face +
            " active rough_len lengths roughness_m, rough_len_h, and z0_vapor must be finite and positive";
    }

    if (any_bulk_model) {
        if (!contract.coeff_origin_given ||
            (contract.coeff_origin != "fixed" &&
             contract.coeff_origin != "most")) {
            return "CondenseVapor Chamber: " + face +
                " active bulk_aero channels require coeff_origin = fixed or most";
        }
    } else if (contract.coeff_origin_given) {
        return "CondenseVapor Chamber: " + face +
            ".coeff_origin requires a bulk_aero or bulk_aero_plus_molecular channel";
    }

    if (momentum_uses_bulk && !coeff_from_most &&
        !contract.momentum_exch_factor_given) {
        return "CondenseVapor Chamber: " + face +
            " requires C_D when momentum_transfer_model = " + contract.momentum_scheme +
            " with coeff_origin = fixed";
    }
    if (momentum_uses_bulk && coeff_from_most && contract.momentum_exch_factor_given) {
        return "CondenseVapor Chamber: " + face +
            ".C_D is not valid with coeff_origin = most";
    }
    if (heat_uses_bulk && !coeff_from_most && !contract.heat_exch_factor_given) {
        return "CondenseVapor Chamber: " + face +
            " requires C_H when heat_transfer_model = " + contract.heat_scheme +
            " with coeff_origin = fixed";
    }
    if (heat_uses_bulk && coeff_from_most && contract.heat_exch_factor_given) {
        return "CondenseVapor Chamber: " + face +
            ".C_H is not valid with coeff_origin = most";
    }
    if (vapor_uses_bulk && !coeff_from_most && !contract.vapor_exch_factor_given) {
        return "CondenseVapor Chamber: " + face +
            " requires C_E when vapor_transfer_model = " + contract.vapor_scheme +
            " with coeff_origin = fixed";
    }
    if (vapor_uses_bulk && coeff_from_most && contract.vapor_exch_factor_given) {
        return "CondenseVapor Chamber: " + face +
            ".C_E is not valid with coeff_origin = most";
    }
    if (contract.momentum_exch_factor_given && !momentum_uses_bulk) {
        return "CondenseVapor Chamber: " + face +
            ".C_D requires momentum_transfer_model = bulk_aero or bulk_aero_plus_molecular";
    }
    if (contract.heat_exch_factor_given && !heat_uses_bulk) {
        return "CondenseVapor Chamber: " + face +
            ".C_H requires heat_transfer_model = bulk_aero or bulk_aero_plus_molecular";
    }
    if (contract.vapor_exch_factor_given && !vapor_uses_bulk) {
        return "CondenseVapor Chamber: " + face +
            ".C_E requires vapor_transfer_model = bulk_aero or bulk_aero_plus_molecular";
    }
    if ((contract.momentum_exch_factor_given &&
         (!finite(contract.momentum_exch_factor) ||
          contract.momentum_exch_factor < amrex::Real(0.0))) ||
        (contract.heat_exch_factor_given &&
         (!finite(contract.heat_exch_factor) ||
          contract.heat_exch_factor < amrex::Real(0.0))) ||
        (contract.vapor_exch_factor_given &&
         (!finite(contract.vapor_exch_factor) ||
          contract.vapor_exch_factor < amrex::Real(0.0)))) {
        return "CondenseVapor Chamber: " + face +
            " bulk coefficients C_D, C_H, and C_E must be finite and nonnegative";
    }
    return {};
}

inline std::string
read_wall_heat (amrex::ParmParse& pp, const std::string& face, bool physical,
                 atmsim_wall_thermodynamics::FaceSpec& wall, const amrex::Geometry& geom,
                 SidewallTempProfile* side_temp_bands)
{
    using namespace atmsim_wall_thermodynamics;
    const bool edges = pp.contains("temperature_height_edges"), values = pp.contains("temperature_values");
    if (edges || values) {
        const auto prefix = "CondenseVapor Chamber: " + face + ": ";
        if (!physical || !side_temp_bands) { return prefix + "temperature temp_zones require a physical x or y sidewall"; }
        if (!(edges && values)) { return prefix + "temperature_height_edges and temperature_values must be supplied together"; }
        if (pp.contains("temperature")) { return prefix + "temperature and temperature temp_zones are mutually exclusive"; }
    }
    if (!physical) {
        if (pp.contains("heat") || pp.contains("thermal")) {
            return "CondenseVapor Chamber: " + face + ".heat and its .thermal alias require physical_temperature_rh";
        }
        return {};
    }

    std::string heat = "conducts_heat";
    const bool heat_key_given = pp.query("heat", heat);
    heat = amrex::toLower(heat);
    if (heat != "conducts_heat" && heat != "adiabatic") {
        return "CondenseVapor Chamber: " + face + ".heat must be conducts_heat or adiabatic";
    }
    std::string alias;
    if (pp.query("thermal", alias)) {
        alias = amrex::toLower(alias);
        if (alias == "fixed_temperature") { alias = "conducts_heat"; }
        else if (alias != "adiabatic") {
            return "CondenseVapor Chamber: " + face + ".thermal must be fixed_temperature or adiabatic";
        }
        if (heat_key_given && heat != alias) {
            return "CondenseVapor Chamber: conflicting " + face + ".heat and " + face + ".thermal";
        }
        heat = alias;
    }

    const bool conducts_heat = heat == "conducts_heat";
    HeatBoundarySpec thermal;
    thermal.mode = conducts_heat ? HeatBoundaryMode::PrescribedTemperature : HeatBoundaryMode::NoHeatFlux;
    if (edges) {
        amrex::Vector<amrex::Real> z, band_values;
        pp.getarr("temperature_height_edges", z);
        pp.getarr("temperature_values", band_values);
        const auto error = side_temp_bands->define(std::move(z), band_values, geom);
        if (!error.empty()) { return "CondenseVapor Chamber: " + face + ": " + error; }
        thermal.wall_temp_K = band_values.front();
    } else if (pp.query("temperature", thermal.wall_temp_K)) {
        if (!finite(thermal.wall_temp_K) || thermal.wall_temp_K <= 0) {
            return "CondenseVapor Chamber: " + face + ".temperature must be finite and positive Kelvin";
        }
    } else if (conducts_heat || wall.vapor_is_saturated()) {
        return "CondenseVapor Chamber: missing required physical " + face +
            ".temperature (needed for conducts_heat heat or wet-wall saturation)";
    }
    wall.thermal = thermal;
    return {};
}

inline std::string
coupled_most_z0_msg (const atmsim_wall_thermodynamics::FaceSpec& wall,
                                   const std::string& face)
{
    if (wall.heat_uses_similarity() && wall.vapor_uses_similarity() && wall.heat.z0 != wall.vap_transfer.z0) {
        return "CondenseVapor Chamber: " + face +
            " coupled heat/vap_transfer SIMILARITY requires rough_len_h == z0_vapor because the "
            "prescribed-temperature bulk-Richardson closure uses one scalar "
            "similarity resistance; rough_len_h=" +
            std::to_string(static_cast<double>(wall.heat.z0)) +
            ", z0_vapor=" +
            std::to_string(static_cast<double>(wall.vap_transfer.z0));
    }
    return {};
}

inline void ensure_nonperiodic_box ()
{
    amrex::ParmParse geom_pp("geometry");
    std::vector<int> periodic;
    geom_pp.getarr("is_periodic", periodic);
    if (periodic.size() != AMREX_SPACEDIM) {
        amrex::Error("CondenseVapor Chamber: geometry.is_periodic must provide three values");
    }
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        if (periodic[d] != 0) {
            amrex::Error("CondenseVapor Chamber: geometry.is_periodic must be 0 0 0");
        }
    }
}

inline void ensure_supported_geometry ()
{
    amrex::ParmParse pp_atmsim("sim");
    std::string value;
    if (pp_atmsim.query("terrain_mode", value) &&
        amrex::toLower(value) != "none") {
        amrex::Error("CondenseVapor Chamber: sim.terrain_mode must be None; terrain and embedded boundaries are out of scope");
    }
    value.clear();
    if (pp_atmsim.query("buildings_repr_type", value) &&
        amrex::toLower(value) != "none") {
        amrex::Error("CondenseVapor Chamber: sim.buildings_repr_type must be None; immersed_somewhere building_mask are out of scope");
    }
    value.clear();
    if (pp_atmsim.query("grid_kind", value) &&
        amrex::toLower(value) != "constantdz") {
        amrex::Error("CondenseVapor Chamber: sim.grid_kind must be UniformSpacing");
    }
    if (SolverSettings::grid_kind != MeshType::UniformSpacing) {
        amrex::Error("CondenseVapor Chamber: the vertical grid must be uniform (no sim.grid_expansion_ratio, "
                     "sim.initial_dz or sim.terrain_z_levels)");
    }
}

inline void error_on_bad_face_keys (amrex::ParmParse& pp,
                                          const std::string& face)
{
    if (pp.contains("physical_temperature") || pp.contains("rh_frac") ||
        pp.contains("rh") || pp.contains("rough_len") ||
        pp.contains("roughness_length") || pp.contains("z0") ||
        pp.contains("most") || pp.contains("SIMILARITY")) {
        amrex::Error("CondenseVapor Chamber: " + face +
                     " must use temperature and humidity_in for physical walls; "
                     "rough_len aliases and legacy aliases are unsupported");
    }
}

inline std::string
roughness_geometry_msg (
    const atmsim_wall_thermodynamics::Boundary& walls,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& dx)
{
    for (int n = 0; n < 2 * AMREX_SPACEDIM; ++n) {
        const auto& wall = walls[n];
        const int dir = n / 2;
        const amrex::Real wall_ref_height = amrex::Real(0.5) * dx[dir];
        const std::string face = face_label(static_cast<ChamberSide>(n));
        const auto check = [&](bool active, const char* key,
                               amrex::Real z0) -> std::string {
            if (!active) { return {}; }
            if (!finite(wall_ref_height) || !finite(z0) ||
                !(z0 > amrex::Real(0.0)) || !(wall_ref_height > z0)) {
                return "CondenseVapor Chamber: " + face + " " + key +
                    " requires 0 < " + key + " < wall_ref_height; " + key + "=" +
                    std::to_string(static_cast<double>(z0)) +
                    ", wall_ref_height=" +
                    std::to_string(static_cast<double>(wall_ref_height));
            }
            return {};
        };
        using namespace atmsim_wall_thermodynamics;
        const bool heat_uses_z0 = wall.heat_uses_similarity() ||
            (wall.heat_is_prescribed() && wall.heat.model == ScalarScheme::NeutralLogLaw);
        const bool vapor_uses_z0 = wall.vap_transfer.model == ScalarScheme::NeutralLogLaw ||
            (wall.vap_transfer.model == ScalarScheme::BulkFormula &&
             wall.vap_transfer.provider == TransferCoefficientSource::SIMILARITY);
        const auto momentum_z0_msg = check(
            wall.momentum.model == MomentumScheme::NeutralLogLaw ||
            wall.momentum_uses_similarity() || heat_uses_z0 || vapor_uses_z0,
            "roughness_m", wall.momentum.roughness_m);
        if (!momentum_z0_msg.empty()) { return momentum_z0_msg; }
        const auto heat_z0_msg = check(
            heat_uses_z0,
            "rough_len_h", wall.heat.z0);
        if (!heat_z0_msg.empty()) { return heat_z0_msg; }
        const auto vapor_z0_msg = check(
            vapor_uses_z0,
            "z0_vapor", wall.vap_transfer.z0);
        if (!vapor_z0_msg.empty()) { return vapor_z0_msg; }
    }
    return {};
}

inline void
check_roughness_geometry (
    const atmsim_wall_thermodynamics::Boundary& walls,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& dx)
{
    const auto error = roughness_geometry_msg(walls, dx);
    if (!error.empty()) { amrex::Error(error); }
}

inline Initialization read_init_settings (const amrex::Real* problo,
                                            const amrex::Real* probhi,
                                            const MoistureScheme chosen_moisture_scheme)
{
    Initialization config;
    config.active = true;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        config.prob_lo[d] = problo[d];
        config.prob_hi[d] = probhi[d];
        ensure_finite("geometry extent", config.prob_lo[d]);
        ensure_finite("geometry extent", config.prob_hi[d]);
        if (!(config.prob_hi[d] > config.prob_lo[d])) {
            amrex::Error("CondenseVapor Chamber: geometry.prob_hi must exceed geometry.prob_lo in every direction");
        }
    }

    amrex::ParmParse pp_atmsim("sim");
    CompressionMode compressibility_mode = CompressionMode::DensityEvolving;
    int basedensityweighted = 0;
    if (pp_atmsim.query("basedensityweighted", basedensityweighted)) {
        if (basedensityweighted == 1) { compressibility_mode = CompressionMode::BaseDensityWeighted; }
    } else {
        pp_atmsim.query_enum_case_insensitive("compressibility_mode", compressibility_mode);
    }
    if (compressibility_mode != CompressionMode::BaseDensityWeighted) {
        amrex::Error("CondenseVapor Chamber: sim.compressibility_mode = BaseDensityWeighted is required "
                     "(DensityEvolving and BasePressureWeighted are not supported)");
    }
    bool apply_gravity = false;
    if (!pp_atmsim.query("apply_gravity", apply_gravity) || !apply_gravity) {
        amrex::Error("CondenseVapor Chamber: sim.apply_gravity = true is required");
    }

    amrex::ParmParse pp_mesh("amr");
    int max_level = 0;
    pp_mesh.query("max_level", max_level);
    if (max_level != 0) {
        amrex::Error("CondenseVapor Chamber: amr.max_level must be 0");
    }
    ensure_nonperiodic_box();
    ensure_supported_geometry();

    amrex::ParmParse problem_parms("prob");
    amrex::Real far_field_pressure = p_0;
    if (problem_parms.query("far_field_pressure", far_field_pressure)) {
        ensure_finite("prob.far_field_pressure", far_field_pressure);
        const amrex::Real press_match_tol = amrex::Real(1.0e-6) * p_0;
        if (std::abs(far_field_pressure - p_0) > press_match_tol) {
            amrex::Error("CondenseVapor Chamber: prob.far_field_pressure must match ATMSIM's p_0 = 100000 Pa within 1e-6 relative tolerance");
        }
    }

    if (!accepts_moisture_model(chosen_moisture_scheme)) {
        amrex::Error("CondenseVapor Chamber: selected humidity_in model is unsupported; use an GridBased model from the supported humidity_in allowlist");
    }
    config.vapor_on = chosen_moisture_scheme != MoistureScheme::None;
    if (!config.vapor_on && pp_atmsim.contains("humidity_treatment")) {
        amrex::Error("CondenseVapor Chamber: omit sim.humidity_treatment for dry mode instead of explicitly selecting None");
    }
    if (!config.vapor_on &&
        (problem_parms.contains("vapor_mix_bottom") || problem_parms.contains("vapor_mix_top"))) {
        amrex::Error("CondenseVapor Chamber: vapor_mix_bottom/vapor_mix_top require an active humidity_in model");
    }

    std::string thermo_init_name;
    problem_parms.get("thermodynamic_initialization", thermo_init_name);
    thermo_init_name = amrex::toLower(thermo_init_name);
    if (thermo_init_name == "physical_temperature_rh") {
        config.phys_init_enabled = true;
        std::string startup_mode;
        pp_atmsim.get("startup_mode", startup_mode);
        if (amrex::toLower(startup_mode) != "homogeneousdensity") {
            amrex::Error("CondenseVapor Chamber: physical initialization requires the existing HSE-backed sim.startup_mode = HomogeneousDensity path");
        }
        bool implicit_vert_flag = false;
        pp_atmsim.query("implicit_vert_flag", implicit_vert_flag);
        if (implicit_vert_flag) {
            amrex::Error("CondenseVapor Chamber: physical wall transfer requires sim.implicit_vert_flag = false");
        }
        problem_parms.get("start_temperature_bottom", config.start_temperature_bottom);
        problem_parms.get("start_temperature_top", config.start_temperature_top);
        const bool rh_key_given = problem_parms.contains("start_rel_humidity");
        auto physical_check_fn = [&](bool theta_qv_keys_given) {
            const InitInputSpec contract {
                ThermoInitKind::TempAndRelHumidity,
                config.vapor_on,
                rh_key_given,
                theta_qv_keys_given,
                false};
            return init_spec_msg(contract);
        };
        std::string init_check_msg = physical_check_fn(false);
        if (!init_check_msg.empty()) {
            amrex::Error(init_check_msg);
        }
        if (config.vapor_on) {
            problem_parms.get("start_rel_humidity", config.start_rel_humidity);
        }
        problem_parms.query("temp_perturb_scale",
                      config.temp_perturb_scale);
        const bool theta_qv_keys_given = problem_parms.contains("pot_temp_bottom") ||
            problem_parms.contains("pot_temp_top") ||
            problem_parms.contains("pot_temp_perturb_scale") ||
            problem_parms.contains("vapor_mix_bottom") ||
            problem_parms.contains("vapor_mix_top");
        init_check_msg = physical_check_fn(theta_qv_keys_given);
        if (!init_check_msg.empty()) {
            amrex::Error(init_check_msg);
        }
        ensure_finite("prob.start_temperature_bottom", config.start_temperature_bottom);
        ensure_finite("prob.start_temperature_top", config.start_temperature_top);
        ensure_finite("prob.temp_perturb_scale",
                       config.temp_perturb_scale);
        if (config.start_temperature_bottom <= amrex::Real(0.0) ||
            config.start_temperature_top <= amrex::Real(0.0)) {
            amrex::Error("CondenseVapor Chamber: physical initial band_values must be positive");
        }
        if (config.vapor_on) {
            ensure_finite("prob.start_rel_humidity", config.start_rel_humidity);
            if (config.start_rel_humidity < amrex::Real(0.0) ||
                config.start_rel_humidity > amrex::Real(1.0)) {
                amrex::Error("CondenseVapor Chamber: start_rel_humidity must lie in [0,1]");
            }
        }
    } else if (thermo_init_name == "legacy_theta_qv") {
        config.phys_init_enabled = false;
        const InitInputSpec contract {
            ThermoInitKind::ThetaQvProfile,
            false,
            false,
            false,
            problem_parms.contains("start_temperature_bottom") ||
                problem_parms.contains("start_temperature_top") ||
                problem_parms.contains("start_rel_humidity") ||
                problem_parms.contains("temp_perturb_scale")};
        const std::string init_check_msg = init_spec_msg(contract);
        if (!init_check_msg.empty()) {
            amrex::Error(init_check_msg);
        }
        problem_parms.get("pot_temp_bottom", config.pot_temp_bottom);
        problem_parms.get("pot_temp_top", config.pot_temp_top);
        problem_parms.query("pot_temp_perturb_scale",
                      config.pot_temp_perturb_scale);
    } else {
        amrex::Error("CondenseVapor Chamber: prob.thermodynamic_initialization must be physical_temperature_rh or legacy_theta_qv");
    }
    std::string disturbance_mode = "deterministic_sine";
    problem_parms.query("disturbance_mode", disturbance_mode);
    if (amrex::toLower(disturbance_mode) != "deterministic_sine") {
        amrex::Error("CondenseVapor Chamber: prob.disturbance_mode must be deterministic_sine");
    }
    if (!config.phys_init_enabled) {
        ensure_finite("prob.pot_temp_bottom", config.pot_temp_bottom);
        ensure_finite("prob.pot_temp_top", config.pot_temp_top);
        ensure_finite("prob.pot_temp_perturb_scale",
                       config.pot_temp_perturb_scale);
        if (config.pot_temp_bottom <= amrex::Real(0.0) ||
            config.pot_temp_top <= amrex::Real(0.0)) {
            amrex::Error("CondenseVapor Chamber: pottemp profile values must be positive");
        }
    }

    if (config.vapor_on) {
        if (!config.phys_init_enabled) {
            problem_parms.get("vapor_mix_bottom", config.vapor_mix_bottom);
            problem_parms.get("vapor_mix_top", config.vapor_mix_top);
            ensure_finite("prob.vapor_mix_bottom", config.vapor_mix_bottom);
            ensure_finite("prob.vapor_mix_top", config.vapor_mix_top);
            if (config.vapor_mix_bottom < amrex::Real(0.0) ||
                config.vapor_mix_top < amrex::Real(0.0)) {
                amrex::Error("CondenseVapor Chamber: qv profile values must be nonnegative");
            }
        }
    }

    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        const amrex::Real length = config.prob_hi[d] - config.prob_lo[d];
        if (!(length > amrex::Real(0.0)) || !finite(length)) {
            amrex::Error("CondenseVapor Chamber: every rectangular dimension must be finite and positive");
        }
    }
    return config;
}

inline std::string assign_wall_transfer_speeds (
    atmsim_wall_thermodynamics::FaceSpec& wall, const FaceTransferSpec& contract,
    const DiffusionSettings& dc, amrex::Real inv_cell_size, const std::string& face)
{
    using namespace atmsim_wall_thermodynamics;
    const auto positive = [](amrex::Real x) { return finite(x) && x > 0; };
    const auto error = [&](const char* channel, const char* key) {
        return "CondenseVapor Chamber: " + face + "." + channel + "_transfer_model = "
            "bulk_aero_plus_molecular requires finite positive " + key;
    };
    const auto inv_cell_gap = amrex::Real(2) * inv_cell_size;
    if (contract.momentum_scheme == "bulk_aero_plus_molecular") {
        if (!positive(dc.shear_viscosity)) { return error("momentum", "shear_viscosity"); }
        if (!positive(dc.transport_ref_density)) { return error("momentum", "transport_ref_density"); }
        const auto speed = (dc.shear_viscosity / dc.transport_ref_density) * inv_cell_gap;
        if (!positive(speed)) {
            return error("momentum", "(shear_viscosity/transport_ref_density) / half-cell distance");
        }
        wall.momentum.viscous_drag_speed = speed;
    } else if (wall.momentum.model == MomentumScheme::GridNoSlip &&
               positive(dc.shear_viscosity) && positive(dc.transport_ref_density)) {
        const auto w = WallDerivCoeffsUniform();
        wall.momentum.wall_row_rate = (std::abs(w.c_0) + std::abs(w.c_1)) *
            (dc.shear_viscosity / dc.transport_ref_density) * inv_cell_size * inv_cell_size;
    }
    const auto scalar = [&](ScalarFluxSpec& transfer, const std::string& model, bool active,
                            amrex::Real alpha, const char* channel, const char* key) -> std::string {
        if (model == "bulk_aero_plus_molecular") {
            if (!positive(alpha)) { return error(channel, key); }
            if (active) {
                const auto speed = alpha * inv_cell_gap;
                if (!positive(speed)) { return error(channel, "molecular transfer speed"); }
                transfer.viscous_drag_speed = speed;
            }
        } else if (active && transfer.model == ScalarScheme::GridMolecular) {
            transfer.near_wall_speed = alpha * inv_cell_gap;
        }
        return {};
    };
    const auto heat_z0_msg = scalar(wall.heat, contract.heat_scheme,
        wall.heat_is_prescribed(), dc.thermal_diffusivity, "heat", "thermal_diffusivity");
    if (!heat_z0_msg.empty()) { return heat_z0_msg; }
    return scalar(wall.vap_transfer, contract.vapor_scheme,
        wall.vapor_is_saturated(), dc.scalar_diffusivity, "vap_transfer", "scalar_diffusivity");
}

inline Config build_chamber_config (const amrex::Geometry& geom, MoistureScheme chosen_moisture_scheme,
                            const DiffusionSettings& dc)
{
    Config config;
    static_cast<Initialization&>(config) = read_init_settings(
        geom.ProbLo(), geom.ProbHi(), chosen_moisture_scheme);
    if (config.phys_init_enabled && dc.transport_coeff_mode != TransportCoeffMode::ThermalDiffusivity) {
        amrex::Error("CondenseVapor Chamber: physical wall transfer requires sim.transport_coeff_mode = ThermalDiffusivity");
    }
    atmsim_wall_thermodynamics::Boundary walls{};
    const auto inv_cell_size = geom.InvCellSizeArray();
    const ChamberSide faces[] = {ChamberSide::XLo, ChamberSide::XHi, ChamberSide::YLo,
                              ChamberSide::YHi, ChamberSide::ZLo, ChamberSide::ZHi};
    for (int n = 0; n < 2 * AMREX_SPACEDIM; ++n) {
        const std::string face = face_label(faces[n]);
        amrex::ParmParse face_params(face.c_str());
        error_on_bad_face_keys(face_params, face);
        std::string type;
        if (!face_params.query("type", type) ||
            amrex::toLower(type) != "noslipwall") {
            amrex::Error("CondenseVapor Chamber: " + face + ".type must be NoSlipWall");
        }
        auto& wall = walls[n];
        auto face_transfer_spec = read_face_transfer_spec(face_params, face);
        const std::string face_transfer_msg =
            face_transfer_spec_msg(face_transfer_spec, face);
        if (!face_transfer_msg.empty()) {
            amrex::Error(face_transfer_msg);
        }
        const bool any_channel_given =
            face_transfer_spec.momentum_scheme_given ||
            face_transfer_spec.heat_scheme_given ||
            face_transfer_spec.vapor_scheme_given ||
            face_transfer_spec.coeff_origin_given ||
            face_transfer_spec.momentum_exch_factor_given ||
            face_transfer_spec.heat_exch_factor_given ||
            face_transfer_spec.vapor_exch_factor_given ||
            face_transfer_spec.rough_len_m_given ||
            face_transfer_spec.rough_len_h_given ||
            face_transfer_spec.rough_len_q_given;
        if (!config.phys_init_enabled && any_channel_given) {
            amrex::Error("CondenseVapor Chamber: per-channel wall transfer keys require physical temperature initialization");
        }
        if (config.phys_init_enabled) {
            if (face_params.contains("pottemp") || face_params.contains("qv") ||
                face_params.contains("theta_gradient_value") || face_params.contains("qv_grad")) {
                amrex::Error("CondenseVapor Chamber: physical walls cannot combine temperature/humidity_in with legacy pottemp/qv wall keys");
            }
            std::string humidity_in;
            face_params.get("humidity_in", humidity_in);
            humidity_in = amrex::toLower(humidity_in);
            if (humidity_in == "dry") {
                wall.humidity_in = atmsim_wall_thermodynamics::MoistureBoundaryMode::DryNoVaporFlux;
            } else if (humidity_in == "wet") {
                wall.humidity_in = atmsim_wall_thermodynamics::MoistureBoundaryMode::SaturatedSurface;
                wall.saturation_formula = SolverSettings::saturation_scheme;
                if (!config.vapor_on) {
                    amrex::Error("CondenseVapor Chamber: wet walls require an active humidity_in model");
                }
            } else {
                amrex::Error("CondenseVapor Chamber: " + face + ".humidity_in must be dry or wet");
            }
            if (face_transfer_spec.momentum_scheme == "law_of_wall_momentum") {
                face_transfer_spec.momentum_scheme = "neutral_roughness_log";
            }
            wall.momentum.model =
                face_transfer_spec.momentum_scheme == "neutral_roughness_log" ?
                atmsim_wall_thermodynamics::MomentumScheme::NeutralLogLaw :
                (is_bulk_scheme(face_transfer_spec.momentum_scheme) ?
                 atmsim_wall_thermodynamics::MomentumScheme::BulkFormula :
                 atmsim_wall_thermodynamics::MomentumScheme::GridNoSlip);
            wall.heat.model =
                is_bulk_scheme(face_transfer_spec.heat_scheme) ?
                atmsim_wall_thermodynamics::ScalarScheme::BulkFormula :
                (face_transfer_spec.heat_scheme == "neutral_roughness_log" ?
                 atmsim_wall_thermodynamics::ScalarScheme::NeutralLogLaw :
                 atmsim_wall_thermodynamics::ScalarScheme::GridMolecular);
            wall.vap_transfer.model =
                is_bulk_scheme(face_transfer_spec.vapor_scheme) ?
                atmsim_wall_thermodynamics::ScalarScheme::BulkFormula :
                (face_transfer_spec.vapor_scheme == "neutral_roughness_log" ?
                 atmsim_wall_thermodynamics::ScalarScheme::NeutralLogLaw :
                 atmsim_wall_thermodynamics::ScalarScheme::GridMolecular);
            wall.momentum.roughness_m = face_transfer_spec.roughness_m;
            wall.momentum.C_D = face_transfer_spec.momentum_exch_factor;
            wall.heat.z0 = face_transfer_spec.rough_len_h;
            wall.vap_transfer.z0 = face_transfer_spec.z0_vapor;
            if (wall.momentum.model == atmsim_wall_thermodynamics::MomentumScheme::BulkFormula) {
                wall.momentum.provider = (!(face_transfer_spec.coeff_origin == "most") ? (atmsim_wall_thermodynamics::TransferCoefficientSource::Fixed) : (atmsim_wall_thermodynamics::TransferCoefficientSource::SIMILARITY));
            }
            if (wall.heat.model == atmsim_wall_thermodynamics::ScalarScheme::BulkFormula) {
                wall.heat.provider = (!(face_transfer_spec.coeff_origin == "most") ? (atmsim_wall_thermodynamics::TransferCoefficientSource::Fixed) : (atmsim_wall_thermodynamics::TransferCoefficientSource::SIMILARITY));
                wall.heat.coefficient = face_transfer_spec.heat_exch_factor;
            }
            if (wall.vap_transfer.model == atmsim_wall_thermodynamics::ScalarScheme::BulkFormula) {
                wall.vap_transfer.provider = face_transfer_spec.coeff_origin == "most" ?
                    atmsim_wall_thermodynamics::TransferCoefficientSource::SIMILARITY :
                    atmsim_wall_thermodynamics::TransferCoefficientSource::Fixed;
                wall.vap_transfer.coefficient = face_transfer_spec.vapor_exch_factor;
            }
        } else {
            if (!face_params.query("pottemp", wall.thermal.wall_temp_K)) {
                amrex::Error("CondenseVapor Chamber: missing required " + face + ".pottemp");
            }
            wall.thermal.mode = atmsim_wall_thermodynamics::HeatBoundaryMode::ClassicScheme;
            wall.humidity_in = config.vapor_on ?
                atmsim_wall_thermodynamics::MoistureBoundaryMode::ClassicScheme :
                atmsim_wall_thermodynamics::MoistureBoundaryMode::DryNoVaporFlux;
            if (config.vapor_on && !face_params.contains("qv")) {
                amrex::Error("CondenseVapor Chamber: legacy condensate_present walls require " + face + ".qv");
            }
        }
        const auto heat_z0_msg = read_wall_heat(face_params, face, config.phys_init_enabled, wall,
                            geom, n < 4 ? &config.m_side_bands[n] : nullptr);
        if (!heat_z0_msg.empty()) { amrex::Error(heat_z0_msg); }
        const auto coupled_z0_msg = coupled_most_z0_msg(wall, face);
        if (!coupled_z0_msg.empty()) { amrex::Error(coupled_z0_msg); }
        if (config.phys_init_enabled) {
            const auto transfer_speed_msg = assign_wall_transfer_speeds(
                wall, face_transfer_spec, dc, inv_cell_size[n/2], face);
            if (!transfer_speed_msg.empty()) { amrex::Error(transfer_speed_msg); }
        }
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            if (face_params.contains("velocity")) {
                amrex::Error("CondenseVapor Chamber: wall velocity metadata is not active; use NoSlipWall with zero velocity");
            }
            wall.wall_motion[d] = amrex::Real(0.0);
        }
        const auto wetness_msg = read_wall_wetness(face_params, face, wall);
        if (!wetness_msg.empty()) { amrex::Error(wetness_msg); }
    }
    check_roughness_geometry(walls, geom.CellSizeArray());
    config.m_wall_boundary = walls;
    return config;
}

}

#endif
