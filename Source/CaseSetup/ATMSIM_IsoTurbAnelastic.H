#ifndef ATMSIM_ISOTURB_ANELASTIC_H_
#define ATMSIM_ISOTURB_ANELASTIC_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>

#include <AMReX_Geometry.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Reduce.H>

#include "AtmSim_Constants.H"
#include "AtmSim_StateData.H"
#include "ATMSIM_STATE_LAW.H"
#include "AtmSim_IndexMap.H"

namespace atmsim_isoturb_anelastic {

struct Config
{
    bool active = false;
    bool is_forced_isoturb = false;
    bool transport_passive = true;
    bool vapor_on = false;
    std::uint32_t anelastic_level_bits = 0u;

    amrex::Real reference_pressure_pa = amrex::Real(98000.0);
    amrex::Real ambient_temp = amrex::Real(288.15);
    amrex::Real ref_density = amrex::Real(1.0);
    amrex::Real theta_init_val = amrex::Real(300.0);

    amrex::Real V_0 = amrex::Real(0.25);
    amrex::Real high_k_amp_fraction = amrex::Real(0.35);
    amrex::Real theta_amp = amrex::Real(0.10);
    amrex::Real scalar_amp = amrex::Real(0.10);
    amrex::Real vap_mean_val = amrex::Real(0.0);
    amrex::Real cloud_water_mean = amrex::Real(0.0);
    amrex::Real total_water_amp = amrex::Real(0.0);

    amrex::Real phase_shift_x = amrex::Real(0.0);
    amrex::Real phase_shift_y = amrex::Real(0.0);
    amrex::Real phase_shift_z = amrex::Real(0.0);

    amrex::Real target_dissipation = amrex::Real(3.2e-4);
    amrex::Real max_gain = amrex::Real(50.0);
    amrex::Real theta_forcing_sigma = amrex::Real(0.0);
    amrex::Real scalar_forcing_sigma = amrex::Real(0.0);
    amrex::Real qt_forcing_sigma = amrex::Real(0.0);
    amrex::Real target_correlation = amrex::Real(0.5);

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    bool anelastic_at_level (int lev) const noexcept
    {
        return (lev >= 0 && lev < 32) && (((anelastic_level_bits >> lev) & 1u) != 0u);
    }
};

static_assert(std::is_trivially_copyable_v<Config>,
              "atmsim_isoturb_anelastic::Config must remain trivially copyable for GPU kernels");

struct TimedGain
{
    double time = 0.0;
    amrex::Real alpha = amrex::Real(0.0);
};

struct ForcingGainHistory
{
    std::array<TimedGain, 4> coarse_gains{};
    int num_coarse_gains = 0;
    bool fine_seen_since_coarse = false;
    std::uint32_t warned_fine_bits = 0u;
};

inline Config
build_chamber_config ()
{
    Config cfg;
    amrex::ParmParse pp_atmsim("sim");
    std::string case_tag;
    pp_atmsim.query("case_tag", case_tag);
    const std::string prob_lower_name = amrex::toLower(case_tag);
    if (prob_lower_name != "hit_anelastic") {
        return cfg;
    }
    cfg.active = true;

    auto legacy_rhotheta_flag = false;
    bool legacy_moisture_flag = false;
    pp_atmsim.query("add_custom_rhotheta_forcing", legacy_rhotheta_flag);
    pp_atmsim.query("add_custom_moisture_forcing", legacy_moisture_flag);
    if (legacy_rhotheta_flag) {
        amrex::Abort("hit_anelastic: sim.add_custom_rhotheta_forcing is not used by hit_anelastic; "
                     "enable sim.add_custom_scalar_forcing = true with prob.theta_forcing_sigma instead");
    }
    if (legacy_moisture_flag) {
        amrex::Abort("hit_anelastic: sim.add_custom_moisture_forcing is not used by hit_anelastic; "
                     "enable sim.add_custom_scalar_forcing = true with prob.qt_forcing_sigma instead");
    }

    pp_atmsim.query("transport_passive", cfg.transport_passive);
    MoistureScheme humidity_treatment = MoistureScheme::None;
    pp_atmsim.query_enum_case_insensitive("humidity_treatment", humidity_treatment);
    cfg.vapor_on = (humidity_treatment != MoistureScheme::None);

    amrex::ParmParse pp("prob");
    std::string case_kind = "tgv";
    pp.query("case_kind", case_kind);
    cfg.is_forced_isoturb = (amrex::toLower(case_kind) == "forced_hit");

    pp.query("reference_pressure_pa", cfg.reference_pressure_pa);
    pp.query("ambient_temp", cfg.ambient_temp);

    cfg.ref_density = cfg.reference_pressure_pa / (R_d * cfg.ambient_temp);
    cfg.theta_init_val = cfg.ambient_temp * std::pow(p_0 / cfg.reference_pressure_pa, dry_r_over_spheat);
    pp.query("ref_density", cfg.ref_density);
    pp.query("theta_init_val", cfg.theta_init_val);

    pp.query("V_0", cfg.V_0);
    pp.query("high_k_amp_fraction", cfg.high_k_amp_fraction);
    pp.query("theta_amp", cfg.theta_amp);
    pp.query("scalar_amp", cfg.scalar_amp);
    pp.query("vap_mean_val", cfg.vap_mean_val);
    pp.query("cloud_water_mean", cfg.cloud_water_mean);
    pp.query("total_water_amp", cfg.total_water_amp);

    pp.query("phase_shift_x", cfg.phase_shift_x);
    pp.query("phase_shift_y", cfg.phase_shift_y);
    pp.query("phase_shift_z", cfg.phase_shift_z);

    pp.query("target_dissipation", cfg.target_dissipation);
    pp.query("max_gain", cfg.max_gain);
    if (!std::isfinite(cfg.max_gain) || cfg.max_gain < zero) {
        amrex::Abort("hit_anelastic: prob.max_gain must be finite and >= 0");
    }
    pp.query("theta_forcing_sigma", cfg.theta_forcing_sigma);
    pp.query("scalar_forcing_sigma", cfg.scalar_forcing_sigma);
    pp.query("qt_forcing_sigma", cfg.qt_forcing_sigma);
    pp.query("target_correlation", cfg.target_correlation);
    cfg.target_correlation = amrex::max(amrex::Real(-0.995), amrex::min(amrex::Real(0.995), cfg.target_correlation));

    int max_level = 0;
    amrex::ParmParse pp_mesh("amr");
    pp_mesh.query("max_level", max_level);
    amrex::Vector<std::string> compressibility_names;
    pp_atmsim.queryarr("compressibility_mode", compressibility_names);
    int legacy_anelastic_flag = 0;
    const bool has_legacy_anelastic = pp_atmsim.query("basedensityweighted", legacy_anelastic_flag);
    const int mask_level_count = amrex::min(max_level + 1, 32);
    for (int lev = 0; lev < mask_level_count; ++lev) {
        auto is_anelastic_level = false;
        if (!compressibility_names.empty()) {
            const std::string& s = (static_cast<int>(compressibility_names.size()) == 1)
                                 ? compressibility_names[0]
                                 : compressibility_names[amrex::min(lev, static_cast<int>(compressibility_names.size()) - 1)];
            is_anelastic_level = (amrex::toLower(s) == "basedensityweighted");
        } else if (has_legacy_anelastic) {
            is_anelastic_level = (legacy_anelastic_flag != 0);
        }
        if (is_anelastic_level) {
            cfg.anelastic_level_bits |= (std::uint32_t(1u) << lev);
        }
    }

    if (cfg.is_forced_isoturb) {
        bool user_scalar_forcing = false;
        pp_atmsim.query("add_custom_scalar_forcing", user_scalar_forcing);
        if (user_scalar_forcing) {
            if (cfg.scalar_forcing_sigma != zero && !cfg.transport_passive) {
                amrex::Abort("hit_anelastic: nonzero prob.scalar_forcing_sigma with sim.add_custom_scalar_forcing "
                             "requires sim.transport_passive = true");
            }
            if (cfg.qt_forcing_sigma != zero && !cfg.vapor_on) {
                amrex::Abort("hit_anelastic: nonzero prob.qt_forcing_sigma with sim.add_custom_scalar_forcing "
                             "requires an active sim.humidity_treatment (not None)");
            }
        }

        bool user_momentum_forcing = false;
        pp_atmsim.query("add_custom_momentum_forcing", user_momentum_forcing);
        if (user_momentum_forcing && cfg.target_dissipation > zero && max_level > 0) {
            if (amrex::ParallelDescriptor::IOProcessor()) {
                amrex::Warning("[hit_anelastic] amr.max_level > 0 with constant-power momentum forcing: "
                               "box-wide forcing gain alpha(t) is computed on level 0 and reused/interpolated "
                               "on refined levels > 0 for coarse/fine forcing continuity.");
            }
        }
    }

    return cfg;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
stream_low_x (amrex::Real x, amrex::Real y, amrex::Real z, amrex::Real k0) noexcept
{
    const amrex::Real xi = k0 * x;
    const amrex::Real eta = k0 * y;
    const amrex::Real zeta = k0 * z;
    return ( std::sin(eta + zeta + amrex::Real(0.3))
           + std::cos(eta - zeta + amrex::Real(1.1))
           + amrex::Real(0.6) * std::sin(amrex::Real(2.0) * eta + amrex::Real(2.0))
           + amrex::Real(0.6) * std::cos(amrex::Real(2.0) * zeta + amrex::Real(0.7))
           + amrex::Real(0.5) * std::sin(xi + eta + zeta + amrex::Real(1.7)) ) / k0;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
stream_low_y (amrex::Real x, amrex::Real y, amrex::Real z, amrex::Real k0) noexcept
{
    const amrex::Real xi = k0 * x;
    const amrex::Real eta = k0 * y;
    const amrex::Real zeta = k0 * z;
    return ( std::sin(zeta + xi + amrex::Real(0.9))
           + std::cos(zeta - xi + amrex::Real(2.3))
           + amrex::Real(0.6) * std::sin(amrex::Real(2.0) * zeta + amrex::Real(0.4))
           + amrex::Real(0.6) * std::cos(amrex::Real(2.0) * xi + amrex::Real(1.9))
           + amrex::Real(0.5) * std::sin(xi - eta + zeta + amrex::Real(2.8)) ) / k0;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
stream_low_z (amrex::Real x, amrex::Real y, amrex::Real z, amrex::Real k0) noexcept
{
    const amrex::Real xi = k0 * x;
    const amrex::Real eta = k0 * y;
    const amrex::Real zeta = k0 * z;
    return ( std::sin(xi + eta + amrex::Real(1.5))
           + std::cos(xi - eta + amrex::Real(0.5))
           + amrex::Real(0.6) * std::sin(amrex::Real(2.0) * xi + amrex::Real(1.3))
           + amrex::Real(0.6) * std::cos(amrex::Real(2.0) * eta + amrex::Real(2.6))
           + amrex::Real(0.5) * std::sin(xi + eta - zeta + amrex::Real(0.2)) ) / k0;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
stream_high_x (amrex::Real x, amrex::Real y, amrex::Real z, amrex::Real k0) noexcept
{
    const amrex::Real xi = k0 * x;
    const amrex::Real eta = k0 * y;
    const amrex::Real zeta = k0 * z;
    return ( std::sin(amrex::Real(2.0) * xi + amrex::Real(2.0) * eta + zeta + amrex::Real(0.6))
           + std::cos(xi - amrex::Real(3.0) * zeta + amrex::Real(2.1)) ) / (amrex::Real(3.0) * k0);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
stream_high_y (amrex::Real x, amrex::Real y, amrex::Real z, amrex::Real k0) noexcept
{
    const amrex::Real xi = k0 * x;
    const amrex::Real eta = k0 * y;
    const amrex::Real zeta = k0 * z;
    return ( std::sin(amrex::Real(2.0) * eta + amrex::Real(2.0) * zeta + xi + amrex::Real(1.4))
           + std::cos(eta - amrex::Real(3.0) * xi + amrex::Real(0.8)) ) / (amrex::Real(3.0) * k0);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
stream_high_z (amrex::Real x, amrex::Real y, amrex::Real z, amrex::Real k0) noexcept
{
    const amrex::Real xi = k0 * x;
    const amrex::Real eta = k0 * y;
    const amrex::Real zeta = k0 * z;
    return ( std::sin(amrex::Real(2.0) * zeta + amrex::Real(2.0) * xi + eta + amrex::Real(2.5))
           + std::cos(zeta - amrex::Real(3.0) * eta + amrex::Real(1.2)) ) / (amrex::Real(3.0) * k0);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
forcing_field_u (int i, int j, int k,
                 const amrex::Real* prob_lo, const amrex::Real* dx, amrex::Real k0) noexcept
{
    const amrex::Real x  = prob_lo[0] + static_cast<amrex::Real>(i) * dx[0];
    const amrex::Real y0 = prob_lo[1] + static_cast<amrex::Real>(j) * dx[1];
    const amrex::Real y1 = prob_lo[1] + static_cast<amrex::Real>(j + 1) * dx[1];
    const amrex::Real yc = prob_lo[1] + (static_cast<amrex::Real>(j) + half_value) * dx[1];
    const amrex::Real z0 = prob_lo[2] + static_cast<amrex::Real>(k) * dx[2];
    const amrex::Real z1 = prob_lo[2] + static_cast<amrex::Real>(k + 1) * dx[2];
    const amrex::Real zc = prob_lo[2] + (static_cast<amrex::Real>(k) + half_value) * dx[2];

    const amrex::Real dstream_z_dy = (stream_low_z(x, y1, zc, k0) - stream_low_z(x, y0, zc, k0)) / dx[1];
    const amrex::Real dstream_y_dz = (stream_low_y(x, yc, z1, k0) - stream_low_y(x, yc, z0, k0)) / dx[2];
    return dstream_z_dy - dstream_y_dz;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
forcing_field_v (int i, int j, int k,
                 const amrex::Real* prob_lo, const amrex::Real* dx, amrex::Real k0) noexcept
{
    const amrex::Real x0 = prob_lo[0] + static_cast<amrex::Real>(i) * dx[0];
    const amrex::Real x1 = prob_lo[0] + static_cast<amrex::Real>(i + 1) * dx[0];
    const amrex::Real xc = prob_lo[0] + (static_cast<amrex::Real>(i) + half_value) * dx[0];
    const amrex::Real y  = prob_lo[1] + static_cast<amrex::Real>(j) * dx[1];
    const amrex::Real z0 = prob_lo[2] + static_cast<amrex::Real>(k) * dx[2];
    const amrex::Real z1 = prob_lo[2] + static_cast<amrex::Real>(k + 1) * dx[2];
    const amrex::Real zc = prob_lo[2] + (static_cast<amrex::Real>(k) + half_value) * dx[2];

    const amrex::Real dstream_x_dz = (stream_low_x(xc, y, z1, k0) - stream_low_x(xc, y, z0, k0)) / dx[2];
    const amrex::Real dstream_z_dx = (stream_low_z(x1, y, zc, k0) - stream_low_z(x0, y, zc, k0)) / dx[0];
    return dstream_x_dz - dstream_z_dx;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
forcing_field_w (int i, int j, int k,
                 const amrex::Real* prob_lo, const amrex::Real* dx, amrex::Real k0) noexcept
{
    const amrex::Real x0 = prob_lo[0] + static_cast<amrex::Real>(i) * dx[0];
    const amrex::Real x1 = prob_lo[0] + static_cast<amrex::Real>(i + 1) * dx[0];
    const amrex::Real xc = prob_lo[0] + (static_cast<amrex::Real>(i) + half_value) * dx[0];
    const amrex::Real y0 = prob_lo[1] + static_cast<amrex::Real>(j) * dx[1];
    const amrex::Real y1 = prob_lo[1] + static_cast<amrex::Real>(j + 1) * dx[1];
    const amrex::Real yc = prob_lo[1] + (static_cast<amrex::Real>(j) + half_value) * dx[1];
    const amrex::Real z  = prob_lo[2] + static_cast<amrex::Real>(k) * dx[2];

    const amrex::Real dstream_y_dx = (stream_low_y(x1, yc, z, k0) - stream_low_y(x0, yc, z, k0)) / dx[0];
    const amrex::Real dstream_x_dy = (stream_low_x(xc, y1, z, k0) - stream_low_x(xc, y0, z, k0)) / dx[1];
    return dstream_y_dx - dstream_x_dy;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void
fill_mode_pair (amrex::Real x, amrex::Real y, amrex::Real z, amrex::Real k0,
                 amrex::Real& base_mode, amrex::Real& orth_mode) noexcept
{
    constexpr amrex::Real ph0 = amrex::Real(0.7123889803846898);
    constexpr amrex::Real ph1 = amrex::Real(4.1887902047863905);
    constexpr amrex::Real ph2 = amrex::Real(2.3561944901923450);
    constexpr amrex::Real ph3 = amrex::Real(5.4977871437821380);
    constexpr amrex::Real ph4 = amrex::Real(1.2566370614359172);
    constexpr amrex::Real inv_mode_std = amrex::Real(0.9123958476762812);

    const amrex::Real raw_base = std::sin(k0 * z + ph0)
                            + amrex::Real(0.8) * std::cos(k0 * x + ph1)
                            + amrex::Real(0.8) * std::sin(k0 * y + ph2)
                            + amrex::Real(0.35) * std::cos(k0 * (x + z) + ph3);
    const amrex::Real raw_orth = std::cos(k0 * z + ph0)
                            - amrex::Real(0.8) * std::sin(k0 * x + ph1)
                            + amrex::Real(0.8) * std::cos(k0 * y + ph2)
                            - amrex::Real(0.35) * std::sin(k0 * (y - z) + ph4);
    base_mode = raw_base * inv_mode_std;
    orth_mode = raw_orth * inv_mode_std;
}

inline void
validate (const Config&  , const SolverSettings& sc, const amrex::GeometryData& geomdata)
{
    const amrex::Real Lx = geomdata.ProbHi(0) - geomdata.ProbLo(0);
    const amrex::Real Ly = geomdata.ProbHi(1) - geomdata.ProbLo(1);
    const amrex::Real Lz = geomdata.ProbHi(2) - geomdata.ProbLo(2);
    const amrex::Real tol = amrex::Real(1.e-6) * Lx;
    if (std::abs(Ly - Lx) > tol || std::abs(Lz - Lx) > tol) {
        amrex::Abort("hit_anelastic: the domain must be a cube (equal x, y and z extents)");
    }
    if (!geomdata.isPeriodic(0) || !geomdata.isPeriodic(1) || !geomdata.isPeriodic(2)) {
        amrex::Abort("hit_anelastic: the domain must be periodic in x, y and z (geometry.is_periodic = 1 1 1)");
    }
    if (sc.terrain_mode != TerrainKind::None) {
        amrex::Abort("hit_anelastic: needs a flat mesh with uniform dz (sim.terrain_mode = None)");
    }

    for (int lev = 0; lev < static_cast<int>(sc.compressibility_mode.size()); ++lev) {
        if (!sc.dycore_z_periodic_at(geomdata.isPeriodic(2), lev)) {
            amrex::Abort("hit_anelastic: every level needs a z-periodic dycore configuration "
                         "(flat mesh with BaseDensityWeighted, or DensityEvolving with RK3_NoSubcycle)");
        }
    }
}

inline void
check_level_boxes (const Config& cfg,
                          int level,
                          const amrex::BoxArray& ba,
                          const amrex::Geometry& geom)
{
    if (level <= 0 || !cfg.anelastic_at_level(level)) { return; }
    const amrex::Box& dom = geom.Domain();
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        if (!geom.isPeriodic(d)) { continue; }
        for (int ib = 0; ib < static_cast<int>(ba.size()); ++ib) {
            if (ba[ib].smallEnd(d) != dom.smallEnd(d) &&
                ba[ib].bigEnd(d)   != dom.bigEnd(d)) { continue; }
            amrex::Box domain_span_box(ba[ib]);
            domain_span_box.setSmall(d, dom.smallEnd(d));
            domain_span_box.setBig(d, dom.bigEnd(d));
            if (!ba.contains(domain_span_box)) {
                amrex::Abort("hit_anelastic: on an basedensityweighted refined level (level > 0), refined patches "
                             "may not touch or straddle a periodic domain boundary unless they span that "
                             "periodic direction completely; keep refined patches strictly inside [prob_lo, prob_hi]");
            }
        }
    }
}

inline void
init_state_disturbance (const Config& cfg,
                  const amrex::Box& bx,
                  const amrex::Array4<amrex::Real>& state_disturbance,
                  const amrex::Array4<const amrex::Real>& hydrostatic_density,
                  const amrex::GeometryData& geomdata,
                  const SolverSettings& sc)
{
    validate(cfg, sc, geomdata);

    const amrex::Real Lx = geomdata.ProbHi(0) - geomdata.ProbLo(0);
    const amrex::Real k0 = amrex::Real(2.0) * PI / Lx;
    const bool vapor_on = (sc.moist_physics_kind != MoistureScheme::None);

    amrex::ParallelFor(bx, [=,zero_dev=zero,one_dev=one] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        const amrex::Real* prob_lo = geomdata.ProbLo();
        const amrex::Real* dx = geomdata.CellSize();
        const amrex::Real x = prob_lo[0] + (static_cast<amrex::Real>(i) + half_value) * dx[0];
        const amrex::Real y = prob_lo[1] + (static_cast<amrex::Real>(j) + half_value) * dx[1];
        const amrex::Real z = prob_lo[2] + (static_cast<amrex::Real>(k) + half_value) * dx[2];
        const amrex::Real rho0 = hydrostatic_density(i, j, k);

        if (!cfg.is_forced_isoturb) {
            const amrex::Real xs = k0 * x + cfg.phase_shift_x;
            const amrex::Real ys = k0 * y + cfg.phase_shift_y;
            const amrex::Real zs = k0 * z + cfg.phase_shift_z;
            const amrex::Real theta_pattern = cfg.theta_amp * std::sin(xs) * std::sin(ys) * std::cos(zs);
            const amrex::Real scalar_pattern = cfg.scalar_amp * std::cos(xs) * std::sin(ys) * std::sin(zs);
            state_disturbance(i, j, k, RhoPotTemp_comp)  = rho0 * theta_pattern;
            state_disturbance(i, j, k, RhoTracer_comp) = rho0 * scalar_pattern;
            if (vapor_on) {
                state_disturbance(i, j, k, RhoMoist1_comp) = rho0 * (cfg.vap_mean_val + cfg.total_water_amp * scalar_pattern);
                state_disturbance(i, j, k, RhoMoist2_comp) = rho0 * cfg.cloud_water_mean;
            }
        } else {
            amrex::Real base_mode = zero, orth_mode = zero;
            fill_mode_pair(x, y, z, k0, base_mode, orth_mode);
            const amrex::Real rc = cfg.target_correlation;
            const amrex::Real orthogonal_weight = std::sqrt(amrex::max(zero_dev, one_dev - rc * rc));
            const amrex::Real correlated_mode = rc * base_mode + orthogonal_weight * orth_mode;

            state_disturbance(i, j, k, RhoPotTemp_comp)  = rho0 * (cfg.theta_amp * base_mode);
            state_disturbance(i, j, k, RhoTracer_comp) = rho0 * (cfg.scalar_amp * correlated_mode);
            if (vapor_on) {
                const amrex::Real local_vapor = amrex::max(zero_dev, cfg.vap_mean_val + cfg.total_water_amp * correlated_mode);
                state_disturbance(i, j, k, RhoMoist1_comp) = rho0 * local_vapor;
                state_disturbance(i, j, k, RhoMoist2_comp) = rho0 * cfg.cloud_water_mean;
            }
        }
    });
}

inline void
init_velocity_disturbance (const Config& cfg,
                       const amrex::Box& xbx,
                       const amrex::Box& ybx,
                       const amrex::Box& zbx,
                       const amrex::Array4<amrex::Real>& x_vel_disturbance,
                       const amrex::Array4<amrex::Real>& y_vel_disturbance,
                       const amrex::Array4<amrex::Real>& z_vel_disturbance,
                       const amrex::GeometryData& geomdata)
{
    const amrex::Real Lx = geomdata.ProbHi(0) - geomdata.ProbLo(0);
    const amrex::Real k0 = amrex::Real(2.0) * PI / Lx;

    if (!cfg.is_forced_isoturb) {
        amrex::ParallelFor(xbx, ybx, zbx,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const amrex::Real* prob_lo = geomdata.ProbLo();
            const amrex::Real* dx = geomdata.CellSize();
            const amrex::Real xs = k0 * (prob_lo[0] + static_cast<amrex::Real>(i) * dx[0]) + cfg.phase_shift_x;
            const amrex::Real ys = k0 * (prob_lo[1] + (static_cast<amrex::Real>(j) + half_value) * dx[1]) + cfg.phase_shift_y;
            const amrex::Real zs = k0 * (prob_lo[2] + (static_cast<amrex::Real>(k) + half_value) * dx[2]) + cfg.phase_shift_z;
            x_vel_disturbance(i, j, k) = cfg.V_0 * std::sin(xs) * std::cos(ys) * std::cos(zs);
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const amrex::Real* prob_lo = geomdata.ProbLo();
            const amrex::Real* dx = geomdata.CellSize();
            const amrex::Real xs = k0 * (prob_lo[0] + (static_cast<amrex::Real>(i) + half_value) * dx[0]) + cfg.phase_shift_x;
            const amrex::Real ys = k0 * (prob_lo[1] + static_cast<amrex::Real>(j) * dx[1]) + cfg.phase_shift_y;
            const amrex::Real zs = k0 * (prob_lo[2] + (static_cast<amrex::Real>(k) + half_value) * dx[2]) + cfg.phase_shift_z;
            y_vel_disturbance(i, j, k) = -cfg.V_0 * std::cos(xs) * std::sin(ys) * std::cos(zs);
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            z_vel_disturbance(i, j, k) = zero;
        });
    } else {
        constexpr amrex::Real inv_pattern_rms = amrex::Real(1.0 / 2.0940391591371923);
        const amrex::Real low_mode_amp  = cfg.V_0 * inv_pattern_rms;
        const amrex::Real high_mode_amp = cfg.V_0 * cfg.high_k_amp_fraction * inv_pattern_rms;

        amrex::ParallelFor(xbx, ybx, zbx,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const amrex::Real* prob_lo = geomdata.ProbLo();
            const amrex::Real* dx = geomdata.CellSize();
            const amrex::Real x  = prob_lo[0] + static_cast<amrex::Real>(i) * dx[0];
            const amrex::Real y0 = prob_lo[1] + static_cast<amrex::Real>(j) * dx[1];
            const amrex::Real y1 = prob_lo[1] + static_cast<amrex::Real>(j + 1) * dx[1];
            const amrex::Real yc = prob_lo[1] + (static_cast<amrex::Real>(j) + half_value) * dx[1];
            const amrex::Real z0 = prob_lo[2] + static_cast<amrex::Real>(k) * dx[2];
            const amrex::Real z1 = prob_lo[2] + static_cast<amrex::Real>(k + 1) * dx[2];
            const amrex::Real zc = prob_lo[2] + (static_cast<amrex::Real>(k) + half_value) * dx[2];

            const amrex::Real low_mode_u = forcing_field_u(i, j, k, prob_lo, dx, k0);
            const amrex::Real high_mode_u =
                (stream_high_z(x, y1, zc, k0) - stream_high_z(x, y0, zc, k0)) / dx[1]
              - (stream_high_y(x, yc, z1, k0) - stream_high_y(x, yc, z0, k0)) / dx[2];
            x_vel_disturbance(i, j, k) = low_mode_amp * low_mode_u + high_mode_amp * high_mode_u;
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const amrex::Real* prob_lo = geomdata.ProbLo();
            const amrex::Real* dx = geomdata.CellSize();
            const amrex::Real x0 = prob_lo[0] + static_cast<amrex::Real>(i) * dx[0];
            const amrex::Real x1 = prob_lo[0] + static_cast<amrex::Real>(i + 1) * dx[0];
            const amrex::Real xc = prob_lo[0] + (static_cast<amrex::Real>(i) + half_value) * dx[0];
            const amrex::Real y  = prob_lo[1] + static_cast<amrex::Real>(j) * dx[1];
            const amrex::Real z0 = prob_lo[2] + static_cast<amrex::Real>(k) * dx[2];
            const amrex::Real z1 = prob_lo[2] + static_cast<amrex::Real>(k + 1) * dx[2];
            const amrex::Real zc = prob_lo[2] + (static_cast<amrex::Real>(k) + half_value) * dx[2];

            const amrex::Real low_mode_v = forcing_field_v(i, j, k, prob_lo, dx, k0);
            const amrex::Real high_mode_v =
                (stream_high_x(xc, y, z1, k0) - stream_high_x(xc, y, z0, k0)) / dx[2]
              - (stream_high_z(x1, y, zc, k0) - stream_high_z(x0, y, zc, k0)) / dx[0];
            y_vel_disturbance(i, j, k) = low_mode_amp * low_mode_v + high_mode_amp * high_mode_v;
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const amrex::Real* prob_lo = geomdata.ProbLo();
            const amrex::Real* dx = geomdata.CellSize();
            const amrex::Real x0 = prob_lo[0] + static_cast<amrex::Real>(i) * dx[0];
            const amrex::Real x1 = prob_lo[0] + static_cast<amrex::Real>(i + 1) * dx[0];
            const amrex::Real xc = prob_lo[0] + (static_cast<amrex::Real>(i) + half_value) * dx[0];
            const amrex::Real y0 = prob_lo[1] + static_cast<amrex::Real>(j) * dx[1];
            const amrex::Real y1 = prob_lo[1] + static_cast<amrex::Real>(j + 1) * dx[1];
            const amrex::Real yc = prob_lo[1] + (static_cast<amrex::Real>(j) + half_value) * dx[1];
            const amrex::Real z  = prob_lo[2] + static_cast<amrex::Real>(k) * dx[2];

            const amrex::Real low_mode_w = forcing_field_w(i, j, k, prob_lo, dx, k0);
            const amrex::Real high_mode_w =
                (stream_high_y(x1, yc, z, k0) - stream_high_y(x0, yc, z, k0)) / dx[0]
              - (stream_high_x(xc, y1, z, k0) - stream_high_x(xc, y0, z, k0)) / dx[1];
            z_vel_disturbance(i, j, k) = low_mode_amp * low_mode_w + high_mode_amp * high_mode_w;
        });
    }
}

inline void
record_coarse_gain (ForcingGainHistory& rt, double time, amrex::Real alpha) noexcept
{
    if (rt.fine_seen_since_coarse) {
        rt.num_coarse_gains = 0;
        rt.fine_seen_since_coarse = false;
    }
    constexpr double tol = 1.0e-12;
    for (int m = 0; m < rt.num_coarse_gains; ++m) {
        if (std::abs(rt.coarse_gains[m].time - time) <= tol) {
            rt.coarse_gains[m].alpha = alpha;
            return;
        }
    }
    if (!(rt.num_coarse_gains == static_cast<int>(rt.coarse_gains.size()))) {
        rt.coarse_gains[rt.num_coarse_gains++] = TimedGain{time, alpha};
    } else {
        for (int m = 1; m < rt.num_coarse_gains; ++m) {
            rt.coarse_gains[m - 1] = rt.coarse_gains[m];
        }
        rt.coarse_gains[rt.num_coarse_gains - 1] = TimedGain{time, alpha};
    }
}

inline amrex::Real
lookup_coarse_gain (const ForcingGainHistory& rt, double time)
{
    if (rt.num_coarse_gains <= 0) {
        amrex::Abort("hit_anelastic: refined-level momentum forcing requires level-0 stage gain history");
    }
    constexpr double tol = 1.0e-12;
    int lower_idx = -1;
    int upper_idx = -1;
    double lower_time = -std::numeric_limits<double>::infinity();
    double upper_time =  std::numeric_limits<double>::infinity();
    int nearest_gain_index = 0;
    double nearest_gap = std::abs(rt.coarse_gains[0].time - time);

    for (int m = 0; m < rt.num_coarse_gains; ++m) {
        const double tm = rt.coarse_gains[m].time;
        const double abs_time_gap = std::abs(tm - time);
        if (abs_time_gap <= tol) {
            return rt.coarse_gains[m].alpha;
        }
        if (abs_time_gap < nearest_gap) {
            nearest_gap = abs_time_gap;
            nearest_gain_index = m;
        }
        if (tm <= time && tm > lower_time) {
            lower_time = tm;
            lower_idx = m;
        }
        if (tm >= time && tm < upper_time) {
            upper_time = tm;
            upper_idx = m;
        }
    }

    if (lower_idx >= 0 && upper_idx >= 0 && (upper_time - lower_time) > tol) {
        const amrex::Real w = static_cast<amrex::Real>((time - lower_time) / (upper_time - lower_time));
        return (one - w) * rt.coarse_gains[lower_idx].alpha + w * rt.coarse_gains[upper_idx].alpha;
    }
    return rt.coarse_gains[nearest_gain_index].alpha;
}

inline void
accumulate_scalar_source_terms (const Config& cfg,
                    int level,
                    const amrex::MultiFab& q_cell_state,
                    amrex::MultiFab& center_source,
                    const amrex::Geometry& geom)
{
    if (!cfg.active) { return; }
    check_level_boxes(cfg, level, q_cell_state.boxArray(), geom);
    if (!cfg.is_forced_isoturb) { return; }

    const bool apply_theta_source  = (cfg.theta_forcing_sigma != zero);
    const bool apply_scalar_source = (cfg.scalar_forcing_sigma != zero && cfg.transport_passive &&
                            center_source.nComp() > RhoTracer_comp);
    const bool apply_qt_source     = (cfg.qt_forcing_sigma != zero && cfg.vapor_on &&
                            center_source.nComp() > RhoMoist1_comp);
    if (!apply_theta_source && !apply_scalar_source && !apply_qt_source) { return; }

    const amrex::Real Lx = geom.ProbHi(0) - geom.ProbLo(0);
    const amrex::Real k0 = amrex::Real(2.0) * PI / Lx;
    const amrex::Real rc = cfg.target_correlation;
    const amrex::Real orthogonal_weight = std::sqrt(amrex::max(zero, one - rc * rc));
    const auto geomdata = geom.data();

    for (amrex::MFIter mfi(center_source, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.tilebox();
        const amrex::Array4<const amrex::Real>& state_cell_view = q_cell_state.const_array(mfi);
        const amrex::Array4<amrex::Real>& src_cell_view = center_source.array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const amrex::Real* prob_lo = geomdata.ProbLo();
            const amrex::Real* dx = geomdata.CellSize();
            const amrex::Real x = prob_lo[0] + (static_cast<amrex::Real>(i) + half_value) * dx[0];
            const amrex::Real y = prob_lo[1] + (static_cast<amrex::Real>(j) + half_value) * dx[1];
            const amrex::Real z = prob_lo[2] + (static_cast<amrex::Real>(k) + half_value) * dx[2];
            amrex::Real base_mode = zero, orth_mode = zero;
            fill_mode_pair(x, y, z, k0, base_mode, orth_mode);
            const amrex::Real correlated_mode = rc * base_mode + orthogonal_weight * orth_mode;
            const amrex::Real rho = state_cell_view(i, j, k, ConsDensity_comp);
            if (apply_theta_source) {
                src_cell_view(i, j, k, RhoPotTemp_comp) += rho * (cfg.theta_forcing_sigma * base_mode);
            }
            if (apply_scalar_source) {
                src_cell_view(i, j, k, RhoTracer_comp) += rho * (cfg.scalar_forcing_sigma * correlated_mode);
            }
            if (apply_qt_source) {
                src_cell_view(i, j, k, RhoMoist1_comp) += rho * (cfg.qt_forcing_sigma * correlated_mode);
            }
        });
    }
}

inline void
apply_const_power_momentum_source (const Config& cfg,
                                     ForcingGainHistory& rt,
                                     int level,
                                     const double& time,
                                     const amrex::MultiFab& q_cell_state,
                                     const amrex::MultiFab& xvel,
                                     const amrex::MultiFab& yvel,
                                     const amrex::MultiFab& zvel,
                                     amrex::MultiFab& xmom_forcing,
                                     amrex::MultiFab& ymom_forcing,
                                     amrex::MultiFab& zmom_forcing,
                                     const amrex::Geometry& geom)
{
    if (!cfg.active) { return; }
    check_level_boxes(cfg, level, q_cell_state.boxArray(), geom);
    if (!cfg.is_forced_isoturb || cfg.target_dissipation <= zero) { return; }

    const amrex::Real Lx = geom.ProbHi(0) - geom.ProbLo(0);
    const amrex::Real k0 = amrex::Real(2.0) * PI / Lx;
    const auto geomdata = geom.data();

    amrex::Real alpha = zero;
    if (level == 0) {
        if (q_cell_state.boxArray().numPts() != geom.Domain().numPts()) {
            amrex::Abort("hit_anelastic: level 0 must cover the whole domain for constant-power forcing");
        }

        amrex::ReduceOps<amrex::ReduceOpSum> reduce_op;
        amrex::ReduceData<amrex::Real> reduce_data(reduce_op);
        using ReduceTuple = typename decltype(reduce_data)::Type;

        for (amrex::MFIter mfi(q_cell_state, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.tilebox();
            const amrex::Array4<const amrex::Real>& u = xvel.const_array(mfi);
            const amrex::Array4<const amrex::Real>& v = yvel.const_array(mfi);
            const amrex::Array4<const amrex::Real>& w = zvel.const_array(mfi);

            reduce_op.eval(bx, reduce_data, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept -> ReduceTuple
            {
                const amrex::Real* prob_lo = geomdata.ProbLo();
                const amrex::Real* dx = geomdata.CellSize();
                const amrex::Real f0x = forcing_field_u(i, j, k, prob_lo, dx, k0);
                const amrex::Real f0y = forcing_field_v(i, j, k, prob_lo, dx, k0);
                const amrex::Real f0z = forcing_field_w(i, j, k, prob_lo, dx, k0);
                return {u(i, j, k) * f0x + v(i, j, k) * f0y + w(i, j, k) * f0z};
            });
        }

        amrex::Real force_work_sum = amrex::get<0>(reduce_data.value(reduce_op));
        amrex::ParallelDescriptor::ReduceRealSum(force_work_sum);

        const amrex::Real n_domain_points = static_cast<amrex::Real>(geom.Domain().d_numPts());
        const amrex::Real mean_forcing_power = force_work_sum / n_domain_points;

        if (std::abs(mean_forcing_power) > amrex::Real(1.0e-14)) {
            alpha = cfg.target_dissipation / mean_forcing_power;
        } else {
            alpha = amrex::Real(0.05);
        }
        alpha = amrex::max(-cfg.max_gain, amrex::min(cfg.max_gain, alpha));
        record_coarse_gain(rt, time, alpha);
    } else {
        rt.fine_seen_since_coarse = true;
        alpha = lookup_coarse_gain(rt, time);
        if (level < 32 && ((rt.warned_fine_bits >> level) & 1u) == 0u) {
            rt.warned_fine_bits |= (std::uint32_t(1u) << level);
            if (amrex::ParallelDescriptor::IOProcessor()) {
                amrex::Warning("[hit_anelastic] Reusing/interpolating level-0 box-wide forcing gain alpha(t) "
                               "on refined level " + std::to_string(level) +
                               " for coarse/fine forcing continuity.");
            }
        }
    }

    for (amrex::MFIter mfi(q_cell_state, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box tbx = mfi.nodaltilebox(0);
        const amrex::Box tby = mfi.nodaltilebox(1);
        const amrex::Box tbz = mfi.nodaltilebox(2);

        const amrex::Array4<const amrex::Real>& cell_values = q_cell_state.const_array(mfi);
        const amrex::Array4<amrex::Real>& x_mom_src = xmom_forcing.array(mfi);
        const amrex::Array4<amrex::Real>& y_mom_src = ymom_forcing.array(mfi);
        const amrex::Array4<amrex::Real>& z_mom_src = zmom_forcing.array(mfi);

        amrex::ParallelFor(tbx, tby, tbz,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const amrex::Real* prob_lo = geomdata.ProbLo();
            const amrex::Real* dx = geomdata.CellSize();
            const amrex::Real rho_stagger_val = half_value * (cell_values(i, j, k, ConsDensity_comp) + cell_values(i - 1, j, k, ConsDensity_comp));
            x_mom_src(i, j, k) += rho_stagger_val * alpha * forcing_field_u(i, j, k, prob_lo, dx, k0);
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const amrex::Real* prob_lo = geomdata.ProbLo();
            const amrex::Real* dx = geomdata.CellSize();
            const amrex::Real rho_stagger_val = half_value * (cell_values(i, j, k, ConsDensity_comp) + cell_values(i, j - 1, k, ConsDensity_comp));
            y_mom_src(i, j, k) += rho_stagger_val * alpha * forcing_field_v(i, j, k, prob_lo, dx, k0);
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const amrex::Real* prob_lo = geomdata.ProbLo();
            const amrex::Real* dx = geomdata.CellSize();
            const amrex::Real rho_stagger_val = half_value * (cell_values(i, j, k, ConsDensity_comp) + cell_values(i, j, k - 1, ConsDensity_comp));
            z_mom_src(i, j, k) += rho_stagger_val * alpha * forcing_field_w(i, j, k, prob_lo, dx, k0);
        });
    }
}

}

#endif
