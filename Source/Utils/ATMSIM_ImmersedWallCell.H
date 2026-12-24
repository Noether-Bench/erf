#ifndef ATMSIM_IMMERSED_WALL_CELL_H_
#define ATMSIM_IMMERSED_WALL_CELL_H_

#include <cmath>
#include <limits>

#include <AMReX_REAL.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Algorithm.H>

#include "AtmSim_Constants.H"
#include "AtmSim_MOSTUtils.H"

namespace immersed_wall {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool is_open_cell (amrex::Real small, amrex::Real beta) noexcept
{
    return beta < small;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool is_blocked_cell (amrex::Real small, amrex::Real beta) noexcept
{
    return beta >= amrex::Real(1.0) - small;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool is_transition_cell (amrex::Real small, amrex::Real solid_frac_km1, amrex::Real b_k, amrex::Real solid_frac_kp1) noexcept
{
    const bool partial = !is_open_cell(small, b_k) && !is_blocked_cell(small, b_k);
    return (partial && is_open_cell(small, solid_frac_kp1)) || (is_open_cell(small, b_k) && is_blocked_cell(small, solid_frac_km1));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real solid_fraction (amrex::Real small, amrex::Real b_k) noexcept
{
    return is_open_cell(small, b_k) ? amrex::Real(0.0) : amrex::min(b_k, amrex::Real(1.0));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real wall_shear_speed (amrex::Real ut, amrex::Real ut_above, amrex::Real beta,
                               amrex::Real dz, amrex::Real z0) noexcept
{
    const amrex::Real min_displacement = amrex::Real(2.0) * z0;
    const amrex::Real d1 = amrex::max(amrex::Real(0.5) * (amrex::Real(1.0) - beta) * dz, min_displacement);
    const amrex::Real d2 = amrex::max((amrex::Real(1.5) - beta) * dz, d1);
    const amrex::Real own_shear_speed = VON_KARMAN * ut     / std::log(d1 / z0);
    const amrex::Real ref_shear_speed = VON_KARMAN * ut_above / std::log(d2 / z0);
    return std::sqrt((amrex::Real(1.0) - beta) * own_shear_speed * own_shear_speed + beta * ref_shear_speed * ref_shear_speed);
}


AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real above_face_weight (amrex::Real beta, amrex::Real dz, amrex::Real z0, int spacing) noexcept
{
    const amrex::Real d1 = amrex::max(amrex::Real(0.5) * (amrex::Real(1.0) - beta) * dz, amrex::Real(2.0) * z0);
    const amrex::Real d2 = amrex::max((amrex::Real(1.5) - beta) * dz, d1);
    const amrex::Real dz_linear = d2 - d1;
    const amrex::Real dz_logspace  = (d1 + d2) * std::log(d2 / d1) / (amrex::Real(2.0) * amrex::Real(1.0986122886681098));
    const amrex::Real dz_effective  = (spacing == 1) ? dz_linear : ((spacing == 2) ? dz_logspace : dz);
    return dz / amrex::max(dz_effective, std::numeric_limits<amrex::Real>::min());
}

struct WallBoundary
{
    static constexpr int neutral     = 0;
    static constexpr int sensible_flux   = 1;
    static constexpr int fixed_rough_temp = 2;
    static constexpr int length_given     = 3;
    int type{neutral};
    amrex::Real q{0.0};
    amrex::Real surface_theta{0.0};
    amrex::Real inv_obukhov{0.0};
    stability_funcs stab_fns{};
    static constexpr int no_moisture    = 0;
    static constexpr int surf_moisture_on    = 1;
    static constexpr int surface_humidity = 2;
    int moist_method{no_moisture};
    amrex::Real vapor_flux_mo{0.0};
    amrex::Real q_s{0.0};
    bool moisture_flag{false};
};

struct WallScales
{
    amrex::Real ustar{0.0};
    amrex::Real pot_temp_scale{0.0};
    amrex::Real moist_star{0.0};
    amrex::Real inv_obukhov{0.0};
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real virtual_pot_temp (amrex::Real pottemp, amrex::Real q) noexcept
{
    return pottemp * (amrex::Real(1.0) + virtual_temp_coef * q);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real virtual_pot_scale (const WallScales& w, amrex::Real pottemp, amrex::Real q) noexcept
{
    return w.pot_temp_scale * (amrex::Real(1.0) + virtual_temp_coef * q) + virtual_temp_coef * pottemp * w.moist_star;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real phi (amrex::Real d, amrex::Real z0, amrex::Real psi) noexcept
{
    return amrex::max(std::log(d / z0) - psi, amrex::Real(0.6931471805599453));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
WallScales estimate_wall_scales (amrex::Real ut, amrex::Real ut_above, amrex::Real pottemp, amrex::Real theta_ref_scale,
                      amrex::Real q, amrex::Real q_above,
                      amrex::Real beta, amrex::Real dz, amrex::Real z0, const WallBoundary& c) noexcept
{
    const stability_funcs& stab_fns = c.stab_fns;
    const amrex::Real real_one  = amrex::Real(1.0);
    const amrex::Real min_displacement  = amrex::Real(2.0) * z0;
    const amrex::Real d1 = amrex::max(amrex::Real(0.5) * (real_one - beta) * dz, min_displacement);
    const amrex::Real d2 = amrex::max((amrex::Real(1.5) - beta) * dz, d1);
    const amrex::Real zmax   = amrex::Real(100.0);
    const amrex::Real min_shear_speed = amrex::Real(1.0e-3);
    const amrex::Real kg     = VON_KARMAN * GRAVITY_ACCEL;
    const bool has_moisture_bc = c.moisture_flag && (c.moist_method != WallBoundary::no_moisture);
    const bool solve_inv_length = (c.type == WallBoundary::sensible_flux || c.type == WallBoundary::fixed_rough_temp ||
                          (has_moisture_bc && c.type != WallBoundary::length_given));
    const int iter_count = solve_inv_length ? 12 : 1;

    WallScales w;
    w.inv_obukhov = (c.type == WallBoundary::length_given) ? c.inv_obukhov : amrex::Real(0.0);
    const amrex::Real inv_obukhov_max = zmax / d1;
    for (int it = 0; it < iter_count; ++it) {
        w.inv_obukhov = amrex::max(amrex::min(w.inv_obukhov, inv_obukhov_max), -inv_obukhov_max);
        const amrex::Real z1 = amrex::max(amrex::min(d1 * w.inv_obukhov, zmax), -zmax);
        const amrex::Real z2 = amrex::max(amrex::min(d2 * w.inv_obukhov, zmax), -zmax);
        const amrex::Real own_shear_speed = VON_KARMAN * ut     / phi(d1, z0, stab_fns.calc_mom_psi(z1));
        const amrex::Real ref_shear_speed = VON_KARMAN * ut_above / phi(d2, z0, stab_fns.calc_mom_psi(z2));
        w.ustar = std::sqrt((real_one - beta) * own_shear_speed * own_shear_speed + beta * ref_shear_speed * ref_shear_speed);
        const amrex::Real speed_floored = amrex::max(w.ustar, min_shear_speed);
        if (c.moist_method == WallBoundary::surf_moisture_on) {
            w.moist_star = -c.vapor_flux_mo / speed_floored;
        } else if (c.moist_method == WallBoundary::surface_humidity) {
            w.moist_star = (real_one - beta) * VON_KARMAN * (q     - c.q_s) / phi(d1, z0, stab_fns.calc_heat_psi(z1))
                    +          beta  * VON_KARMAN * (q_above - c.q_s) / phi(d2, z0, stab_fns.calc_heat_psi(z2));
        } else {
            w.moist_star = amrex::Real(0.0);
        }
        if (c.type == WallBoundary::sensible_flux) {
            w.pot_temp_scale = -c.q / speed_floored;
        } else if (c.type == WallBoundary::fixed_rough_temp) {
            w.pot_temp_scale = (real_one - beta) * VON_KARMAN * (pottemp     - c.surface_theta) / phi(d1, z0, stab_fns.calc_heat_psi(z1))
                        +          beta  * VON_KARMAN * (theta_ref_scale - c.surface_theta) / phi(d2, z0, stab_fns.calc_heat_psi(z2));
        } else if (c.type == WallBoundary::length_given) {
            if (c.moisture_flag) {
                const amrex::Real theta_v_scale = virtual_pot_temp(pottemp, q) * speed_floored * speed_floored * c.inv_obukhov / kg;
                w.pot_temp_scale = (theta_v_scale - virtual_temp_coef * pottemp * w.moist_star) / (real_one + virtual_temp_coef * q);
            } else {
                w.pot_temp_scale = pottemp * speed_floored * speed_floored * c.inv_obukhov / kg;
            }
        } else {
            w.pot_temp_scale = amrex::Real(0.0);
        }
        if (solve_inv_length) {
            w.inv_obukhov = c.moisture_flag ? kg * virtual_pot_scale(w, pottemp, q) / (speed_floored * speed_floored * virtual_pot_temp(pottemp, q))
                             : kg * w.pot_temp_scale / (speed_floored * speed_floored * pottemp);
        }
    }
    w.ustar = amrex::max(w.ustar, min_shear_speed);
    w.inv_obukhov  = amrex::max(amrex::min(w.inv_obukhov, inv_obukhov_max), -inv_obukhov_max);
    return w;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
WallScales estimate_wall_scales (amrex::Real ut, amrex::Real ut_above, amrex::Real pottemp, amrex::Real theta_ref_scale,
                      amrex::Real beta, amrex::Real dz, amrex::Real z0, const WallBoundary& c) noexcept
{
    return estimate_wall_scales(ut, ut_above, pottemp, theta_ref_scale, amrex::Real(0.0), amrex::Real(0.0), beta, dz, z0, c);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real relax_toward (amrex::Real flux, amrex::Real delta, amrex::Real dt) noexcept
{
    const amrex::Real eps  = std::numeric_limits<amrex::Real>::epsilon();
    const amrex::Real rate = -flux / (delta + std::copysign(eps, delta));
    const amrex::Real dt_floor = amrex::max(dt, std::numeric_limits<amrex::Real>::min());
    const amrex::Real exact = std::expm1(-amrex::max(rate, amrex::Real(0.0)) * dt_floor) / dt_floor * delta;
    return (rate > amrex::Real(0.0) && std::abs(delta) > eps) ? exact : flux;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real theta_source (const WallScales& w, amrex::Real pottemp, const WallBoundary& c,
                         amrex::Real dz, amrex::Real dt) noexcept
{
    const amrex::Real flux = -w.ustar * w.pot_temp_scale / dz;
    if (c.type != WallBoundary::fixed_rough_temp) { return flux; }
    return relax_toward(flux, pottemp - c.surface_theta, dt);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real wall_vapor_source (const WallScales& w, amrex::Real q, const WallBoundary& c,
                          amrex::Real dz, amrex::Real dt) noexcept
{
    const amrex::Real flux = -w.ustar * w.moist_star / dz;
    if (c.moist_method != WallBoundary::surface_humidity) { return flux; }
    return relax_toward(flux, q - c.q_s, dt);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real momentum_loss_rate (amrex::Real ustar, amrex::Real ut, amrex::Real dz, amrex::Real dt) noexcept
{
    const amrex::Real r = ustar * ustar / (dz * (ut + std::numeric_limits<amrex::Real>::epsilon()));
    const amrex::Real dt_floor = amrex::max(dt, std::numeric_limits<amrex::Real>::min());
    return -std::expm1(-r * dt_floor) / dt_floor;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real wall_turb_energy (const WallScales& w, amrex::Real beta, amrex::Real dz, amrex::Real z0,
                      amrex::Real turb_visc_coeff_base, amrex::Real buoy_scale, amrex::Real cell_potential) noexcept
{
    const amrex::Real d1 = amrex::max(amrex::Real(0.5) * (amrex::Real(1.0) - beta) * dz,
                                      amrex::Real(2.0) * z0);
    const amrex::Real B  = (buoy_scale < amrex::Real(-1.e-8))
                         ? -GRAVITY_ACCEL * w.ustar * buoy_scale / cell_potential : amrex::Real(0.0);
    return std::pow(w.ustar * w.ustar * w.ustar + VON_KARMAN * B * d1, amrex::Real(2.0) / amrex::Real(3.0))
         / (turb_visc_coeff_base * turb_visc_coeff_base);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real wall_turb_energy (const WallScales& w, amrex::Real beta, amrex::Real dz, amrex::Real z0,
                      amrex::Real pottemp, amrex::Real turb_visc_coeff_base) noexcept
{
    return wall_turb_energy(w, beta, dz, z0, turb_visc_coeff_base, w.pot_temp_scale, pottemp);
}

}

#endif
