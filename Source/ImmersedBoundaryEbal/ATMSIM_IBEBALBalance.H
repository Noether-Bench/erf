#ifndef ATMSIM_IBEBAL_BALANCE_H
#define ATMSIM_IBEBAL_BALANCE_H

#include <AMReX_REAL.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Math.H>
#include <cmath>

namespace ibebal {

constexpr amrex::Real STEFAN_BOLTZ = 5.670374419e-8;

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real solve_surface_balance (amrex::Real start_temp,
                                amrex::Real SW_gain, amrex::Real Q_gain, amrex::Real LW_incident,
                                amrex::Real emit_coef, amrex::Real bldg_frac,
                                amrex::Real C_H, amrex::Real pressure_ratio_pow, amrex::Real theta_ambient,
                                amrex::Real LE, amrex::Real lin_slope, amrex::Real lin_offset,
                                amrex::Real T_lower, amrex::Real T_upper,
                                amrex::Real max_step, amrex::Real tol, int max_iter,
                                int& iter_count, amrex::Real& resid)
{
    using amrex::Real;
    const Real emit_eff = emit_coef * (Real(1.0) - bldg_frac) * STEFAN_BOLTZ;
    auto residual = [&](Real T) {
        const Real T4 = T * T * T * T;
        return SW_gain + Q_gain + emit_coef * LW_incident - emit_eff * T4
             - C_H * (T / pressure_ratio_pow - theta_ambient) - LE - (lin_slope * T - lin_offset);
    };
    Real T = amrex::max(amrex::min(start_temp, T_upper), T_lower);
    iter_count = 0;
    Real F = residual(T);
    for (int it = 0; it < max_iter; ++it) {
        ++iter_count;
        const Real Fp = -Real(4.0) * emit_eff * T * T * T - C_H / pressure_ratio_pow - lin_slope;
        Real step = -F / Fp;
        step = amrex::max(amrex::min(step, max_step), -max_step);
        const Real T_next = amrex::max(amrex::min(T + step, T_upper), T_lower);
        const Real dT = std::abs(T_next - T);
        T = T_next;
        F = residual(T);
        if (dT < tol) break;
    }
    resid = std::abs(F);
    return T;
}

}

#endif
