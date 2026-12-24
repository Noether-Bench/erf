#ifndef ATMSIM_CANOPY_EDDY_H_
#define ATMSIM_CANOPY_EDDY_H_

#include <cmath>
#include <limits>
#include <string>

#include <AMReX_GpuQualifiers.H>
#include <AMReX_Array4.H>
#include <AMReX_Box.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_REAL.H>

#include <AtmSim_CanopyTurbStruct.H>
#include <AtmSim_IndexMap.H>

namespace canopy_eddy {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real capped_length (amrex::Real length, amrex::Real drag_factor, amrex::Real alpha)
{
    const amrex::Real cap = alpha / (amrex::max(drag_factor, amrex::Real(0.0))
                                     + std::numeric_limits<amrex::Real>::min());
    const bool capped = (alpha > amrex::Real(0.0)) && (drag_factor > amrex::Real(0.0))
                        && (alpha < length * drag_factor);
    return capped ? cap : length;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real eddy_energy_source (amrex::Real rho, amrex::Real rho_eddy_old, amrex::Real drag_factor,
                        amrex::Real wind, amrex::Real production_factor, amrex::Real damp_coef,
                        amrex::Real dt)
{
    const amrex::Real x = damp_coef * drag_factor * wind * dt;
    const amrex::Real decay = -std::expm1(-x);
    const amrex::Real x_safe_val = amrex::max(x, std::numeric_limits<amrex::Real>::min());
    const amrex::Real canopy_coef_a = -std::expm1(-x_safe_val) / x_safe_val;
    return rho * production_factor * drag_factor * wind * wind * wind * canopy_coef_a - rho_eddy_old * decay / dt;
}

}

AMREX_INLINE void
AddCanopyEddyEnergySources (const amrex::Box&                        bx,
                     const amrex::Array4<amrex::Real>&       cell_increment,
                     const amrex::Array4<const amrex::Real>& cell_values,
                     const amrex::Array4<const amrex::Real>& cell_state_old,
                     const amrex::Array4<const amrex::Real>& u,
                     const amrex::Array4<const amrex::Real>& v,
                     const amrex::Array4<const amrex::Real>& w,
                     const amrex::Array4<const amrex::Real>& value_arr,
                     const amrex::Array4<const amrex::Real>& blank_cell_arr,
                     const ForestTurbClosure&                  canopy_params,
                     amrex::Real                              dt)
{
    const amrex::Real production_factor = canopy_params.production_factor;
    const amrex::Real damp_coef = canopy_params.damp_coef;
    const bool has_blanking_field = static_cast<bool>(blank_cell_arr);

    amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        const amrex::Real drag_factor = value_arr(i, j, k);
        if (drag_factor <= amrex::Real(0.0)) {
            return;
        }
        if (has_blanking_field && blank_cell_arr(i, j, k) == amrex::Real(1.0)) {
            return;
        }
        const amrex::Real rho  = cell_values(i, j, k, ConsDensity_comp);
        const amrex::Real rho_eddy_old = amrex::max(cell_state_old(i, j, k, RhoTurbEnergy_comp), amrex::Real(0.0));
        const amrex::Real x_vel_cc = amrex::Real(0.5) * (u(i, j, k) + u(i+1, j, k));
        const amrex::Real y_vel_cc = amrex::Real(0.5) * (v(i, j, k) + v(i, j+1, k));
        const amrex::Real z_vel_cc = amrex::Real(0.5) * (w(i, j, k) + w(i, j, k+1));
        const amrex::Real wind = std::sqrt(x_vel_cc*x_vel_cc + y_vel_cc*y_vel_cc + z_vel_cc*z_vel_cc);
        cell_increment(i, j, k, RhoTurbEnergy_comp) +=
            canopy_eddy::eddy_energy_source(rho, rho_eddy_old, drag_factor, wind, production_factor, damp_coef, dt);
    });
}


#endif
