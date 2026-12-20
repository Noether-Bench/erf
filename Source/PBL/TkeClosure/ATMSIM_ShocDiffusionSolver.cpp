#include "ATMSIM_ShocDiffusionSolver.H"

#include "AtmSim_Constants.H"
#include "ATMSIM_ShocEnergyBalancer.H"
#include "ATMSIM_ShocThermoUtils.H"
#include "ATMSIM_ColumnTriSolve.H"

#include <AMReX_BLProfiler.H>

#include <algorithm>
#include <cmath>

using namespace amrex;

namespace {
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_virt_coeff () noexcept { return 0.61_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_min_wind_speed () noexcept { return 1.0_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_min_exch_coeff () noexcept { return 1.0e-4_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_min_friction_vel () noexcept { return 0.01_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_min_turb_energy () noexcept { return 4.0e-4_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_max_turb_energy () noexcept { return 50.0_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_min_total_water () noexcept { return 0.0_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real interp_linear_at (Real x0, Real x1, Real y0, Real y1, Real x)
    {
        const Real denom = x1 - x0;
        if (amrex::Math::abs(denom) <= 1.0e-12_rt) {
            return 0.5_rt * (y0 + y1);
        }
        return y0 + (y1 - y0) * (x - x0) / denom;
    }

    void linear_cc_to_iface (const ShocColumnFields& col,
                                  const FArrayBox& cc_input,
                                  FArrayBox& iface_result)
    {
        const auto zt = col.zt.const_array();
        const auto zi = col.zi.const_array();
        const auto in = cc_input.const_array();
        auto out = iface_result.array();
        const auto layout = col.layout;
        const Box vertical_index_box(IntVect(0,0,0), IntVect(layout.ncell - 1, 0, 0));
        ParallelFor(vertical_index_box, [=] AMREX_GPU_DEVICE (int ic, int, int) noexcept
        {
            if (layout.nlev == 1) {
                out(ic,0,0) = in(ic,0,0);
                out(ic,1,0) = in(ic,0,0);
                return;
            }

            out(ic,0,0) = interp_linear_at(zt(ic,0,0), zt(ic,1,0),
                                                 in(ic,0,0), in(ic,1,0),
                                                 zi(ic,0,0));
            for (int k = 1; k < layout.nlev; ++k) {
                out(ic,k,0) = interp_linear_at(zt(ic,k-1,0), zt(ic,k,0),
                                                     in(ic,k-1,0), in(ic,k,0),
                                                     zi(ic,k,0));
            }
            out(ic,layout.nlev,0) =
                interp_linear_at(zt(ic,layout.nlev-2,0), zt(ic,layout.nlev-1,0),
                                       in(ic,layout.nlev-2,0), in(ic,layout.nlev-1,0),
                                       zi(ic,layout.nlev,0));
        });
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real iface_spacing (const Array4<const Real>& zt,
                            const Array4<const Real>& zi,
                            const ShocColumnGrid& layout,
                            int ic, int k)
    {
        if (k <= 0) {
            return amrex::max(zt(ic,0,0) - zi(ic,0,0), 1.0e-12_rt);
        }
        if (k >= layout.nlev) {
            return amrex::max(zi(ic,layout.nlev,0) - zt(ic,layout.nlev-1,0), 1.0e-12_rt);
        }
        return amrex::max(zt(ic,k,0) - zt(ic,k-1,0), 1.0e-12_rt);
    }
}

void
ShocDiffusionSolver::save_baseline_state (ShocColumnFields& col)
{
    auto liq_pot_temp = col.liq_pot_temp.const_array();
    auto pottemp = col.pottemp.const_array();
    auto qv = col.qv.const_array();
    auto qc = col.qc.const_array();
    auto qi = col.qi.const_array();
    auto u = col.u.const_array();
    auto v = col.v.const_array();
    auto tke = col.tke.const_array();

    auto theta_liq_base = col.theta_liq_base.array();
    auto pot_temp_base = col.pot_temp_base.array();
    auto vapor_base = col.vapor_base.array();
    auto liq_base = col.liq_base.array();
    auto ice_base = col.ice_base.array();
    auto wind_u_base = col.wind_u_base.array();
    auto wind_v_base = col.wind_v_base.array();
    auto turb_energy_base = col.tke_reference_fab.array();

    const Box cell_box(IntVect(0,0,0), IntVect(col.layout.ncell - 1, col.layout.nlev - 1, 0));
    ParallelFor(cell_box, [=] AMREX_GPU_DEVICE (int ic, int k, int) noexcept
    {
        theta_liq_base(ic,k,0) = liq_pot_temp(ic,k,0);
        pot_temp_base(ic,k,0) = pottemp(ic,k,0);
        vapor_base(ic,k,0) = qv(ic,k,0);
        liq_base(ic,k,0) = qc(ic,k,0);
        ice_base(ic,k,0) = qi(ic,k,0);
        wind_u_base(ic,k,0) = u(ic,k,0);
        wind_v_base(ic,k,0) = v(ic,k,0);
        turb_energy_base(ic,k,0) = tke(ic,k,0);
    });
}

void
ShocDiffusionSolver::compute_iface_factor (const ShocColumnFields& col,
                            int ic,
                            double dt,
                            const Vector<Real>& rho_iface,
    Vector<Real>& iface_factor)
{
    iface_factor.assign(col.layout.nlev + 1, 0.0_rt);
    const auto zt = col.zt.const_array();
    const auto zi = col.zi.const_array();
    const auto layout = col.layout;
    for (int k = 0; k <= col.layout.nlev; ++k) {
        iface_factor[k] = static_cast<amrex::Real>(dt) * GRAVITY_ACCEL * amrex::max(rho_iface[k], 1.0e-12_rt) /
                  iface_spacing(zt, zi, layout, ic, k);
    }
}

void
ShocDiffusionSolver::compute_inv_dp_center (const ShocColumnFields& col,
                                  int ic,
                                  Vector<Real>& inv_dp_center)
{
    inv_dp_center.assign(col.layout.nlev, 0.0);
    const auto rho = col.rho.const_array();
    const auto dz = col.dz.const_array();
    for (int k = 0; k < col.layout.nlev; ++k) {
        inv_dp_center[k] = 1.0_rt / amrex::max(GRAVITY_ACCEL * rho(ic,k,0) * dz(ic,k,0), 1.0e-12_rt);
    }
}

AMREX_GPU_HOST_DEVICE
Real
ShocDiffusionSolver::temp_from_thetal (Real liq_pot_temp,
                                   Real ql,
                                   Real pressure_ratio_pow)
{
    return sgs_pbl::temp_from_theta_liq(liq_pot_temp, ql, 0.0_rt, pressure_ratio_pow);
}

AMREX_GPU_HOST_DEVICE
Real
ShocDiffusionSolver::vapor_from_total (Real qw,
                             Real ql)
{
    return amrex::max(0.0_rt, qw - amrex::max(0.0_rt, ql));
}

void
ShocDiffusionSolver::advance_column_diffusion (ShocColumnFields& col,
                                      const ShocRunSettings& opts,
                                      double implicit_timestep)
{
    static_cast<void>(opts);

    Real dt = static_cast<Real>(implicit_timestep);

    AMREX_ALWAYS_ASSERT(dt > zero);

    const int nlev = col.layout.nlev;
    if (nlev == 0) {
        return;
    }

    const Box level_edge_box(IntVect(0,0,0), IntVect(col.layout.ncell - 1, nlev, 0));
    const Box tridiag_box(IntVect(0,0,0), IntVect(col.layout.ncell - 1, 0, nlev - 1));
    FArrayBox rho_iface_fab(level_edge_box, 1, The_Async_Arena());
    FArrayBox tk_iface_fab(level_edge_box, 1, The_Async_Arena());
    FArrayBox tkh_iface_fab(level_edge_box, 1, The_Async_Arena());
    FArrayBox iface_factor_fab(level_edge_box, 1, The_Async_Arena());
    FArrayBox inv_dp_center_fab(Box(IntVect(0,0,0), IntVect(col.layout.ncell - 1, nlev - 1, 0)), 1, The_Async_Arena());
    FArrayBox rhs_tile(tridiag_box, 1, The_Async_Arena());
    FArrayBox solution_fab(tridiag_box, 1, The_Async_Arena());
    FArrayBox lower_diag_fab(tridiag_box, 1, The_Async_Arena());
    FArrayBox main_diag_fab(tridiag_box, 1, The_Async_Arena());
    FArrayBox inv_main_diag_fab(tridiag_box, 1, The_Async_Arena());
    FArrayBox upper_band_fab(tridiag_box, 1, The_Async_Arena());

    linear_cc_to_iface(col, col.rho, rho_iface_fab);
    linear_cc_to_iface(col, col.tk, tk_iface_fab);
    linear_cc_to_iface(col, col.tkh, tkh_iface_fab);

    auto liq_pot_temp = col.liq_pot_temp.array();
    auto qw = col.qw.array();
    auto tke = col.tke.array();
    auto u = col.u.array();
    auto v = col.v.array();

    const auto surf_stress_u = col.surf_stress_u.const_array();
    const auto surf_stress_v = col.surf_stress_v.const_array();
    const auto surf_sensible_flux = col.surf_sensible_flux.const_array();
    const auto surf_latent_flux = col.surf_latent_flux.const_array();
    const auto rho = col.rho.const_array();
    const auto dz = col.dz.const_array();
    const auto zt = col.zt.const_array();
    const auto zi = col.zi.const_array();
    const auto rho_iface = rho_iface_fab.const_array();
    const auto tk_iface = tk_iface_fab.const_array();
    const auto tkh_iface = tkh_iface_fab.const_array();
    const auto layout = col.layout;
    auto iface_factor = iface_factor_fab.array();
    auto inv_dp_center = inv_dp_center_fab.array();
    auto rhs = rhs_tile.array();
    auto soln = solution_fab.array();
    auto lower_diag = lower_diag_fab.array();
    auto main_diag = main_diag_fab.array();
    auto inv_main_diag = inv_main_diag_fab.array();
    auto upper_diag = upper_band_fab.array();

    const Box vertical_index_box(IntVect(0,0,0), IntVect(layout.ncell - 1, 0, 0));
    ParallelFor(vertical_index_box, [=] AMREX_GPU_DEVICE (int ic, int, int) noexcept
    {
        for (int k = 0; k <= nlev; ++k) {
            iface_factor(ic,k,0) = dt * GRAVITY_ACCEL * amrex::max(rho_iface(ic,k,0), 1.0e-12_rt) /
                           iface_spacing(zt, zi, layout, ic, k);
            if (k < nlev) {
                inv_dp_center(ic,k,0) = 1.0_rt / amrex::max(GRAVITY_ACCEL * rho(ic,k,0) * dz(ic,k,0), 1.0e-12_rt);
            }
        }

        const Real sfc_flux_factor = dt * GRAVITY_ACCEL * amrex::max(rho_iface(ic,0,0), 1.0e-12_rt) * inv_dp_center(ic,0,0);

        const Real uw_surf_flux = surf_stress_u(ic,0,0);
        const Real vw_surf_flux = surf_stress_v(ic,0,0);
        const Real stress_magnitude = std::sqrt(uw_surf_flux * uw_surf_flux + vw_surf_flux * vw_surf_flux);
        Real surf_k = 0.0_rt;
        Real turb_flux_sfc = 0.0_rt;
        if (stress_magnitude > 1.0e-12_rt) {
            const Real ws = amrex::max(std::sqrt(u(ic,0,0) * u(ic,0,0) + v(ic,0,0) * v(ic,0,0)), shoc_min_wind_speed());
            const Real rho_iface_sfc = amrex::max(rho_iface(ic,0,0), 1.0e-12_rt);
            const Real stress_u_sfc = rho_iface_sfc * uw_surf_flux;
            const Real stress_v_sfc = rho_iface_sfc * vw_surf_flux;
            const Real tau = std::sqrt(stress_u_sfc * stress_u_sfc + stress_v_sfc * stress_v_sfc);
            surf_k = amrex::max(tau / ws, shoc_min_exch_coeff());
            const Real ustar = amrex::max(std::sqrt(stress_magnitude), shoc_min_friction_vel());
            turb_flux_sfc = ustar * ustar * ustar;
        }

        for (int k = 0; k < nlev; ++k) {
            rhs(ic,0,k) = u(ic,k,0);
            lower_diag(ic,0,k) = (k > 0) ? -tk_iface(ic,k,0) * iface_factor(ic,k,0) * inv_dp_center(ic,k,0) : 0.0_rt;
            upper_diag(ic,0,k) = (k < nlev - 1) ? -tk_iface(ic,k+1,0) * iface_factor(ic,k+1,0) * inv_dp_center(ic,k,0) : 0.0_rt;
            main_diag(ic,0,k) = 1.0_rt - lower_diag(ic,0,k) - upper_diag(ic,0,k);
        }
        main_diag(ic,0,0) += surf_k * dt * GRAVITY_ACCEL * inv_dp_center(ic,0,0);
        ColumnTriSolve(ic, 0, 0, nlev - 1, soln, lower_diag, main_diag, inv_main_diag, upper_diag, rhs);
        for (int k = 0; k < nlev; ++k) {
            u(ic,k,0) = soln(ic,0,k);
        }

        for (int k = 0; k < nlev; ++k) {
            rhs(ic,0,k) = v(ic,k,0);
            lower_diag(ic,0,k) = (k > 0) ? -tk_iface(ic,k,0) * iface_factor(ic,k,0) * inv_dp_center(ic,k,0) : 0.0_rt;
            upper_diag(ic,0,k) = (k < nlev - 1) ? -tk_iface(ic,k+1,0) * iface_factor(ic,k+1,0) * inv_dp_center(ic,k,0) : 0.0_rt;
            main_diag(ic,0,k) = 1.0_rt - lower_diag(ic,0,k) - upper_diag(ic,0,k);
        }
        main_diag(ic,0,0) += surf_k * dt * GRAVITY_ACCEL * inv_dp_center(ic,0,0);
        ColumnTriSolve(ic, 0, 0, nlev - 1, soln, lower_diag, main_diag, inv_main_diag, upper_diag, rhs);
        for (int k = 0; k < nlev; ++k) {
            v(ic,k,0) = soln(ic,0,k);
        }

        for (int k = 0; k < nlev; ++k) {
            rhs(ic,0,k) = liq_pot_temp(ic,k,0);
            lower_diag(ic,0,k) = (k > 0) ? -tkh_iface(ic,k,0) * iface_factor(ic,k,0) * inv_dp_center(ic,k,0) : 0.0_rt;
            upper_diag(ic,0,k) = (k < nlev - 1) ? -tkh_iface(ic,k+1,0) * iface_factor(ic,k+1,0) * inv_dp_center(ic,k,0) : 0.0_rt;
            main_diag(ic,0,k) = 1.0_rt - lower_diag(ic,0,k) - upper_diag(ic,0,k);
        }
        rhs(ic,0,0) += sfc_flux_factor * surf_sensible_flux(ic,0,0);
        ColumnTriSolve(ic, 0, 0, nlev - 1, soln, lower_diag, main_diag, inv_main_diag, upper_diag, rhs);
        for (int k = 0; k < nlev; ++k) {
            liq_pot_temp(ic,k,0) = soln(ic,0,k);
        }

        for (int k = 0; k < nlev; ++k) {
            rhs(ic,0,k) = qw(ic,k,0);
            lower_diag(ic,0,k) = (k > 0) ? -tkh_iface(ic,k,0) * iface_factor(ic,k,0) * inv_dp_center(ic,k,0) : 0.0_rt;
            upper_diag(ic,0,k) = (k < nlev - 1) ? -tkh_iface(ic,k+1,0) * iface_factor(ic,k+1,0) * inv_dp_center(ic,k,0) : 0.0_rt;
            main_diag(ic,0,k) = 1.0_rt - lower_diag(ic,0,k) - upper_diag(ic,0,k);
        }
        rhs(ic,0,0) += sfc_flux_factor * surf_latent_flux(ic,0,0);
        ColumnTriSolve(ic, 0, 0, nlev - 1, soln, lower_diag, main_diag, inv_main_diag, upper_diag, rhs);
        for (int k = 0; k < nlev; ++k) {
            qw(ic,k,0) = amrex::max(soln(ic,0,k), shoc_min_total_water());
        }

        for (int k = 0; k < nlev; ++k) {
            rhs(ic,0,k) = clamp_range(tke(ic,k,0), shoc_min_turb_energy(), shoc_max_turb_energy());
            lower_diag(ic,0,k) = (k > 0) ? -tkh_iface(ic,k,0) * iface_factor(ic,k,0) * inv_dp_center(ic,k,0) : 0.0_rt;
            upper_diag(ic,0,k) = (k < nlev - 1) ? -tkh_iface(ic,k+1,0) * iface_factor(ic,k+1,0) * inv_dp_center(ic,k,0) : 0.0_rt;
            main_diag(ic,0,k) = 1.0_rt - lower_diag(ic,0,k) - upper_diag(ic,0,k);
        }
        rhs(ic,0,0) += sfc_flux_factor * turb_flux_sfc;
        ColumnTriSolve(ic, 0, 0, nlev - 1, soln, lower_diag, main_diag, inv_main_diag, upper_diag, rhs);
        for (int k = 0; k < nlev; ++k) {
            tke(ic,k,0) = clamp_range(soln(ic,0,k), shoc_min_turb_energy(), shoc_max_turb_energy());
        }
    });
}

void
ShocDiffusionSolver::finalize_cell_state (ShocColumnFields& col,
                                 const ShocRunSettings& opts,
                                 double implicit_timestep)
{
    Real dt = static_cast<Real>(implicit_timestep);

    AMREX_ALWAYS_ASSERT(dt > zero);

    const int nlev = col.layout.nlev;
    if (nlev == 0) {
        return;
    }

    auto liq_pot_temp = col.liq_pot_temp.array();
    auto pottemp = col.pottemp.array();
    auto theta_virtual = col.theta_virtual.array();
    auto qv = col.qv.array();
    auto qc = col.qc.array();
    auto qi = col.qi.array();
    auto qw = col.qw.array();
    auto tabs = col.tabs.array();
    auto dry_static_energy = col.dry_static_energy.array();
    auto tke = col.tke.array();
    auto u = col.u.array();
    auto v = col.v.array();
    auto shoc_condensate = col.shoc_condensate.array();
    auto pot_temp_tendency = col.pot_temp_tendency.array();
    auto vapor_tendency = col.vapor_tendency.array();
    auto cloud_water_tendency = col.cloud_water_tendency.array();
    auto cloud_ice_tendency = col.cloud_ice_tendency.array();
    auto wind_u_tend = col.wind_u_tend.array();
    auto wind_v_tend = col.wind_v_tend.array();
    auto tkin_tendency = col.tkin_tendency.array();

    const auto zt = col.zt.const_array();
    const auto pressure_ratio_pow = col.pressure_ratio_pow.const_array();
    const auto shoc_pdf_liq = col.shoc_condensate.const_array();
    const auto pot_temp_base = col.pot_temp_base.const_array();
    const auto vapor_base = col.vapor_base.const_array();
    const auto liq_base = col.liq_base.const_array();
    const auto ice_base = col.ice_base.const_array();
    const auto wind_u_base = col.wind_u_base.const_array();
    const auto wind_v_base = col.wind_v_base.const_array();
    const auto turb_energy_base = col.tke_reference_fab.const_array();
    const bool with_momentum_energy =
        subgrid_momentum_is_state_update(opts.subgrid_momentum_mode);
    const auto balancer_view = sgs_pbl::make_energy_balancer_view(col, with_momentum_energy);
    const Box vertical_index_box(IntVect(0,0,0), IntVect(col.layout.ncell - 1, 0, 0));
    const Box cell_box(IntVect(0,0,0), IntVect(col.layout.ncell - 1, nlev - 1, 0));

    {
        BL_PROFILE("LEGACY_CLOSURE_PBL::advance::finalize::energy_fix");
        ParallelFor(vertical_index_box, [=] AMREX_GPU_DEVICE (int ic, int, int) noexcept
        {
            sgs_pbl::enforce_column_energy(balancer_view, ic, dt);
        });
    }

    {
        BL_PROFILE("LEGACY_CLOSURE_PBL::advance::finalize::reconstruct");
        ParallelFor(cell_box, [=] AMREX_GPU_DEVICE (int ic, int k, int) noexcept
        {
            const Real total_water_new_loc = amrex::max(qw(ic,k,0), shoc_min_total_water());
            const Real condensate_baseline = amrex::max(0.0_rt, liq_base(ic,k,0) + ice_base(ic,k,0));
            const Real pdf_liq_raw = clamp_range(shoc_pdf_liq(ic,k,0), 0.0_rt, total_water_new_loc);
            const Real pdf_liq = opts.debug_skip_pdf_cloud_increment
                ? clamp_range(condensate_baseline, 0.0_rt, total_water_new_loc)
                : pdf_liq_raw;
            const auto [temperature_new, vapor_new_loc, liq_new_loc, ice_new_loc] =
                sgs_pbl::state_from_subgrid_pdf(liq_pot_temp(ic,k,0), total_water_new_loc,
                                            pressure_ratio_pow(ic,k,0), ice_base(ic,k,0), pdf_liq);

            const Real total_condensate = liq_new_loc + ice_new_loc;
            tabs(ic,k,0) = temperature_new;
            pottemp(ic,k,0) = temperature_new / amrex::max(pressure_ratio_pow(ic,k,0), 1.0e-12_rt);
            qw(ic,k,0) = total_water_new_loc;
            qv(ic,k,0) = vapor_new_loc;
            qc(ic,k,0) = liq_new_loc;
            qi(ic,k,0) = ice_new_loc;
            shoc_condensate(ic,k,0) = total_condensate;
            theta_virtual(ic,k,0) = pottemp(ic,k,0) * (1.0_rt + shoc_virt_coeff() * vapor_new_loc - total_condensate);
            dry_static_energy(ic,k,0) = dry_spheat * temperature_new + GRAVITY_ACCEL * zt(ic,k,0);

            pot_temp_tendency(ic,k,0) = (pottemp(ic,k,0) - pot_temp_base(ic,k,0)) / dt;
            vapor_tendency(ic,k,0) = (vapor_new_loc - vapor_base(ic,k,0)) / dt;
            cloud_water_tendency(ic,k,0) = (liq_new_loc - liq_base(ic,k,0)) / dt;
            cloud_ice_tendency(ic,k,0) = (ice_new_loc - ice_base(ic,k,0)) / dt;
            wind_u_tend(ic,k,0) = (u(ic,k,0) - wind_u_base(ic,k,0)) / dt;
            wind_v_tend(ic,k,0) = (v(ic,k,0) - wind_v_base(ic,k,0)) / dt;
            tkin_tendency(ic,k,0) = (tke(ic,k,0) - turb_energy_base(ic,k,0)) / dt;
        });
    }
}

void
ShocDiffusionSolver::commit_prognostic_fields (ShocColumnFields& col,
                                  const ShocRunSettings& opts,
                                  double dt)
{
    save_baseline_state(col);
    advance_column_diffusion(col, opts, dt);
    finalize_cell_state(col, opts, dt);
}
