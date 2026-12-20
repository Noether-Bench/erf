#include "ATMSIM_ShocLayerMetrics.H"

#include "AtmSim_Constants.H"
#include "ATMSIM_ShocThermoUtils.H"

#include <algorithm>
#include <cmath>
#include <limits>

using namespace amrex;

namespace
{
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_virt_coeff () noexcept { return 0.61_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_fric_vel_min () noexcept { return 0.01_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_min_turb_energy () noexcept { return 4.0e-4_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_mix_len_min () noexcept { return 20.0_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_mix_len_max () noexcept { return 2.0e4_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_pbl_top_pressure () noexcept { return 4.0e4_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_pbl_crit_richardson () noexcept { return 0.3_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_pbl_shear_weight () noexcept { return 100.0_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_pbl_flux_coef () noexcept { return 8.5_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_pbl_stab_coef () noexcept { return 15.0_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_pbl_surf_frac () noexcept { return 0.1_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_buoy_flux_eps () noexcept { return 1.0e-10_rt; }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    bool shoc_richardson_nearly_equal (Real lhs, Real rhs) noexcept
    {
        const Real scale = amrex::max(Real(1.0),
                                      amrex::max(amrex::Math::abs(lhs), amrex::Math::abs(rhs)));
        const Real tolerance = Real(64.0) * std::numeric_limits<Real>::epsilon() * scale;
        return amrex::Math::abs(lhs - rhs) <= tolerance;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real interp_linear_at (Real x0, Real x1, Real y0, Real y1, Real x)
    {
        const Real denom = x1 - x0;
        if (amrex::Math::abs(denom) <= 1.0e-12_rt) {
            return 0.5_rt * (y0 + y1);
        }
        return y0 + (y1 - y0) * (x - x0) / denom;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    int count_pbl_levels (const Array4<const Real>& mid_pressure,
                       const ShocColumnGrid& layout,
                       int ic)
    {
        int pbl_search_levels = 1;
        for (int k = 0; k < layout.nlev; ++k) {
            if (mid_pressure(ic,k,0) >= shoc_pbl_top_pressure()) {
                pbl_search_levels = k + 1;
            }
        }
        return pbl_search_levels;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real theta_from_state_vars (Real liq_pot_temp, Real qc, Real qi, Real pressure_ratio_pow)
    {
        return sgs_pbl::theta_from_liquid_pot(liq_pot_temp, qc, qi, pressure_ratio_pow);
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real virt_theta_from_state (Real liq_pot_temp, Real qc, Real qi, Real qv, Real pressure_ratio_pow)
    {
        const Real pottemp = theta_from_state_vars(liq_pot_temp, qc, qi, pressure_ratio_pow);
        const Real ql = qc + qi;
        return pottemp * (1.0_rt + shoc_virt_coeff() * qv - ql);
    }
}

void
ShocLayerMetrics::estimate_surface_layer (ShocColumnFields& col)
{
    auto ustar = col.ustar.array();
    auto mo_length = col.mo_length.array();
    auto w_virt_pot_temp_moment = col.w_virt_pot_temp_moment.array();
    auto bl_height = col.bl_height.array();
    const auto zi = col.zi.const_array();
    const auto liq_pot_temp = col.liq_pot_temp.const_array();
    const auto qc = col.qc.const_array();
    const auto qi = col.qi.const_array();
    const auto qv = col.qv.const_array();
    const auto pressure_ratio_pow = col.pressure_ratio_pow.const_array();
    const auto surf_flux_val = col.surf_sensible_flux.const_array();
    const auto latent_view = col.surf_latent_flux.const_array();
    const auto stress_u = col.surf_stress_u.const_array();
    const auto stress_v = col.surf_stress_v.const_array();
    const auto zt = col.zt.const_array();
    const auto layout = col.layout;
    const Box vertical_index_box(IntVect(0,0,0), IntVect(layout.ncell - 1, 0, 0));

    ParallelFor(vertical_index_box, [=] AMREX_GPU_DEVICE (int ic, int, int) noexcept
    {
        const Real sfc_condensate = qc(ic,0,0) + qi(ic,0,0);
        const Real sfc_theta = theta_from_state_vars(liq_pot_temp(ic,0,0), qc(ic,0,0), qi(ic,0,0), pressure_ratio_pow(ic,0,0));
        const Real virt_theta_sfc = sfc_theta * (1.0_rt + shoc_virt_coeff() * qv(ic,0,0) - sfc_condensate);
        const Real stress_magnitude = std::sqrt(stress_u(ic,0,0) * stress_u(ic,0,0) +
                                          stress_v(ic,0,0) * stress_v(ic,0,0));
        const Real fric_vel_raw = std::sqrt(stress_magnitude);
        const Real sfc_buoy_flux = surf_flux_val(ic,0,0) + shoc_virt_coeff() * sfc_theta * latent_view(ic,0,0);
        const Real signed_flux_eps = (sfc_buoy_flux >= 0.0_rt) ? shoc_buoy_flux_eps() : -shoc_buoy_flux_eps();

        ustar(ic,0,0) = amrex::max(shoc_fric_vel_min(), fric_vel_raw);
        const Real fric_vel_cubed = ustar(ic,0,0) * ustar(ic,0,0) * ustar(ic,0,0);
        mo_length(ic,0,0) = -virt_theta_sfc * fric_vel_cubed /
                         (GRAVITY_ACCEL * VON_KARMAN * (sfc_buoy_flux + signed_flux_eps));
        bl_height(ic,0,0) = sgs_pbl::altitude_above_ground(zt(ic,0,0), zi(ic,0,0));

        w_virt_pot_temp_moment(ic,0,0) = sfc_buoy_flux;
    });
}

void
ShocLayerMetrics::estimate_pbl_height (ShocColumnFields& col)
{
    auto bl_height = col.bl_height.array();
    const auto zt = col.zt.const_array();
    const auto zi = col.zi.const_array();
    const auto u = col.u.const_array();
    const auto v = col.v.const_array();
    const auto ustar = col.ustar.const_array();
    const auto mo_length = col.mo_length.const_array();
    const auto w_virt_pot_temp_moment = col.w_virt_pot_temp_moment.const_array();
    const auto liq_pot_temp = col.liq_pot_temp.const_array();
    const auto qc = col.qc.const_array();
    const auto qi = col.qi.const_array();
    const auto qv = col.qv.const_array();
    const auto pressure_ratio_pow = col.pressure_ratio_pow.const_array();
    const auto mid_pressure = col.mid_pressure.const_array();
    const auto layout = col.layout;
    const Box vertical_index_box(IntVect(0,0,0), IntVect(layout.ncell - 1, 0, 0));

    ParallelFor(vertical_index_box, [=] AMREX_GPU_DEVICE (int ic, int, int) noexcept
    {
        const int pbl_search_levels = count_pbl_levels(mid_pressure, layout, ic);
        const Real fric_vel_local = ustar(ic,0,0);
        const Real z_sfc_val = zi(ic,0,0);
        const Real bottom_height_agl = sgs_pbl::altitude_above_ground(zt(ic,0,0), z_sfc_val);
        const Real virt_theta_bottom = virt_theta_from_state(liq_pot_temp(ic,0,0), qc(ic,0,0), qi(ic,0,0),
                                                        qv(ic,0,0), pressure_ratio_pow(ic,0,0));
        Real pbl_height_est = sgs_pbl::altitude_above_ground(zt(ic,pbl_search_levels-1,0), z_sfc_val);
        Real prev_richardson_num = 0.0_rt;
        bool ri_crossing_found = false;

        for (int k = 1; k < pbl_search_levels; ++k) {
            const Real height_agl_k = sgs_pbl::altitude_above_ground(zt(ic,k,0), z_sfc_val);
            const Real virt_theta_level = virt_theta_from_state(liq_pot_temp(ic,k,0), qc(ic,k,0), qi(ic,k,0),
                                                            qv(ic,k,0), pressure_ratio_pow(ic,k,0));
            const Real du = u(ic,k,0) - u(ic,0,0);
            const Real dv = v(ic,k,0) - v(ic,0,0);
            const Real vvk = amrex::max(1.0e-36_rt,
                                        du * du +
                                        dv * dv +
                                        shoc_pbl_shear_weight() * fric_vel_local * fric_vel_local);
            const Real richardson_num = GRAVITY_ACCEL * (virt_theta_level - virt_theta_bottom) * (height_agl_k - bottom_height_agl) /
                              (amrex::max(virt_theta_bottom, 1.0e-12_rt) * vvk);
            if (richardson_num >= shoc_pbl_crit_richardson()) {
                if (shoc_richardson_nearly_equal(richardson_num, prev_richardson_num)) {
                    pbl_height_est = height_agl_k;
                } else {
                    const Real height_agl_below = sgs_pbl::altitude_above_ground(zt(ic,k-1,0), z_sfc_val);
                    pbl_height_est = height_agl_below + (shoc_pbl_crit_richardson() - prev_richardson_num) *
                               (height_agl_k - height_agl_below) / (richardson_num - prev_richardson_num);
                }
                ri_crossing_found = true;
                break;
            }
            prev_richardson_num = richardson_num;
        }

        if (!ri_crossing_found) {
            pbl_height_est = sgs_pbl::altitude_above_ground(zt(ic,pbl_search_levels-1,0), z_sfc_val);
        }

        if (w_virt_pot_temp_moment(ic,0,0) > 0.0_rt) {
            const Real abs_stab_length = amrex::max(amrex::Math::abs(mo_length(ic,0,0)), 1.0e-6_rt);
            const Real obk = std::copysign(abs_stab_length, mo_length(ic,0,0));
            const Real pbl_stab_factor = shoc_pbl_stab_coef() * shoc_pbl_surf_frac();
            const Real stab_phi_inv = std::cbrt(amrex::max(1.0e-12_rt, 1.0_rt - pbl_stab_factor * pbl_height_est / obk));
            const Real tlv = virt_theta_bottom + w_virt_pot_temp_moment(ic,0,0) * shoc_pbl_flux_coef() /
                                   (amrex::max(fric_vel_local, shoc_fric_vel_min()) * stab_phi_inv);
            prev_richardson_num = 0.0_rt;
            for (int k = 1; k < pbl_search_levels; ++k) {
                const Real height_agl_k = sgs_pbl::altitude_above_ground(zt(ic,k,0), z_sfc_val);
                const Real virt_theta_level = virt_theta_from_state(liq_pot_temp(ic,k,0), qc(ic,k,0), qi(ic,k,0),
                                                                qv(ic,k,0), pressure_ratio_pow(ic,k,0));
                const Real du = u(ic,k,0) - u(ic,0,0);
                const Real dv = v(ic,k,0) - v(ic,0,0);
                const Real vvk = amrex::max(1.0e-36_rt,
                                            du * du +
                                            dv * dv +
                                            shoc_pbl_shear_weight() * fric_vel_local * fric_vel_local);
                const Real richardson_num = GRAVITY_ACCEL * (virt_theta_level - tlv) * (height_agl_k - bottom_height_agl) /
                                  (amrex::max(virt_theta_bottom, 1.0e-12_rt) * vvk);
                if (richardson_num >= shoc_pbl_crit_richardson()) {
                    if (shoc_richardson_nearly_equal(richardson_num, prev_richardson_num)) {
                        pbl_height_est = height_agl_k;
                    } else {
                        const Real height_agl_below = sgs_pbl::altitude_above_ground(zt(ic,k-1,0), z_sfc_val);
                        pbl_height_est = height_agl_below + (shoc_pbl_crit_richardson() - prev_richardson_num) *
                                   (height_agl_k - height_agl_below) / (richardson_num - prev_richardson_num);
                    }
                    break;
                }
                prev_richardson_num = richardson_num;
            }
        }

        pbl_height_est = amrex::max(pbl_height_est, 700.0_rt * fric_vel_local);
        if (qc(ic,0,0) + qi(ic,0,0) > 0.0_rt && layout.nlev > 1) {
            pbl_height_est = amrex::max(pbl_height_est, sgs_pbl::altitude_above_ground(zi(ic,1,0), z_sfc_val) + 50.0_rt);
        }
        bl_height(ic,0,0) = pbl_height_est;
    });
}

void
ShocLayerMetrics::mixing_length_and_stability (ShocColumnFields& col,
                                          const ShocRunSettings& opts,
                                          Real dx,
                                          Real dy)
{
    auto stability_freq = col.stability_freq.array();
    auto shoc_mixing_len = col.shoc_mixing_len.array();
    const auto zt = col.zt.const_array();
    const auto zi = col.zi.const_array();
    const auto dz = col.dz.const_array();
    const auto liq_pot_temp = col.liq_pot_temp.const_array();
    const auto qc = col.qc.const_array();
    const auto qi = col.qi.const_array();
    const auto qv = col.qv.const_array();
    const auto pressure_ratio_pow = col.pressure_ratio_pow.const_array();
    const auto tke = col.tke.const_array();
    const auto map_factor_area = col.map_factor_area.const_array();
    const Real horiz_grid_length = std::sqrt(dx * dy);
    const auto layout = col.layout;
    const Box vertical_index_box(IntVect(0,0,0), IntVect(layout.ncell - 1, 0, 0));

    ParallelFor(vertical_index_box, [=] AMREX_GPU_DEVICE (int ic, int, int) noexcept
    {
        const Real z_sfc_val = zi(ic,0,0);
        Real numerator = 0.0_rt;
        Real denom = 0.0_rt;
        for (int k = 0; k < layout.nlev; ++k) {
            const Real sqrt_tke_clamped = std::sqrt(amrex::max(tke(ic,k,0), shoc_min_turb_energy()));
            const Real level_height_agl = sgs_pbl::altitude_above_ground(zt(ic,k,0), z_sfc_val);
            numerator += sqrt_tke_clamped * level_height_agl * dz(ic,k,0);
            denom += sqrt_tke_clamped * dz(ic,k,0);
        }
        const Real asymptotic_mix_length = (denom > 0.0_rt) ? 0.1_rt * numerator / denom : shoc_mix_len_min();
        const Real horiz_length_cap = horiz_grid_length / std::sqrt(map_factor_area(ic,0,0));

        for (int k = 0; k < layout.nlev; ++k) {
            const Real theta_v_level = virt_theta_from_state(liq_pot_temp(ic,k,0), qc(ic,k,0), qi(ic,k,0),
                                                                 qv(ic,k,0), pressure_ratio_pow(ic,k,0));
            Real theta_v_lower = theta_v_level;
            Real theta_v_upper = theta_v_level;
            if (layout.nlev > 1) {
                if (k == 0) {
                    const Real virt_pot_temp_above = virt_theta_from_state(liq_pot_temp(ic,1,0), qc(ic,1,0), qi(ic,1,0),
                                                                           qv(ic,1,0), pressure_ratio_pow(ic,1,0));
                    theta_v_lower = interp_linear_at(zt(ic,0,0), zt(ic,1,0),
                                                        theta_v_level, virt_pot_temp_above, zi(ic,0,0));
                } else {
                    const Real virt_pot_temp_below = virt_theta_from_state(liq_pot_temp(ic,k-1,0), qc(ic,k-1,0), qi(ic,k-1,0),
                                                                           qv(ic,k-1,0), pressure_ratio_pow(ic,k-1,0));
                    theta_v_lower = interp_linear_at(zt(ic,k-1,0), zt(ic,k,0),
                                                        virt_pot_temp_below, theta_v_level, zi(ic,k,0));
                }

                if (k == layout.nlev - 1) {
                    const Real virt_pot_temp_below = virt_theta_from_state(liq_pot_temp(ic,layout.nlev-2,0),
                                                                           qc(ic,layout.nlev-2,0), qi(ic,layout.nlev-2,0),
                                                                           qv(ic,layout.nlev-2,0), pressure_ratio_pow(ic,layout.nlev-2,0));
                    theta_v_upper = interp_linear_at(zt(ic,layout.nlev-2,0), zt(ic,layout.nlev-1,0),
                                                        virt_pot_temp_below, theta_v_level, zi(ic,layout.nlev,0));
                } else {
                    const Real virt_pot_temp_above = virt_theta_from_state(liq_pot_temp(ic,k+1,0), qc(ic,k+1,0), qi(ic,k+1,0),
                                                                           qv(ic,k+1,0), pressure_ratio_pow(ic,k+1,0));
                    theta_v_upper = interp_linear_at(zt(ic,k,0), zt(ic,k+1,0),
                                                        theta_v_level, virt_pot_temp_above, zi(ic,k+1,0));
                }
            }

            stability_freq(ic,k,0) = (GRAVITY_ACCEL / amrex::max(theta_v_level, 1.0e-12_rt)) *
                            (theta_v_upper - theta_v_lower) / amrex::max(dz(ic,k,0), 1.0e-12_rt);
            const Real tke_root_clipped = std::sqrt(amrex::max(tke(ic,k,0), shoc_min_turb_energy()));
            const Real buoy_freq_nonneg = amrex::max(stability_freq(ic,k,0), 0.0_rt);
            const Real level_height_agl = sgs_pbl::altitude_above_ground(zt(ic,k,0), z_sfc_val);
            const Real inv_length_sum = (1.0_rt / amrex::max(400.0_rt * tke_root_clipped * VON_KARMAN * amrex::max(level_height_agl, 1.0_rt), 1.0e-12_rt)) +
                                  (1.0_rt / amrex::max(400.0_rt * tke_root_clipped * amrex::max(asymptotic_mix_length, shoc_mix_len_min()), 1.0e-12_rt)) +
                                  0.01_rt * buoy_freq_nonneg / amrex::max(tke(ic,k,0), shoc_min_turb_energy());
            Real mix = amrex::min(shoc_mix_len_max(),
                                  2.8284_rt * std::sqrt(1.0_rt / amrex::max(inv_length_sum, 1.0e-12_rt)) /
                                  amrex::max(opts.mix_length_factor, 1.0e-12_rt));
            mix = amrex::min(horiz_length_cap, amrex::max(shoc_mix_len_min(), mix));
            shoc_mixing_len(ic,k,0) = mix;
        }
    });
}
