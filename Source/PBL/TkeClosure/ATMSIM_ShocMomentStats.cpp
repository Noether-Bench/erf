#include "ATMSIM_ShocMomentStats.H"

#include "AtmSim_Constants.H"

#include <algorithm>
#include <cmath>

using namespace amrex;

namespace atmsim_detail_ShocMoments {
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_min_turb_energy () noexcept { return 4.0e-4_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_neg_sentinel () noexcept { return -99999999.99_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_skew_clip_factor () noexcept { return 1.2_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_reference_temp () noexcept { return 300.0_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_min_ustar () noexcept { return 0.01_rt; }
#ifdef AMREX_USE_FLOAT
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real eps () { return  Real(1.e-6); }
#else
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real eps () { return Real(1.e-12); }
#endif

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real interp_linear_at (Real x0, Real x1, Real y0, Real y1, Real x)
    {
        const Real denom = x1 - x0;
        if (amrex::Math::abs(denom) <= eps()) {
            return 0.5_rt * (y0 + y1);
        }
        return y0 + (y1 - y0) * (x - x0) / denom;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real sign_safe_divisor (Real value, Real floor_mag = eps())
    {
        if (amrex::Math::abs(value) >= floor_mag) {
            return value;
        }
        return std::copysign(floor_mag, value == zero ? one : value);
    }

    void linear_cc_to_iface (const ShocColumnFields& col,
                                  const FArrayBox& cc_input,
                                  FArrayBox& iface_result,
                                  Real floor_value)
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
                out(ic,0,0) = amrex::max(floor_value, in(ic,0,0));
                out(ic,1,0) = amrex::max(floor_value, in(ic,0,0));
                return;
            }

            out(ic,0,0) = amrex::max(floor_value,
                                     interp_linear_at(zt(ic,0,0), zt(ic,1,0),
                                                            in(ic,0,0), in(ic,1,0),
                                                            zi(ic,0,0)));
            for (int k = 1; k < layout.nlev; ++k) {
                const Real interp = interp_linear_at(zt(ic,k-1,0), zt(ic,k,0),
                                                           in(ic,k-1,0), in(ic,k,0),
                                                           zi(ic,k,0));
                out(ic,k,0) = amrex::max(floor_value, interp);
            }
            out(ic,layout.nlev,0) = amrex::max(floor_value,
                                               interp_linear_at(zt(ic,layout.nlev-2,0),
                                                                      zt(ic,layout.nlev-1,0),
                                                                      in(ic,layout.nlev-2,0),
                                                                      in(ic,layout.nlev-1,0),
                                                                      zi(ic,layout.nlev,0)));
        });
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real center_gap_at_iface (const Array4<const Real>& zt,
                                const Array4<const Real>& zi,
                                const ShocColumnGrid& layout,
                                int ic, int k)
    {
        if (k <= 0) {
            return amrex::max(zt(ic,0,0) - zi(ic,0,0), eps());
        }
        if (k >= layout.nlev) {
            return amrex::max(zi(ic,layout.nlev,0) - zt(ic,layout.nlev-1,0), eps());
        }
        return amrex::max(zt(ic,k,0) - zt(ic,k-1,0), eps());
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real ceiling_damp_from_distance (const ShocRunSettings& opts,
                                  Real ceiling_distance)
    {
        if (opts.taper_zone_depth <= 0.0) {
            return 1.0;
        }

        const Real x = clamp_range(amrex::max(0.0_rt, ceiling_distance) / opts.taper_zone_depth,
                                  0.0_rt, 1.0_rt);
        const Real smooth = x * x * (3.0_rt - 2.0_rt * x);
        return opts.taper_zone_min_weight + (1.0_rt - opts.taper_zone_min_weight) * smooth;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real ceiling_damp_center (const Array4<const Real>& zt,
                         const Array4<const Real>& zi,
                         const ShocColumnGrid& layout,
                         const ShocRunSettings& opts,
                         int ic,
                         int k)
    {
        return ceiling_damp_from_distance(opts, zi(ic,layout.nlev,0) - zt(ic,k,0));
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real ceiling_damp_at_iface (const Array4<const Real>& zi,
                          const ShocColumnGrid& layout,
                          const ShocRunSettings& opts,
                          int ic,
                          int k)
    {
        return ceiling_damp_from_distance(opts, zi(ic,layout.nlev,0) - zi(ic,k,0));
    }

    void enforce_second_moment_edges (ShocColumnFields& col)
    {
        auto liq_pot_temp_moment = col.liq_pot_temp_moment.array();
        auto qtot_moment = col.qtot_moment.array();
        auto qtot_liq_pot_temp_moment = col.qtot_liq_pot_temp_moment.array();
        auto w_liq_pot_temp_moment = col.w_liq_pot_temp_moment.array();
        auto w_qtot_moment = col.w_qtot_moment.array();
        auto uw_cov = col.uw_cov.array();
        auto vw_cov = col.vw_cov.array();
        auto tke_transport_cov = col.tke_transport_cov.array();

        const auto surf_flux_val = col.surf_sensible_flux.const_array();
        const auto latent_view = col.surf_latent_flux.const_array();
        const auto stress_u = col.surf_stress_u.const_array();
        const auto stress_v = col.surf_stress_v.const_array();
        const auto bl_height = col.bl_height.const_array();

        const auto layout = col.layout;
        const Box vertical_index_box(IntVect(0,0,0), IntVect(layout.ncell - 1, 0, 0));
        ParallelFor(vertical_index_box, [=] AMREX_GPU_DEVICE (int ic, int, int) noexcept
        {
            const Real theta_flux_sfc = surf_flux_val(ic,0,0);
            const Real latent_flux_sfc = latent_view(ic,0,0);
            const Real uw_surf_flux = stress_u(ic,0,0);
            const Real vw_surf_flux = stress_v(ic,0,0);
            const Real ustar_squared = std::sqrt(uw_surf_flux * uw_surf_flux + vw_surf_flux * vw_surf_flux);
            const Real mixed_layer_depth = amrex::max(0.0_rt, bl_height(ic,0,0));
            const Real conv_vel = (theta_flux_sfc > 0.0_rt)
                ? std::cbrt((GRAVITY_ACCEL / shoc_reference_temp()) * theta_flux_sfc * mixed_layer_depth)
                : 0.0_rt;
            const Real uf = amrex::max(shoc_min_ustar(),
                                       std::sqrt(ustar_squared + 0.3_rt * conv_vel * conv_vel));
            const Real theta_flux_scaled = theta_flux_sfc / uf;
            const Real latent_flux_scaled = latent_flux_sfc / uf;
            const Real turb_energy_scale = amrex::max(std::sqrt(ustar_squared), shoc_min_ustar());

            liq_pot_temp_moment(ic,0,0) = 0.72_rt * theta_flux_scaled * theta_flux_scaled;
            qtot_moment(ic,0,0) = 0.72_rt * latent_flux_scaled * latent_flux_scaled;
            qtot_liq_pot_temp_moment(ic,0,0) = 0.36_rt * theta_flux_scaled * latent_flux_scaled;
            w_liq_pot_temp_moment(ic,0,0) = theta_flux_sfc;
            w_qtot_moment(ic,0,0) = latent_flux_sfc;
            uw_cov(ic,0,0) = uw_surf_flux;
            vw_cov(ic,0,0) = vw_surf_flux;
            tke_transport_cov(ic,0,0) = turb_energy_scale * turb_energy_scale * turb_energy_scale;

            const int top_idx = layout.nlev;
            liq_pot_temp_moment(ic,top_idx,0) = 0.0_rt;
            qtot_moment(ic,top_idx,0) = 0.0_rt;
            qtot_liq_pot_temp_moment(ic,top_idx,0) = 0.0_rt;
            w_liq_pot_temp_moment(ic,layout.nlev,0) = 0.0_rt;
            w_qtot_moment(ic,layout.nlev,0) = 0.0_rt;
            uw_cov(ic,layout.nlev,0) = 0.0_rt;
            vw_cov(ic,layout.nlev,0) = 0.0_rt;
            tke_transport_cov(ic,layout.nlev,0) = 0.0_rt;
        });
    }

    void apply_ceiling_damp_to_second_moments (ShocColumnFields& col,
                                            const ShocRunSettings& opts)
    {
        if (opts.taper_zone_depth <= 0.0) {
            return;
        }

        auto liq_pot_temp_moment = col.liq_pot_temp_moment.array();
        auto qtot_moment = col.qtot_moment.array();
        auto qtot_liq_pot_temp_moment = col.qtot_liq_pot_temp_moment.array();
        auto w_liq_pot_temp_moment = col.w_liq_pot_temp_moment.array();
        auto w_qtot_moment = col.w_qtot_moment.array();
        auto uw_cov = col.uw_cov.array();
        auto vw_cov = col.vw_cov.array();
        auto tke_transport_cov = col.tke_transport_cov.array();
        auto w_moment = col.w_moment.array();

        const auto zt = col.zt.const_array();
        const auto zi = col.zi.const_array();
        const auto layout = col.layout;
        const Box vertical_index_box(IntVect(0,0,0), IntVect(layout.ncell - 1, 0, 0));
        ParallelFor(vertical_index_box, [=] AMREX_GPU_DEVICE (int ic, int, int) noexcept
        {
            for (int k = 0; k < layout.nlev; ++k) {
                w_moment(ic,k,0) *= ceiling_damp_center(zt, zi, layout, opts, ic, k);
            }
            for (int k = 0; k <= layout.nlev; ++k) {
                const Real factor = ceiling_damp_at_iface(zi, layout, opts, ic, k);
                liq_pot_temp_moment(ic,k,0) *= factor;
                qtot_moment(ic,k,0) *= factor;
                qtot_liq_pot_temp_moment(ic,k,0) *= factor;
                w_liq_pot_temp_moment(ic,k,0) *= factor;
                w_qtot_moment(ic,k,0) *= factor;
                uw_cov(ic,k,0) *= factor;
                vw_cov(ic,k,0) *= factor;
                tke_transport_cov(ic,k,0) *= factor;
            }
        });
    }

    void apply_ceiling_damp_to_third_moments (ShocColumnFields& col,
                                           const ShocRunSettings& opts)
    {
        if (opts.taper_zone_depth <= 0.0) {
            return;
        }

        auto w3 = col.w3.array();
        const auto zi = col.zi.const_array();
        const auto layout = col.layout;
        const Box vertical_index_box(IntVect(0,0,0), IntVect(layout.ncell - 1, 0, 0));
        ParallelFor(vertical_index_box, [=] AMREX_GPU_DEVICE (int ic, int, int) noexcept
        {
            for (int k = 0; k <= layout.nlev; ++k) {
                w3(ic,k,0) *= ceiling_damp_at_iface(zi, layout, opts, ic, k);
            }
        });
    }
}
using namespace atmsim_detail_ShocMoments;

void
ShocMomentStats::compute_covariance (const ShocColumnFields& col,
                                Real tune_factor,
                                const FArrayBox& isotropy_iface,
                                const FArrayBox& tkh_iface,
                                const FArrayBox& field_a,
                                const FArrayBox& field_b,
                                FArrayBox& out_field)
{
    auto out = out_field.array();
    const auto iso = isotropy_iface.const_array();
    const auto tkh = tkh_iface.const_array();
    const auto v1 = field_a.const_array();
    const auto v2 = field_b.const_array();
    const auto zt = col.zt.const_array();
    const auto zi = col.zi.const_array();
    const auto layout = col.layout;
    const Box vertical_index_box(IntVect(0,0,0), IntVect(layout.ncell - 1, 0, 0));
    ParallelFor(vertical_index_box, [=] AMREX_GPU_DEVICE (int ic, int, int) noexcept
    {
        for (int k = 1; k < layout.nlev; ++k) {
            const Real dz_iface = center_gap_at_iface(zt, zi, layout, ic, k);
            const Real inv_layer_depth_sq = 1.0_rt / (dz_iface * dz_iface);
            out(ic,k,0) = tune_factor * (iso(ic,k,0) * tkh(ic,k,0)) * inv_layer_depth_sq *
                          (v1(ic,k-1,0) - v1(ic,k,0)) * (v2(ic,k-1,0) - v2(ic,k,0));
        }
    });
}

void
ShocMomentStats::compute_vert_flux (const ShocColumnFields& col,
                            const FArrayBox& tkh_iface,
                            const FArrayBox& in_field,
                            FArrayBox& vert_flux)
{
    auto out = vert_flux.array();
    const auto tkh = tkh_iface.const_array();
    const auto v = in_field.const_array();
    const auto zt = col.zt.const_array();
    const auto zi = col.zi.const_array();
    const auto layout = col.layout;
    const Box vertical_index_box(IntVect(0,0,0), IntVect(layout.ncell - 1, 0, 0));
    ParallelFor(vertical_index_box, [=] AMREX_GPU_DEVICE (int ic, int, int) noexcept
    {
        for (int k = 1; k < layout.nlev; ++k) {
            const Real dz_iface = center_gap_at_iface(zt, zi, layout, ic, k);
            out(ic,k,0) = -(tkh(ic,k,0) / dz_iface) * (v(ic,k,0) - v(ic,k-1,0));
        }
    });
}

void
ShocMomentStats::evaluate_second_moments (ShocColumnFields& col,
                                      const ShocRunSettings& opts)
{
    FArrayBox isotropy_iface, tkh_iface, tk_iface;
    const Box level_edge_box(IntVect(0,0,0), IntVect(col.layout.ncell - 1, col.layout.nlev, 0));
    isotropy_iface.resize(level_edge_box, 1, The_Async_Arena());
    tkh_iface.resize(level_edge_box, 1, The_Async_Arena());
    tk_iface.resize(level_edge_box, 1, The_Async_Arena());

    linear_cc_to_iface(col, col.isotropy_ratio, isotropy_iface, 0.0);
    linear_cc_to_iface(col, col.tkh, tkh_iface, 0.0);
    linear_cc_to_iface(col, col.tk, tk_iface, 0.0);

    auto liq_pot_temp_moment = col.liq_pot_temp_moment.array();
    auto qtot_moment = col.qtot_moment.array();
    auto qtot_liq_pot_temp_moment = col.qtot_liq_pot_temp_moment.array();
    auto w_moment = col.w_moment.array();

    const auto tke = col.tke.const_array();
    const auto layout = col.layout;
    const Box vertical_index_box(IntVect(0,0,0), IntVect(layout.ncell - 1, 0, 0));
    ParallelFor(vertical_index_box, [=] AMREX_GPU_DEVICE (int ic, int, int) noexcept
    {
        for (int k = 0; k < layout.nlev; ++k) {
            w_moment(ic,k,0) = opts.shoc_order15_tke ? 0.0_rt : opts.w_var_tune * (2.0_rt / 3.0_rt) * tke(ic,k,0);
        }
    });

    if (opts.shoc_order15_tke) {
        ParallelFor(vertical_index_box, [=] AMREX_GPU_DEVICE (int ic, int, int) noexcept
        {
            for (int k = 0; k <= layout.nlev; ++k) {
                liq_pot_temp_moment(ic,k,0) = 0.0_rt;
                qtot_moment(ic,k,0) = 0.0_rt;
                qtot_liq_pot_temp_moment(ic,k,0) = 0.0_rt;
            }
        });
    } else {
        compute_covariance(col, opts.thl_var_tune, isotropy_iface, tkh_iface, col.liq_pot_temp, col.liq_pot_temp, col.liq_pot_temp_moment);
        compute_covariance(col, opts.qw_var_tune, isotropy_iface, tkh_iface, col.qw, col.qw, col.qtot_moment);
        compute_covariance(col, opts.qw_thl_cov_tune, isotropy_iface, tkh_iface, col.liq_pot_temp, col.qw, col.qtot_liq_pot_temp_moment);
    }

    compute_vert_flux(col, tkh_iface, col.liq_pot_temp, col.w_liq_pot_temp_moment);
    compute_vert_flux(col, tkh_iface, col.qw, col.w_qtot_moment);
    compute_vert_flux(col, tkh_iface, col.tke, col.tke_transport_cov);
    compute_vert_flux(col, tk_iface, col.u, col.uw_cov);
    compute_vert_flux(col, tk_iface, col.v, col.vw_cov);

    enforce_second_moment_edges(col);
    apply_ceiling_damp_to_second_moments(col, opts);
}

void
ShocMomentStats::bound_third_moment (const ShocColumnFields& col,
                                 const FArrayBox& w_sec_iface,
                                 FArrayBox& skew_fab)
{
    auto w3 = skew_fab.array();
    const auto w_var_arr = w_sec_iface.const_array();

    const auto layout = col.layout;
    const Box vertical_index_box(IntVect(0,0,0), IntVect(layout.ncell - 1, 0, 0));
    ParallelFor(vertical_index_box, [=] AMREX_GPU_DEVICE (int ic, int, int) noexcept
    {
        for (int k = 0; k <= layout.nlev; ++k) {
            const Real w_var_cube = w_var_arr(ic,k,0) * w_var_arr(ic,k,0) * w_var_arr(ic,k,0);
            const Real skew_limit = shoc_skew_clip_factor() * std::sqrt(amrex::max(0.0_rt, 2.0_rt * w_var_cube));
            if (amrex::Math::abs(w3(ic,k,0)) > skew_limit) {
                w3(ic,k,0) = std::copysign(skew_limit, w3(ic,k,0));
            }
        }
    });
}

void
ShocMomentStats::evaluate_third_moments (ShocColumnFields& col,
                                     const ShocRunSettings& opts)
{
    FArrayBox isotropy_iface, buoy_freq_zi, w_sec_iface, theta_liq_zi;
    const Box level_edge_box(IntVect(0,0,0), IntVect(col.layout.ncell - 1, col.layout.nlev, 0));
    isotropy_iface.resize(level_edge_box, 1, The_Async_Arena());
    buoy_freq_zi.resize(level_edge_box, 1, The_Async_Arena());
    w_sec_iface.resize(level_edge_box, 1, The_Async_Arena());
    theta_liq_zi.resize(level_edge_box, 1, The_Async_Arena());

    linear_cc_to_iface(col, col.isotropy_ratio, isotropy_iface, 0.0);
    linear_cc_to_iface(col, col.stability_freq, buoy_freq_zi, shoc_neg_sentinel());
    linear_cc_to_iface(col, col.w_moment, w_sec_iface, (2.0_rt / 3.0_rt) * shoc_min_turb_energy());
    linear_cc_to_iface(col, col.liq_pot_temp, theta_liq_zi, 0.0);

    auto w3 = col.w3.array();
    const auto w_moment = col.w_moment.const_array();
    const auto liq_pot_temp_moment = col.liq_pot_temp_moment.const_array();
    const auto w_liq_pot_temp_moment = col.w_liq_pot_temp_moment.const_array();
    const auto tke = col.tke.const_array();
    const auto dz = col.dz.const_array();
    const auto iso_coef_i = isotropy_iface.const_array();
    const auto buoy_freq_i = buoy_freq_zi.const_array();
    const auto w_var_i = w_sec_iface.const_array();
    const auto theta_liq_i = theta_liq_zi.const_array();
    const auto zt = col.zt.const_array();
    const auto zi = col.zi.const_array();
    const auto layout = col.layout;
    const Box vertical_index_box(IntVect(0,0,0), IntVect(layout.ncell - 1, 0, 0));
    ParallelFor(vertical_index_box, [=] AMREX_GPU_DEVICE (int ic, int, int) noexcept
    {
        w3(ic,0,0) = 0.0_rt;
        w3(ic,layout.nlev,0) = 0.0_rt;

        for (int k = 1; k < layout.nlev; ++k) {
            if (opts.shoc_order15_tke) {
                w3(ic,k,0) = 0.0_rt;
                continue;
            }

            const Real dz_center_k = amrex::max(dz(ic,k,0), eps());
            const Real dz_center_km1 = amrex::max(dz(ic,k-1,0), eps());
            const Real dz_iface = center_gap_at_iface(zt, zi, layout, ic, k);
            const Real inv_dz_iface = 1.0_rt / dz_iface;
            const Real inv_dz_pair = 1.0_rt / (dz_center_k + dz_center_km1);
            const Real iso = iso_coef_i(ic,k,0);
            const Real iso_coef_sq = iso * iso;
            const Real sgs_buoy_term = iso_coef_sq * buoy_freq_i(ic,k,0);
            const Real buoy_coef = GRAVITY_ACCEL / amrex::max(theta_liq_i(ic,k,0), eps());

            const Real theta_var_diff = liq_pot_temp_moment(ic,amrex::min(k+1, layout.nlev),0) - liq_pot_temp_moment(ic,k-1,0);
            const Real theta_flux_diff = w_liq_pot_temp_moment(ic,amrex::min(k+1, layout.nlev),0) - w_liq_pot_temp_moment(ic,k-1,0);
            const Real w_var_diff = w_moment(ic,k,0) - w_moment(ic,k-1,0);
            const Real turb_energy_diff = tke(ic,k,0) - tke(ic,k-1,0);

            const Real c = opts.third_moment_coef;
            const Real a0 = (0.52_rt / (c * c)) / amrex::max(c - 2.0_rt, eps());
            const Real a1 = 0.87_rt / (c * c);
            const Real a2 = 0.5_rt / c;
            const Real a3 = 0.6_rt / (c * amrex::max(c - 2.0_rt, eps()));
            const Real a4 = 2.4_rt / (3.0_rt * c + 5.0_rt);
            const Real a5 = 0.6_rt / (c * (3.0_rt + 5.0_rt * c));
            const Real buoy_coef_sq = buoy_coef * buoy_coef;
            const Real buoy_coef_cu = buoy_coef_sq * buoy_coef;
            const Real iso_coef_cu = iso_coef_sq * iso;

            const Real f0 = inv_dz_pair * buoy_coef_cu * iso_coef_sq * iso_coef_sq *
                            w_liq_pot_temp_moment(ic,k,0) * theta_var_diff;
            const Real f1 = inv_dz_pair * buoy_coef_sq * iso_coef_cu *
                            (w_liq_pot_temp_moment(ic,k,0) * theta_flux_diff +
                            0.5_rt * w_var_i(ic,k,0) * theta_var_diff);
            const Real f2 = inv_dz_iface * buoy_coef * iso_coef_sq * w_liq_pot_temp_moment(ic,k,0) * w_var_diff +
                            2.0_rt * inv_dz_pair * buoy_coef * iso_coef_sq * w_var_i(ic,k,0) * theta_flux_diff;
            const Real f3 = inv_dz_pair * buoy_coef * iso_coef_sq * w_var_i(ic,k,0) * theta_flux_diff +
                            inv_dz_iface * buoy_coef * iso_coef_sq * (w_liq_pot_temp_moment(ic,k,0) * turb_energy_diff);
            const Real f4 = inv_dz_iface * iso * w_var_i(ic,k,0) * (w_var_diff + turb_energy_diff);
            const Real f5 = inv_dz_iface * iso * w_var_i(ic,k,0) * w_var_diff;

            const Real lead_denom = sign_safe_divisor(1.0_rt - (a1 + a3) * sgs_buoy_term);
            const Real closure_wgt0 = a4 / sign_safe_divisor(1.0_rt - a5 * sgs_buoy_term);
            const Real closure_wgt1 = closure_wgt0 / (2.0_rt * c);
            const Real closure_wgt2 = closure_wgt1 * f3 + 1.25_rt * closure_wgt0 * f4;
            const Real x0 = (a2 * sgs_buoy_term * (1.0_rt - a3 * sgs_buoy_term)) / lead_denom;
            const Real y0 = (2.0_rt * a2 * sgs_buoy_term * x0) / sign_safe_divisor(1.0_rt - a3 * sgs_buoy_term);
            const Real x1 = (a0 * f0 + a1 * f1 + a2 * (1.0_rt - a3 * sgs_buoy_term) * f2) / lead_denom;
            const Real y1 = (2.0_rt * a2 * (sgs_buoy_term * x1 + (a0 / amrex::max(a1, eps())) * f0 + f1)) /
                            sign_safe_divisor(1.0_rt - a3 * sgs_buoy_term);
            const Real aa0 = closure_wgt0 * x0 + closure_wgt1 * y0;
            const Real aa1 = closure_wgt0 * x1 + closure_wgt1 * y1 + closure_wgt2;

            const Real denom = sign_safe_divisor(c - 1.2_rt * x0 + aa0);
            Real skew_val = (aa1 - 1.2_rt * x1 - 1.5_rt * f5) / denom;
            w3(ic,k,0) = skew_val;
        }
    });

    bound_third_moment(col, w_sec_iface, col.w3);
    apply_ceiling_damp_to_third_moments(col, opts);
}

void
ShocMomentStats::evaluate_all_moments (ShocColumnFields& col,
                               const ShocRunSettings& opts)
{
    evaluate_second_moments(col, opts);
    evaluate_third_moments(col, opts);
}
