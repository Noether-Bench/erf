#include "ATMSIM_ShocTurbEnergy.H"

#include "AtmSim_Constants.H"
#include "ATMSIM_ShocGpuUtils.H"

#include <algorithm>
#include <cmath>

using namespace amrex;

namespace atmsim_detail_ShocTurbEnergy {
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_reference_temp () noexcept { return 300.0_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_min_turb_energy () noexcept { return 4.0e-4_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_max_turb_energy () noexcept { return 50.0_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_isotropy_cap () noexcept { return 2.0e4_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_abs_temp_limit () noexcept { return 182.0_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_pbl_transition_depth () noexcept { return 200.0_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_stable_heat_coef () noexcept { return 0.1_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_stable_mom_coef () noexcept { return 0.1_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_shear_coef () noexcept { return 0.1_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_mix_scale_coef () noexcept { return 0.15_rt; }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real shoc_dissip_base () noexcept
    {
        return (shoc_shear_coef() * shoc_shear_coef() * shoc_shear_coef()) /
               ((shoc_mix_scale_coef() * shoc_mix_scale_coef()) * (shoc_mix_scale_coef() * shoc_mix_scale_coef()));
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real shoc_dissip_coef () noexcept
    {
        return (shoc_dissip_base() / 0.7_rt) * 0.19_rt + (shoc_dissip_base() / 0.7_rt) * 0.51_rt;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_tropopause_pressure () noexcept { return 8.0e4_rt; }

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

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real upper_taper_weight (const Array4<const Real>& zt,
                           const Array4<const Real>& zi,
                           const ShocColumnGrid& layout,
                           const ShocRunSettings& opts,
                           int ic, int k)
    {
        if (opts.taper_zone_depth <= 0.0) {
            return 1.0;
        }

        const Real ztop_val = zi(ic,layout.nlev,0);
        const Real ceiling_distance = amrex::max(0.0_rt, ztop_val - zt(ic,k,0));
        const Real x = clamp_range(ceiling_distance / opts.taper_zone_depth, 0.0_rt, 1.0_rt);
        const Real smooth = x * x * (3.0_rt - 2.0_rt * x);
        return opts.taper_zone_min_weight + (1.0_rt - opts.taper_zone_min_weight) * smooth;
    }

    void half_to_full_levels (const ShocColumnFields& col,
                                  const FArrayBox& half_level_in,
                                  FArrayBox& cell_center_out,
                                  Real floor_value)
    {
        const auto zt = col.zt.const_array();
        const auto zi = col.zi.const_array();
        const auto in = half_level_in.const_array();
        auto out = cell_center_out.array();
        const auto layout = col.layout;
        const Box vertical_index_box(IntVect(0,0,0), IntVect(layout.ncell - 1, 0, 0));

        ParallelFor(vertical_index_box, [=] AMREX_GPU_DEVICE (int ic, int, int) noexcept
        {
            for (int k = 0; k < layout.nlev; ++k) {
                const Real interp = interp_linear_at(zi(ic,k,0), zi(ic,k+1,0),
                                                           in(ic,k,0), in(ic,k+1,0),
                                                           zt(ic,k,0));
                out(ic,k,0) = amrex::max(floor_value, interp);
            }
        });
    }
}
using namespace atmsim_detail_ShocTurbEnergy;

void
ShocTurbEnergy::evaluate_shear_source (const ShocColumnFields& col,
                                   FArrayBox& shear_source_iface)
{
    const Box level_edge_box(IntVect(0,0,0), IntVect(col.layout.ncell - 1, col.layout.nlev, 0));
    shear_source_iface.resize(level_edge_box, 1, The_Async_Arena());
    shear_source_iface.template setVal<amrex::RunOn::Device>(0.0);

    auto shear_source = shear_source_iface.array();
    const auto u = col.u.const_array();
    const auto v = col.v.const_array();
    const auto zt = col.zt.const_array();
    const auto zi = col.zi.const_array();
    const auto layout = col.layout;
    const Box vertical_index_box(IntVect(0,0,0), IntVect(layout.ncell - 1, 0, 0));

    ParallelFor(vertical_index_box, [=] AMREX_GPU_DEVICE (int ic, int, int) noexcept
    {
        shear_source(ic,0,0) = 0.0_rt;
        shear_source(ic,layout.nlev,0) = 0.0_rt;
        for (int k = 1; k < layout.nlev; ++k) {
            const Real dz_iface = iface_spacing(zt, zi, layout, ic, k);
            const Real u_grad_z = (u(ic,k-1,0) - u(ic,k,0)) / dz_iface;
            const Real v_grad_z = (v(ic,k-1,0) - v(ic,k,0)) / dz_iface;
            shear_source(ic,k,0) = shoc_shear_coef() * (u_grad_z * u_grad_z + v_grad_z * v_grad_z);
        }
    });
}

void
ShocTurbEnergy::integrate_stability_profile (const ShocColumnFields& col,
                                     Vector<Real>& brunt_int)
{
    brunt_int.assign(col.layout.ncell, 0.0);
    const auto dz = col.dz.const_array();
    const auto mid_pressure = col.mid_pressure.const_array();
    const auto stability_freq = col.stability_freq.const_array();

    for (int ic = 0; ic < col.layout.ncell; ++ic) {
        for (int k = 0; k < col.layout.nlev; ++k) {
            if (mid_pressure(ic,k,0) > shoc_tropopause_pressure()) {
                brunt_int[ic] += dz(ic,k,0) * stability_freq(ic,k,0);
            }
        }
    }
}

void
ShocTurbEnergy::update_energy_and_diffusivity (ShocColumnFields& col,
                                         const ShocRunSettings& opts,
                                         double dt)
{
    AMREX_ALWAYS_ASSERT(dt > 0.0);

    const Box cell_box(IntVect(0,0,0), IntVect(col.layout.ncell - 1, col.layout.nlev - 1, 0));
    FArrayBox shear_source_iface;
    FArrayBox shear_source_centered(cell_box, 1, The_Async_Arena());
    FArrayBox dissipation_fab(cell_box, 1, The_Async_Arena());

    evaluate_shear_source(col, shear_source_iface);
    half_to_full_levels(col, shear_source_iface, shear_source_centered, 0.0);

    auto tke = col.tke.array();
    auto isotropy_ratio = col.isotropy_ratio.array();
    auto tk = col.tk.array();
    auto tkh = col.tkh.array();
    auto tkin_tendency = col.tkin_tendency.array();
    auto shear_production_arr = col.shear_production.array();
    auto buoyancy_production_arr = col.buoyancy_production.array();
    auto dissipation_arr = col.tkin_dissipation.array();

    const auto w_virt_pot_temp_moment = col.w_virt_pot_temp_moment.const_array();
    const auto shoc_mixing_len = col.shoc_mixing_len.const_array();
    const auto stability_freq = col.stability_freq.const_array();
    const auto zt = col.zt.const_array();
    const auto tabs = col.tabs.const_array();
    const auto bl_height = col.bl_height.const_array();
    const auto shear_source = shear_source_centered.const_array();
    auto dissipation_view = dissipation_fab.array();
    const auto dz = col.dz.const_array();
    const auto mid_pressure = col.mid_pressure.const_array();
    const auto zi = col.zi.const_array();
    const auto layout = col.layout;
    const Box vertical_index_box(IntVect(0,0,0), IntVect(layout.ncell - 1, 0, 0));

    ParallelFor(vertical_index_box, [=] AMREX_GPU_DEVICE (int ic, int, int) noexcept
    {
        const Real z_sfc_val = zi(ic,0,0);
        Real brunt_int = 0.0_rt;
        for (int k = 0; k < layout.nlev; ++k) {
            if (mid_pressure(ic,k,0) > shoc_tropopause_pressure()) {
                brunt_int += dz(ic,k,0) * stability_freq(ic,k,0);
            }

            const Real prior_tke = amrex::max(0.0_rt, tke(ic,k,0));
            const Real lagged_heat_diffusivity = tkh(ic,k,0);
            const Real buoyancy_production = opts.shoc_order15_tke
                ? -lagged_heat_diffusivity * stability_freq(ic,k,0)
                : (GRAVITY_ACCEL / shoc_reference_temp()) * w_virt_pot_temp_moment(ic,k,0);
            const Real shear_production = tk(ic,k,0) * shear_source(ic,k,0);
            const Real mix = amrex::max(shoc_mixing_len(ic,k,0), 1.0e-12_rt);
            const Real tke_sink = shoc_dissip_coef() / mix * prior_tke * std::sqrt(prior_tke);
            const Real net_tke_production = opts.signed_tke_source
                ? (shear_production + buoyancy_production)
                : amrex::max(0.0_rt, shear_production + buoyancy_production);
            const Real unclamped_tke = clamp_range(static_cast<Real>(prior_tke + dt * (net_tke_production - tke_sink)),
                                                shoc_min_turb_energy(), shoc_max_turb_energy());
            const Real taper_weight = upper_taper_weight(zt, zi, layout, opts, ic, k);
            const Real updated_tke = clamp_range(shoc_min_turb_energy() +
                                            taper_weight * (unclamped_tke - shoc_min_turb_energy()),
                                            shoc_min_turb_energy(), shoc_max_turb_energy());

            dissipation_view(ic,k,0) = taper_weight * tke_sink;
            shear_production_arr(ic,k,0) = taper_weight * shear_production;
            buoyancy_production_arr(ic,k,0) = taper_weight * buoyancy_production;
            dissipation_arr(ic,k,0) = taper_weight * tke_sink;
            tkin_tendency(ic,k,0) = updated_tke - prior_tke;
            tke(ic,k,0) = updated_tke;
        }

        Real lambda = opts.lambda_lower + ((brunt_int / GRAVITY_ACCEL) - opts.lambda_onset) * opts.lambda_gain;
        lambda = clamp_range(lambda, opts.lambda_lower, opts.lambda_upper);

        for (int k = 0; k < layout.nlev; ++k) {
            const Real tke_sink = amrex::max(dissipation_view(ic,k,0), 1.0e-12_rt);
            const Real dissip_tscale = 2.0_rt * tke(ic,k,0) / tke_sink;
            const Real local_stab_coef = (stability_freq(ic,k,0) <= 0.0_rt) ? 0.0_rt : lambda;
            isotropy_ratio(ic,k,0) = amrex::min(shoc_isotropy_cap(),
                                          dissip_tscale / (1.0_rt + local_stab_coef * stability_freq(ic,k,0) * dissip_tscale * dissip_tscale));

            const Real level_height_agl = sgs_pbl::altitude_above_ground(zt(ic,k,0), z_sfc_val);
            const bool stable_mix_active = (level_height_agl < bl_height(ic,0,0) + shoc_pbl_transition_depth()) &&
                                        (tabs(ic,0,0) < shoc_abs_temp_limit());
            if (stable_mix_active) {
                const Real shear_source_root = std::sqrt(amrex::max(shear_source(ic,k,0), 0.0_rt));
                tkh(ic,k,0) = shoc_stable_heat_coef() * shoc_mixing_len(ic,k,0) * shoc_mixing_len(ic,k,0) * shear_source_root;
                tk(ic,k,0) = shoc_stable_mom_coef() * shoc_mixing_len(ic,k,0) * shoc_mixing_len(ic,k,0) * shear_source_root;
            } else {
                tkh(ic,k,0) = opts.heat_diff_scale * isotropy_ratio(ic,k,0) * tke(ic,k,0);
                tk(ic,k,0) = opts.mom_diff_scale * isotropy_ratio(ic,k,0) * tke(ic,k,0);
            }

            const Real taper_weight = upper_taper_weight(zt, zi, layout, opts, ic, k);
            isotropy_ratio(ic,k,0) *= taper_weight;
            tkh(ic,k,0) = taper_weight * amrex::max(0.0_rt, tkh(ic,k,0));
            tk(ic,k,0) = taper_weight * amrex::max(0.0_rt, tk(ic,k,0));
        }
    });
}
