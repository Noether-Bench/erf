#include "ATMSIM_ShocDistrib.H"

#include "AtmSim_Constants.H"
#include "ATMSIM_SaturationUtils.H"
#include "AtmSim_StateData.H"

#include <AMReX_BLProfiler.H>

#include <algorithm>
#include <cmath>
#include <limits>

using namespace amrex;

namespace atmsim_detail_ShocPDF {
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_thl_floor () noexcept { return 1.0e-2_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_rt_floor () noexcept { return 1.0e-4_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_w_var_floor () noexcept { return 4.0e-4_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_plume_sep_min () noexcept { return 0.0_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_neg_sentinel () noexcept { return -99999999.99_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_reference_temp () noexcept { return 300.0_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_temp_floor () noexcept { return 100.0_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_mode_spread () noexcept { return 0.4_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real shoc_sqrt_mode_gap () noexcept { return 0.77459666924148337704_rt; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE bool shoc_use_thetal_skew () noexcept { return false; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real gauss_norm_const () noexcept { return 0.39894228040143267794_rt; }
#ifdef AMREX_USE_FLOAT
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real eps () { return  Real(1.e-6); }
#else
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real eps () { return Real(1.e-12); }
#endif

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real clamp_to_unit (Real x) { return clamp_range(x, 0.0_rt, 1.0_rt); }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real sign_safe_divisor (Real value, Real floor_mag = eps())
    {
        if (amrex::Math::abs(value) >= floor_mag) {
            return value;
        }
        return std::copysign(floor_mag, value == 0.0_rt ? 1.0_rt : value);
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real interp_linear_at (Real x0, Real x1, Real y0, Real y1, Real x)
    {
        const Real denom = x1 - x0;
        if (amrex::Math::abs(denom) <= eps()) {
            return 0.5_rt * (y0 + y1);
        }
        return y0 + (y1 - y0) * (x - x0) / denom;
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
        const Box cell_box(IntVect(0,0,0), IntVect(layout.ncell - 1, layout.nlev - 1, 0));
        ParallelFor(cell_box, [=] AMREX_GPU_DEVICE (int ic, int k, int) noexcept
        {
            const Real interp = interp_linear_at(zi(ic,k,0), zi(ic,k+1,0),
                                                       in(ic,k,0), in(ic,k+1,0),
                                                       zt(ic,k,0));
            out(ic,k,0) = amrex::max(floor_value, interp);
        });
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    void w_plume_params (Real w_cell_mean, Real w_moment, Real w_third,
                        Real& w_third_norm, Real& w_mean_1, Real& w_mean_2,
                        Real& w_var_1, Real& w_var_2, Real& a)
    {
        w_third_norm = 0.0;
        w_mean_1 = w_cell_mean;
        w_mean_2 = w_cell_mean;
        w_var_1 = 0.0;
        w_var_2 = 0.0;
        a = 0.5_rt;

        if (w_moment > shoc_w_var_floor()) {
            const Real w_var_cubed = w_moment * w_moment * w_moment;
            const Real mode_gap = 1.0_rt - shoc_mode_spread();
            const Real mode_gap_cubed = mode_gap * mode_gap * mode_gap;
            const Real w_var_three_halves = std::sqrt(amrex::max(w_var_cubed, 1.0e-18_rt));
            w_third_norm = w_third / w_var_three_halves;
            const Real third_moment_scale = std::sqrt(1.0_rt /
                (4.0_rt * mode_gap_cubed + w_third_norm * w_third_norm));
            a = clamp_range(0.5_rt * (1.0_rt - w_third_norm * third_moment_scale), 0.01_rt, 0.99_rt);
            w_mean_1 = std::sqrt((1.0_rt - a) / a) * shoc_sqrt_mode_gap();
            w_mean_2 = -std::sqrt(a / (1.0_rt - a)) * shoc_sqrt_mode_gap();
            w_var_1 = shoc_mode_spread() * w_moment;
            w_var_2 = shoc_mode_spread() * w_moment;
        }
    }

    struct VerticalVelocityPlumes
    {
        Real w_std_total;
        Real w_mean_1;
        Real w_mean_2;
        Real w_third_norm;
        Real a;
    };

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    void thl_plume_params (Real w_thl_cov, Real thl_std_total,
                         Real thl_sec_moment, Real thl_cell_mean, const VerticalVelocityPlumes& wp,
                         Real& thl_mean_1, Real& thl_mean_2, Real& thl_var_1,
                         Real& thl_var_2, Real& thl_std_1, Real& thl_std_2)
    {
        thl_mean_1 = thl_cell_mean;
        thl_mean_2 = thl_cell_mean;
        thl_var_1 = 0.0;
        thl_var_2 = 0.0;
        thl_std_1 = 0.0;
        thl_std_2 = 0.0;

        if (thl_sec_moment > shoc_thl_floor() * shoc_thl_floor() &&
            amrex::Math::abs(wp.w_mean_2 - wp.w_mean_1) > shoc_plume_sep_min() &&
            wp.w_std_total > 0.0 && thl_std_total > 0.0) {
            const Real corr = clamp_range(w_thl_cov / (wp.w_std_total * thl_std_total), -1.0_rt, 1.0_rt);
            const Real tmp1 = -corr / wp.w_mean_1;
            const Real tmp2 = -corr / wp.w_mean_2;
            const Real slope_gap = amrex::Math::abs(tmp1 - tmp2);
            Real thl_third = 0.0_rt;
            if (shoc_use_thetal_skew()) {
                if (slope_gap > 0.4_rt) {
                    thl_third = 1.2_rt * wp.w_third_norm;
                } else if (slope_gap > 0.2_rt) {
                    thl_third = ((1.2_rt * wp.w_third_norm) / 0.2_rt) * (slope_gap - 0.2_rt);
                }
            }

            thl_var_1 = clamp_range(
                (3.0_rt * tmp1 * (1.0_rt - wp.a * tmp2 * tmp2 - (1.0_rt - wp.a) * tmp1 * tmp1)
                 - (thl_third - wp.a * tmp2 * tmp2 * tmp2 - (1.0_rt - wp.a) * tmp1 * tmp1 * tmp1)) /
                sign_safe_divisor(3.0_rt * wp.a * (tmp1 - tmp2)),
                0.0_rt, 100.0_rt) * thl_sec_moment;

            thl_var_2 = clamp_range(
                (-3.0_rt * tmp2 * (1.0_rt - wp.a * tmp2 * tmp2 - (1.0_rt - wp.a) * tmp1 * tmp1)
                 + (thl_third - wp.a * tmp2 * tmp2 * tmp2 - (1.0_rt - wp.a) * tmp1 * tmp1 * tmp1)) /
                sign_safe_divisor(3.0_rt * (1.0_rt - wp.a) * (tmp1 - tmp2)),
                0.0_rt, 100.0_rt) * thl_sec_moment;

            thl_mean_1 = tmp2 * thl_std_total + thl_cell_mean;
            thl_mean_2 = tmp1 * thl_std_total + thl_cell_mean;
            thl_std_1 = std::sqrt(amrex::max(thl_var_1, 0.0_rt));
            thl_std_2 = std::sqrt(amrex::max(thl_var_2, 0.0_rt));
        }
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    void qw_plume_params (Real w_qw_cov, const VerticalVelocityPlumes& wp, Real qw_std_total,
                        Real qw_sec_mom, Real qw_cell_mean,
                        Real& qw_mean_1, Real& qw_mean_2, Real& qw_var_1, Real& qw_var_2,
                        Real& qw_std_1, Real& qw_std_2)
    {
        qw_mean_1 = qw_cell_mean;
        qw_mean_2 = qw_cell_mean;
        qw_var_1 = 0.0;
        qw_var_2 = 0.0;
        qw_std_1 = 0.0;
        qw_std_2 = 0.0;

        if (qw_sec_mom > shoc_rt_floor() * shoc_rt_floor() &&
            amrex::Math::abs(wp.w_mean_2 - wp.w_mean_1) > shoc_plume_sep_min() &&
            wp.w_std_total > 0.0 && qw_std_total > 0.0) {
            const Real corr = clamp_range(w_qw_cov / (wp.w_std_total * qw_std_total), -1.0_rt, 1.0_rt);
            const Real tmp1 = -corr / wp.w_mean_1;
            const Real tmp2 = -corr / wp.w_mean_2;
            const Real slope_gap = amrex::Math::abs(tmp1 - tmp2);
            Real qw_third = 0.0_rt;
            if (slope_gap > 0.4_rt) {
                qw_third = 1.2_rt * wp.w_third_norm;
            } else if (slope_gap > 0.2_rt) {
                qw_third = ((1.2_rt * wp.w_third_norm) / 0.2_rt) * (slope_gap - 0.2_rt);
            }

            qw_var_1 = clamp_range(
                (3.0_rt * tmp1 * (1.0_rt - wp.a * tmp2 * tmp2 - (1.0_rt - wp.a) * tmp1 * tmp1)
                 - (qw_third - wp.a * tmp2 * tmp2 * tmp2 - (1.0_rt - wp.a) * tmp1 * tmp1 * tmp1)) /
                sign_safe_divisor(3.0_rt * wp.a * (tmp1 - tmp2)),
                0.0_rt, 100.0_rt) * qw_sec_mom;

            qw_var_2 = clamp_range(
                (-3.0_rt * tmp2 * (1.0_rt - wp.a * tmp2 * tmp2 - (1.0_rt - wp.a) * tmp1 * tmp1)
                 + (qw_third - wp.a * tmp2 * tmp2 * tmp2 - (1.0_rt - wp.a) * tmp1 * tmp1 * tmp1)) /
                sign_safe_divisor(3.0_rt * (1.0_rt - wp.a) * (tmp1 - tmp2)),
                0.0_rt, 100.0_rt) * qw_sec_mom;

            qw_mean_1 = tmp2 * qw_std_total + qw_cell_mean;
            qw_mean_2 = tmp1 * qw_std_total + qw_cell_mean;
            qw_std_1 = std::sqrt(amrex::max(qw_var_1, 0.0_rt));
            qw_std_2 = std::sqrt(amrex::max(qw_var_2, 0.0_rt));
        }
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real plume_qwthl_corr (Real qw_std_1, Real thl_std_1, Real a,
                              Real qw_std_2, Real thl_std_2,
                              Real qw_thl_cov, Real qw_mean_1, Real qw_cell_mean,
                              Real thl_mean_1, Real thl_cell_mean,
                              Real qw_mean_2, Real thl_mean_2)
    {
        const Real denom = a * qw_std_1 * thl_std_1 + (1.0_rt - a) * qw_std_2 * thl_std_2;
        if (amrex::Math::abs(denom) <= 1.0e-18_rt) {
            return 0.0_rt;
        }
        return clamp_range((qw_thl_cov
                          - a * (qw_mean_1 - qw_cell_mean) * (thl_mean_1 - thl_cell_mean)
                          - (1.0_rt - a) * (qw_mean_2 - qw_cell_mean) * (thl_mean_2 - thl_cell_mean)) / denom,
                          -1.0_rt, 1.0_rt);
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real temp_from_thetal (Real thetal_in, Real pval)
    {
        const Real ref_pressure_ratio = p_0 / amrex::max(pval, eps());
        return thetal_in / std::exp(dry_r_over_spheat * std::log(ref_pressure_ratio));
    }

    struct SaturationSlope {
        Real qs;
        Real beta;
    };

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    SaturationSlope sat_qs_and_slope (Real temp, Real pval, SaturationFormula saturation_formula)
    {
        Real qs = 0.0_rt;
        atmsim_satq_water(temp, 0.01_rt * pval, qs, saturation_formula);
        qs = amrex::max(0.0_rt, qs);
        const Real beta = (R_d / R_v) * (L_v / (R_d * temp)) * (L_v / (dry_spheat * temp));
        return {qs, beta};
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    void saturation_excess_terms (Real qw1, Real qs, Real beta, Real pval,
                          Real thl_var_comp, Real qw2, Real thl_std_comp, Real qw_std_comp,
                          Real qw_thl_corr, Real& s, Real& excess_std, Real& qn, Real& pdf_cloud_frac)
    {
        const Real sat_adjust_denom = 1.0_rt + beta * qs;
        const Real ref_pressure_ratio = pval / p_0;
        const Real pres_ratio_pow = std::exp(dry_r_over_spheat * std::log(ref_pressure_ratio));
        const Real thl_coef = ((1.0_rt + beta * qw1) / (sat_adjust_denom * sat_adjust_denom))
                        * (dry_spheat / L_v) * beta * qs * pres_ratio_pow;
        const Real cqt = 1.0_rt / (1.0_rt + beta * qs);
        const Real variance = thl_coef * thl_coef * thl_var_comp
                            + cqt * cqt * qw2
                            - 2.0_rt * thl_coef * thl_std_comp * cqt * qw_std_comp * qw_thl_corr;
        excess_std = std::sqrt(amrex::max(0.0_rt, variance));
        s = qw1 - qs * ((1.0_rt + beta * qw1) / (1.0_rt + beta * qs));

        pdf_cloud_frac = 0.0_rt;
        qn = 0.0_rt;
        if (excess_std > std::sqrt(std::numeric_limits<Real>::min()) * 100.0_rt) {
            pdf_cloud_frac = 0.5_rt * (1.0_rt + std::erf(s / (std::sqrt(2.0_rt) * excess_std)));
            if (pdf_cloud_frac != 0.0_rt) {
                qn = s * pdf_cloud_frac + excess_std * gauss_norm_const() * std::exp(-0.5_rt * (s / excess_std) * (s / excess_std));
            }
        } else if (s > 0.0_rt) {
            pdf_cloud_frac = 1.0_rt;
            qn = s;
        }

        if (qn <= 0.0_rt) {
            pdf_cloud_frac = 0.0_rt;
            qn = 0.0_rt;
        }
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real virtual_buoyancy_flux (Real w_thl_cov, Real w_qw_cov, Real pval, Real w_ql_flux)
    {
        const Real rd_rv_ratio = R_d / R_v;
        const Real ref_pressure_ratio = p_0 / amrex::max(pval, eps());
        const Real pres_ratio_pow = std::exp(dry_r_over_spheat * std::log(ref_pressure_ratio));
        return w_thl_cov
                 + ((1.0_rt - rd_rv_ratio) / rd_rv_ratio) * shoc_reference_temp() * w_qw_cov
             + ((L_v / dry_spheat) * pres_ratio_pow
                     - (1.0_rt / rd_rv_ratio) * shoc_reference_temp()) * w_ql_flux;
    }
}
using namespace atmsim_detail_ShocPDF;

void
ShocDistrib::diagnose_distribution (ShocColumnFields& col,
                       const ShocRunSettings& opts,
                       double implicit_timestep)
{
    FArrayBox w_third_zt, thl_var_zt, qw_var_zt, w_thl_cov_zt, w_qw_cov_zt, qw_thl_cov_zt;
    const auto layout = col.layout;
    const Box cell_box(IntVect(0,0,0), IntVect(layout.ncell - 1, layout.nlev - 1, 0));
    w_third_zt.resize(cell_box, 1, The_Async_Arena());
    thl_var_zt.resize(cell_box, 1, The_Async_Arena());
    qw_var_zt.resize(cell_box, 1, The_Async_Arena());
    w_thl_cov_zt.resize(cell_box, 1, The_Async_Arena());
    w_qw_cov_zt.resize(cell_box, 1, The_Async_Arena());
    qw_thl_cov_zt.resize(cell_box, 1, The_Async_Arena());

    {
        BL_PROFILE("LEGACY_CLOSURE_PBL::advance::pdf::interpolate");
        half_to_full_levels(col, col.w3, w_third_zt, shoc_neg_sentinel());
        half_to_full_levels(col, col.liq_pot_temp_moment, thl_var_zt, 0.0_rt);
        half_to_full_levels(col, col.qtot_moment, qw_var_zt, 0.0_rt);
        half_to_full_levels(col, col.w_liq_pot_temp_moment, w_thl_cov_zt, shoc_neg_sentinel());
        half_to_full_levels(col, col.w_qtot_moment, w_qw_cov_zt, shoc_neg_sentinel());
        half_to_full_levels(col, col.qtot_liq_pot_temp_moment, qw_thl_cov_zt, shoc_neg_sentinel());
    }

    auto shoc_cloud_frac = col.shoc_cloud_frac.array();
    auto shoc_condensate = col.shoc_condensate.array();
    auto shoc_condensate_var = col.shoc_condensate_var.array();
    auto shoc_condensation = col.shoc_condensation.array();
    auto condensate_evap = col.condensate_evap.array();
    auto w_condensate_moment = col.w_condensate_moment.array();
    auto w_virt_pot_temp_moment = col.w_virt_pot_temp_moment.array();

    const auto liq_pot_temp = col.liq_pot_temp.const_array();
    const auto qw = col.qw.const_array();
    const auto w_wind_view = col.w.const_array();
    const auto mid_pressure = col.mid_pressure.const_array();
    const auto liq_pot_temp_moment = thl_var_zt.const_array();
    const auto qtot_moment = qw_var_zt.const_array();
    const auto qtot_liq_pot_temp_moment = qw_thl_cov_zt.const_array();
    const auto w_liq_pot_temp_moment = w_thl_cov_zt.const_array();
    const auto w_qtot_moment = w_qw_cov_zt.const_array();
    const auto w_moment = col.w_moment.const_array();
    const auto w3 = w_third_zt.const_array();

    {
        BL_PROFILE("LEGACY_CLOSURE_PBL::advance::pdf::main_kernel");
        const SaturationFormula saturation_formula = SolverSettings::saturation_scheme;
        ParallelFor(cell_box, [=] AMREX_GPU_DEVICE (int ic, int k, int) noexcept
        {
            const Real thl_cell_mean = liq_pot_temp(ic,k,0);
            const Real qw_cell_mean = qw(ic,k,0);
            const Real w_cell_mean = w_wind_view(ic,k,0);
            const Real w_var = amrex::max(w_moment(ic,k,0), 0.0_rt);
            const Real w_std_total = std::sqrt(w_var);
            const Real thl_std_total = amrex::max(shoc_thl_floor(), std::sqrt(amrex::max(liq_pot_temp_moment(ic,k,0), 0.0_rt)));
            const Real qw_std_total = amrex::max(shoc_rt_floor(), std::sqrt(amrex::max(qtot_moment(ic,k,0), 0.0_rt)));

            Real w_third_norm = 0.0, w_mean_1 = w_cell_mean, w_mean_2 = w_cell_mean, w_var_1 = 0.0, w_var_2 = 0.0, a = 0.5;
            w_plume_params(w_cell_mean, w_var, w3(ic,k,0), w_third_norm, w_mean_1, w_mean_2, w_var_1, w_var_2, a);

            const VerticalVelocityPlumes w_plumes{w_std_total, w_mean_1, w_mean_2, w_third_norm, a};

            Real thl_mean_1 = thl_cell_mean, thl_mean_2 = thl_cell_mean, thl_var_1 = 0.0, thl_var_2 = 0.0;
            Real thl_std_1 = 0.0, thl_std_2 = 0.0;
            thl_plume_params(w_liq_pot_temp_moment(ic,k,0), thl_std_total, amrex::max(liq_pot_temp_moment(ic,k,0), 0.0_rt),
                           thl_cell_mean, w_plumes,
                           thl_mean_1, thl_mean_2, thl_var_1, thl_var_2, thl_std_1, thl_std_2);

            Real qw_mean_1 = qw_cell_mean, qw_mean_2 = qw_cell_mean, qw_var_1 = 0.0, qw_var_2 = 0.0;
            Real qw_std_1 = 0.0, qw_std_2 = 0.0;
            qw_plume_params(w_qtot_moment(ic,k,0), w_plumes, qw_std_total, amrex::max(qtot_moment(ic,k,0), 0.0_rt),
                          qw_cell_mean,
                          qw_mean_1, qw_mean_2, qw_var_1, qw_var_2, qw_std_1, qw_std_2);

            w_mean_1 = w_mean_1 * w_std_total + w_cell_mean;
            w_mean_2 = w_mean_2 * w_std_total + w_cell_mean;

            const Real qw_thl_corr_1 = plume_qwthl_corr(qw_std_1, thl_std_1, a,
                                                       qw_std_2, thl_std_2,
                                                       qtot_liq_pot_temp_moment(ic,k,0), qw_mean_1, qw_cell_mean,
                                                       thl_mean_1, thl_cell_mean, qw_mean_2, thl_mean_2);

            Real temp_mean_1 = amrex::max(shoc_temp_floor(), temp_from_thetal(thl_mean_1, mid_pressure(ic,k,0)));
            Real temp_mean_2 = amrex::max(shoc_temp_floor(), temp_from_thetal(thl_mean_2, mid_pressure(ic,k,0)));
            const auto [qs1, qs_slope_1] = sat_qs_and_slope(temp_mean_1, mid_pressure(ic,k,0), saturation_formula);
            const auto [qs2, qs_slope_2] = sat_qs_and_slope(temp_mean_2, mid_pressure(ic,k,0), saturation_formula);

            Real s1 = 0.0_rt, excess_std_1 = 0.0_rt, qn1 = 0.0_rt, c1 = 0.0_rt;
            Real s2 = 0.0_rt, excess_std_2 = 0.0_rt, qn2 = 0.0_rt, c2 = 0.0_rt;
            saturation_excess_terms(qw_mean_1, qs1, qs_slope_1, mid_pressure(ic,k,0), thl_var_1, qw_var_1,
                            thl_std_1, qw_std_1, qw_thl_corr_1, s1, excess_std_1, qn1, c1);

            if (qw_mean_1 == qw_mean_2 && thl_var_1 == thl_var_2 && qs1 == qs2) {
                s2 = s1;
                excess_std_2 = excess_std_1;
                qn2 = qn1;
                c2 = c1;
            } else {
                saturation_excess_terms(qw_mean_2, qs2, qs_slope_2, mid_pressure(ic,k,0), thl_var_2, qw_var_2,
                                thl_std_2, qw_std_2, qw_thl_corr_1, s2, excess_std_2, qn2, c2);
            }

            const Real ql1 = amrex::min(qn1, qw_mean_1);
            const Real ql2 = amrex::min(qn2, qw_mean_2);
            const Real ql_before = shoc_condensate(ic,k,0);
            const Real mix_cloud_frac = amrex::min(1.0_rt, a * c1 + (1.0_rt - a) * c2);
            const Real ql = amrex::max(0.0_rt, a * ql1 + (1.0_rt - a) * ql2);
            const Real ql_variance = amrex::max(0.0_rt, a * (s1 * ql1 + c1 * excess_std_1 * excess_std_1)
                                               + (1.0_rt - a) * (s2 * ql2 + c2 * excess_std_2 * excess_std_2)
                                               - ql * ql);
            const Real w_ql_flux = a * ((w_mean_1 - w_cell_mean) * ql1) + (1.0_rt - a) * ((w_mean_2 - w_cell_mean) * ql2);

            shoc_cloud_frac(ic,k,0) = clamp_to_unit(mix_cloud_frac);
            shoc_condensate(ic,k,0) = ql;
            shoc_condensate_var(ic,k,0) = ql_variance;
            w_condensate_moment(ic,k,0) = w_ql_flux;
            w_virt_pot_temp_moment(ic,k,0) = virtual_buoyancy_flux(w_liq_pot_temp_moment(ic,k,0), w_qtot_moment(ic,k,0),
                                                     mid_pressure(ic,k,0), w_ql_flux);

            if (opts.extra_diag_outputs) {
                const Real dt = static_cast<Real>(implicit_timestep);
                const Real ql_delta = ql - ql_before;
                shoc_condensation(ic,k,0) = amrex::max(0.0_rt, ql_delta / amrex::max(dt, eps()));
                condensate_evap(ic,k,0) = amrex::max(0.0_rt, -ql_delta / amrex::max(dt, eps()));
            } else {
                shoc_condensation(ic,k,0) = 0.0_rt;
                condensate_evap(ic,k,0) = 0.0_rt;
            }
        });
    }
}
