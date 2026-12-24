#ifndef ATMSIM_MYNNEDMF_TURBULENCE_H_
#define ATMSIM_MYNNEDMF_TURBULENCE_H_


#include "ATMSIM_PblEddyMfColumn.H"
#include "ATMSIM_MYNNEDMFLevel2.H"
#include "ATMSIM_MYNNEDMFLength.H"

namespace twohalf_edmf {

constexpr int mym_diffusivities_nwork = 6 + turb_mix_length_nwork;

AMREX_GPU_HOST_DEVICE inline
void mym_diffusivities (int nz, Real land_water_flag, Real closure,
                     PblEddyMfColumn dz, Real dx, PblEddyMfColumn zw,
                     PblEddyMfColumn u, PblEddyMfColumn v, PblEddyMfColumn thl, PblEddyMfColumn virt_pot_temp, PblEddyMfColumn ql, PblEddyMfColumn qw,
                     PblEddyMfColumn qke, PblEddyMfColumn tsq, PblEddyMfColumn qsq, PblEddyMfColumn cov,
                     PblEddyMfColumn vt, PblEddyMfColumn vq,
                     Real rmo, Real flt, Real flux_tv, Real flq,
                     Real zi, PblEddyMfColumn pottemp,
                     PblEddyMfColumn sh, PblEddyMfColumn sm, PblEddyMfColumn el,
                     PblEddyMfColumn dfm, PblEddyMfColumn dfh, PblEddyMfColumn dfq, PblEddyMfColumn tcd, PblEddyMfColumn qcd,
                     PblEddyMfColumn pdk, PblEddyMfColumn pdt, PblEddyMfColumn pdq, PblEddyMfColumn pdc,
                     PblEddyMfColumn shear_prod_1d, PblEddyMfColumn buoy_prod_1d, int energy_budget_diag,
                     Real bl_scale_weight, Real  , PblEddyMfColumn bl_cloud_fraction,
                     int length_scale_mode, PblEddyMfColumn updraft_w1, PblEddyMfColumn updraft_frac1, PblEddyMfColumn tke_topdown_prod,
                     int stochastic_pert_mode, PblEddyMfColumn stoch_pert_col,
                     const PblEddyMfConstants& c, PblEddyMfWorkspace& ws) noexcept
{
    using namespace closure;
    PblEddyMfWorkspaceScope scope(ws);
    PblEddyMfColumn qkw = ws.get();
    PblEddyMfColumn dtl = ws.get();
    PblEddyMfColumn dqw = ws.get();
    PblEddyMfColumn dtv = ws.get();
    PblEddyMfColumn gm  = ws.get();
    PblEddyMfColumn gh  = ws.get();

    constexpr Real sm_sh_cap = Real(5.0);
    const int kte = nz - 1;
    const Real gtr = c.gtr();
    const Real tv0 = c.tv0();

    turb_level2_stab(nz, dz, u, v, thl, virt_pot_temp, qw, ql, vt, vq, dtl, dqw, dtv, gm, gh, sm, sh, c);

    turb_mix_length(nz, land_water_flag, dz, dx, zw, rmo, flt, flux_tv, flq, vt, vq, u, v, qke, dtv, el,
               zi, pottemp, qkw, bl_scale_weight, bl_cloud_fraction, length_scale_mode, updraft_w1, updraft_frac1, c, ws);

    for (int k = 1; k <= kte; ++k) {
        const Real dzk = Real(0.5)*(dz(k) + dz(k-1));
        const Real afk = dz(k)/(dz(k) + dz(k-1));
        const Real abk = Real(1.0) - afk;
        const Real mix_length_sq = el(k)*el(k);
        Real twice_tke = qkw(k)*qkw(k);
        const Real equil_twice_tke = b1*mix_length_sq*(sm(k)*gm(k) + sh(k)*gh(k));

        sh(k) = amrex::max(sh(k), Real(1e-5));

        Real duz = std::pow(u(k) - u(k-1), Real(2)) + std::pow(v(k) - v(k-1), Real(2));
        duz = duz/std::pow(dzk, Real(2));
        const Real ri = -gh(k)/amrex::max(duz, Real(1.0e-10));
        const Real stab_fac = (a2_ri_switch == Real(1)) ? Real(1.)/(Real(1.) + amrex::max(ri, Real(0.0))) : Real(1.);

        const Real stab_factor_sq = stab_fac*stab_fac;
        const Real shear_scaled = gm(k)*mix_length_sq;
        const Real buoy_scaled = gh(k)*mix_length_sq;

        Real diss_len_sq = mix_length_sq;
        if (twice_tke/diss_len_sq < -gh(k)) { twice_tke = -diss_len_sq*gh(k); }

        Real tke_ratio, e1, e2, e3, e4, turb_denom;
        if (!(twice_tke < equil_twice_tke)) {
            e1   = twice_tke - e1c*buoy_scaled*stab_fac;
            e2   = twice_tke - e2c*buoy_scaled*stab_fac;
            e3   = e1   + e3c*buoy_scaled*stab_factor_sq;
            e4   = e1   - e4c*buoy_scaled*stab_fac;
            turb_denom = e2*e4 + e3*e5c*shear_scaled;
            turb_denom = amrex::max(turb_denom, Real(1.0e-20));
            tke_ratio = Real(1.0);
            sm(k) = twice_tke*a1*(e3 - Real(3.0)*c1*e4)/turb_denom;
            sh(k) = twice_tke*(a2*stab_fac)*(e2 + Real(3.0)*c1*e5c*shear_scaled)/turb_denom;
        } else {
            tke_ratio = std::sqrt(twice_tke/equil_twice_tke);
            sh(k) = sh(k)*tke_ratio;
            sm(k) = sm(k)*tke_ratio;
            const Real q2 = tke_ratio*tke_ratio;
            e1   = twice_tke - e1c*buoy_scaled*stab_fac*q2;
            e2   = twice_tke - e2c*buoy_scaled*stab_fac*q2;
            e3   = e1   + e3c*buoy_scaled*stab_factor_sq*q2;
            e4   = e1   - e4c*buoy_scaled*stab_fac*q2;
            turb_denom = e2*e4 + e3*e5c*shear_scaled*q2;
            turb_denom = amrex::max(turb_denom, Real(1.0e-20));
        }

        constexpr Real sh_cap_max = Real(4.);
        constexpr Real sh_cap_min = Real(0.0);
        if (sh(k) > sh_cap_max) { sh(k) = sh_cap_max; }
        if (sh(k) < sh_cap_min) { sh(k) = sh_cap_min; }

        const Real shb = amrex::max(sh(k), Real(0.02));
        sm(k) = amrex::min(sm(k), sm_sh_cap*shb);

        Real cgrad_th, cgrad_q, cgrad_tv;
        if (closure >= Real(3.0)) {
            Real t2_sq_mynn = tke_ratio*b2*mix_length_sq*sh(k)*(dtl(k)*dtl(k));
            Real moist_var_term = tke_ratio*b2*mix_length_sq*sh(k)*(dqw(k)*dqw(k));
            Real thl_qw_cov = tke_ratio*b2*mix_length_sq*sh(k)*dtl(k)*dqw(k);
            Real temp_variance = amrex::max(tsq(k)*abk + tsq(k-1)*afk, Real(0.0));
            Real water_variance = amrex::max(qsq(k)*abk + qsq(k-1)*afk, Real(0.0));
            Real cov_clipped = cov(k)*abk + cov(k-1)*afk;
            cov_clipped = std::copysign(amrex::min(std::abs(cov_clipped), std::sqrt(temp_variance*water_variance)), cov_clipped);

            const Real vtt = Real(1.0) + vt(k)*abk + vt(k-1)*afk;
            const Real vqq = tv0 + vq(k)*abk + vq(k-1)*afk;

            t2_sq_mynn = vtt*t2_sq_mynn + vqq*thl_qw_cov;
            moist_var_term = vtt*thl_qw_cov + vqq*moist_var_term;
            thl_qw_cov = amrex::max(vtt*t2_sq_mynn + vqq*moist_var_term, Real(0.0));
            temp_variance = vtt*temp_variance + vqq*cov_clipped;
            water_variance = vtt*cov_clipped + vqq*water_variance;
            cov_clipped = amrex::max(vtt*temp_variance + vqq*water_variance, Real(0.0));

            const Real q2 = tke_ratio*tke_ratio;
            const Real wcov_coeff = e1*(e2 + Real(3.0)*c1*e5c*shear_scaled*q2)/(Real(3.0)*turb_denom);

            diss_len_sq = mix_length_sq;
            if (twice_tke/diss_len_sq < -gh(k)) { twice_tke = -diss_len_sq*gh(k); }

            e2   = twice_tke - e2c*buoy_scaled*stab_fac*q2;
            e3   = twice_tke + e3c*buoy_scaled*stab_factor_sq*q2;
            e4   = twice_tke - e4c*buoy_scaled*stab_fac*q2;
            turb_denom = e2*e4 + e3*e5c*shear_scaled*q2;

            const Real w_denom = cc3*(gtr*gtr)*(diss_len_sq*diss_len_sq)/mix_length_sq*q2
                            * (e2*e4c*stab_fac - e3c*e5c*shear_scaled*stab_factor_sq*q2);

            if (w_denom != Real(0.0)) {
                const Real cov_lo = twice_tke*(Real(0.12) - wcov_coeff)*turb_denom/w_denom;
                const Real cov_hi = twice_tke*(Real(0.76) - wcov_coeff)*turb_denom/w_denom;
                if (!(w_denom > Real(0.0))) {
                    cov_clipped = amrex::max(amrex::min(cov_clipped, thl_qw_cov + cov_lo), thl_qw_cov + cov_hi);
                } else {
                    cov_clipped = amrex::min(amrex::max(cov_clipped, thl_qw_cov + cov_lo), thl_qw_cov + cov_hi);
                }
            }

            e1   = e2 + e5c*shear_scaled*q2;
            turb_denom = amrex::max(turb_denom, Real(1.0e-20));

            const Real e6c = Real(3.0)*(a2*stab_fac)*cc3*gtr*diss_len_sq/mix_length_sq;

            Real turb_numer;
            if (t2_sq_mynn >= Real(0.0)) {
                turb_numer = amrex::max(tke_ratio*e6c*(temp_variance - t2_sq_mynn), Real(0.0));
            } else {
                turb_numer = amrex::min(tke_ratio*e6c*(temp_variance - t2_sq_mynn), Real(0.0));
            }
            cgrad_th = -e1*turb_numer/turb_denom;

            if (moist_var_term >= Real(0.0)) {
                turb_numer = amrex::max(tke_ratio*e6c*(water_variance - moist_var_term), Real(0.0));
            } else {
                turb_numer = amrex::min(tke_ratio*e6c*(water_variance - moist_var_term), Real(0.0));
            }
            cgrad_q = -e1*turb_numer/turb_denom;

            turb_numer = amrex::max(tke_ratio*e6c*(cov_clipped - thl_qw_cov), Real(0.0));

            const Real smd = diss_len_sq*turb_numer*gtr/turb_denom*q2*(e3c*stab_factor_sq + e4c*stab_fac)*a1/(a2*stab_fac);
            cgrad_tv = e1*turb_numer*gtr/turb_denom;
            sm(k) = sm(k) + smd;

            tke_ratio = Real(1.0);
        } else {
            cgrad_th = Real(0.0);
            cgrad_q = Real(0.0);
            cgrad_tv = Real(0.0);
        }

        const Real cloud_frac_avg = Real(0.5)*(bl_cloud_fraction(k-1) + bl_cloud_fraction(k));
        if (updraft_frac1(k) > Real(0.001) || cloud_frac_avg > Real(0.02)) {
            sm(k) = amrex::max(sm(k), Real(0.03)*amrex::min(Real(10.)*updraft_frac1(k)*updraft_w1(k), Real(1.0)));
            sh(k) = amrex::max(sh(k), Real(0.03)*amrex::min(Real(10.)*updraft_frac1(k)*updraft_w1(k), Real(1.0)));
            sm(k) = amrex::max(sm(k), Real(0.05)*amrex::min(cloud_frac_avg, Real(1.0)));
            sh(k) = amrex::max(sh(k), Real(0.05)*amrex::min(cloud_frac_avg, Real(1.0)));
        }

        const Real elq = el(k)*qkw(k);
        const Real elh = elq*tke_ratio;

        pdk(k) = elq*(sm(k)*gm(k) + sh(k)*gh(k) + cgrad_tv) + Real(0.5)*tke_topdown_prod(k);
        pdt(k) = elh*(sh(k)*dtl(k) + cgrad_th)*dtl(k);
        pdq(k) = elh*(sh(k)*dqw(k) + cgrad_q)*dqw(k);
        pdc(k) = elh*(sh(k)*dtl(k) + cgrad_th)*dqw(k)*Real(0.5)
               + elh*(sh(k)*dqw(k) + cgrad_q)*dtl(k)*Real(0.5);

        tcd(k) = elq*cgrad_th;
        qcd(k) = elq*cgrad_q;

        dfm(k) = elq*sm(k)/dzk;
        dfh(k) = elq*sh(k)/dzk;
        dfq(k) = dfm(k);

        if (energy_budget_diag == 1) {
            shear_prod_1d(k) = elq*sm(k)*gm(k);
            buoy_prod_1d(k)  = elq*(sh(k)*gh(k) + cgrad_tv) + Real(0.5)*tke_topdown_prod(k);
        }
    }

    dfm(0) = Real(0.0);
    dfh(0) = Real(0.0);
    dfq(0) = Real(0.0);
    tcd(0) = Real(0.0);
    qcd(0) = Real(0.0);
    tcd(kte) = Real(0.0);
    qcd(kte) = Real(0.0);

    for (int k = 0; k <= kte-1; ++k) {
        const Real dzk = dz(k);
        tcd(k) = (tcd(k+1) - tcd(k))/dzk;
        qcd(k) = (qcd(k+1) - qcd(k))/dzk;
    }

    if (stochastic_pert_mode == 1) {
        for (int k = 0; k <= kte; ++k) {
            const Real stoch_taper = amrex::max(std::exp(-amrex::max(zw(k) - Real(8000.), Real(0.0))/Real(2000.)), Real(0.001));
            dfm(k) = dfm(k) + dfm(k)*stoch_pert_col(k)*Real(1.5)*stoch_taper;
            dfh(k) = dfh(k) + dfh(k)*stoch_pert_col(k)*Real(1.5)*stoch_taper;
        }
    }
}

}

#endif
