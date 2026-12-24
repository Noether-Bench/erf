#ifndef ATMSIM_PBLEDDYMF_CONDENSATION_H_
#define ATMSIM_PBLEDDYMF_CONDENSATION_H_


#include "ATMSIM_PblEddyMfColumn.H"
#include "ATMSIM_MYNNEDMFUtils.H"

namespace twohalf_edmf {

constexpr int pbl_condensation_nwork = 0;

AMREX_GPU_HOST_DEVICE inline
void pbl_condensation (int nz, PblEddyMfColumn dz, Real land_water_flag,
                       PblEddyMfColumn thl, PblEddyMfColumn qw, PblEddyMfColumn  , PblEddyMfColumn qc, PblEddyMfColumn qi, PblEddyMfColumn qs,
                       PblEddyMfColumn p, PblEddyMfColumn pressure_ratio_pow,
                       PblEddyMfColumn tsq, PblEddyMfColumn qsq, PblEddyMfColumn cov,
                       PblEddyMfColumn sh, PblEddyMfColumn el, int cloud_pdf_mode,
                       PblEddyMfColumn bl_cloud_water, PblEddyMfColumn bl_cloud_ice, PblEddyMfColumn bl_cloud_fraction,
                       Real pbl_height_in,
                       PblEddyMfColumn vt, PblEddyMfColumn vq, PblEddyMfColumn th, PblEddyMfColumn sgm,
                       int stochastic_pert_mode, PblEddyMfColumn stoch_pert_col,
                       const PblEddyMfConstants& c) noexcept
{
    using namespace closure;

    constexpr Real qsat_frac_sfc = Real(0.025);
    constexpr Real qsat_frac_pbl = Real(0.030);
    constexpr Real qsat_frac_trp = Real(0.040);
    constexpr Real rh_critical   = Real(0.83);
    constexpr Real rh_upper_limit    = Real(1.02);

    const int kte = nz - 1;
    const Real dry_vap_ratio  = c.dry_vap_ratio();
    const Real one_minus_ratio  = c.one_minus_ratio();
    const Real lv_over_cp_v = c.lv_over_cp_v();
    const Real virt_temp_coef  = c.virt_temp_coef();
    const Real tv0   = c.tv0();

    int k = kte - 3;
    for (; k >= 0; --k) {
        const Real theta_lower = th(k);
        const Real theta_upper = th(k+2);
        const Real ht1 = Real(44307.692)*(Real(1.0) - std::pow(p(k)/Real(101325.), Real(0.190)));
        const Real ht2 = Real(44307.692)*(Real(1.0) - std::pow(p(k+2)/Real(101325.), Real(0.190)));
        if ((((theta_upper - theta_lower)/(ht2 - ht1)) < Real(10.)/Real(1500.)) &&
            (ht1 < Real(19000.)) && (ht1 > Real(4000.))) {
            break;
        }
    }
    const int tropo_level = (!((k >= 0 || c.meso_tropopause_fallback)) ? (nz) : (amrex::max(2, k + 2)));

    if (cloud_pdf_mode == 0 || cloud_pdf_mode == 1 || cloud_pdf_mode == -1)
    {
        for (k = 0; k <= kte-1; ++k) {
            const Real t    = th(k)*pressure_ratio_pow(k);
            const Real sat_vapor_pres = sat_pres_blend(t, c);
            const Real qsl  = dry_vap_ratio*sat_vapor_pres/amrex::max(Real(1.e-4), (p(k) - one_minus_ratio*sat_vapor_pres));
            const Real dqsat_dtemp = qsl*dry_vap_ratio*c.xlv/(c.r_d*t*t);
            const Real alp  = Real(1.0)/(Real(1.0) + dqsat_dtemp*lv_over_cp_v);
            const Real bet  = dqsat_dtemp*pressure_ratio_pow(k);

            if (cloud_pdf_mode == 0) {
                const Real temp_variance = amrex::max(tsq(k), Real(0.0));
                Real water_variance = amrex::max(qsq(k), Real(0.0));
                Real cov_clipped = cov(k);
                cov_clipped = std::copysign(amrex::min(std::abs(cov_clipped), std::sqrt(temp_variance*water_variance)), cov_clipped);
                water_variance = water_variance + bet*bet*temp_variance - Real(2.0)*bet*cov_clipped;
                sgm(k) = std::sqrt(amrex::max(water_variance, Real(1.0e-10)));
            } else {
                const Real dzk = (k == 0) ? Real(0.5)*dz(k) : dz(k);
                const int km1 = amrex::max(k-1, 0);
                const Real dth = Real(0.5)*(thl(k+1) + thl(k)) - Real(0.5)*(thl(k) + thl(km1));
                const Real dqw = Real(0.5)*(qw(k+1) + qw(k)) - Real(0.5)*(qw(k) + qw(km1));
                const Real grad = dqw/dzk - bet*(dth/dzk);
                sgm(k) = std::sqrt(amrex::max((alp*alp*amrex::max(el(k)*el(k), Real(0.1))*
                                               b2*amrex::max(sh(k), Real(0.03)))/Real(4.)*
                                              grad*grad, Real(1.0e-10)));
            }

            const Real qmq = qw(k) - qsl;
            const Real q1k = qmq/sgm(k);
            bl_cloud_fraction(k) = Real(0.5)*(Real(1.0) + std::erf(q1k*rr2));

            const Real eq1 = rrp*std::exp(Real(-0.5)*q1k*q1k);
            const Real qll = amrex::max(bl_cloud_fraction(k)*q1k + eq1, Real(0.0));
            const Real ql  = alp*sgm(k)*qll;
            const Real liquid_fraction = amrex::min(Real(1.0), amrex::max(Real(0.0), (t - Real(240.0))/Real(29.0)));
            bl_cloud_water(k) = liquid_fraction*ql;
            bl_cloud_ice(k) = (Real(1.0) - liquid_fraction)*ql;

            const Real q2p = lv_over_cp_v/pressure_ratio_pow(k);
            const Real pt  = thl(k) + q2p*ql;
            const Real qt  = Real(1.0) + virt_temp_coef*qw(k) - (Real(1.) + virt_temp_coef)*(bl_cloud_water(k) + bl_cloud_ice(k))*bl_cloud_fraction(k);
            const Real rac = alp*(bl_cloud_fraction(k) - qll*eq1)*(q2p*qt - (Real(1.) + virt_temp_coef)*pt);
            vt(k) = qt - Real(1.0) - rac*bet;
            vq(k) = virt_temp_coef*pt - tv0 + rac;
        }
    }
    else if (cloud_pdf_mode == 2 || cloud_pdf_mode == -2)
    {
        const Real pbl_height_floor = amrex::max(Real(10.), pbl_height_in);
        Real agl_height = Real(0.);
        Real prev_layer_dz = Real(0.);
        for (k = 0; k <= kte-1; ++k) {
            agl_height = agl_height + Real(0.5)*(dz(k) + prev_layer_dz);
            prev_layer_dz = dz(k);

            const Real t       = th(k)*pressure_ratio_pow(k);
            const Real xl      = latent_blend(t, c);
            const Real qsat_at_temp = qv_sat_blend(t, p(k), c);
            Real rh = amrex::max(amrex::min(rh_upper_limit, qw(k)/amrex::max(Real(1.E-10), qsat_at_temp)), Real(0.001));

            const Real rsl = xl*qsat_at_temp/(c.r_v*t*t);
            const Real cpm = c.cp + qw(k)*c.cpv;
            const Real a   = Real(1.)/(Real(1.) + xl*rsl/cpm);
            const Real b   = a*rsl;

            Real qw_perturbed = qw(k);
            if (stochastic_pert_mode != 0 && stoch_pert_col.valid()) {
                qw_perturbed = qw(k) + qw(k)*Real(0.5)*stoch_pert_col(k)*Real(stochastic_pert_mode);
            }
            const Real qmq = qw_perturbed - qsat_at_temp;

            const Real water_variance = amrex::max(qsq(k), Real(0.0));
            sgm(k) = std::sqrt(water_variance);
            sgm(k) = amrex::min(sgm(k), qsat_at_temp*Real(0.666));
            Real wt = amrex::max(Real(500.) - amrex::max(dz(k) - Real(100.), Real(0.0)), Real(0.0))/Real(500.);
            sgm(k) = sgm(k) + sgm(k)*Real(0.2)*(Real(1.0) - wt);
            Real qsat_frac = qsat_frac_pbl*wt + qsat_frac_trp*(Real(1.0) - wt);
            qsat_frac = amrex::min(qsat_frac, amrex::max(qsat_frac_sfc, qsat_frac_pbl*agl_height/Real(500.)));
            sgm(k) = amrex::max(sgm(k), qsat_at_temp*qsat_frac);

            Real q1 = qmq/sgm(k);

            const Real wt2 = amrex::min(amrex::max(agl_height - pbl_height_floor, Real(0.0))/Real(300.), Real(1.0));
            if ((qi(k) + qs(k)) > Real(1.e-9) && (agl_height > pbl_height_floor)) {
                const Real rh_cloud_adjust = amrex::min(rh_upper_limit, rh_critical + wt2*Real(0.045)*(Real(9.0) + std::log10(qi(k) + qs(k))));
                rh = amrex::max(rh, rh_cloud_adjust);
                const Real sat_deficit_rh = Real(-3.) + Real(3.)*(rh - rh_critical)/(Real(1.) - rh_critical);
                q1 = amrex::max(sat_deficit_rh, q1);
            }
            if (qc(k) > Real(1.e-6) && (agl_height > pbl_height_floor)) {
                const Real rh_cloud_adjust = amrex::min(rh_upper_limit, rh_critical + wt2*Real(0.08)*(Real(6.0) + std::log10(qc(k))));
                rh = amrex::max(rh, rh_cloud_adjust);
                const Real sat_deficit_rh = Real(-3.) + Real(3.)*(rh - rh_critical)/(Real(1.) - rh_critical);
                q1 = amrex::max(sat_deficit_rh, q1);
            }

            Real q1k = q1;
            bl_cloud_fraction(k) = amrex::max(Real(0.), amrex::min(Real(1.), Real(0.5) + Real(0.36)*std::atan(Real(1.8)*(q1 + Real(0.2)))));

            const Real supersat_excess = amrex::max(qw(k) - qsat_at_temp, Real(0.0));
            Real liquid_condensate, ice_condensate;
            if (q1k < Real(0.)) {
                liquid_condensate = sgm(k)*std::exp(Real(1.2)*q1k - Real(1.));
                ice_condensate   = sgm(k)*std::exp(Real(1.2)*q1k - Real(1.));
            } else if (!(q1k > Real(2.))) {
                liquid_condensate = amrex::min(sgm(k)*(std::exp(Real(-1.)) + Real(0.66)*q1k + Real(0.086)*q1k*q1k), supersat_excess);
                ice_condensate   = sgm(k)*(std::exp(Real(-1.)) + Real(0.66)*q1k + Real(0.086)*q1k*q1k);
            } else {
                liquid_condensate = amrex::min(sgm(k)*q1k, supersat_excess);
                ice_condensate   = sgm(k)*q1k;
            }

            if (bl_cloud_fraction(k) < Real(0.001)) {
                ice_condensate   = Real(0.0);
                liquid_condensate = Real(0.0);
                bl_cloud_fraction(k) = Real(0.0);
            }

            const Real liquid_fraction = amrex::min(Real(1.0), amrex::max(Real(0.0), (t - c.all_ice_temp)/(all_liquid_temp - c.all_ice_temp)));
            bl_cloud_water(k) = liquid_fraction*liquid_condensate;
            bl_cloud_ice(k) = (Real(1.0) - liquid_fraction)*ice_condensate;

            if (k >= tropo_level) {
                bl_cloud_fraction(k) = Real(0.);
                bl_cloud_water(k)     = Real(0.);
                bl_cloud_ice(k)     = Real(0.);
            }

            q1k = ((land_water_flag - Real(1.5)) >= Real(0)) ? amrex::max(q1, Real(-2.5)) : amrex::max(q1, Real(-2.0));
            Real fng;
            if (q1k >= Real(1.0)) {
                fng = Real(1.0);
            } else if (q1k >= Real(-1.7) && q1k < Real(1.0)) {
                fng = std::exp(Real(-0.4)*(q1k - Real(1.0)));
            } else if (q1k >= Real(-2.5) && q1k < Real(-1.7)) {
                fng = Real(3.0) + std::exp(Real(-3.8)*(q1k + Real(1.7)));
            } else {
                fng = amrex::min(Real(23.9) + std::exp(Real(-1.6)*(q1k + Real(2.5))), Real(60.));
            }

            Real cloud_frac_cap = amrex::min(bl_cloud_fraction(k), Real(0.6));
            const Real zsl = amrex::min(amrex::max(Real(25.), Real(0.1)*pbl_height_floor), Real(100.));
            wt = amrex::min(agl_height/zsl, Real(1.0));
            cloud_frac_cap = cloud_frac_cap*wt;

            const Real bb    = b*t/th(k);
            const Real qww   = Real(1.) + Real(0.61)*qw(k);
            const Real alpha = Real(0.61)*th(k);
            const Real beta  = (th(k)/t)*(xl/c.cp) - Real(1.61)*th(k);
            vt(k) = qww   - cloud_frac_cap*beta*bb*fng - Real(1.);
            vq(k) = alpha + cloud_frac_cap*beta*a*fng  - tv0;

            const Real height_damp = amrex::min(agl_height*Real(0.0025), Real(1.0));
            const Real rhx = amrex::max(Real(0.0), (rh - Real(0.92)))/Real(0.145);
            const Real cloud_frac_boost = Real(1.0) + height_damp*amrex::min(rhx*rhx, Real(0.37));
            bl_cloud_fraction(k) = amrex::min(Real(1.), cloud_frac_boost*bl_cloud_fraction(k));
        }
    }

    if (cloud_pdf_mode < 0) {
        for (k = 0; k <= kte-1; ++k) {
            bl_cloud_fraction(k) = Real(0.0);
            bl_cloud_water(k)     = Real(0.0);
            bl_cloud_ice(k)     = Real(0.0);
        }
    }

    vt(kte) = vt(kte-1);
    vq(kte) = vq(kte-1);
    bl_cloud_water(kte)     = Real(0.);
    bl_cloud_ice(kte)     = Real(0.);
    bl_cloud_fraction(kte) = Real(0.);
}

}

#endif
