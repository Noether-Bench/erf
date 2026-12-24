#ifndef ATMSIM_MYNNEDMF_INITIALIZE_H_
#define ATMSIM_MYNNEDMF_INITIALIZE_H_


#include "ATMSIM_PblEddyMfColumn.H"
#include "ATMSIM_MYNNEDMFLevel2.H"
#include "ATMSIM_MYNNEDMFLength.H"

namespace twohalf_edmf {

constexpr int turb_initialize_nwork = 13 + turb_mix_length_nwork;

AMREX_GPU_HOST_DEVICE inline
void turb_initialize (int nz, Real land_water_flag, PblEddyMfColumn dz, Real dx, PblEddyMfColumn zw,
                     PblEddyMfColumn u, PblEddyMfColumn v, PblEddyMfColumn thl, PblEddyMfColumn qw,
                     Real zi, PblEddyMfColumn pottemp, PblEddyMfColumn virt_pot_temp, PblEddyMfColumn sh, PblEddyMfColumn sm,
                     Real ust, Real rmo, PblEddyMfColumn el,
                     PblEddyMfColumn qke, PblEddyMfColumn tsq, PblEddyMfColumn qsq, PblEddyMfColumn cov,
                     Real bl_scale_weight, PblEddyMfColumn bl_cloud_fraction, int length_scale_mode,
                     PblEddyMfColumn updraft_w1, PblEddyMfColumn updraft_frac1, bool init_tke_flag,
                     int  , PblEddyMfColumn  ,
                     const PblEddyMfConstants& c, PblEddyMfWorkspace& ws) noexcept
{
    using namespace closure;
    PblEddyMfWorkspaceScope scope(ws);
    PblEddyMfColumn ql  = ws.get();
    PblEddyMfColumn pdk = ws.get();
    PblEddyMfColumn pdt = ws.get();
    PblEddyMfColumn pdq = ws.get();
    PblEddyMfColumn pdc = ws.get();
    PblEddyMfColumn dtl = ws.get();
    PblEddyMfColumn dqw = ws.get();
    PblEddyMfColumn dtv = ws.get();
    PblEddyMfColumn gm  = ws.get();
    PblEddyMfColumn gh  = ws.get();
    PblEddyMfColumn qkw = ws.get();
    PblEddyMfColumn vt  = ws.get();
    PblEddyMfColumn vq  = ws.get();

    for (int k = 0; k <= nz; ++k) { ql(k) = vt(k) = vq(k) = Real(0.0); }

    const int kte = nz - 1;
    constexpr Real pmz = Real(1.), phh = Real(1.);
    constexpr Real flt = Real(0.), flux_tv = Real(0.), flq = Real(0.);
    constexpr Real exp_frac_23 = Real(2.)/Real(3.);

    turb_level2_stab(nz, dz, u, v, thl, virt_pot_temp, qw, ql, vt, vq, dtl, dqw, dtv, gm, gh, sm, sh, c);

    el(0) = Real(0.0);
    if (init_tke_flag) {
        qke(0) = Real(1.5)*(ust*ust)*std::pow(b1*pmz, Real(2.0)/Real(3.0));
        for (int k = 1; k <= kte; ++k) {
            qke(k) = qke(0)*amrex::max((ust*Real(700.) - zw(k))/(amrex::max(ust, Real(0.01))*Real(700.)), Real(0.01));
        }
    }

    Real phm = phh*b2/std::pow(b1*pmz, Real(1.0)/Real(3.0));
    tsq(0) = phm*((flt/ust)*(flt/ust));
    qsq(0) = phm*((flq/ust)*(flq/ust));
    cov(0) = phm*(flt/ust)*(flq/ust);

    for (int k = 1; k <= kte; ++k) {
        const Real vkz = c.kappa_const*zw(k);
        el(k)  = vkz/(Real(1.0) + vkz/Real(100.0));
        tsq(k) = Real(0.0);
        qsq(k) = Real(0.0);
        cov(k) = Real(0.0);
    }

    constexpr int lmax = 5;
    for (int l = 1; l <= lmax; ++l) {
        turb_mix_length(nz, land_water_flag, dz, dx, zw, rmo, flt, flux_tv, flq, vt, vq, u, v, qke, dtv, el,
                   zi, pottemp, qkw, bl_scale_weight, bl_cloud_fraction, length_scale_mode, updraft_w1, updraft_frac1, c, ws);

        for (int k = 1; k <= kte; ++k) {
            const Real elq = el(k)*qkw(k);
            pdk(k) = elq*(sm(k)*gm(k) + sh(k)*gh(k));
            pdt(k) = elq*sh(k)*(dtl(k)*dtl(k));
            pdq(k) = elq*sh(k)*(dqw(k)*dqw(k));
            pdc(k) = elq*sh(k)*dtl(k)*dqw(k);
        }

        const Real vkz = c.kappa_const*Real(0.5)*dz(0);
        const Real elv = Real(0.5)*(el(1) + el(0))/vkz;
        if (init_tke_flag) {
            const Real ust_clamped = amrex::max(ust, Real(0.02));
            qke(0) = Real(1.0)*(ust_clamped*ust_clamped)*std::pow(b1*pmz*elv, Real(2.0)/Real(3.0));
        }

        phm = phh*b2/std::pow(b1*pmz/(elv*elv), Real(1.0)/Real(3.0));
        tsq(0) = phm*((flt/ust)*(flt/ust));
        qsq(0) = phm*((flq/ust)*(flq/ust));
        cov(0) = phm*(flt/ust)*(flq/ust);

        for (int k = 1; k <= kte-1; ++k) {
            const Real b1l = b1*Real(0.25)*(el(k+1) + el(k));
            const Real mass_sum = amrex::min(amrex::max(b1l*(pdk(k+1) + pdk(k)), Real(turb_energy_floor)), Real(125.));
            if (init_tke_flag) {
                qke(k) = std::pow(mass_sum, exp_frac_23);
            }
            const Real b2l = (!((qke(k) <= Real(0.0))) ? (b2*(b1l/b1)/std::sqrt(qke(k))) : (Real(0.0)));
            tsq(k) = b2l*(pdt(k+1) + pdt(k));
            qsq(k) = b2l*(pdq(k+1) + pdq(k));
            cov(k) = b2l*(pdc(k+1) + pdc(k));
        }
    }

    if (init_tke_flag) {
        qke(0)   = Real(0.5)*(qke(0) + qke(1));
        qke(kte) = qke(kte-1);
    }
    tsq(kte) = tsq(kte-1);
    qsq(kte) = qsq(kte-1);
    cov(kte) = cov(kte-1);
}

}

#endif
