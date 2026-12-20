#ifndef ATMSIM_MYNNEDMF_LEVEL2_H_
#define ATMSIM_MYNNEDMF_LEVEL2_H_


#include "ATMSIM_PblEddyMfColumn.H"

namespace twohalf_edmf {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void find_pbl_depth (int nz, Real& zi, int& kzi,
               PblEddyMfColumn virt_pot_temp, PblEddyMfColumn qke, PblEddyMfColumn zw, PblEddyMfColumn dz, Real surf_kind_code) noexcept
{
    constexpr Real stable_layer_limit  = Real(200.);
    constexpr Real stable_layer_damp_scale = Real(400.);

    const int kte = nz - 1;

    kzi = 1;

    Real thv_floor = Real(9.E9);
    for (int k = 1; k <= kte && zw(k) <= Real(200.); ++k) {
        if (thv_floor > virt_pot_temp(k)) { thv_floor = virt_pot_temp(k); }
    }

    const Real thv_jump = (surf_kind_code - Real(1.5) >= Real(0)) ? Real(1.0) : Real(1.25);
    zi = Real(0.);
    for (int k = 1; k <= kte-1; ++k) {
        if (virt_pot_temp(k) >= (thv_floor + thv_jump)) {
            zi = zw(k) - dz(k-1)*
                 amrex::min((virt_pot_temp(k) - (thv_floor + thv_jump))/
                            amrex::max(virt_pot_temp(k) - virt_pot_temp(k-1), Real(1E-6)), Real(1.0));
        }
        if (k == kte-1) { zi = zw(1); }
        if (zi != Real(0.0)) { break; }
    }

    const Real qke_peak = amrex::max(qke(0), Real(0.));
    Real tke_thresh = qke_peak/Real(40.);
    tke_thresh = amrex::max(tke_thresh, Real(0.02));
    Real pbl_tke_top = Real(0.);
    for (int k = 1; k <= kte-1; ++k) {
        const Real half_tke   = amrex::max(qke(k)/Real(2.), Real(0.));
        const Real tke_below = amrex::max(qke(k-1)/Real(2.), Real(0.));
        if (half_tke <= tke_thresh) {
            pbl_tke_top = zw(k) - dz(k-1)*
                       amrex::min((tke_thresh - half_tke)/amrex::max(tke_below - half_tke, Real(1E-6)), Real(1.0));
            pbl_tke_top = amrex::max(pbl_tke_top, zw(1));
        }
        if (k == kte-1) { pbl_tke_top = zw(1); }
        if (pbl_tke_top != Real(0.)) { break; }
    }

    pbl_tke_top = amrex::min(pbl_tke_top, zi + Real(350.));
    pbl_tke_top = amrex::max(pbl_tke_top, amrex::max(zi - Real(350.), Real(10.)));

    const Real wt = Real(.5)*std::tanh((zi - stable_layer_limit)/stable_layer_damp_scale) + Real(.5);
    if (qke_peak > Real(0.05)) {
        zi = pbl_tke_top*(Real(1.) - wt) + zi*wt;
    }

    for (int k = 1; k <= kte-1; ++k) {
        if (zw(k) >= zi) {
            kzi = k - 1;
            break;
        }
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void turb_level2_stab (int nz, PblEddyMfColumn dz,
                 PblEddyMfColumn u, PblEddyMfColumn v, PblEddyMfColumn thl, PblEddyMfColumn  , PblEddyMfColumn qw,
                 PblEddyMfColumn  , PblEddyMfColumn vt, PblEddyMfColumn vq,
                 PblEddyMfColumn dtl, PblEddyMfColumn dqw, PblEddyMfColumn dtv, PblEddyMfColumn gm, PblEddyMfColumn gh,
                 PblEddyMfColumn sm, PblEddyMfColumn sh, const PblEddyMfConstants& c) noexcept
{
    using namespace closure;
    const Real tv0 = c.tv0();
    const Real gtr = c.gtr();

    for (int k = 1; k < nz; ++k) {
        const Real dzk = Real(0.5)*(dz(k) + dz(k-1));
        const Real afk = dz(k)/(dz(k) + dz(k-1));
        const Real abk = Real(1.0) - afk;
        Real duz = std::pow(u(k) - u(k-1), Real(2)) + std::pow(v(k) - v(k-1), Real(2));
        duz = duz/std::pow(dzk, Real(2));
        const Real dtz = (thl(k) - thl(k-1))/dzk;
        const Real dqz = (qw(k) - qw(k-1))/dzk;

        const Real vtt = Real(1.0) + vt(k)*abk + vt(k-1)*afk;
        const Real vqq = tv0 + vq(k)*abk + vq(k-1)*afk;
        const Real dtq = vtt*dtz + vqq*dqz;

        dtl(k) = dtz;
        dqw(k) = dqz;
        dtv(k) = dtq;
        gm(k)  = duz;
        gh(k)  = -dtq*gtr;

        const Real ri = -gh(k)/amrex::max(duz, Real(1.0e-10));

        const Real stab_fac = (a2_ri_switch == Real(1)) ? Real(1.)/(Real(1.) + amrex::max(ri, Real(0.0))) : Real(1.);

        const Real rfc = g1/(g1 + g2);
        const Real f1  = b1*(g1 - c1) + Real(3.0)*a2*stab_fac*(Real(1.0) - c2)*(Real(1.0) - c5)
                       + Real(2.0)*a1*(Real(3.0) - Real(2.0)*c2);
        const Real f2  = b1*(g1 + g2) - Real(3.0)*a1*(Real(1.0) - c2);
        const Real rf1 = b1*(g1 - c1)/f1;
        const Real rf2 = b1*g1/f2;
        const Real smc = a1/(a2*stab_fac)*f1/f2;
        const Real shc = Real(3.0)*(a2*stab_fac)*(g1 + g2);

        const Real ri1 = Real(0.5)/smc;
        const Real ri2 = rf1*smc;
        const Real ri3 = Real(4.0)*rf2*smc - Real(2.0)*ri2;
        const Real ri4 = ri2*ri2;

        const Real rf = amrex::min(ri1*(ri + ri2 - std::sqrt(ri*ri - ri3*ri + ri4)), rfc);

        sh(k) = shc*(rfc - rf)/(Real(1.0) - rf);
        sm(k) = smc*(rf1 - rf)/(rf2 - rf)*sh(k);
    }
}

}

#endif
