#ifndef ATMSIM_MYNNEDMF_PREDICT_H_
#define ATMSIM_MYNNEDMF_PREDICT_H_


#include "ATMSIM_PblEddyMfColumn.H"
#include "ATMSIM_MYNNEDMFUtils.H"

namespace twohalf_edmf {

constexpr int predict_nwork = 16;

AMREX_GPU_HOST_DEVICE inline
void predict_closure (int nz, Real closure_rank, Real timestep_sec, PblEddyMfColumn dz,
                  Real ust, Real  , Real  , Real pmz, Real phh,
                  PblEddyMfColumn el, PblEddyMfColumn dfq, PblEddyMfColumn rho,
                  PblEddyMfColumn pdk, PblEddyMfColumn pdt, PblEddyMfColumn pdq, PblEddyMfColumn pdc,
                  PblEddyMfColumn qke, PblEddyMfColumn tsq, PblEddyMfColumn qsq, PblEddyMfColumn cov,
                  PblEddyMfColumn mf_w_flux, PblEddyMfColumn mf_w_twice_tke, int mass_flux_tke,
                  PblEddyMfColumn qwt, PblEddyMfColumn tke_dissip, int energy_budget_diag,
                  PblEddyMfWorkspace& ws, const PblEddyMfConstants& c) noexcept
{
    using namespace closure;
    PblEddyMfWorkspaceScope scope(ws);
    PblEddyMfColumn qkw    = ws.get();
    PblEddyMfColumn bp     = ws.get();
    PblEddyMfColumn rp     = ws.get();
    PblEddyMfColumn tke_mixing   = ws.get();
    PblEddyMfColumn dtz    = ws.get();
    PblEddyMfColumn a      = ws.get();
    PblEddyMfColumn b      = ws.get();
    PblEddyMfColumn cc     = ws.get();
    PblEddyMfColumn d      = ws.get();
    PblEddyMfColumn x      = ws.get();
    PblEddyMfColumn rhoinv = ws.get();
    PblEddyMfColumn rho_face_mynn   = ws.get();
    PblEddyMfColumn tke_diff_coef   = ws.get();
    PblEddyMfColumn mom_diff_coef   = ws.get();

    const int kte = nz - 1;
    const Real mf_tke_on = (mass_flux_tke == 0) ? Real(0.0) : Real(1.0);

    const Real vkz = c.kappa_const*Real(0.5)*dz(0);

    for (int k = 0; k <= kte; ++k) {
        qkw(k)  = std::sqrt(amrex::max(qke(k), Real(0.0)));
        tke_mixing(k) = ke_diff_factor*dfq(k);
        dtz(k)  = timestep_sec/dz(k);
    }

    rho_face_mynn(0)   = rho(0);
    rhoinv(0) = Real(1.)/rho(0);
    tke_diff_coef(0)   = rho_face_mynn(0)*tke_mixing(0);
    mom_diff_coef(0)   = rho_face_mynn(0)*dfq(0);
    for (int k = 1; k <= kte; ++k) {
        rho_face_mynn(k)   = (rho(k)*dz(k-1) + rho(k-1)*dz(k))/(dz(k-1) + dz(k));
        rho_face_mynn(k)   = amrex::max(rho_face_mynn(k), Real(1E-4));
        rhoinv(k) = Real(1.)/amrex::max(rho(k), Real(1E-4));
        tke_diff_coef(k)   = rho_face_mynn(k)*tke_mixing(k);
        mom_diff_coef(k)   = rho_face_mynn(k)*dfq(k);
    }
    rho_face_mynn(kte+1) = rho_face_mynn(kte);
    tke_diff_coef(kte+1) = rho_face_mynn(kte+1)*tke_mixing(kte);
    mom_diff_coef(kte+1) = rho_face_mynn(kte+1)*dfq(kte);

    for (int k = 1; k <= kte-1; ++k) {
        tke_diff_coef(k) = amrex::max(tke_diff_coef(k),  Real(0.5)* mf_w_flux(k));
        tke_diff_coef(k) = amrex::max(tke_diff_coef(k), -Real(0.5)*(mf_w_flux(k) - mf_w_flux(k+1)));
        mom_diff_coef(k) = amrex::max(mom_diff_coef(k),  Real(0.5)* mf_w_flux(k));
        mom_diff_coef(k) = amrex::max(mom_diff_coef(k), -Real(0.5)*(mf_w_flux(k) - mf_w_flux(k+1)));
    }

    const Real pdk_surf = Real(2.0)*std::pow(ust, Real(3))*pmz/vkz;
    (void) phh;
    pdk(0) = pdk_surf - pdk(1);
    pdt(0) = pdt(1);
    pdq(0) = pdq(1);
    pdc(0) = pdc(1);

    for (int k = 0; k <= kte-1; ++k) {
        const Real b1l = b1*Real(0.5)*(el(k+1) + el(k));
        bp(k) = Real(2.)*qkw(k)/b1l;
        rp(k) = pdk(k+1) + pdk(k);
    }
    bp(kte) = Real(0.);
    for (int k = 0; k <= kte-1; ++k) {
        a(k)  =           - dtz(k)*tke_diff_coef(k)*rhoinv(k)
                + Real(0.5)*dtz(k)*rhoinv(k)*mf_w_flux(k)*mf_tke_on;
        b(k)  = Real(1.) + dtz(k)*(tke_diff_coef(k) + tke_diff_coef(k+1))*rhoinv(k)
                + Real(0.5)*dtz(k)*rhoinv(k)*(mf_w_flux(k) - mf_w_flux(k+1))*mf_tke_on
                + bp(k)*timestep_sec;
        cc(k) =           - dtz(k)*tke_diff_coef(k+1)*rhoinv(k)
                - Real(0.5)*dtz(k)*rhoinv(k)*mf_w_flux(k+1)*mf_tke_on;
        d(k)  = rp(k)*timestep_sec + qke(k)
                + dtz(k)*rhoinv(k)*(mf_w_twice_tke(k) - mf_w_twice_tke(k+1))*mf_tke_on;
    }
    a(kte)  = Real(0.);
    b(kte)  = Real(1.);
    cc(kte) = Real(0.);
    d(kte)  = qke(kte);

    solve_tridiag(nz, a, b, cc, d, x, ws);

    for (int k = 0; k <= kte; ++k) {
        qke(k) = amrex::max(x(k), Real(turb_energy_floor));
        qke(k) = amrex::min(qke(k), Real(150.));
    }

    if (energy_budget_diag == 1) {
        auto tke_face = [&] (int k) { return Real(0.5)*qke(k); };
        int k = 0;
        qwt(k) = (Real(1.)/dz(k))*(
                 (tke_diff_coef(k+1)*(tke_face(k+1) - tke_face(k)) - tke_diff_coef(k)*tke_face(k))
                 + Real(0.5)*rhoinv(k)*(mf_w_flux(k+1)*tke_face(k+1)
                 + (mf_w_flux(k+1) - mf_w_flux(k))*tke_face(k)
                 + (mf_w_twice_tke(k) - mf_w_twice_tke(k+1)))*mf_tke_on);
        for (k = 1; k <= kte-1; ++k) {
            qwt(k) = (Real(1.)/dz(k))*(
                     (tke_diff_coef(k+1)*(tke_face(k+1) - tke_face(k)) - tke_diff_coef(k)*(tke_face(k) - tke_face(k-1)))
                     + Real(0.5)*rhoinv(k)*(mf_w_flux(k+1)*tke_face(k+1)
                     + (mf_w_flux(k+1) - mf_w_flux(k))*tke_face(k)
                     - mf_w_flux(k)*tke_face(k-1)
                     + (mf_w_twice_tke(k) - mf_w_twice_tke(k+1)))*mf_tke_on);
        }
        k = kte;
        qwt(k) = (Real(1.)/dz(k))*(-tke_diff_coef(k)*(tke_face(k) - tke_face(k-1))
                 + Real(0.5)*rhoinv(k)*(-mf_w_flux(k)*tke_face(k) - mf_w_flux(k)*tke_face(k-1) + mf_w_twice_tke(k))*mf_tke_on);
        for (k = 0; k <= kte; ++k) {
            tke_dissip(k) = bp(k)*tke_face(k);
        }
    }

    if (closure_rank > Real(2.5)) {
        for (int k = 0; k <= kte-1; ++k) {
            const Real b2l = b2*Real(0.5)*(el(k+1) + el(k));
            bp(k) = Real(2.)*qkw(k)/b2l;
            rp(k) = pdq(k+1) + pdq(k);
        }
        for (int k = 0; k <= kte-1; ++k) {
            a(k)  =          - dtz(k)*mom_diff_coef(k)*rhoinv(k);
            b(k)  = Real(1.) + dtz(k)*(mom_diff_coef(k) + mom_diff_coef(k+1))*rhoinv(k) + bp(k)*timestep_sec;
            cc(k) =          - dtz(k)*mom_diff_coef(k+1)*rhoinv(k);
            d(k)  = rp(k)*timestep_sec + qsq(k);
        }
        a(kte)  = Real(-1.);
        b(kte)  = Real(1.);
        cc(kte) = Real(0.);
        d(kte)  = Real(0.);

        solve_tridiag(nz, a, b, cc, d, x, ws);

        for (int k = 0; k <= kte; ++k) {
            qsq(k) = amrex::max(x(k), Real(1e-17));
        }
    } else {
        for (int k = 0; k <= kte-1; ++k) {
            const Real b2l = (qkw(k) <= Real(0.0)) ? Real(0.0)
                           : b2*Real(0.25)*(el(k+1) + el(k))/qkw(k);
            qsq(k) = b2l*(pdq(k+1) + pdq(k));
        }
        qsq(kte) = qsq(kte-1);
    }

    if (closure_rank >= Real(3.0)) {
        for (int k = 0; k <= kte-1; ++k) {
            const Real b2l = b2*Real(0.5)*(el(k+1) + el(k));
            bp(k) = Real(2.)*qkw(k)/b2l;
            rp(k) = pdt(k+1) + pdt(k);
        }
        for (int k = 0; k <= kte-1; ++k) {
            a(k)  =          - dtz(k)*mom_diff_coef(k)*rhoinv(k);
            b(k)  = Real(1.) + dtz(k)*(mom_diff_coef(k) + mom_diff_coef(k+1))*rhoinv(k) + bp(k)*timestep_sec;
            cc(k) =          - dtz(k)*mom_diff_coef(k+1)*rhoinv(k);
            d(k)  = rp(k)*timestep_sec + tsq(k);
        }
        a(kte)  = Real(-1.);
        b(kte)  = Real(1.);
        cc(kte) = Real(0.);
        d(kte)  = Real(0.);

        solve_tridiag(nz, a, b, cc, d, x, ws);

        for (int k = 0; k <= kte; ++k) { tsq(k) = x(k); }

        for (int k = 0; k <= kte-1; ++k) {
            const Real b2l = b2*Real(0.5)*(el(k+1) + el(k));
            bp(k) = Real(2.)*qkw(k)/b2l;
            rp(k) = pdc(k+1) + pdc(k);
        }
        for (int k = 0; k <= kte-1; ++k) {
            a(k)  =          - dtz(k)*mom_diff_coef(k)*rhoinv(k);
            b(k)  = Real(1.) + dtz(k)*(mom_diff_coef(k) + mom_diff_coef(k+1))*rhoinv(k) + bp(k)*timestep_sec;
            cc(k) =          - dtz(k)*mom_diff_coef(k+1)*rhoinv(k);
            d(k)  = rp(k)*timestep_sec + cov(k);
        }
        a(kte)  = Real(-1.);
        b(kte)  = Real(1.);
        cc(kte) = Real(0.);
        d(kte)  = Real(0.);

        solve_tridiag(nz, a, b, cc, d, x, ws);

        for (int k = 0; k <= kte; ++k) { cov(k) = x(k); }
    } else {
        for (int k = 0; k <= kte-1; ++k) {
            const Real b2l = (qkw(k) <= Real(0.0)) ? Real(0.0)
                           : b2*Real(0.25)*(el(k+1) + el(k))/qkw(k);
            tsq(k) = b2l*(pdt(k+1) + pdt(k));
            cov(k) = b2l*(pdc(k+1) + pdc(k));
        }
        tsq(kte) = tsq(kte-1);
        cov(kte) = cov(kte-1);
    }
}

}

#endif
