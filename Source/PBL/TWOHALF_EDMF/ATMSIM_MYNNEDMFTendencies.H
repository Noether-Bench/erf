#ifndef ATMSIM_MYNNEDMF_TENDENCIES_H_
#define ATMSIM_MYNNEDMF_TENDENCIES_H_


#include "ATMSIM_PblEddyMfColumn.H"
#include "ATMSIM_MYNNEDMFUtils.H"

namespace twohalf_edmf {

struct MYNNStateProfiles
{
    PblEddyMfColumn dz, rho, p, pressure_ratio_pow;
    PblEddyMfColumn u, v, th, tk, qv;
    PblEddyMfColumn qnc, qni;
    PblEddyMfColumn thl, sqv, sqc, sqi, sqs, sqw;
    PblEddyMfColumn wet_aero_n, ice_aero_n, bc_aero_n, o3_mix;
    PblEddyMfColumn tcd, qcd;
    PblEddyMfColumn dfm, dfh;
    PblEddyMfColumn tke_heating;
};

struct MYNNSurfaceBoundary
{
    Real ground_pres_val = 0, ust = 0, flt = 0, flq = 0, flux_qv = 0, flux_qc = 0, wind_spd_val = 0;
    Real ocean_u = 0, ocean_v = 0;
};

struct MYNNMassFluxTerms
{
    PblEddyMfColumn mf_w_flux, mflux_thl, mflux_qt, mflux_qv, mflux_qc, mflux_u, mflux_v;
    PblEddyMfColumn mf_w_cloud_num, mflux_ice_n, mflux_wet_aero_n, mflux_ice_aero_n, mflux_bc_aero_n;
    PblEddyMfColumn dn_mass_flux, solve_flux_thl, solve_flux_qt, solve_flux_qv, solve_flux_qc, solve_flux_u, solve_flux_v;
    PblEddyMfColumn subsided_thl, subsided_qv, subsided_u, subsided_v;
    PblEddyMfColumn detrain_thl, detrained_qv, detrained_qc, detrained_u, detrained_v;
};

struct MYNNSpeciesSwitches
{
    bool qc = true, qi = false, qnc = false, qni = false, qs = false;
    bool wet_aero_n = false, ice_aero_n = false, bc_aero_n = false, o3_mix = false;
};

struct MYNNDeltaFields
{
    PblEddyMfColumn du, dv, dth, dqv, dqc, dqi, dqs, dq_cloud_number, dq_ice_number, dwet_aero_n, dice_aero_n, dbc_aero_n, do3_mix;
    PblEddyMfColumn uw, vw, vert_flux_thl, wqv;
};

constexpr int mynn_increments_nwork = 23;

AMREX_GPU_HOST_DEVICE inline
void clamp_moisture (int nz, Real timestep_sec, PblEddyMfColumn dp, PblEddyMfColumn pressure_ratio_pow,
                     PblEddyMfColumn qv, PblEddyMfColumn qc, PblEddyMfColumn qi, PblEddyMfColumn qs, PblEddyMfColumn th,
                     PblEddyMfColumn dqv, PblEddyMfColumn dqc, PblEddyMfColumn dqi, PblEddyMfColumn dqs, PblEddyMfColumn dth,
                     const PblEddyMfConstants& c) noexcept
{
    constexpr Real vapor_floor = Real(1e-20), cloud_floor = Real(0.0), ice_floor = Real(0.0);
    const Real lv_over_cp_v = c.lv_over_cp_v();
    const Real sub_over_cp = c.sub_over_cp();

    Real vapor_deficit = Real(0.0);
    for (int k = nz-1; k >= 0; --k) {
        const Real cloud_deficit = amrex::max(Real(0.0), cloud_floor - qc(k));
        const Real ice_deficit = amrex::max(Real(0.0), ice_floor - qi(k));
        const Real snow_deficit = amrex::max(Real(0.0), ice_floor - qs(k));

        dqc(k) = dqc(k) + cloud_deficit/timestep_sec;
        dqi(k) = dqi(k) + ice_deficit/timestep_sec;
        dqs(k) = dqs(k) + snow_deficit/timestep_sec;
        dqv(k) = dqv(k) - (cloud_deficit + ice_deficit + snow_deficit)/timestep_sec;
        dth(k) = dth(k) + lv_over_cp_v/pressure_ratio_pow(k)*(cloud_deficit/timestep_sec) + sub_over_cp/pressure_ratio_pow(k)*((ice_deficit + snow_deficit)/timestep_sec);
        qc(k) = qc(k) + cloud_deficit;
        qi(k) = qi(k) + ice_deficit;
        qs(k) = qs(k) + snow_deficit;
        qv(k) = qv(k) - cloud_deficit - ice_deficit - snow_deficit;
        th(k) = th(k) + lv_over_cp_v/pressure_ratio_pow(k)*cloud_deficit + sub_over_cp/pressure_ratio_pow(k)*(ice_deficit + snow_deficit);

        vapor_deficit   = amrex::max(Real(0.0), vapor_floor - qv(k));
        dqv(k) = dqv(k) + vapor_deficit/timestep_sec;
        qv(k)  = qv(k) + vapor_deficit;
        if (k != 0) {
            qv(k-1)  = qv(k-1)  - vapor_deficit*dp(k)/dp(k-1);
            dqv(k-1) = dqv(k-1) - vapor_deficit*dp(k)/dp(k-1)/timestep_sec;
        }
        qv(k) = amrex::max(qv(k), vapor_floor);
        qc(k) = amrex::max(qc(k), cloud_floor);
        qi(k) = amrex::max(qi(k), ice_floor);
        qs(k) = amrex::max(qs(k), ice_floor);
    }

    if (vapor_deficit > Real(1.e-20)) {
        Real sum = Real(0.0);
        for (int k = 0; k < nz; ++k) {
            if (qv(k) > Real(2.0)*vapor_floor) { sum = sum + qv(k)*dp(k); }
        }
        const Real aa = vapor_deficit*dp(0)/amrex::max(Real(1.e-20), sum);
        if (aa < Real(0.5)) {
            for (int k = 0; k < nz; ++k) {
                if (qv(k) > Real(2.0)*vapor_floor) {
                    const Real dum = aa*qv(k);
                    qv(k)  = qv(k) - dum;
                    dqv(k) = dqv(k) - dum/timestep_sec;
                }
            }
        }
    }
}

enum class BottomFlux { None, Applied };

namespace detail {

AMREX_GPU_HOST_DEVICE inline
void implicit_scalar (int nz, Real timestep_sec, PblEddyMfColumn phi, PblEddyMfColumn canopy_coef_b,
                        PblEddyMfColumn dtz, PblEddyMfColumn scalar_exch_dz, PblEddyMfColumn rhoinv,
                        PblEddyMfColumn mf_w_flux, PblEddyMfColumn up_phi_flux, PblEddyMfColumn dn_mass_flux, PblEddyMfColumn dn_phi_flux,
                        BottomFlux sfc, Real rho_surf, Real flux,
                        PblEddyMfColumn src0, PblEddyMfColumn ex1, PblEddyMfColumn ex2, PblEddyMfColumn ex3,
                        PblEddyMfColumn a, PblEddyMfColumn b, PblEddyMfColumn cc, PblEddyMfColumn d, PblEddyMfWorkspace& ws) noexcept
{
    const int kte = nz - 1;
    const bool up = mf_w_flux.valid();
    const bool dn = dn_mass_flux.valid();

    int k = 0;
    a(k) = -dtz(k)*scalar_exch_dz(k)*rhoinv(k);
    b(k) = Real(1.) + dtz(k)*(scalar_exch_dz(k+1) + scalar_exch_dz(k))*rhoinv(k);
    cc(k) = -dtz(k)*scalar_exch_dz(k+1)*rhoinv(k);
    if (up) {
        b(k)  = b(k)  - Real(0.5)*dtz(k)*rhoinv(k)*mf_w_flux(k+1);
        cc(k) = cc(k) - Real(0.5)*dtz(k)*rhoinv(k)*mf_w_flux(k+1);
    }
    if (dn) {
        b(k)  = b(k)  - Real(0.5)*dtz(k)*rhoinv(k)*dn_mass_flux(k+1);
        cc(k) = cc(k) - Real(0.5)*dtz(k)*rhoinv(k)*dn_mass_flux(k+1);
    }
    d(k) = phi(k);
    if (sfc == BottomFlux::Applied) { d(k) = d(k) + dtz(k)*rho_surf*flux*rhoinv(k); }
    if (src0.valid())   { d(k) = d(k) + src0(k)*timestep_sec; }
    if (up)             { d(k) = d(k) - dtz(k)*rhoinv(k)*up_phi_flux(k+1); }
    if (dn)             { d(k) = d(k) - dtz(k)*rhoinv(k)*dn_phi_flux(k+1); }
    if (ex1.valid())    { d(k) = d(k) + ex1(k)*timestep_sec; }
    if (ex2.valid())    { d(k) = d(k) + ex2(k)*timestep_sec; }
    if (ex3.valid())    { d(k) = d(k) + ex3(k)*timestep_sec; }

    for (k = 1; k <= kte-1; ++k) {
        a(k) = -dtz(k)*scalar_exch_dz(k)*rhoinv(k);
        b(k) = Real(1.) + dtz(k)*(scalar_exch_dz(k) + scalar_exch_dz(k+1))*rhoinv(k);
        cc(k) = -dtz(k)*scalar_exch_dz(k+1)*rhoinv(k);
        if (up) {
            a(k)  = a(k)  + Real(0.5)*dtz(k)*rhoinv(k)*mf_w_flux(k);
            b(k)  = b(k)  + Real(0.5)*dtz(k)*rhoinv(k)*(mf_w_flux(k) - mf_w_flux(k+1));
            cc(k) = cc(k) - Real(0.5)*dtz(k)*rhoinv(k)*mf_w_flux(k+1);
        }
        if (dn) {
            a(k)  = a(k)  + Real(0.5)*dtz(k)*rhoinv(k)*dn_mass_flux(k);
            b(k)  = b(k)  + Real(0.5)*dtz(k)*rhoinv(k)*(dn_mass_flux(k) - dn_mass_flux(k+1));
            cc(k) = cc(k) - Real(0.5)*dtz(k)*rhoinv(k)*dn_mass_flux(k+1);
        }
        d(k) = phi(k);
        if (src0.valid()) { d(k) = d(k) + src0(k)*timestep_sec; }
        if (up)           { d(k) = d(k) + dtz(k)*rhoinv(k)*(up_phi_flux(k) - up_phi_flux(k+1)); }
        if (dn)           { d(k) = d(k) + dtz(k)*rhoinv(k)*(dn_phi_flux(k) - dn_phi_flux(k+1)); }
        if (ex1.valid())  { d(k) = d(k) + ex1(k)*timestep_sec; }
        if (ex2.valid())  { d(k) = d(k) + ex2(k)*timestep_sec; }
        if (ex3.valid())  { d(k) = d(k) + ex3(k)*timestep_sec; }
    }

    a(kte) = Real(0.);
    b(kte) = Real(1.);
    cc(kte) = Real(0.);
    d(kte) = phi(kte);

    solve_tridiag(nz, a, b, cc, d, canopy_coef_b, ws);
}

AMREX_GPU_HOST_DEVICE inline
void implicit_momentum (int nz, Real timestep_sec, PblEddyMfColumn phi, PblEddyMfColumn canopy_coef_b,
                          PblEddyMfColumn dtz, PblEddyMfColumn mom_diff_coef, PblEddyMfColumn rhoinv,
                          PblEddyMfColumn mf_w_flux, PblEddyMfColumn up_phi_flux, PblEddyMfColumn dn_mass_flux, PblEddyMfColumn dn_phi_flux,
                          PblEddyMfColumn sub, PblEddyMfColumn det, Real mf_tke_on,
                          Real rho_surf, Real ust, Real wind_spd_val, Real ocean_vel,
                          PblEddyMfColumn a, PblEddyMfColumn b, PblEddyMfColumn cc, PblEddyMfColumn d, PblEddyMfWorkspace& ws) noexcept
{
    const int kte = nz - 1;
    int k = 0;
    a(k) = -dtz(k)*mom_diff_coef(k)*rhoinv(k);
    b(k) = Real(1.) + dtz(k)*(mom_diff_coef(k+1) + rho_surf*(ust*ust)/wind_spd_val)*rhoinv(k)
         - Real(0.5)*dtz(k)*rhoinv(k)*mf_w_flux(k+1)*mf_tke_on
         - Real(0.5)*dtz(k)*rhoinv(k)*dn_mass_flux(k+1)*mf_tke_on;
    cc(k) = -dtz(k)*mom_diff_coef(k+1)*rhoinv(k)
          - Real(0.5)*dtz(k)*rhoinv(k)*mf_w_flux(k+1)*mf_tke_on
          - Real(0.5)*dtz(k)*rhoinv(k)*dn_mass_flux(k+1)*mf_tke_on;
    d(k) = phi(k) + dtz(k)*ocean_vel*(ust*ust)/wind_spd_val
         - dtz(k)*rhoinv(k)*up_phi_flux(k+1)*mf_tke_on
         + dtz(k)*rhoinv(k)*dn_phi_flux(k+1)*mf_tke_on
         + sub(k)*timestep_sec + det(k)*timestep_sec;

    for (k = 1; k <= kte-1; ++k) {
        a(k) = -dtz(k)*mom_diff_coef(k)*rhoinv(k)
             + Real(0.5)*dtz(k)*rhoinv(k)*mf_w_flux(k)*mf_tke_on
             + Real(0.5)*dtz(k)*rhoinv(k)*dn_mass_flux(k)*mf_tke_on;
        b(k) = Real(1.) + dtz(k)*(mom_diff_coef(k) + mom_diff_coef(k+1))*rhoinv(k)
             + Real(0.5)*dtz(k)*rhoinv(k)*(mf_w_flux(k) - mf_w_flux(k+1))*mf_tke_on
             + Real(0.5)*dtz(k)*rhoinv(k)*(dn_mass_flux(k) - dn_mass_flux(k+1))*mf_tke_on;
        cc(k) = -dtz(k)*mom_diff_coef(k+1)*rhoinv(k)
              - Real(0.5)*dtz(k)*rhoinv(k)*mf_w_flux(k+1)*mf_tke_on
              - Real(0.5)*dtz(k)*rhoinv(k)*dn_mass_flux(k+1)*mf_tke_on;
        d(k) = phi(k) + dtz(k)*rhoinv(k)*(up_phi_flux(k) - up_phi_flux(k+1))*mf_tke_on
             - dtz(k)*rhoinv(k)*(dn_phi_flux(k) - dn_phi_flux(k+1))*mf_tke_on
             + sub(k)*timestep_sec + det(k)*timestep_sec;
    }

    a(kte) = Real(0);
    b(kte) = Real(1.);
    cc(kte) = Real(0.);
    d(kte) = phi(kte);

    solve_tridiag(nz, a, b, cc, d, canopy_coef_b, ws);
}

AMREX_GPU_HOST_DEVICE inline
void flux_at_faces (int nz, PblEddyMfColumn canopy_coef_b, PblEddyMfColumn kdz, PblEddyMfColumn rho_face_mynn,
                     PblEddyMfColumn mf_w_flux, PblEddyMfColumn up_phi_flux, PblEddyMfColumn dn_mass_flux, PblEddyMfColumn dn_phi_flux,
                     Real mf_gate, Real downdraft_sign, PblEddyMfColumn flux) noexcept
{
    for (int k = 1; k < nz; ++k) {
        const Real phi_face = Real(0.5)*(canopy_coef_b(k-1) + canopy_coef_b(k));
        Real f = -kdz(k)*(canopy_coef_b(k) - canopy_coef_b(k-1));
        if (mf_w_flux.valid())  { f = f + mf_gate*(up_phi_flux(k) - mf_w_flux(k)*phi_face); }
        if (dn_mass_flux.valid()) { f = f + mf_gate*(downdraft_sign*dn_phi_flux(k) - dn_mass_flux(k)*phi_face); }
        flux(k) = f/rho_face_mynn(k);
    }
}

}

AMREX_GPU_HOST_DEVICE inline
void mynn_increments (int nz, Real timestep_sec,
                      const MYNNStateProfiles& col, const MYNNSurfaceBoundary& sfc,
                      const MYNNMassFluxTerms& mf, const MYNNSpeciesSwitches& flag,
                      const PblEddyMfOptions& opt, const MYNNDeltaFields& out,
                      PblEddyMfWorkspace& ws, const PblEddyMfConstants& c) noexcept
{
    const int kte = nz - 1;
    const Real virt_temp_coef  = c.virt_temp_coef();
    const Real lv_over_cp_v = c.lv_over_cp_v();
    const Real sub_over_cp = c.sub_over_cp();

    PblEddyMfWorkspaceScope scope(ws);
    PblEddyMfColumn dtz    = ws.get();
    PblEddyMfColumn layer_dp   = ws.get();
    PblEddyMfColumn rhoinv = ws.get();
    PblEddyMfColumn rho_face_mynn   = ws.get();
    PblEddyMfColumn scalar_exch_dz   = ws.get();
    PblEddyMfColumn mom_diff_coef   = ws.get();
    PblEddyMfColumn a = ws.get(), b = ws.get(), cc = ws.get(), d = ws.get(), x = ws.get();
    PblEddyMfColumn vapor_mix_new = ws.get(), cloud_mix_new = ws.get(), ice_mix_new = ws.get(), snow_mix_new = ws.get(), total_water_new = ws.get();
    PblEddyMfColumn ice_num_new = ws.get(), cloud_num_new = ws.get(), water_aer_num_new = ws.get(), ice_aer_num_new = ws.get(), soot_aer_num_new = ws.get();
    const PblEddyMfColumn none{};

    const Real mf_tke_on = (opt.mass_flux_momentum == 0) ? Real(0.0) : Real(1.0);

    const Real rho_surf = sfc.ground_pres_val/(c.r_d*(col.tk(0) + virt_temp_coef*col.qv(0)));

    dtz(0)    = timestep_sec/col.dz(0);
    rho_face_mynn(0)   = col.rho(0);
    rhoinv(0) = Real(1.)/col.rho(0);
    scalar_exch_dz(0)   = rho_face_mynn(0)*col.dfh(0);
    mom_diff_coef(0)   = rho_face_mynn(0)*col.dfm(0);
    layer_dp(0)   = sfc.ground_pres_val - (col.p(1)*col.dz(0) + col.p(0)*col.dz(1))/(col.dz(0) + col.dz(1));
    for (int k = 1; k <= kte; ++k) {
        dtz(k)    = timestep_sec/col.dz(k);
        rho_face_mynn(k)   = (col.rho(k)*col.dz(k-1) + col.rho(k-1)*col.dz(k))/(col.dz(k-1) + col.dz(k));
        rho_face_mynn(k)   = amrex::max(rho_face_mynn(k), Real(1E-4));
        rhoinv(k) = Real(1.)/amrex::max(col.rho(k), Real(1E-4));
        scalar_exch_dz(k)   = rho_face_mynn(k)*col.dfh(k);
        mom_diff_coef(k)   = rho_face_mynn(k)*col.dfm(k);
    }
    for (int k = 1; k <= kte-1; ++k) {
        layer_dp(k) = (col.p(k)*col.dz(k-1) + col.p(k-1)*col.dz(k))/(col.dz(k) + col.dz(k-1))
                - (col.p(k+1)*col.dz(k) + col.p(k)*col.dz(k+1))/(col.dz(k) + col.dz(k+1));
    }
    layer_dp(kte)  = layer_dp(kte-1);
    rho_face_mynn(kte+1) = rho_face_mynn(kte);
    scalar_exch_dz(kte+1) = rho_face_mynn(kte+1)*col.dfh(kte);
    mom_diff_coef(kte+1) = rho_face_mynn(kte+1)*col.dfm(kte);

    for (int k = 1; k <= kte-1; ++k) {
        scalar_exch_dz(k) = amrex::max(scalar_exch_dz(k), Real(0.5)*mf.mf_w_flux(k));
        scalar_exch_dz(k) = amrex::max(scalar_exch_dz(k), Real(-0.5)*(mf.mf_w_flux(k) - mf.mf_w_flux(k+1)));
        mom_diff_coef(k) = amrex::max(mom_diff_coef(k), Real(0.5)*mf.mf_w_flux(k));
        mom_diff_coef(k) = amrex::max(mom_diff_coef(k), Real(-0.5)*(mf.mf_w_flux(k) - mf.mf_w_flux(k+1)));
    }

    for (int k = 0; k < nz; ++k) { out.dth(k) = Real(0.0); }

    auto surface_drag = [&] (Real phi0, Real ocean_vel) {
        return -(rho_surf*phi0 - col.rho(0)*ocean_vel)*(sfc.ust*sfc.ust)/sfc.wind_spd_val/rho_surf;
    };

    detail::implicit_momentum(nz, timestep_sec, col.u, x, dtz, mom_diff_coef, rhoinv,
                                mf.mf_w_flux, mf.mflux_u, mf.dn_mass_flux, mf.solve_flux_u, mf.subsided_u, mf.detrained_u,
                                mf_tke_on, rho_surf, sfc.ust, sfc.wind_spd_val, sfc.ocean_u, a, b, cc, d, ws);
    for (int k = 0; k < nz; ++k) { out.du(k) = (x(k) - col.u(k))/timestep_sec; }
    if (out.uw.valid()) {
        out.uw(0) = surface_drag(x(0), sfc.ocean_u);
        detail::flux_at_faces(nz, x, mom_diff_coef, rho_face_mynn, mf.mf_w_flux, mf.mflux_u, mf.dn_mass_flux, mf.solve_flux_u,
                               mf_tke_on, Real(-1.), out.uw);
    }

    detail::implicit_momentum(nz, timestep_sec, col.v, x, dtz, mom_diff_coef, rhoinv,
                                mf.mf_w_flux, mf.mflux_v, mf.dn_mass_flux, mf.solve_flux_v, mf.subsided_v, mf.detrained_v,
                                mf_tke_on, rho_surf, sfc.ust, sfc.wind_spd_val, sfc.ocean_v, a, b, cc, d, ws);
    for (int k = 0; k < nz; ++k) { out.dv(k) = (x(k) - col.v(k))/timestep_sec; }
    if (out.vw.valid()) {
        out.vw(0) = surface_drag(x(0), sfc.ocean_v);
        detail::flux_at_faces(nz, x, mom_diff_coef, rho_face_mynn, mf.mf_w_flux, mf.mflux_v, mf.dn_mass_flux, mf.solve_flux_v,
                               mf_tke_on, Real(-1.), out.vw);
    }

    detail::implicit_scalar(nz, timestep_sec, col.thl, x, dtz, scalar_exch_dz, rhoinv,
                              mf.mf_w_flux, mf.mflux_thl, mf.dn_mass_flux, mf.solve_flux_thl,
                              BottomFlux::Applied, rho_surf, sfc.flt, col.tcd,
                              col.tke_heating, mf.subsided_thl, mf.detrain_thl, a, b, cc, d, ws);
    for (int k = 0; k < nz; ++k) { col.thl(k) = x(k); }
    if (out.vert_flux_thl.valid()) {
        out.vert_flux_thl(0) = sfc.flt;
        detail::flux_at_faces(nz, x, scalar_exch_dz, rho_face_mynn, mf.mf_w_flux, mf.mflux_thl, mf.dn_mass_flux, mf.solve_flux_thl,
                               Real(1.), Real(1.), out.vert_flux_thl);
    }

    if (opt.total_water_mixing > 0) {
        detail::implicit_scalar(nz, timestep_sec, col.sqw, total_water_new, dtz, scalar_exch_dz, rhoinv,
                                  mf.mf_w_flux, mf.mflux_qt, mf.dn_mass_flux, mf.solve_flux_qt,
                                  BottomFlux::Applied, rho_surf, sfc.flq, col.qcd,
                                  none, none, none, a, b, cc, d, ws);
        if (out.wqv.valid()) {
            out.wqv(0) = sfc.flq;
            detail::flux_at_faces(nz, total_water_new, scalar_exch_dz, rho_face_mynn, mf.mf_w_flux, mf.mflux_qt, mf.dn_mass_flux, mf.solve_flux_qt,
                                   Real(1.), Real(1.), out.wqv);
        }
    } else {
        for (int k = 0; k < nz; ++k) { total_water_new(k) = col.sqw(k); }
    }

    if (opt.total_water_mixing == 0) {
        if (opt.cloud_mix_mode > 0 && flag.qc) {
            detail::implicit_scalar(nz, timestep_sec, col.sqc, cloud_mix_new, dtz, scalar_exch_dz, rhoinv,
                                      mf.mf_w_flux, mf.mflux_qc, mf.dn_mass_flux, mf.solve_flux_qc,
                                      BottomFlux::Applied, rho_surf, sfc.flux_qc, col.qcd,
                                      mf.detrained_qc, none, none, a, b, cc, d, ws);
        } else {
            for (int k = 0; k < nz; ++k) { cloud_mix_new(k) = col.sqc(k); }
        }

        Real vap_flux_mynn = sfc.flux_qv;
        if (vap_flux_mynn < Real(0.0)) {
            vap_flux_mynn = amrex::max(vap_flux_mynn, (amrex::min(Real(0.9)*col.sqv(0) - Real(1e-8), Real(0.0))/dtz(0)));
        }
        detail::implicit_scalar(nz, timestep_sec, col.sqv, vapor_mix_new, dtz, scalar_exch_dz, rhoinv,
                                  mf.mf_w_flux, mf.mflux_qv, mf.dn_mass_flux, mf.solve_flux_qv,
                                  BottomFlux::Applied, rho_surf, vap_flux_mynn, col.qcd,
                                  mf.subsided_qv, mf.detrained_qv, none, a, b, cc, d, ws);
        if (out.wqv.valid()) {
            out.wqv(0) = vap_flux_mynn;
            detail::flux_at_faces(nz, vapor_mix_new, scalar_exch_dz, rho_face_mynn, mf.mf_w_flux, mf.mflux_qv, mf.dn_mass_flux, mf.solve_flux_qv,
                                   Real(1.), Real(1.), out.wqv);
        }
    } else {
        for (int k = 0; k < nz; ++k) { vapor_mix_new(k) = col.sqv(k); }
    }

    if (opt.cloud_mix_mode > 0 && flag.qi) {
        detail::implicit_scalar(nz, timestep_sec, col.sqi, ice_mix_new, dtz, scalar_exch_dz, rhoinv,
                                  none, none, none, none, BottomFlux::None, rho_surf, Real(0),
                                  none, none, none, none, a, b, cc, d, ws);
    } else {
        for (int k = 0; k < nz; ++k) { ice_mix_new(k) = col.sqi(k); }
    }

    for (int k = 0; k < nz; ++k) { snow_mix_new(k) = col.sqs(k); }

    auto mix_count = [&] (bool on, PblEddyMfColumn q, PblEddyMfColumn up_q_flux, PblEddyMfColumn q2)
    {
        if (opt.cloud_mix_mode > 0 && on && opt.scalar_mixing_mode > 0) {
            detail::implicit_scalar(nz, timestep_sec, q, q2, dtz, scalar_exch_dz, rhoinv,
                                      mf.mf_w_flux, up_q_flux, none, none, BottomFlux::None, rho_surf, Real(0),
                                      none, none, none, none, a, b, cc, d, ws);
        } else {
            for (int k = 0; k < nz; ++k) { q2(k) = q(k); }
        }
    };
    mix_count(flag.qni,   col.qni,   mf.mflux_ice_n,   ice_num_new);
    mix_count(flag.qnc,   col.qnc,   mf.mf_w_cloud_num,   cloud_num_new);
    mix_count(flag.wet_aero_n, col.wet_aero_n, mf.mflux_wet_aero_n, water_aer_num_new);
    mix_count(flag.ice_aero_n, col.ice_aero_n, mf.mflux_ice_aero_n, ice_aer_num_new);
    mix_count(flag.bc_aero_n, col.bc_aero_n, mf.mflux_bc_aero_n, soot_aer_num_new);

    if (flag.o3_mix) {
        detail::implicit_scalar(nz, timestep_sec, col.o3_mix, x, dtz, scalar_exch_dz, rhoinv,
                                  none, none, none, none, BottomFlux::None, rho_surf, Real(0),
                                  none, none, none, none, a, b, cc, d, ws);
        for (int k = 0; k < nz; ++k) { out.do3_mix(k) = (x(k) - col.o3_mix(k))/timestep_sec; }
    } else {
        for (int k = 0; k < nz; ++k) { out.do3_mix(k) = Real(0.0); }
    }

    if (opt.total_water_mixing > 0) {
        for (int k = 0; k < nz; ++k) {
            const Real pot_temp_new = col.thl(k) + lv_over_cp_v/col.pressure_ratio_pow(k)*col.sqc(k)
                              + sub_over_cp/col.pressure_ratio_pow(k)*col.sqi(k);
            const Real t    = pot_temp_new*col.pressure_ratio_pow(k);
            const Real saturation_mix = qv_sat_blend(t, col.p(k), c);
            if (col.sqc(k) > Real(0.0) || col.sqi(k) > Real(0.0)) {
                vapor_mix_new(k) = amrex::min(total_water_new(k), saturation_mix);
                const Real cloud_share = col.sqc(k)/(col.sqc(k) + col.sqi(k));
                const Real ice_share = col.sqi(k)/(col.sqc(k) + col.sqi(k));
                const Real cond_amount = amrex::max(total_water_new(k) - saturation_mix, Real(0.0));
                cloud_mix_new(k) = cond_amount*cloud_share;
                ice_mix_new(k) = cond_amount*ice_share;
            } else {
                vapor_mix_new(k) = total_water_new(k);
                ice_mix_new(k) = Real(0.0);
                cloud_mix_new(k) = Real(0.0);
            }
        }
    }

    for (int k = 0; k < nz; ++k) { out.dqv(k) = (vapor_mix_new(k) - col.sqv(k))/timestep_sec; }

    if (opt.cloud_mix_mode > 0) {
        for (int k = 0; k < nz; ++k) {
            out.dqc(k)  = flag.qc ? (cloud_mix_new(k) - col.sqc(k))/timestep_sec : Real(0.);
            out.dq_cloud_number(k) = (flag.qnc && opt.scalar_mixing_mode > 0) ? (cloud_num_new(k) - col.qnc(k))/timestep_sec : Real(0.);
            out.dqi(k)  = flag.qi ? (ice_mix_new(k) - col.sqi(k))/timestep_sec : Real(0.);
            out.dqs(k)  = Real(0.);
            out.dq_ice_number(k) = (flag.qni && opt.scalar_mixing_mode > 0) ? (ice_num_new(k) - col.qni(k))/timestep_sec : Real(0.);
        }
    } else {
        for (int k = 0; k < nz; ++k) {
            out.dqc(k) = Real(0.); out.dq_cloud_number(k) = Real(0.); out.dqi(k) = Real(0.);
            out.dq_ice_number(k) = Real(0.); out.dqs(k) = Real(0.);
        }
    }

    clamp_moisture(nz, timestep_sec, layer_dp, col.pressure_ratio_pow, vapor_mix_new, cloud_mix_new, ice_mix_new, snow_mix_new, col.thl,
                   out.dqv, out.dqc, out.dqi, out.dqs, out.dth, c);

    for (int k = 0; k < nz; ++k) {
        if (out.do3_mix(k)*timestep_sec + col.o3_mix(k) < Real(0.)) {
            out.do3_mix(k) = -col.o3_mix(k)*Real(0.99)/timestep_sec;
        }
    }

    if (flag.qi) {
        for (int k = 0; k < nz; ++k) {
            out.dth(k) = (col.thl(k) + lv_over_cp_v/col.pressure_ratio_pow(k)*cloud_mix_new(k)
                          + sub_over_cp/col.pressure_ratio_pow(k)*(ice_mix_new(k)) - col.th(k))/timestep_sec;
        }
    } else {
        for (int k = 0; k < nz; ++k) {
            out.dth(k) = (col.thl(k) + lv_over_cp_v/col.pressure_ratio_pow(k)*cloud_mix_new(k) - col.th(k))/timestep_sec;
        }
    }

    for (int k = 0; k < nz; ++k) {
        const bool aer_pair_on = flag.wet_aero_n && flag.ice_aero_n && opt.scalar_mixing_mode > 0;
        out.dwet_aero_n(k) = aer_pair_on ? (water_aer_num_new(k) - col.wet_aero_n(k))/timestep_sec : Real(0.);
        out.dice_aero_n(k) = aer_pair_on ? (ice_aer_num_new(k) - col.ice_aero_n(k))/timestep_sec : Real(0.);
        out.dbc_aero_n(k) = (flag.bc_aero_n && opt.scalar_mixing_mode > 0) ? (soot_aer_num_new(k) - col.bc_aero_n(k))/timestep_sec : Real(0.);
    }
}

constexpr int mynn_diffuse_scalar_nwork = 10;

AMREX_GPU_HOST_DEVICE inline
void mynn_diffuse_scalar (int nz, Real timestep_sec, PblEddyMfColumn dz, PblEddyMfColumn rho, PblEddyMfColumn diff_heat,
                      PblEddyMfColumn phi, PblEddyMfColumn dphi, PblEddyMfWorkspace& ws) noexcept
{
    const int kte = nz - 1;
    PblEddyMfWorkspaceScope scope(ws);
    PblEddyMfColumn dtz = ws.get(), rhoinv = ws.get(), scalar_exch_dz = ws.get();
    PblEddyMfColumn a = ws.get(), b = ws.get(), cc = ws.get(), d = ws.get(), x = ws.get();
    const PblEddyMfColumn none{};

    dtz(0)    = timestep_sec/dz(0);
    rhoinv(0) = Real(1.)/rho(0);
    scalar_exch_dz(0)   = Real(0.);
    for (int k = 1; k <= kte; ++k) {
        dtz(k)    = timestep_sec/dz(k);
        Real rho_face_mynn = (rho(k)*dz(k-1) + rho(k-1)*dz(k))/(dz(k-1) + dz(k));
        rho_face_mynn      = amrex::max(rho_face_mynn, Real(1E-4));
        rhoinv(k) = Real(1.)/amrex::max(rho(k), Real(1E-4));
        const Real dzk = Real(0.5)*(dz(k) + dz(k-1));
        scalar_exch_dz(k)   = rho_face_mynn*diff_heat(k)/dzk;
    }

    detail::implicit_scalar(nz, timestep_sec, phi, x, dtz, scalar_exch_dz, rhoinv, none, none, none, none,
                              BottomFlux::None, Real(0.), Real(0.), none, none, none, none,
                              a, b, cc, d, ws);
    for (int k = 0; k < nz; ++k) { dphi(k) = (x(k) - phi(k))/timestep_sec; }
}

}

#endif
