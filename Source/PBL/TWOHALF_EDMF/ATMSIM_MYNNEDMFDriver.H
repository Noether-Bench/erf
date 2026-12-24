#ifndef ATMSIM_MYNNEDMF_DRIVER_H_
#define ATMSIM_MYNNEDMF_DRIVER_H_


#include "ATMSIM_PblEddyMfColumn.H"
#include "ATMSIM_MYNNEDMFUtils.H"
#include "ATMSIM_MYNNEDMFLevel2.H"
#include "ATMSIM_MYNNEDMFLength.H"
#include "ATMSIM_MYNNEDMFInitialize.H"
#include "ATMSIM_MYNNEDMFTurbulence.H"
#include "ATMSIM_MYNNEDMFPredict.H"
#include "ATMSIM_PblEddyMfCondensation.H"
#include "ATMSIM_MYNNEDMFMassFlux.H"
#include "ATMSIM_MYNNEDMFTendencies.H"
#include "ATMSIM_MYNNEDMFTopdown.H"

namespace twohalf_edmf {

struct MYNNInputProfiles
{
    PblEddyMfColumn dz, u, v, w, th, tk, p, pressure_ratio_pow, rho;
    PblEddyMfColumn sqv, sqc, sqi, sqs;
    PblEddyMfColumn qnc, qni, wet_aero_n, ice_aero_n, bc_aero_n, o3_mix;
    PblEddyMfColumn rad_heating;

    Real dx    = 0;
    Real land_water_flag = 1;
    Real ust   = 0;
    Real hfx   = 0;
    Real qfx   = 0;
    Real ts    = 0;
    Real ps    = 0;
    Real wind_spd_val  = 0;
    Real ocean_u  = 0, ocean_v = 0;
};

struct MYNNStateFields
{
    PblEddyMfColumn qke, el, sh, sm, tsq, qsq, cov;
    PblEddyMfColumn bl_cloud_qc, bl_cloud_qi, pbl_cloud_fraction;
    Real bl_height = 0;
    Real inv_obuk = 0;
    int  k_bltop = 0;
};

struct MYNNOutputProfiles
{
    PblEddyMfColumn diff_mom, diff_heat, diff_moist;
    PblEddyMfColumn du, dv, dth, dqv, dqc, dqi, dqs, dq_cloud_number, dq_ice_number, dwet_aero_n, dice_aero_n, dbc_aero_n, do3_mix;
    PblEddyMfColumn uw, vw, vert_flux_thl, wqv;
    PblEddyMfColumn updraft_frac, updraft_w, massflux_qt, massflux_thl, updraft_entr, massflux_qc;
    PblEddyMfColumn subsided_thl, subsided_qv, detrain_thl, detrained_qv;
    Real max_plume_width = 0, max_mass_flux = 0, ztop_val = 0;
    int  top_idx = -1;
};

namespace detail {
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    PblEddyMfColumn pick_scratch (PblEddyMfColumn c, PblEddyMfWorkspace& ws) noexcept { return c.valid() ? c : ws.take_zeroed(); }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    PblEddyMfColumn gate_field (bool use, PblEddyMfColumn c, PblEddyMfColumn zero) noexcept { return (use && c.valid()) ? c : zero; }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    void derive_thermo_fields (int nz, const MYNNInputProfiles& in, PblEddyMfColumn sqi, PblEddyMfColumn zw, PblEddyMfColumn sqw,
                        PblEddyMfColumn thl, PblEddyMfColumn virt_pot_temp, const PblEddyMfConstants& c) noexcept
    {
        const Real lv_over_cp_v = c.lv_over_cp_v(), sub_over_cp = c.sub_over_cp(), virt_temp_coef = c.virt_temp_coef();
        for (int k = 0; k < nz; ++k) {
            zw(k) = (k == 0) ? Real(0.) : zw(k-1) + in.dz(k-1);
            sqw(k)    = in.sqv(k) + in.sqc(k) + sqi(k);
            thl(k)    = in.th(k) - lv_over_cp_v/in.pressure_ratio_pow(k)*in.sqc(k) - sub_over_cp/in.pressure_ratio_pow(k)*sqi(k);
            virt_pot_temp(k) = in.th(k)*(Real(1.) + virt_temp_coef*in.sqv(k));
        }
        zw(nz) = zw(nz-1) + in.dz(nz-1);
    }
}

constexpr int mynn_setup_state_nwork = 8 + turb_initialize_nwork;

AMREX_GPU_HOST_DEVICE inline
void mynn_setup_state (int nz, const MYNNInputProfiles& in, MYNNStateFields& st,
                       const PblEddyMfOptions& opt, bool with_ice, bool init_tke_flag,
                       PblEddyMfWorkspace& ws, const PblEddyMfConstants& c) noexcept
{
    PblEddyMfWorkspaceScope scope(ws);
    PblEddyMfColumn zero   = ws.take_zeroed();
    PblEddyMfColumn sqi    = detail::gate_field(with_ice, in.sqi, zero);
    PblEddyMfColumn zw     = ws.get();
    PblEddyMfColumn sqw    = ws.get();
    PblEddyMfColumn thl    = ws.get();
    PblEddyMfColumn virt_pot_temp = ws.get();
    PblEddyMfColumn updraft_w = ws.take_zeroed();
    PblEddyMfColumn updraft_frac = ws.take_zeroed();
    PblEddyMfColumn stoch_noise = ws.take_zeroed();

    for (int k = 0; k < nz; ++k) {
        st.sh(k) = st.sm(k) = st.el(k) = Real(0.);
        st.tsq(k) = st.qsq(k) = st.cov(k) = Real(0.);
        st.pbl_cloud_fraction(k) = st.bl_cloud_qc(k) = st.bl_cloud_qi(k) = Real(0.);
    }

    detail::derive_thermo_fields(nz, in, sqi, zw, sqw, thl, virt_pot_temp, c);

    if (init_tke_flag) {
        for (int k = 0; k < nz; ++k) {
            st.qke(k) = Real(5.)*in.ust*amrex::max((in.ust*Real(700.) - zw(k))
                                                   /(amrex::max(in.ust, Real(0.01))*Real(700.)), Real(0.01));
        }
    }

    find_pbl_depth(nz, st.bl_height, st.k_bltop, virt_pot_temp, st.qke, zw, in.dz, in.land_water_flag);

    Real bl_scale_weight = Real(1.0), shallow_scale = Real(1.0);
    if (opt.resolution_adaptive) { grid_weights(in.dx, st.bl_height, bl_scale_weight, shallow_scale); }

    turb_initialize(nz, in.land_water_flag, in.dz, in.dx, zw, in.u, in.v, thl, in.sqv,
                   st.bl_height, in.th, virt_pot_temp, st.sh, st.sm, in.ust, st.inv_obuk, st.el,
                   st.qke, st.tsq, st.qsq, st.cov, bl_scale_weight, st.pbl_cloud_fraction, opt.length_scale_mode,
                   updraft_w, updraft_frac, init_tke_flag, opt.stochastic_pert_mode, stoch_noise, c, ws);
}

constexpr int mynn_advance_state_nwork_local = 74;
constexpr int mynn_advance_state_nwork = mynn_advance_state_nwork_local +
    amrex::max(amrex::max(pbl_condensation_nwork, mass_flux_nwork),
               amrex::max(amrex::max(mym_diffusivities_nwork, predict_nwork), mynn_increments_nwork));

constexpr int mynn_advance_state_k_only_nwork = (mynn_advance_state_nwork_local - 14) +
    amrex::max(amrex::max(pbl_condensation_nwork, mass_flux_nwork),
               amrex::max(mym_diffusivities_nwork, predict_nwork));

AMREX_GPU_HOST_DEVICE inline
void mynn_advance_state (int nz, Real timestep_sec, const MYNNInputProfiles& in, MYNNStateFields& st,
                       MYNNOutputProfiles& out, const MYNNSpeciesSwitches& flag,
                       const PblEddyMfOptions& opt, bool with_tendencies,
                       PblEddyMfWorkspace& ws, const PblEddyMfConstants& c) noexcept
{
    PblEddyMfWorkspaceScope scope(ws);

    PblEddyMfColumn zero = ws.take_zeroed();
    PblEddyMfColumn sqi   = detail::gate_field(flag.qi, in.sqi, zero);
    PblEddyMfColumn sqs   = detail::gate_field(flag.qs, in.sqs, zero);
    PblEddyMfColumn qnc   = detail::gate_field(flag.qnc, in.qnc, zero);
    PblEddyMfColumn qni   = detail::gate_field(flag.qni, in.qni, zero);
    PblEddyMfColumn wet_aero_n = detail::gate_field(flag.wet_aero_n, in.wet_aero_n, zero);
    PblEddyMfColumn ice_aero_n = detail::gate_field(flag.ice_aero_n, in.ice_aero_n, zero);
    PblEddyMfColumn bc_aero_n = detail::gate_field(flag.bc_aero_n, in.bc_aero_n, zero);
    PblEddyMfColumn o3_mix = detail::gate_field(flag.o3_mix, in.o3_mix, zero);

    PblEddyMfColumn qv1 = ws.get();
    for (int k = 0; k < nz; ++k) { qv1(k) = in.sqv(k)/(Real(1.) - in.sqv(k)); }

    PblEddyMfColumn zw     = ws.get();
    PblEddyMfColumn sqw    = ws.get();
    PblEddyMfColumn thl    = ws.get();
    PblEddyMfColumn virt_pot_temp = ws.get();
    detail::derive_thermo_fields(nz, in, sqi, zw, sqw, thl, virt_pot_temp, c);

    const bool keep_cloud_state = opt.keep_bl_clouds > 0;
    PblEddyMfColumn bl_cloud_qc     = keep_cloud_state ? st.bl_cloud_qc     : ws.get();
    PblEddyMfColumn bl_cloud_qi     = keep_cloud_state ? st.bl_cloud_qi     : ws.get();
    PblEddyMfColumn pbl_cloud_fraction = keep_cloud_state ? st.pbl_cloud_fraction : ws.get();

    find_pbl_depth(nz, st.bl_height, st.k_bltop, virt_pot_temp, st.qke, zw, in.dz, in.land_water_flag);

    Real bl_scale_weight = Real(1.0), shallow_scale = Real(1.0);
    if (opt.resolution_adaptive) { grid_weights(in.dx, st.bl_height, bl_scale_weight, shallow_scale); }

    const Real cpm    = c.cp*(Real(1.) + Real(0.84)*qv1(0));
    const Real flux_qv   = in.qfx/in.rho(0);
    const Real flux_qc   = Real(0.0);
    const Real sfc_theta = in.ts/in.pressure_ratio_pow(0);
    const Real flq    = flux_qv + flux_qc;
    const Real flt    = in.hfx/(in.rho(0)*cpm) - c.lv_over_cp_v()*flux_qc/in.pressure_ratio_pow(0);
    const Real flux_tv   = flt + flux_qv*c.virt_temp_coef()*sfc_theta;
    st.inv_obuk = -c.kappa_const*c.gtr()*flux_tv/amrex::max(std::pow(in.ust, Real(3)), Real(1.0e-6));
    Real zet = Real(0.5)*in.dz(0)*st.inv_obuk;
    zet = amrex::min(amrex::max(zet, Real(-20.)), Real(20.));
    const Real wind_shear_fn = stab_fn_mom(zet, c);
    const Real pmz   = wind_shear_fn - zet;
    const Real phh   = stab_fn_heat(zet, c);

    PblEddyMfColumn vt  = ws.get();
    PblEddyMfColumn vq  = ws.get();
    PblEddyMfColumn sgm = ws.take_zeroed();
    PblEddyMfColumn stoch_noise = ws.take_zeroed();
    pbl_condensation(nz, in.dz, in.land_water_flag, thl, sqw, in.sqv, in.sqc, sqi, sqs, in.p, in.pressure_ratio_pow,
                     st.tsq, st.qsq, st.cov, st.sh, st.el, opt.cloud_pdf_mode,
                     bl_cloud_qc, bl_cloud_qi, pbl_cloud_fraction, st.bl_height, vt, vq, in.th, sgm,
                     opt.stochastic_pert_mode, stoch_noise, c);

    PblEddyMfColumn tke_topdown_prod = ws.take_zeroed();
    if (opt.top_down_mix_mode > 0 && in.rad_heating.valid()) {
        PblEddyMfWorkspaceScope topdown_scope(ws);
        PblEddyMfColumn kh_topdown = ws.get();
        Real kh_topdown_max;
        radcool_mixing(nz, in.dz, zw, flux_tv, in.land_water_flag, st.k_bltop, st.bl_height, in.sqc, sqi, sqw, thl,
                         in.th, in.pressure_ratio_pow, in.p, in.rho, virt_pot_temp, pbl_cloud_fraction, in.rad_heating,
                         kh_topdown_max, kh_topdown, tke_topdown_prod, c);
    }

    MassFluxOutput mf;
    mf.updraft_frac   = detail::pick_scratch(out.updraft_frac, ws);
    mf.updraft_w   = detail::pick_scratch(out.updraft_w, ws);
    mf.massflux_qt  = detail::pick_scratch(out.massflux_qt, ws);
    mf.massflux_thl = detail::pick_scratch(out.massflux_thl, ws);
    mf.updraft_entr = detail::pick_scratch(out.updraft_entr, ws);
    mf.massflux_qc  = detail::pick_scratch(out.massflux_qc, ws);
    for (int k = 0; k < nz; ++k) {
        mf.updraft_frac(k) = mf.updraft_w(k) = mf.massflux_qt(k) = Real(0.);
        mf.massflux_thl(k) = mf.updraft_entr(k) = mf.massflux_qc(k) = Real(0.);
    }
    mf.mf_w_flux = ws.take_zeroed(); mf.mflux_thl = ws.take_zeroed(); mf.mflux_qt = ws.take_zeroed();
    mf.mflux_qv = ws.take_zeroed(); mf.mflux_qc = ws.take_zeroed(); mf.mflux_u = ws.take_zeroed();
    mf.mflux_v = ws.take_zeroed(); mf.mf_w_twice_tke = ws.take_zeroed(); mf.mf_w_cloud_num = ws.take_zeroed();
    mf.mflux_ice_n = ws.take_zeroed(); mf.mflux_wet_aero_n = ws.take_zeroed();
    mf.mflux_ice_aero_n = ws.take_zeroed(); mf.mflux_bc_aero_n = ws.take_zeroed();
    mf.subsided_thl = detail::pick_scratch(out.subsided_thl, ws);
    mf.subsided_qv = detail::pick_scratch(out.subsided_qv, ws);
    mf.detrain_thl = detail::pick_scratch(out.detrain_thl, ws);
    mf.detrained_qv = detail::pick_scratch(out.detrained_qv, ws);
    for (int k = 0; k < nz; ++k) {
        mf.subsided_thl(k) = mf.subsided_qv(k) = mf.detrain_thl(k) = mf.detrained_qv(k) = Real(0.);
    }
    mf.subsided_u = ws.take_zeroed(); mf.subsided_v = ws.take_zeroed(); mf.detrained_qc = ws.take_zeroed();
    mf.detrained_u = ws.take_zeroed(); mf.detrained_v = ws.take_zeroed();

    out.max_plume_width = Real(0.); out.max_mass_flux = Real(0.); out.ztop_val = Real(0.); out.top_idx = -1;
    if (opt.mass_flux_enable > 0) {
        compute_mass_flux(nz, timestep_sec, zw, in.dz, in.p, in.rho, opt.mass_flux_momentum, opt.mass_flux_tke, opt.scalar_mixing_mode,
               in.u, in.v, in.w, in.th, thl, virt_pot_temp, in.tk, sqw, in.sqv, in.sqc, st.qke,
               qnc, qni, wet_aero_n, ice_aero_n, bc_aero_n, in.pressure_ratio_pow, vt, vq, flt, flux_tv, flq,
               st.bl_height, in.dx, in.land_water_flag, sfc_theta, mf, bl_cloud_qc, pbl_cloud_fraction,
               shallow_scale, stoch_noise, out.max_plume_width, out.top_idx, out.max_mass_flux, out.ztop_val, ws, c);
    }

    PblEddyMfColumn dfm = ws.get(), dfh = ws.get(), dfq = ws.get();
    PblEddyMfColumn tcd = ws.get(), qcd = ws.get();
    PblEddyMfColumn pdk = ws.get(), pdt = ws.get(), pdq = ws.get(), pdc = ws.get();
    PblEddyMfColumn shear_gen_term = ws.take_zeroed(), buoy_gen_term = ws.take_zeroed(), qwt = ws.take_zeroed(), tke_dissip = ws.take_zeroed();
    mym_diffusivities(nz, in.land_water_flag, opt.closure, in.dz, in.dx, zw, in.u, in.v, thl, virt_pot_temp,
                   in.sqc, sqw, st.qke, st.tsq, st.qsq, st.cov, vt, vq,
                   st.inv_obuk, flt, flux_tv, flq, st.bl_height, in.th, st.sh, st.sm, st.el,
                   dfm, dfh, dfq, tcd, qcd, pdk, pdt, pdq, pdc, shear_gen_term, buoy_gen_term, opt.energy_budget_diag,
                   bl_scale_weight, shallow_scale, pbl_cloud_fraction, opt.length_scale_mode, mf.updraft_w, mf.updraft_frac,
                   tke_topdown_prod, opt.stochastic_pert_mode, stoch_noise, c, ws);

    predict_closure(nz, opt.closure, timestep_sec, in.dz, in.ust, flt, flq, pmz, phh,
                st.el, dfq, in.rho, pdk, pdt, pdq, pdc, st.qke, st.tsq, st.qsq, st.cov,
                mf.mf_w_flux, mf.mf_w_twice_tke, opt.mass_flux_tke, qwt, tke_dissip, opt.energy_budget_diag, ws, c);

    PblEddyMfColumn diff_mom = detail::pick_scratch(out.diff_mom, ws);
    PblEddyMfColumn diff_heat = detail::pick_scratch(out.diff_heat, ws);
    PblEddyMfColumn diff_moist = detail::pick_scratch(out.diff_moist, ws);
    diff_mom(0) = diff_heat(0) = diff_moist(0) = Real(0.);
    for (int k = 1; k < nz; ++k) {
        const Real dzk = Real(0.5)*(in.dz(k) + in.dz(k-1));
        diff_mom(k) = dfm(k)*dzk;
        diff_heat(k) = dfh(k)*dzk;
        diff_moist(k) = dfq(k)*dzk;
    }

    if (!with_tendencies) { return; }

    PblEddyMfColumn tke_heating = ws.get();
    for (int k = 0; k < nz-1; ++k) {
        tke_heating(k) = amrex::min(amrex::max(Real(1.0)*std::pow(st.qke(k), Real(1.5))
                       /(closure::b1*amrex::max(Real(0.5)*(st.el(k) + st.el(k+1)), Real(1.)))/c.cp,
                       Real(0.0)), Real(0.002));
        tke_heating(k) = tke_heating(k)*std::exp(Real(-10000.)/amrex::max(in.p(k), Real(1.)));
    }
    tke_heating(nz-1) = Real(0.);

    MYNNStateProfiles tc;
    tc.dz = in.dz; tc.rho = in.rho; tc.p = in.p; tc.pressure_ratio_pow = in.pressure_ratio_pow;
    tc.u = in.u; tc.v = in.v; tc.th = in.th; tc.tk = in.tk; tc.qv = qv1;
    tc.qnc = qnc; tc.qni = qni;
    tc.thl = thl; tc.sqv = in.sqv; tc.sqc = in.sqc; tc.sqi = sqi; tc.sqs = zero; tc.sqw = sqw;
    tc.wet_aero_n = wet_aero_n; tc.ice_aero_n = ice_aero_n; tc.bc_aero_n = bc_aero_n; tc.o3_mix = o3_mix;
    tc.tcd = tcd; tc.qcd = qcd; tc.dfm = dfm; tc.dfh = dfh; tc.tke_heating = tke_heating;

    MYNNSurfaceBoundary sfc;
    sfc.ground_pres_val = in.ps; sfc.ust = in.ust; sfc.flt = flt; sfc.flq = flq; sfc.flux_qv = flux_qv;
    sfc.flux_qc = flux_qc; sfc.wind_spd_val = in.wind_spd_val; sfc.ocean_u = in.ocean_u; sfc.ocean_v = in.ocean_v;

    MYNNMassFluxTerms tm;
    tm.mf_w_flux = mf.mf_w_flux; tm.mflux_thl = mf.mflux_thl; tm.mflux_qt = mf.mflux_qt; tm.mflux_qv = mf.mflux_qv;
    tm.mflux_qc = mf.mflux_qc; tm.mflux_u = mf.mflux_u; tm.mflux_v = mf.mflux_v;
    tm.mf_w_cloud_num = mf.mf_w_cloud_num; tm.mflux_ice_n = mf.mflux_ice_n; tm.mflux_wet_aero_n = mf.mflux_wet_aero_n;
    tm.mflux_ice_aero_n = mf.mflux_ice_aero_n; tm.mflux_bc_aero_n = mf.mflux_bc_aero_n;
    tm.dn_mass_flux = tm.solve_flux_thl = tm.solve_flux_qt = tm.solve_flux_qv = tm.solve_flux_qc = tm.solve_flux_u = tm.solve_flux_v = zero;
    tm.subsided_thl = mf.subsided_thl; tm.subsided_qv = mf.subsided_qv; tm.subsided_u = mf.subsided_u; tm.subsided_v = mf.subsided_v;
    tm.detrain_thl = mf.detrain_thl; tm.detrained_qv = mf.detrained_qv; tm.detrained_qc = mf.detrained_qc;
    tm.detrained_u = mf.detrained_u; tm.detrained_v = mf.detrained_v;

    MYNNDeltaFields to;
    to.du = detail::pick_scratch(out.du, ws);         to.dv = detail::pick_scratch(out.dv, ws);
    to.dth = detail::pick_scratch(out.dth, ws);       to.dqv = detail::pick_scratch(out.dqv, ws);
    to.dqc = detail::pick_scratch(out.dqc, ws);       to.dqi = detail::pick_scratch(out.dqi, ws);
    to.dqs = detail::pick_scratch(out.dqs, ws);       to.dq_cloud_number = detail::pick_scratch(out.dq_cloud_number, ws);
    to.dq_ice_number = detail::pick_scratch(out.dq_ice_number, ws);     to.dwet_aero_n = detail::pick_scratch(out.dwet_aero_n, ws);
    to.dice_aero_n = detail::pick_scratch(out.dice_aero_n, ws); to.dbc_aero_n = detail::pick_scratch(out.dbc_aero_n, ws);
    to.do3_mix = detail::pick_scratch(out.do3_mix, ws);
    to.uw = out.uw; to.vw = out.vw; to.vert_flux_thl = out.vert_flux_thl; to.wqv = out.wqv;

    mynn_increments(nz, timestep_sec, tc, sfc, tm, flag, opt, to, ws, c);
}

}

#endif
