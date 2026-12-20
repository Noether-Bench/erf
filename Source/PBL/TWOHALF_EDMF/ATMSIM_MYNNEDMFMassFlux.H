#ifndef ATMSIM_MYNNEDMF_MASSFLUX_H_
#define ATMSIM_MYNNEDMF_MASSFLUX_H_


#include "ATMSIM_PblEddyMfColumn.H"
#include "ATMSIM_MYNNEDMFUtils.H"

namespace twohalf_edmf {

constexpr int mass_flux_nwork = 10;

struct MassFluxOutput
{
    PblEddyMfColumn updraft_frac, updraft_w, massflux_qt, massflux_thl, updraft_entr, massflux_qc;
    PblEddyMfColumn mf_w_flux, mflux_thl, mflux_qt, mflux_qv, mflux_qc, mflux_u, mflux_v, mf_w_twice_tke;
    PblEddyMfColumn mf_w_cloud_num, mflux_ice_n, mflux_wet_aero_n, mflux_ice_aero_n, mflux_bc_aero_n;
    PblEddyMfColumn subsided_thl, subsided_qv, subsided_u, subsided_v;
    PblEddyMfColumn detrain_thl, detrained_qv, detrained_qc, detrained_u, detrained_v;
};

AMREX_GPU_HOST_DEVICE inline
void compute_mass_flux (int nz, Real dt, PblEddyMfColumn zw, PblEddyMfColumn dz, PblEddyMfColumn p, PblEddyMfColumn rho,
             int mom_mix, int tke_mix, int scalar_mix,
             PblEddyMfColumn u, PblEddyMfColumn v, PblEddyMfColumn w, PblEddyMfColumn th, PblEddyMfColumn thl, PblEddyMfColumn thv, PblEddyMfColumn tk,
             PblEddyMfColumn qt, PblEddyMfColumn qv, PblEddyMfColumn qc, PblEddyMfColumn qke,
             PblEddyMfColumn qnc, PblEddyMfColumn qni, PblEddyMfColumn wet_aero_n, PblEddyMfColumn ice_aero_n, PblEddyMfColumn bc_aero_n,
             PblEddyMfColumn pressure_ratio_pow, PblEddyMfColumn vt, PblEddyMfColumn vq,
             Real flt, Real flux_tv, Real flq,
             Real bl_height, Real dx, Real surf_kind_code, Real ts,
             const MassFluxOutput& o,
             PblEddyMfColumn bl_cloud_qc, PblEddyMfColumn pbl_cloud_fraction,
             Real shallow_scale, PblEddyMfColumn stoch_pert_col,
             Real& max_plume_width, int& top_idx, Real& max_mass_flux, Real& ztop_val,
             PblEddyMfWorkspace& ws, const PblEddyMfConstants& c) noexcept
{
    constexpr int nup = 8;
    constexpr Real PlumeArea  = Real(0.10);
    constexpr Real lmax  = Real(1000.);
    constexpr Real lmin  = Real(300.);
    constexpr Real min_width_slope = Real(0.);
    constexpr Real width_mult  = Real(1.2);
    constexpr Real cloud_frac_min   = Real(0.5);
    constexpr Real flux_limit_frac = Real(0.75);
    constexpr Real DetrainCoef   = Real(1.)/Real(45.);
    constexpr Real dz_plume_max = Real(300.);
    constexpr Real SubsidCoef   = Real(0.25);
    constexpr Real pgf_coef  = Real(0.00);
    constexpr Real exp_frac_13 = Real(1.)/Real(3.);

    const int kts = 0;
    const int kte = nz - 1;
    const Real gravitational_accel  = c.gravitational_accel;
    const Real gtr   = c.gtr();
    const Real virt_temp_coef  = c.virt_temp_coef();
    const Real lv_over_cp_v = c.lv_over_cp_v();
    const Real tv0   = c.tv0();
    const bool water = (surf_kind_code - Real(1.5)) >= Real(0);

    PblEddyMfWorkspaceScope scope(ws);
    PblEddyMfColumn env_mean_thl = ws.get();
    PblEddyMfColumn env_mean_sqv = ws.get();
    PblEddyMfColumn env_mean_sqc = ws.get();
    PblEddyMfColumn env_mean_u   = ws.get();
    PblEddyMfColumn env_mean_v   = ws.get();
    PblEddyMfColumn env_area   = ws.get();
    PblEddyMfColumn env_w_face   = ws.get();
    PblEddyMfColumn rho_face_mynn     = ws.get();
    PblEddyMfColumn dzi      = ws.get();
    PblEddyMfColumn edmf_theta  = ws.get();

    auto clear_face_fluxes = [&] (int k)
    {
        o.mf_w_flux(k) = Real(0.); o.mflux_thl(k) = Real(0.); o.mflux_qt(k) = Real(0.);
        o.mflux_qv(k) = Real(0.); o.mflux_qc(k) = Real(0.); o.mflux_u(k) = Real(0.);
        o.mflux_v(k) = Real(0.); o.mf_w_twice_tke(k) = Real(0.); o.mf_w_cloud_num(k) = Real(0.);
        o.mflux_ice_n(k) = Real(0.); o.mflux_wet_aero_n(k) = Real(0.); o.mflux_ice_aero_n(k) = Real(0.);
        o.mflux_bc_aero_n(k) = Real(0.);
    };

    for (int k = 0; k < nz; ++k) {
        o.updraft_frac(k) = Real(0.); o.updraft_w(k) = Real(0.); o.massflux_qt(k) = Real(0.);
        o.massflux_thl(k) = Real(0.); o.updraft_entr(k) = Real(0.); o.massflux_qc(k) = Real(0.);
        o.subsided_thl(k) = Real(0.); o.subsided_qv(k) = Real(0.); o.subsided_u(k) = Real(0.); o.subsided_v(k) = Real(0.);
        o.detrain_thl(k) = Real(0.); o.detrained_qv(k) = Real(0.); o.detrained_qc(k) = Real(0.);
        o.detrained_u(k) = Real(0.); o.detrained_v(k) = Real(0.);
    }
    for (int k = 0; k <= nz; ++k) {
        clear_face_fluxes(k);
    }

    Real active_plumes = nup;

    Real peak_w = Real(0.0);
    Real cloud_bottom = Real(9000.0);
    int k50 = 0;
    for (int k = 0; k <= kte-1; ++k) {
        if (zw(k) > bl_height + Real(500.)) { break; }
        Real w_pbl_skew = w(k);
        if (w(k) < Real(0.)) { w_pbl_skew = Real(2.)*w(k); }
        peak_w = amrex::max(peak_w, std::abs(w_pbl_skew));
        if (zw(k) <= Real(50.)) { k50 = k; }
        const Real qc_subgrid = amrex::max(qc(k), bl_cloud_qc(k));
        if (qc_subgrid > Real(1E-5) && (pbl_cloud_fraction(k) >= Real(0.5)) && cloud_bottom == Real(9000.0)) {
            cloud_bottom = Real(0.5)*(zw(k) + zw(k+1));
        }
    }
    peak_w = amrex::max(Real(0.), peak_w - Real(1.0));
    Real plume_scale = amrex::max(Real(0.0), Real(1.0) - peak_w);
    plume_scale = amrex::min(plume_scale, shallow_scale);

    Real fltv_adj = flux_tv;
    if (plume_scale == Real(0.0) && flux_tv > Real(0.0)) { fltv_adj = Real(-1.)*flux_tv; }

    bool superadiab_flag = false;
    const Real hux = water ? Real(-0.001) : Real(-0.005);
    const Real tvs = ts*(Real(1.0) + virt_temp_coef*qv(kts));
    for (int k = 0; k <= amrex::max(0, k50 - 1); ++k) {
        const Real grad = (k == 0) ? (thv(k) - tvs)/(Real(0.5)*dz(k))
                                   : (thv(k) - thv(k-1))/(Real(0.5)*(dz(k) + dz(k-1)));
        if (grad < hux) {
            superadiab_flag = true;
        } else {
            superadiab_flag = false;
            break;
        }
    }

    max_plume_width = amrex::min(dx*width_mult, lmax);
    max_plume_width = amrex::min(max_plume_width, Real(1.1)*bl_height);
    max_plume_width = water ? amrex::min(max_plume_width, Real(0.9)*cloud_bottom)
                     : amrex::min(max_plume_width, Real(0.5)*cloud_bottom);
    const Real surf_wind = std::sqrt(amrex::max(u(kts)*u(kts) + v(kts)*v(kts), Real(0.01)));
    const Real width_flux_cap = water
        ? amrex::max(amrex::min(Real(1000.)*(Real(0.6)*std::tanh((flux_tv - Real(0.007))/Real(0.02)) + Real(.5)), Real(1000.)), Real(0.))
        : amrex::max(amrex::min(Real(1000.)*(Real(0.6)*std::tanh((flux_tv - Real(0.040))/Real(0.04)) + Real(.5)), Real(1000.)), Real(0.));
    max_plume_width = amrex::min(max_plume_width, width_flux_cap);
    Real width_floor = lmin;
    if (max_plume_width >= (lmax - Real(1.0)) && flux_tv > Real(0.2)) {
        width_floor = lmin + min_width_slope*amrex::min((flux_tv - Real(0.2))/Real(0.3), Real(1.));
    }
    if (max_plume_width <= width_floor) {
        active_plumes = 0;
        max_plume_width = Real(0.0);
    }

    top_idx  = -1;
    ztop_val  = Real(0.0);
    max_mass_flux = Real(0.0);

    for (int k = kts; k <= kte-1; ++k) {
        rho_face_mynn(k) = (rho(k)*dz(k+1) + rho(k+1)*dz(k))/(dz(k+1) + dz(k));
    }
    rho_face_mynn(kte) = rho(kte);

    for (int k = 0; k < nz; ++k) {
        env_mean_thl(k) = thl(k);
        env_mean_sqv(k) = qv(k);
        env_mean_sqc(k) = qc(k);
        env_mean_u(k)   = u(k);
        env_mean_v(k)   = v(k);
    }

    if (fltv_adj > Real(0.002) && (max_plume_width > width_floor) && superadiab_flag) {

        constexpr Real d = Real(-1.9);
        const Real dl = (max_plume_width - width_floor)/Real(nup - 1);
        Real cn = Real(0.);
        for (int i = 0; i < nup; ++i) {
            const Real l = width_floor + dl*Real(i);
            cn = cn + std::pow(l, d)*(l*l)/(dx*dx)*dl;
        }
        const Real C = PlumeArea/cn;

        Real area_fac = Real(.5)*std::tanh((fltv_adj - Real(0.02))/Real(0.05)) + Real(.5);
        const Real wind_damp = (surf_wind <= Real(10.)) ? Real(1.0)
                          : Real(1.0) - amrex::min((surf_wind - Real(10.0))/Real(15.), Real(1.0));
        area_fac = area_fac*wind_damp;

        constexpr Real z0 = Real(50.), w_sigma_min = Real(0.1), w_sigma_max = Real(0.4);
        const Real conv_vel  = amrex::max(Real(1.E-2), std::pow(gtr*fltv_adj*bl_height, exp_frac_13));
        const Real moist_star  = amrex::max(flq, Real(1.0E-5))/conv_vel;
        const Real th_fric_scale = flt/conv_vel;
        const Real csigma = Real(1.34);
        Real boost_fac;
        if (closure::env_subsidence_enabled) {
            boost_fac = Real(0.0);
        } else {
            boost_fac = water ? Real(0.58)*Real(4.0) : Real(0.58);
        }
        boost_fac = boost_fac*wind_damp;

        const Real WStdDev  = csigma*conv_vel*std::pow(z0/bl_height, exp_frac_13)*(Real(1) - Real(0.8)*z0/bl_height);
        const Real QtStdDev = csigma*moist_star*std::pow(z0/bl_height, exp_frac_13);
        const Real ThStdDev = csigma*th_fric_scale*std::pow(z0/bl_height, exp_frac_13);
        const Real w_base_min = amrex::min(WStdDev*w_sigma_min, Real(0.1));
        const Real w_base_max = amrex::min(WStdDev*w_sigma_max, Real(0.5));

        auto lowest_face = [&] (PblEddyMfColumn f) {
            return (f(kts)*dz(kts+1) + f(kts+1)*dz(kts))/(dz(kts) + dz(kts+1));
        };

        const Real grid_scale_fac = Real(1.) - amrex::min(amrex::max((Real(12000.0) - dx)/(Real(12000.0) - Real(3000.0)), Real(0.)), Real(1.));

        Real dzp = Real(0.);
        for (int i = 0; i < nup; ++i) {

            const Real l = width_floor + dl*Real(i);
            Real upa = C*std::pow(l, d)*l*l/(dx*dx)*dl;
            upa = upa*area_fac;
            Real upw   = w_base_min + Real(i+1)/Real(nup)*(w_base_max - w_base_min);
            Real upu   = lowest_face(u);
            Real upv   = lowest_face(v);
            Real up_qc  = Real(0.0);
            const Real boost_heat = boost_fac*upw*ThStdDev/WStdDev;
            Real up_thl = lowest_face(thl) + boost_heat;
            const Real boost_moist = boost_fac*upw*QtStdDev/WStdDev;
            Real up_qt  = lowest_face(qt) + boost_moist;
            Real up_twice_tke = lowest_face(qke);
            Real up_cloud_num = lowest_face(qnc), up_ice_num = lowest_face(qni);
            Real up_soluble_aer_num = lowest_face(wet_aero_n), up_insol_aer_num = lowest_face(ice_aero_n), up_bc_aer_num = lowest_face(bc_aero_n);
            Real ent = Real(0.001);

            auto accumulate = [&] (int k) {
                o.mf_w_flux(k+1)    += rho_face_mynn(k)*upa*upw*plume_scale;
                o.mflux_thl(k+1) += rho_face_mynn(k)*upa*upw*up_thl*plume_scale;
                o.mflux_qt(k+1)  += rho_face_mynn(k)*upa*upw*up_qt*plume_scale;
                o.mflux_qc(k+1)  += rho_face_mynn(k)*upa*upw*up_qc*plume_scale;
                if (mom_mix > 0) {
                    o.mflux_u(k+1) += rho_face_mynn(k)*upa*upw*upu*plume_scale;
                    o.mflux_v(k+1) += rho_face_mynn(k)*upa*upw*upv*plume_scale;
                }
                if (tke_mix > 0) {
                    o.mf_w_twice_tke(k+1) += rho_face_mynn(k)*upa*upw*up_twice_tke*plume_scale;
                }
                if (scalar_mix > 0) {
                    o.mf_w_cloud_num(k+1)   += rho_face_mynn(k)*upa*upw*up_cloud_num*plume_scale;
                    o.mflux_ice_n(k+1)   += rho_face_mynn(k)*upa*upw*up_ice_num*plume_scale;
                    o.mflux_wet_aero_n(k+1) += rho_face_mynn(k)*upa*upw*up_soluble_aer_num*plume_scale;
                    o.mflux_ice_aero_n(k+1) += rho_face_mynn(k)*upa*upw*up_insol_aer_num*plume_scale;
                    o.mflux_bc_aero_n(k+1) += rho_face_mynn(k)*upa*upw*up_bc_aer_num*plume_scale;
                }
                o.updraft_frac(k)   += upa;
                o.updraft_w(k)   += upa*upw;
                o.massflux_qt(k)  += upa*up_qt;
                o.massflux_thl(k) += upa*up_thl;
                o.updraft_entr(k) += upa*ent;
                o.massflux_qc(k)  += upa*up_qc;
            };
            accumulate(kts);

            Real qcn = Real(0.);
            int overshoot = 0;
            for (int k = kts+1; k <= kte-1; ++k) {
                const Real w_ent_floor = Real(0.3) + l*Real(0.0005);
                ent = Real(0.33)/(amrex::min(amrex::max(upw, w_ent_floor), Real(0.9))*l);
                ent = amrex::max(ent, Real(0.0003));
                if (zw(k) >= amrex::min(bl_height + Real(1500.), Real(4000.))) {
                    ent = ent + (zw(k) - amrex::min(bl_height + Real(1500.), Real(4000.)))*Real(5.0E-6);
                }
                ent = ent*(Real(1.0) - (stoch_pert_col.valid() ? stoch_pert_col(k) : Real(0.)));
                ent = amrex::min(ent, Real(0.9)/(zw(k+1) - zw(k)));

                const Real Uk   = (u(k)*dz(k+1) + u(k+1)*dz(k))/(dz(k+1) + dz(k));
                const Real UFaceBelow = (u(k-1)*dz(k) + u(k)*dz(k-1))/(dz(k-1) + dz(k));
                const Real Vk   = (v(k)*dz(k+1) + v(k+1)*dz(k))/(dz(k+1) + dz(k));
                const Real VFaceBelow = (v(k-1)*dz(k) + v(k)*dz(k-1))/(dz(k-1) + dz(k));

                const Real MixFrac = ent*(zw(k+1) - zw(k));
                const Real MixFracMom = MixFrac*Real(0.3333);
                const Real qtn  = up_qt*(Real(1.) - MixFrac) + qt(k)*MixFrac;
                const Real thl_plume = up_thl*(Real(1.) - MixFrac) + thl(k)*MixFrac;
                const Real un   = upu*(Real(1.) - MixFracMom) + u(k)*MixFracMom + grid_scale_fac*pgf_coef*(Uk - UFaceBelow);
                const Real vn   = upv*(Real(1.) - MixFracMom) + v(k)*MixFracMom + grid_scale_fac*pgf_coef*(Vk - VFaceBelow);
                const Real twice_tke_plume = up_twice_tke*(Real(1.) - MixFrac) + qke(k)*MixFrac;
                const Real cloud_num_plume = up_cloud_num*(Real(1.) - MixFrac) + qnc(k)*MixFrac;
                const Real ice_num_plume = up_ice_num*(Real(1.) - MixFrac) + qni(k)*MixFrac;
                const Real soluble_aer_num_plume = up_soluble_aer_num*(Real(1.) - MixFrac) + wet_aero_n(k)*MixFrac;
                const Real insol_aer_num_plume = up_insol_aer_num*(Real(1.) - MixFrac) + ice_aero_n(k)*MixFrac;
                const Real bc_aer_num_plume = up_bc_aer_num*(Real(1.) - MixFrac) + bc_aero_n(k)*MixFrac;

                const Real qc_mixed  = qcn;
                const Real qt_mixed  = qtn;
                const Real thl_mixed = thl_plume;

                const Real Pk = (p(k)*dz(k+1) + p(k+1)*dz(k))/(dz(k+1) + dz(k));
                Real thv_plume;
                edmf_saturate(qtn, thl_plume, Pk, zw(k+1), thv_plume, qcn, c);

                const Real VirtTheta   = (thv(k)*dz(k+1) + thv(k+1)*dz(k))/(dz(k+1) + dz(k));
                const Real VirtThetaBelow = (thv(k-1)*dz(k) + thv(k)*dz(k-1))/(dz(k-1) + dz(k));

                const Real B = gravitational_accel*(thv_plume/VirtTheta - Real(1.0));
                const Real BUOY_COEF = (B > Real(0.)) ? Real(0.15) : Real(0.2);

                Real wn;
                if (upw < Real(0.2)) {
                    wn = upw + (Real(-2.)*ent*upw + BUOY_COEF*B/amrex::max(upw, Real(0.2)))*amrex::min(zw(k) - zw(k-1), Real(250.));
                } else {
                    wn = upw + (Real(-2.)*ent*upw + BUOY_COEF*B/upw)*amrex::min(zw(k) - zw(k-1), Real(250.));
                }
                const Real w_change_max = amrex::min(Real(1.25)*(zw(k) - zw(k-1))/Real(200.), Real(2.0));
                if (wn > upw + w_change_max) { wn = upw + w_change_max; }
                if (wn < upw - w_change_max) { wn = upw - w_change_max; }
                wn = amrex::min(amrex::max(wn, Real(0.0)), Real(3.0));

                if (k == kts+1 && wn == Real(0.)) {
                    active_plumes = 0;
                    break;
                }

                if (wn <= Real(0.0) && overshoot == 0) {
                    overshoot = 1;
                    if (VirtTheta - VirtThetaBelow > Real(0.0)) {
                        const Real bvf = std::sqrt(gtr*(VirtTheta - VirtThetaBelow)/dz(k));
                        const Real Frz = upw/(bvf*dz(k));
                        dzp = dz(k)*amrex::max(amrex::min(Frz, Real(1.0)), Real(0.0));
                    }
                } else {
                    dzp = dz(k);
                }

                const Real area_ratio = amrex::min(upa/(Real(1.) - upa), Real(0.5));
                constexpr Real detrain_floor = Real(0.00008);
                const Real oow = Real(-0.060)/amrex::max(Real(1.0), (Real(0.5)*(wn + upw)));
                const Real detrain_rate   = amrex::min(amrex::max(oow*(wn - upw)/dz(k), detrain_floor), Real(.0002));
                const Real detrainRateUV = amrex::min(amrex::max(oow*(wn - upw)/dz(k), detrain_floor), Real(.0001));
                const Real dzd = amrex::min(dzp, dz_plume_max);
                env_mean_thl(k) = env_mean_thl(k) + (Real(0.5)*(thl_mixed + up_thl) - thl(k))*detrain_rate*area_ratio*dzd;
                const Real qv_mixed = Real(0.5)*(amrex::max(qt_mixed - qc_mixed, Real(0.)) + amrex::max(up_qt - up_qc, Real(0.)));
                env_mean_sqv(k) = env_mean_sqv(k) + (qv_mixed - qv(k))*detrain_rate*area_ratio*dzd;
                if (up_qc > Real(1E-8)) {
                    const Real qc_cell = (qc(k) > Real(1E-6)) ? qc(k) : pbl_cloud_fraction(k)*bl_cloud_qc(k);
                    env_mean_sqc(k) = env_mean_sqc(k) + amrex::max(upa*Real(0.5)*(qcn + up_qc) - qc_cell, Real(0.0))*detrain_rate*area_ratio*dzd;
                }
                env_mean_u(k) = env_mean_u(k) + (Real(0.5)*(un + upu) - u(k))*detrainRateUV*area_ratio*dzd;
                env_mean_v(k) = env_mean_v(k) + (Real(0.5)*(vn + upv) - v(k))*detrainRateUV*area_ratio*dzd;

                if (wn > Real(0.)) {
                    upw = wn;  up_thl = thl_plume;  up_qt = qtn;  up_qc = qcn;
                    upu = un;  upv = vn;      up_twice_tke = twice_tke_plume;
                    up_cloud_num = cloud_num_plume; up_ice_num = ice_num_plume;
                    up_soluble_aer_num = soluble_aer_num_plume; up_insol_aer_num = insol_aer_num_plume; up_bc_aer_num = bc_aer_num_plume;
                    accumulate(k);
                    top_idx = amrex::max(top_idx, k);
                } else {
                    break;
                }
            }
        }
    } else {
        active_plumes = Real(0.);
    }

    top_idx = amrex::min(top_idx, kte-1);
    ztop_val = (top_idx < 0) ? Real(0.0) : zw(top_idx);

    if (active_plumes > Real(0)) {
        for (int k = kts; k <= kte-1; ++k) {
            o.mflux_qv(k+1) = o.mflux_qt(k+1) - o.mflux_qc(k+1);
        }

        Real flux_bottom;
        if (o.mf_w_flux(kts+1) != Real(0.)) {
            dzi(kts) = Real(0.5)*(dz(kts) + dz(kts+1));
            flux_bottom = amrex::max(o.mf_w_flux(kts+1)*(th(kts) - th(kts+1))/dzi(kts), Real(1.0e-5));
        } else {
            flux_bottom = Real(0.0);
        }
        Real flux_scale = Real(1.0);
        const Real flt_pos = amrex::max(flt, Real(0.0));
        if (flux_bottom > flux_limit_frac*flt_pos/dz(kts) && flux_bottom > Real(0.0)) {
            flux_scale = flux_limit_frac*flt_pos/dz(kts)/flux_bottom;
            for (int k = 0; k <= nz; ++k) {
                o.mf_w_flux(k)      *= flux_scale;
                o.mflux_thl(k)   *= flux_scale;
                o.mflux_qt(k)    *= flux_scale;
                o.mflux_qc(k)    *= flux_scale;
                o.mflux_qv(k)    *= flux_scale;
                o.mf_w_cloud_num(k)   *= flux_scale;
                o.mflux_ice_n(k)   *= flux_scale;
                o.mflux_wet_aero_n(k) *= flux_scale;
                o.mflux_ice_aero_n(k) *= flux_scale;
                o.mflux_bc_aero_n(k) *= flux_scale;
                if (mom_mix > 0) {
                    o.mflux_u(k) *= flux_scale;
                    o.mflux_v(k) *= flux_scale;
                }
                if (tke_mix > 0) {
                    o.mf_w_twice_tke(k) *= flux_scale;
                }
            }
        }

        for (int k = kts; k <= kte-1; ++k) {
            o.updraft_frac(k)   *= flux_scale;
            o.updraft_w(k)   *= flux_scale;
            o.massflux_qt(k)  *= flux_scale;
            o.massflux_thl(k) *= flux_scale;
            o.updraft_entr(k) *= flux_scale;
            o.massflux_qc(k)  *= flux_scale;
            if (o.updraft_frac(k) > Real(0.)) {
                o.updraft_w(k)   = o.updraft_w(k)/o.updraft_frac(k);
                o.massflux_qt(k)  = o.massflux_qt(k)/o.updraft_frac(k);
                o.massflux_thl(k) = o.massflux_thl(k)/o.updraft_frac(k);
                o.updraft_entr(k) = o.updraft_entr(k)/o.updraft_frac(k);
                o.massflux_qc(k)  = o.massflux_qc(k)/o.updraft_frac(k);
                o.updraft_frac(k)   = o.updraft_frac(k)*plume_scale;
                if (o.updraft_frac(k)*o.updraft_w(k) > max_mass_flux) { max_mass_flux = o.updraft_frac(k)*o.updraft_w(k); }
            }
        }

        if (closure::env_subsidence_enabled) {
            for (int k = kts+1; k <= kte-1; ++k) {
                env_w_face(k) = exp_frac_13*(o.updraft_w(k-1) + o.updraft_w(k) + o.updraft_w(k+1));
                env_area(k) = exp_frac_13*(o.updraft_frac(k-1) + o.updraft_frac(k) + o.updraft_frac(k+1))*flux_scale;
            }
            env_w_face(kts)   = o.updraft_w(kts);
            env_area(kts)   = o.updraft_frac(kts);
            env_w_face(kte)   = Real(0.0);
            env_area(kte)   = o.updraft_frac(kte);
            env_w_face(kte+1) = Real(0.0);
            env_area(kte+1) = o.updraft_frac(kte);
            const Real sink_limit = (env_w_face(kts) > Real(0.9)*dz(kts)/dt) ? Real(0.9)*dz(kts)/dt/env_w_face(kts) : Real(1.0);
            for (int k = kts; k <= kte; ++k) {
                const Real temp = env_area(k);
                env_area(k) = Real(1.0) - temp;
                env_w_face(k) = SubsidCoef*sink_limit*env_w_face(k)*temp/(Real(1.) - temp);
            }
            dzi(kts) = Real(0.5)*(dz(kts) + dz(kts+1));
            o.subsided_thl(kts) = Real(0.5)*env_w_face(kts)*env_area(kts)*
                             (rho(kts+1)*thl(kts+1) - rho(kts)*thl(kts))/dzi(kts)/rho_face_mynn(kts);
            o.subsided_qv(kts) = Real(0.5)*env_w_face(kts)*env_area(kts)*
                             (rho(kts+1)*qv(kts+1) - rho(kts)*qv(kts))/dzi(kts)/rho_face_mynn(kts);
            for (int k = kts+1; k <= kte-1; ++k) {
                dzi(k) = Real(0.5)*(dz(k) + dz(k+1));
                const Real fac = Real(0.5)*(env_w_face(k) + env_w_face(k-1))*Real(0.5)*(env_area(k) + env_area(k-1));
                o.subsided_thl(k) = fac*(rho(k+1)*thl(k+1) - rho(k)*thl(k))/dzi(k)/rho_face_mynn(k);
                o.subsided_qv(k) = fac*(rho(k+1)*qv(k+1) - rho(k)*qv(k))/dzi(k)/rho_face_mynn(k);
            }
            for (int k = kts; k <= kte-1; ++k) {
                o.detrain_thl(k) = DetrainCoef*(env_mean_thl(k) - thl(k))*env_area(k)*plume_scale;
                o.detrained_qv(k) = DetrainCoef*(env_mean_sqv(k) - qv(k))*env_area(k)*plume_scale;
                o.detrained_qc(k) = DetrainCoef*(env_mean_sqc(k) - qc(k))*env_area(k)*plume_scale;
            }
            if (mom_mix > 0) {
                o.subsided_u(kts) = Real(0.5)*env_w_face(kts)*env_area(kts)*
                               (rho(kts+1)*u(kts+1) - rho(kts)*u(kts))/dzi(kts)/rho_face_mynn(kts);
                o.subsided_v(kts) = Real(0.5)*env_w_face(kts)*env_area(kts)*
                               (rho(kts+1)*v(kts+1) - rho(kts)*v(kts))/dzi(kts)/rho_face_mynn(kts);
                for (int k = kts+1; k <= kte-1; ++k) {
                    const Real fac = Real(0.5)*(env_w_face(k) + env_w_face(k-1))*Real(0.5)*(env_area(k) + env_area(k-1));
                    o.subsided_u(k) = fac*(rho(k+1)*u(k+1) - rho(k)*u(k))/dzi(k)/rho_face_mynn(k);
                    o.subsided_v(k) = fac*(rho(k+1)*v(k+1) - rho(k)*v(k))/dzi(k)/rho_face_mynn(k);
                }
                for (int k = kts; k <= kte-1; ++k) {
                    o.detrained_u(k) = DetrainCoef*(env_mean_u(k) - u(k))*env_area(k)*plume_scale;
                    o.detrained_v(k) = DetrainCoef*(env_mean_v(k) - v(k))*env_area(k)*plume_scale;
                }
            }
        }

        for (int k = kts; k <= kte-1; ++k) {
            const Real exner_face = (pressure_ratio_pow(k)*dz(k+1) + pressure_ratio_pow(k+1)*dz(k))/(dz(k+1) + dz(k));
            edmf_theta(k) = o.massflux_thl(k) + lv_over_cp_v/exner_face*o.massflux_qc(k);
            dzi(k) = Real(0.5)*(dz(k) + dz(k+1));
        }

        for (int k = kts+1; k <= kte-2; ++k) {
            if (k > top_idx) { break; }
            if (Real(0.5)*(o.massflux_qc(k) + o.massflux_qc(k-1)) > Real(0.0) && (pbl_cloud_fraction(k) < cloud_frac_min)) {
                const Real Aup = (o.updraft_frac(k)*dzi(k-1) + o.updraft_frac(k-1)*dzi(k))/(dzi(k-1) + dzi(k));
                const Real QTp = (o.massflux_qt(k)*dzi(k-1) + o.massflux_qt(k-1)*dzi(k))/(dzi(k-1) + dzi(k));
                Real QCp;
                if (o.massflux_qc(k) > Real(0.0) && o.massflux_qc(k-1) > Real(0.0)) {
                    QCp = (o.massflux_qc(k)*dzi(k-1) + o.massflux_qc(k-1)*dzi(k))/(dzi(k-1) + dzi(k));
                } else {
                    QCp = amrex::max(o.massflux_qc(k), o.massflux_qc(k-1));
                }

                const Real xl      = latent_blend(tk(k), c);
                const Real qsat_at_temp = qv_sat_blend(tk(k), p(k), c);
                const Real rsl = xl*qsat_at_temp/(c.r_v*std::pow(tk(k), Real(2)));
                const Real cpm = c.cp + qt(k)*c.cpv;
                const Real a   = Real(1.)/(Real(1.) + xl*rsl/cpm);
                const Real b9  = a*rsl;
                const Real q2p = lv_over_cp_v/pressure_ratio_pow(k);
                const Real pt  = thl(k) + q2p*QCp*Aup;
                const Real bb  = b9*tk(k)/pt;
                const Real qww   = Real(1.) + Real(0.61)*qt(k);
                const Real alpha = Real(0.61)*pt;
                const Real beta  = pt*xl/(tk(k)*c.cp) - Real(1.61)*pt;

                Real env_qt_std = Real(10.)*Aup*(QTp - qt(k));
                env_qt_std = amrex::max(env_qt_std, qsat_at_temp*Real(0.02));
                env_qt_std = amrex::min(env_qt_std, qsat_at_temp*Real(0.25));
                const Real qmq = a*(qt(k) - qsat_at_temp);
                Real Q1 = qmq/env_qt_std;

                Real mf_cloud_frac = amrex::min(amrex::max(Real(0.5) + Real(0.36)*std::atan(Real(1.55)*Q1), Real(0.01)), Real(0.6));
                mf_cloud_frac = amrex::max(mf_cloud_frac, (water ? Real(1.2) : Real(1.8))*Aup);
                mf_cloud_frac = amrex::min(mf_cloud_frac, Real(5.0)*Aup);

                if (QCp*Aup > Real(5e-5)) {
                    bl_cloud_qc(k) = Real(1.86)*(QCp*Aup) - Real(2.2e-5);
                } else {
                    bl_cloud_qc(k) = Real(1.18)*(QCp*Aup);
                }
                pbl_cloud_fraction(k) = mf_cloud_frac;

                Q1 = amrex::max(Q1, Real(-2.25));
                Real Fng;
                if (Q1 >= Real(1.0)) {
                    Fng = Real(1.0);
                } else if (Q1 >= Real(-1.7) && Q1 < Real(1.0)) {
                    Fng = std::exp(Real(-0.4)*(Q1 - Real(1.0)));
                } else if (Q1 >= Real(-2.5) && Q1 < Real(-1.7)) {
                    Fng = Real(3.0) + std::exp(Real(-3.8)*(Q1 + Real(1.7)));
                } else {
                    Fng = amrex::min(Real(23.9) + std::exp(Real(-1.6)*(Q1 + Real(2.5))), Real(60.));
                }
                vt(k) = qww - (Real(1.5)*Aup)*beta*bb*Fng - Real(1.);
                vq(k) = alpha + (Real(1.5)*Aup)*beta*a*Fng - tv0;
            }
        }
    } else {
        for (int k = 0; k < nz; ++k) {
            o.updraft_frac(k) = Real(0.); o.updraft_w(k) = Real(0.); o.massflux_qt(k) = Real(0.);
            o.massflux_thl(k) = Real(0.); o.updraft_entr(k) = Real(0.); o.massflux_qc(k) = Real(0.);
        }
        for (int k = 0; k <= nz; ++k) {
            clear_face_fluxes(k);
        }
    }

    if (top_idx >= 0) {
        Real supersat_excess = o.massflux_qc(0);
        for (int k = 1; k <= top_idx; ++k) { supersat_excess = amrex::max(supersat_excess, o.massflux_qc(k)); }
        if (supersat_excess < Real(1.E-8)) { max_mass_flux = Real(-1.0)*max_mass_flux; }
    }
}

}

#endif
