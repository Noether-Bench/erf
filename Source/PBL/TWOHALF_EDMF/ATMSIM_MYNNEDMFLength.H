#ifndef ATMSIM_MYNNEDMF_LENGTH_H_
#define ATMSIM_MYNNEDMF_LENGTH_H_


#include "ATMSIM_PblEddyMfColumn.H"

namespace twohalf_edmf {

constexpr int boundary_layer_length_nwork = 2;
constexpr int turb_mix_length_nwork    = 4 + boundary_layer_length_nwork;

AMREX_GPU_HOST_DEVICE inline
void boundary_layer_length (int nz, PblEddyMfColumn zw, PblEddyMfColumn dz, PblEddyMfColumn half_tke, PblEddyMfColumn pottemp,
                    PblEddyMfColumn lb1, PblEddyMfColumn lb2, const PblEddyMfConstants& c, PblEddyMfWorkspace& ws) noexcept
{
    PblEddyMfWorkspaceScope scope(ws);
    PblEddyMfColumn dlu = ws.get();
    PblEddyMfColumn dld = ws.get();

    constexpr Real length_cap = Real(2000.);
    const int kte = nz - 1;
    const Real beta = c.gtr();

    for (int iz = 0; iz <= kte; ++iz) {
        Real zup = Real(0.);
        dlu(iz) = zw(kte+1) - zw(iz) - dz(iz)*Real(0.5);
        Real zzz = Real(0.);
        Real tke_lo_up = Real(0.);
        if (iz < kte) {
            int izz = iz;
            while (izz < kte) {
                const Real dzt = dz(izz);
                zup = zup - beta*pottemp(iz)*dzt;
                zup = zup + beta*(pottemp(izz+1) + pottemp(izz))*dzt*Real(0.5);
                zzz = zzz + dzt;
                if (half_tke(iz) < zup && half_tke(iz) >= tke_lo_up) {
                    const Real bbb = (pottemp(izz+1) - pottemp(izz))/dzt;
                    Real tl;
                    if (bbb != Real(0.)) {
                        const Real bt = beta*(pottemp(izz) - pottemp(iz));
                        tl = (-bt + std::sqrt(amrex::max(Real(0.), bt*bt +
                              Real(2.)*bbb*beta*(half_tke(iz) - tke_lo_up))))/bbb/beta;
                    } else if (!(pottemp(izz) != pottemp(iz))) {
                        tl = Real(0.);
                    } else {
                        tl = (half_tke(iz) - tke_lo_up)/(beta*(pottemp(izz) - pottemp(iz)));
                    }
                    dlu(iz) = zzz - dzt + tl;
                    break;
                }
                tke_lo_up = zup;
                ++izz;
            }
        }

        Real zdo = Real(0.);
        Real tke_lo_dn = Real(0.);
        dld(iz) = zw(iz);
        zzz = Real(0.);
        if (iz > 0) {
            int izz = iz;
            while (izz > 0) {
                const Real dzt = dz(izz-1);
                zdo = zdo + beta*pottemp(iz)*dzt;
                zdo = zdo - beta*(pottemp(izz-1) + pottemp(izz))*dzt*Real(0.5);
                zzz = zzz + dzt;
                if (half_tke(iz) < zdo && half_tke(iz) >= tke_lo_dn) {
                    const Real bbb = (pottemp(izz) - pottemp(izz-1))/dzt;
                    Real tl;
                    if (bbb != Real(0.)) {
                        const Real bt = beta*(pottemp(izz) - pottemp(iz));
                        tl = (bt + std::sqrt(amrex::max(Real(0.), bt*bt +
                              Real(2.)*bbb*beta*(half_tke(iz) - tke_lo_dn))))/bbb/beta;
                    } else if (pottemp(izz) != pottemp(iz)) {
                        tl = (half_tke(iz) - tke_lo_dn)/(beta*(pottemp(izz) - pottemp(iz)));
                    } else {
                        tl = Real(0.);
                    }
                    dld(iz) = zzz - dzt + tl;
                    break;
                }
                tke_lo_dn = zdo;
                --izz;
            }
        }

        dld(iz) = amrex::min(dld(iz), zw(iz+1));
        lb1(iz) = amrex::min(dlu(iz), dld(iz));
        dlu(iz) = amrex::max(Real(0.1), amrex::min(dlu(iz), Real(1000.)));
        dld(iz) = amrex::max(Real(0.1), amrex::min(dld(iz), Real(1000.)));
        lb2(iz) = std::sqrt(dlu(iz)*dld(iz));

        lb1(iz) = lb1(iz)/(Real(1.) + (lb1(iz)/length_cap));
        lb2(iz) = lb2(iz)/(Real(1.) + (lb2(iz)/length_cap));

        if (iz == kte) {
            lb1(kte) = lb1(kte-1);
            lb2(kte) = lb2(kte-1);
        }
    }
}

namespace detail {
    struct IntegralScales {
        Real elt;
        Real vsc;
    };

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    IntegralScales vertical_integral_scales (int nz, PblEddyMfColumn zw, PblEddyMfColumn dz, PblEddyMfColumn qkw,
                                             Real zeta_limit, Real q_weight_min, Real q_weight_max) noexcept
    {
        Real elt = Real(1.0e-5);
        Real vsc = Real(1.0e-5);
        int k = 1;
        Real zwk = zw(k);
        while (k <= nz-1 && zwk <= zeta_limit) {
            const Real dzk = Real(0.5)*(dz(k) + dz(k-1));
            const Real qdz = amrex::min(amrex::max(qkw(k) - closure::wdm_qfloor, q_weight_min), q_weight_max)*dzk;
            elt = elt + qdz*zwk;
            vsc = vsc + qdz;
            ++k;
            zwk = zw(k);
        }
        return {elt, vsc};
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real surf_len_scale (Real zwk, Real rmo, Real cns, Real len_coef4, Real kappa_const) noexcept
    {
        if (rmo > Real(0.0)) {
            return kappa_const*zwk/(Real(1.0) + cns*amrex::min(zwk*rmo, Real(closure::zmax)));
        } else {
            return kappa_const*zwk*std::pow(Real(1.0) - len_coef4*zwk*rmo, Real(0.2));
        }
    }
}

AMREX_GPU_HOST_DEVICE inline
void turb_mix_length (int nz, Real  , PblEddyMfColumn dz, Real  , PblEddyMfColumn zw,
                 Real rmo, Real flt, Real flux_tv, Real flq,
                 PblEddyMfColumn vt, PblEddyMfColumn vq, PblEddyMfColumn u1, PblEddyMfColumn v1, PblEddyMfColumn qke,
                 PblEddyMfColumn dtv, PblEddyMfColumn el, Real zi, PblEddyMfColumn pottemp, PblEddyMfColumn qkw,
                 Real bl_scale_weight, PblEddyMfColumn  , int length_scale_mode,
                 PblEddyMfColumn updraft_w1, PblEddyMfColumn updraft_frac1,
                 const PblEddyMfConstants& c, PblEddyMfWorkspace& ws) noexcept
{
    using closure::turb_energy_floor;
    PblEddyMfWorkspaceScope scope(ws);
    PblEddyMfColumn half_tke    = ws.get();
    PblEddyMfColumn bl_len_min = ws.get();
    PblEddyMfColumn bl_len_avg = ws.get();
    PblEddyMfColumn theta_iface  = ws.get();

    constexpr Real h1_floor = Real(300.);
    constexpr Real h1_cap = Real(750.);
    constexpr Real tke_len_floor = Real(0.018);
    constexpr Real tau_coef = Real(1000.);
    constexpr Real exp_frac_13 = Real(1.)/Real(3.);

    const int kte = nz - 1;
    const Real gtr = c.gtr();
    const Real kappa_const = c.kappa_const;

    if (length_scale_mode == 0) {
        constexpr Real cns = Real(2.7), len_coef1 = Real(0.23), len_coef2 = Real(1.0), len_coef3 = Real(5.0);
        constexpr Real len_coef4 = Real(100.);

        const Real zi2 = amrex::min(Real(10000.), zw(kte-2));
        Real h1 = amrex::max(Real(0.3)*zi2, h1_floor);
        h1 = amrex::min(h1, h1_cap);

        qkw(0) = std::sqrt(amrex::max(qke(0), Real(turb_energy_floor)));
        for (int k = 1; k <= kte; ++k) {
            const Real afk = dz(k)/(dz(k) + dz(k-1));
            const Real abk = Real(1.0) - afk;
            qkw(k) = std::sqrt(amrex::max(qke(k)*abk + qke(k-1)*afk, Real(turb_energy_floor)));
        }

        auto [elt, vsc] = detail::vertical_integral_scales(nz, zw, dz, qkw, zi2 + h1, Real(0.03), std::numeric_limits<Real>::max());
        elt = len_coef1*elt/vsc;
        const Real buoy_flux = (vt(0) + Real(1.0))*flt + (vq(0) + c.tv0())*flq;
        vsc = std::pow(gtr*elt*amrex::max(buoy_flux, Real(0.0)), exp_frac_13);

        el(0) = Real(0.0);
        for (int k = 1; k <= kte; ++k) {
            const Real zwk = zw(k);
            Real elb, elf;
            if (dtv(k) > Real(0.0)) {
                const Real bv = std::sqrt(gtr*dtv(k));
                elb = len_coef2*qkw(k)/bv*(Real(1.0) + len_coef3/len_coef2*std::sqrt(vsc/(bv*elt)));
                elf = len_coef2*qkw(k)/bv;
            } else {
                elb = Real(1.0e10);
                elf = elb;
            }
            const Real els = detail::surf_len_scale(zwk, rmo, cns, len_coef4, kappa_const);
            el(k) = amrex::min(elb/(elb/elt + elb/els + Real(1.0)), elf);
        }

    } else if (length_scale_mode == 1) {
        const Real wind_lowest = std::sqrt(u1(0)*u1(0) + v1(0)*v1(0));
        constexpr Real wind_onset = Real(15.);
        const Real wind_weight = (Real(1.0) - amrex::min(amrex::max(wind_lowest - wind_onset, Real(0.0))/Real(30.0), Real(0.5)));
        constexpr Real cns = Real(3.5), len_coef1 = Real(0.23), len_coef2 = Real(0.3);
        const Real len_coef3 = Real(2.5)*wind_weight;
        constexpr Real len_coef4 = Real(5.0), len_coef5 = Real(0.3), len_coef6 = Real(50.);

        const Real zi2 = amrex::max(zi, Real(300.));
        Real h1 = amrex::max(Real(0.3)*zi2, Real(300.));
        h1 = amrex::min(h1, Real(600.));
        const Real h2 = h1/Real(2.0);

        half_tke(0)   = amrex::max(Real(0.5)*qke(0), Real(0.5)*turb_energy_floor);
        theta_iface(0) = pottemp(0);
        qkw(0)    = std::sqrt(amrex::max(qke(0), Real(turb_energy_floor)));
        for (int k = 1; k <= kte; ++k) {
            const Real afk = dz(k)/(dz(k) + dz(k-1));
            const Real abk = Real(1.0) - afk;
            qkw(k)    = std::sqrt(amrex::max(qke(k)*abk + qke(k-1)*afk, Real(turb_energy_floor)));
            half_tke(k)   = amrex::max(Real(0.5)*(qkw(k)*qkw(k)), Real(0.005));
            theta_iface(k) = pottemp(k)*abk + pottemp(k-1)*afk;
        }

        auto [elt, vsc] = detail::vertical_integral_scales(nz, zw, dz, qkw, zi2 + h1, Real(0.01), Real(30.0));
        elt = amrex::min(amrex::max(len_coef1*elt/vsc, Real(8.)), Real(400.));
        const Real buoy_flux = flux_tv;
        vsc = std::pow(gtr*elt*amrex::max(buoy_flux, Real(0.0)), exp_frac_13);

        el(0) = Real(0.0);
        boundary_layer_length(nz, zw, dz, half_tke, theta_iface, bl_len_min, bl_len_avg, c, ws);

        for (int k = 1; k <= kte; ++k) {
            const Real zwk = zw(k);
            Real elb, elf;
            if (dtv(k) > Real(0.0)) {
                const Real bv = amrex::max(std::sqrt(gtr*dtv(k)), Real(0.0001));
                elb = amrex::max(len_coef2*amrex::max(qkw(k), tke_len_floor),
                                 len_coef6*updraft_frac1(k-1)*updraft_w1(k-1))/bv
                    * (Real(1.0) + len_coef3*std::sqrt(vsc/(bv*elt)));
                elb = amrex::min(elb, zwk);
                elf = Real(1.0)*amrex::max(qkw(k), tke_len_floor)/bv;
                bl_len_avg(k) = amrex::max(bl_len_avg(k), len_coef6*updraft_frac1(k-1)*updraft_w1(k-1)/bv);
            } else {
                elb = Real(1.0e10);
                elf = elb;
            }
            const Real els = detail::surf_len_scale(zwk, rmo, cns, len_coef4, kappa_const);

            const Real wt = Real(.5)*std::tanh((zwk - (zi2 + h1))/h2) + Real(.5);
            el(k) = std::sqrt(els*els/(Real(1.) + (els*els/(elt*elt))));
            el(k) = amrex::min(el(k), elb);
            el(k) = amrex::min(el(k), elf);
            el(k) = el(k)*(Real(1.) - wt) + len_coef5*bl_len_avg(k)*wt;
            el(k) = el(k)*bl_scale_weight;
        }

    } else {
        constexpr Real cns = Real(3.5), len_coef1 = Real(0.22), len_coef2 = Real(0.30), len_coef3 = Real(2.0);
        constexpr Real len_coef4 = Real(5.0), len_coef5 = len_coef2, len_coef6 = Real(50.0);

        const Real zi2 = amrex::max(zi, Real(300.));
        Real h1 = amrex::max(Real(0.3)*zi2, Real(300.));
        h1 = amrex::min(h1, Real(600.));
        const Real h2 = h1*Real(0.5);

        half_tke(0) = amrex::max(Real(0.5)*qke(0), Real(0.5)*turb_energy_floor);
        qkw(0)  = std::sqrt(amrex::max(qke(0), Real(turb_energy_floor)));
        for (int k = 1; k <= kte; ++k) {
            const Real afk = dz(k)/(dz(k) + dz(k-1));
            const Real abk = Real(1.0) - afk;
            qkw(k)  = std::sqrt(amrex::max(qke(k)*abk + qke(k-1)*afk, Real(turb_energy_floor)));
            half_tke(k) = Real(0.5)*(qkw(k)*qkw(k));
        }

        const Real entr_layer_top = amrex::max(zi + h1, Real(100.));
        auto [elt, vsc] = detail::vertical_integral_scales(nz, zw, dz, qkw, entr_layer_top, Real(0.03), Real(30.0));
        elt = amrex::min(amrex::max(len_coef1*elt/vsc, Real(10.)), Real(400.));
        const Real buoy_flux = flux_tv;
        vsc = std::pow(gtr*elt*amrex::max(buoy_flux, Real(0.0)), exp_frac_13);

        el(0) = Real(0.0);
        for (int k = 1; k <= kte; ++k) {
            const Real zwk = zw(k);
            const Real dzk = Real(0.5)*(dz(k) + dz(k-1));
            Real elb, elf, mf_buoy_len;
            const Real conv_vel = Real(1.25)*std::pow(gtr*zi*amrex::max(buoy_flux, Real(1.0e-4)), exp_frac_13);
            const Real wt = Real(.5)*std::tanh((zwk - (zi2 + h1))/h2) + Real(.5);
            if (dtv(k) > Real(0.0)) {
                const Real bv = amrex::max(std::sqrt(gtr*dtv(k)), Real(0.001));
                mf_buoy_len = amrex::max(len_coef2*qkw(k), len_coef6*updraft_frac1(k-1)*updraft_w1(k-1))/bv
                       * (Real(1.0) + len_coef3*std::sqrt(vsc/(bv*elt)));
                elb = amrex::min(amrex::max(len_coef5*qkw(k), len_coef6*updraft_frac1(k)*updraft_w1(k))/bv, zwk);
                Real cloud_timescale = amrex::min(amrex::max(tau_coef*conv_vel/c.gravitational_accel, Real(30.)), Real(150.));
                cloud_timescale = cloud_timescale*(Real(1.) - wt) + Real(50.)*wt;
                elf = amrex::min(amrex::max(cloud_timescale*std::sqrt(amrex::min(half_tke(k), Real(40.))),
                                            len_coef6*updraft_frac1(k)*updraft_w1(k)/bv), zwk);
            } else {
                Real cloud_timescale = amrex::min(amrex::max(tau_coef*conv_vel/c.gravitational_accel, Real(50.)), Real(200.));
                cloud_timescale = cloud_timescale*(Real(1.) - wt) + amrex::max(Real(100.), dzk*Real(0.25))*wt;
                elb = amrex::min(cloud_timescale*std::sqrt(amrex::min(half_tke(k), Real(40.))), zwk);
                elf = elb;
                mf_buoy_len = elb;
            }
            elf    = elf/(Real(1.) + (elf/Real(800.)));
            mf_buoy_len = amrex::max(mf_buoy_len, Real(0.01));
            const Real els = detail::surf_len_scale(zwk, rmo, cns, len_coef4, kappa_const);

            el(k) = std::sqrt(els*els/(Real(1.) + (els*els/(elt*elt)) + (els*els/(mf_buoy_len*mf_buoy_len))));
            el(k) = el(k)*(Real(1.) - wt) + elf*wt;

            const Real les_length = amrex::min(els/(Real(1.) + (els/Real(12.))), mf_buoy_len);
            el(k) = el(k)*bl_scale_weight + (Real(1.) - bl_scale_weight)*les_length;
        }
    }
}

}

#endif
