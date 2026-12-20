#ifndef ATMSIM_MYNNEDMF_UTILS_H_
#define ATMSIM_MYNNEDMF_UTILS_H_


#include "ATMSIM_PblEddyMfColumn.H"
#include "AtmSim_MOSTUtils.H"

namespace twohalf_edmf {

namespace detail {
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real meso_esat_liq (Real xc) noexcept
    {
        constexpr Real J0 = Real( .611583699E03), J1 = Real( .444606896E02), J2 = Real( .143177157E01);
        constexpr Real J3 = Real( .264224321E-1), J4 = Real( .299291081E-3), J5 = Real( .203154182E-5);
        constexpr Real J6 = Real( .702620698E-8), J7 = Real( .379534310E-11), J8 = Real(-.321582393E-13);
        return J0+xc*(J1+xc*(J2+xc*(J3+xc*(J4+xc*(J5+xc*(J6+xc*(J7+xc*J8)))))));
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real meso_esat_ice (Real xc) noexcept
    {
        constexpr Real K0 = Real( .609868993E03), K1 = Real( .499320233E02), K2 = Real( .184672631E01);
        constexpr Real K3 = Real( .402737184E-1), K4 = Real( .565392987E-3), K5 = Real( .521693933E-5);
        constexpr Real K6 = Real( .307839583E-7), K7 = Real( .105785160E-9), K8 = Real( .161444444E-12);
        return K0+xc*(K1+xc*(K2+xc*(K3+xc*(K4+xc*(K5+xc*(K6+xc*(K7+xc*K8)))))));
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real liq_sat_pres (Real t, const PblEddyMfConstants& c) noexcept
    {
        return (c.air_state == PblEddyMfThermo::MESO) ? meso_esat_liq(amrex::max(Real(-80.), t - c.t0c()))
                                             : Real(100.)*atmsim_satvp_water(t, c.saturation_formula);
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real ice_sat_pres (Real t, const PblEddyMfConstants& c) noexcept
    {
        return (c.air_state == PblEddyMfThermo::MESO) ? meso_esat_ice(amrex::max(Real(-80.), t - c.t0c()))
                                             : Real(100.)*atmsim_satvp_ice(t, c.saturation_formula);
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real mol_ratio (const PblEddyMfConstants& c) noexcept
    {
        return (c.air_state == PblEddyMfThermo::MESO) ? Real(0.622) : dry_over_vapor_r;
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real sat_pres_blend (Real t, const PblEddyMfConstants& c) noexcept
{
    const Real t0c = c.t0c();
    if (t >= (t0c - Real(6.))) {
        return detail::liq_sat_pres(t, c);
    } else if (t <= c.all_ice_temp) {
        return detail::ice_sat_pres(t, c);
    } else {
        const Real esl = detail::liq_sat_pres(t, c);
        const Real esi = detail::ice_sat_pres(t, c);
        const Real chi = ((t0c - Real(6.)) - t)/((t0c - Real(6.)) - c.all_ice_temp);
        return (Real(1.) - chi)*esl + chi*esi;
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real qv_sat_blend (Real t, Real p, const PblEddyMfConstants& c) noexcept
{
    const Real t0c = c.t0c();
    const Real eps = detail::mol_ratio(c);
    if (t >= (t0c - Real(6.))) {
        const Real esl = amrex::min(detail::liq_sat_pres(t, c), p*Real(0.15));
        return eps*esl/amrex::max(p - esl, Real(1e-5));
    } else if (t <= c.all_ice_temp) {
        const Real esi = amrex::min(detail::ice_sat_pres(t, c), p*Real(0.15));
        return eps*esi/amrex::max(p - esi, Real(1e-5));
    } else {
        const Real esl  = amrex::min(detail::liq_sat_pres(t, c), p*Real(0.15));
        const Real esi  = amrex::min(detail::ice_sat_pres(t, c), p*Real(0.15));
        const Real qv_sat_liq = eps*esl/amrex::max(p - esl, Real(1e-5));
        const Real qv_sat_ice = eps*esi/amrex::max(p - esi, Real(1e-5));
        const Real chi  = ((t0c - Real(6.)) - t)/((t0c - Real(6.)) - c.all_ice_temp);
        return (Real(1.) - chi)*qv_sat_liq + chi*qv_sat_ice;
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real latent_blend (Real t, const PblEddyMfConstants& c) noexcept
{
    const Real t0c = c.t0c();
    if (t >= t0c) {
        return c.xlv + (c.cpv - c.heat_cap_liquid)*(t - t0c);
    } else if (t <= c.all_ice_temp) {
        return c.xls + (c.cpv - c.heat_cap_ice)*(t - t0c);
    } else {
        const Real lat_vap_t = c.xlv + (c.cpv - c.heat_cap_liquid)*(t - t0c);
        const Real lat_sub_val = c.xls + (c.cpv - c.heat_cap_ice)*(t - t0c);
        const Real chi  = (t0c - t)/(t0c - c.all_ice_temp);
        return (Real(1.) - chi)*lat_vap_t + chi*lat_sub_val;
    }
}

namespace detail {
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real meso_phi_unstable_blend (Real zet, Real phi_base, Real psi_base, Real blend_coef) noexcept
    {
        Real d0  = Real(1.) - blend_coef*zet;
        Real d1  = std::pow(d0, Real(0.333333));
        Real d11 = Real(-0.33333)*blend_coef*std::pow(d0, Real(-0.6666667));
        Real d2  = Real(0.33333)*(std::pow(d1, Real(2.)) + d1 + Real(1.));
        Real d22 = Real(0.3333)*d11*(Real(2.)*d1 + Real(1.));
        Real d3  = Real(0.57735)*(Real(2.)*d1 + Real(1.));
        Real d33 = Real(1.1547)*d11;
        Real d4  = Real(1.5)*std::log(d2) - Real(1.73205)*std::atan(d3) + Real(1.813799364);
        Real d44 = (Real(1.5)/d2)*d22 - Real(1.73205)*d33/(Real(1.) + std::pow(d3, Real(2.)));
        d0  = zet*zet;
        d1  = Real(1.)/(Real(1.) + d0);
        d11 = Real(2.)*zet;
        d2  = ((Real(1.) - phi_base)/zet + d11*d4 + d0*d44)*d1;
        d22 = -d11*(psi_base + d0*d4)*d1*d1;
        return Real(1.) - zet*(d2 + d22);
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real meso_phim (Real zet) noexcept
    {
        constexpr Real mom_stab_a = Real(6.1), mom_stab_exp = Real(2.5), mom_inv_exp = Real(1.)/mom_stab_exp;
        constexpr Real mom_unst_a = Real(10.);
        if (zet >= Real(0.0)) {
            const Real d0  = Real(1.) + std::pow(zet, mom_stab_exp);
            const Real d1  = zet + std::pow(d0, mom_inv_exp);
            const Real d11 = Real(1.) + std::pow(d0, mom_inv_exp - Real(1.))*std::pow(zet, mom_stab_exp - Real(1.));
            const Real d2  = (-mom_stab_a/d1)*d11;
            return Real(1.) - zet*d2;
        } else {
            const Real d0    = std::pow(Real(1.0) - closure::mom_unstable_coef*zet, Real(0.25));
            const Real phi_base = Real(1.)/d0;
            const Real psi_base = Real(2.)*std::log(Real(0.5)*(Real(1.) + d0))
                             + std::log(Real(0.5)*(Real(1.) + std::pow(d0, Real(2))))
                             - Real(2.)*std::atan(d0) + Real(1.570796);
            return meso_phi_unstable_blend(zet, phi_base, psi_base, mom_unst_a);
        }
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real meso_phih (Real zet) noexcept
    {
        constexpr Real heat_stab_a = Real(5.3), heat_stab_exp = Real(1.1), heat_inv_exp = Real(1.)/heat_stab_exp;
        constexpr Real heat_unst_a = Real(34.);
        if (zet >= Real(0.0)) {
            const Real d0  = Real(1.) + std::pow(zet, heat_stab_exp);
            const Real d1  = zet + std::pow(d0, heat_inv_exp);
            const Real d11 = Real(1.) + std::pow(d0, heat_inv_exp - Real(1.))*std::pow(zet, heat_stab_exp - Real(1.));
            const Real d2  = (-heat_stab_a/d1)*d11;
            return Real(1.) - zet*d2;
        } else {
            const Real d0    = std::pow(Real(1.0) - closure::heat_unstable_coef*zet, Real(0.5));
            const Real phi_base = Real(1.)/d0;
            const Real psi_base = Real(2.)*std::log(Real(0.5)*(Real(1.) + d0));
            return meso_phi_unstable_blend(zet, phi_base, psi_base, heat_unst_a);
        }
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real stab_fn_mom (Real zet, const PblEddyMfConstants& c) noexcept
{
    return (c.air_state == PblEddyMfThermo::MESO) ? detail::meso_phim(zet) : c.stab_fns.calc_mom_gradient(zet);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real stab_fn_heat (Real zet, const PblEddyMfConstants& c) noexcept
{
    return (c.air_state == PblEddyMfThermo::MESO) ? detail::meso_phih(zet) : c.stab_fns.calc_heat_gradient(zet);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void edmf_saturate (Real qt, Real thl, Real p, Real agl_height, Real& thv, Real& qc,
                        const PblEddyMfConstants& c) noexcept
{
    constexpr int  niter = 50;
    constexpr Real diff  = Real(1.e-6);
    const Real lv_over_cp_v = c.lv_over_cp_v();
    const Real exn   = std::pow(p/c.reference_pressure, c.rcp());
    for (int i = 0; i < niter; ++i) {
        const Real t     = exn*thl + lv_over_cp_v*qc;
        const Real qs    = qv_sat_blend(t, p, c);
        const Real qc_prev = qc;
        qc = Real(0.5)*qc + Real(0.5)*amrex::max(qt - qs, Real(0.));
        if (std::abs(qc - qc_prev) < diff) { break; }
    }
    const Real t  = exn*thl + lv_over_cp_v*qc;
    const Real qs = qv_sat_blend(t, p, c);
    qc = amrex::max(qt - qs, Real(0.));
    if (agl_height < Real(100.)) { qc = Real(0.); }
    thv = (thl + lv_over_cp_v*qc)*(Real(1.) + qt*(c.vapor_over_dry() - Real(1.)) - c.vapor_over_dry()*qc);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void grid_weights (Real dx, Real pbl_height, Real& bl_scale_weight, Real& shallow_scale) noexcept
{
    Real dx_over_pbl = amrex::max(Real(2.5)*dx, Real(10.))/amrex::min(pbl_height, Real(3000.));
    bl_scale_weight = (std::pow(dx_over_pbl, Real(2)) + Real(0.106)*std::pow(dx_over_pbl, Real(0.667)))
            / (std::pow(dx_over_pbl, Real(2)) + Real(0.066)*std::pow(dx_over_pbl, Real(0.667)) + Real(0.071));

    dx_over_pbl = amrex::max(Real(2.5)*dx, Real(10.))/amrex::min(pbl_height + Real(500.), Real(3500.));
    shallow_scale = (std::pow(dx_over_pbl, Real(2)) + Real(0.145)*std::pow(dx_over_pbl, Real(0.667)))
              / (std::pow(dx_over_pbl, Real(2)) + Real(0.172)*std::pow(dx_over_pbl, Real(0.667)) + Real(0.170));

    bl_scale_weight   = amrex::min(amrex::max(bl_scale_weight,   Real(0.0)), Real(1.0));
    shallow_scale = amrex::min(amrex::max(shallow_scale, Real(0.0)), Real(1.0));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void solve_tridiag (int n, PblEddyMfColumn a, PblEddyMfColumn b, PblEddyMfColumn c, PblEddyMfColumn d, PblEddyMfColumn x,
               PblEddyMfWorkspace& ws) noexcept
{
    PblEddyMfWorkspaceScope scope(ws);
    PblEddyMfColumn cp = ws.get();
    PblEddyMfColumn dp = ws.get();

    cp(0) = c(0)/b(0);
    dp(0) = d(0)/b(0);
    for (int i = 1; i < n; ++i) {
        const Real m = b(i) - cp(i-1)*a(i);
        cp(i) = c(i)/m;
        dp(i) = (d(i) - dp(i-1)*a(i))/m;
    }
    x(n-1) = dp(n-1);
    for (int i = n-2; i >= 0; --i) {
        x(i) = dp(i) - cp(i)*x(i+1);
    }
}

}

#endif
