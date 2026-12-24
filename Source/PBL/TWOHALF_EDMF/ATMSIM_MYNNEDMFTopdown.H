#ifndef ATMSIM_MYNNEDMF_TOPDOWN_H_
#define ATMSIM_MYNNEDMF_TOPDOWN_H_


#include "ATMSIM_PblEddyMfColumn.H"

namespace twohalf_edmf {

AMREX_GPU_HOST_DEVICE inline
void radcool_mixing (int nz, PblEddyMfColumn dz1, PblEddyMfColumn zw, Real flux_tv, Real land_water_flag, int k_bltop, Real bl_height,
                       PblEddyMfColumn sqc, PblEddyMfColumn sqi, PblEddyMfColumn sqw, PblEddyMfColumn thl, PblEddyMfColumn th1,
                       PblEddyMfColumn ex1, PblEddyMfColumn p1, PblEddyMfColumn rho1, PblEddyMfColumn virt_pot_temp,
                       PblEddyMfColumn bl_cloud_fraction, PblEddyMfColumn rad_heating,
                       Real& kh_topdown_max, PblEddyMfColumn kh_topdown, PblEddyMfColumn tke_topdown_prod,
                       const PblEddyMfConstants& c) noexcept
{
    constexpr Real zfac_floor = Real(0.01), wscale_coef = Real(8.0);
    constexpr Real exp_frac_13 = Real(1.)/Real(3.), exp_frac_23 = Real(2.)/Real(3.);
    const int kte = nz - 1;
    const Real dry_vap_ratio = c.dry_vap_ratio(), virt_temp_coef = c.virt_temp_coef(), lv_over_cp_v = c.lv_over_cp_v();

    auto cloud_flag = false;
    Real min_rad_tend   = Real(100.);
    int  k_min_rad  = k_bltop;
    Real z_min_rad  = bl_height;

    for (int k = 0; k < nz; ++k) { kh_topdown(k) = Real(0.0); tke_topdown_prod(k) = Real(0.0); }
    kh_topdown_max = Real(0.0);

    for (int kk = amrex::max(0, k_bltop-2); kk <= amrex::min(k_bltop+3, kte); ++kk) {
        if (sqc(kk) > Real(1.e-6) || sqi(kk) > Real(1.e-6) || bl_cloud_fraction(kk) > Real(0.5)) {
            cloud_flag = true;
        }
        if (rad_heating(kk) < min_rad_tend) {
            min_rad_tend  = rad_heating(kk);
            k_min_rad = kk;
            z_min_rad = zw(kk) + Real(0.5)*dz1(kk);
        }
    }
    if (amrex::max(k_min_rad, k_bltop) < 1) { cloud_flag = false; }

    if (cloud_flag) {
        const Real zl1 = dz1(0);
        const int  k   = amrex::max(k_bltop-1, k_min_rad-1);

        const Real temp_at_k = thl(k)*ex1(k);
        Real qv_sat = Real(100.)*Real(6.112)*std::exp(Real(17.67)*(temp_at_k - Real(273.16))/(temp_at_k - Real(29.65)))
                  *(dry_vap_ratio/p1(k+1));
        const Real temps = temp_at_k + (sqw(k) - qv_sat)/(c.cp/c.xlv + dry_vap_ratio*c.xlv*qv_sat/(c.r_d*temp_at_k*temp_at_k));
        qv_sat = Real(100.)*Real(6.112)*std::exp(Real(17.67)*(temps - Real(273.15))/(temps - Real(29.65)))
             *(dry_vap_ratio/p1(k+1));
        const Real sat_excess = amrex::max(sqw(k) - qv_sat, Real(0.));

        const int k2 = amrex::min(k+2, kte);
        Real dtheta_virt = (thl(k2) + th1(k2)*virt_temp_coef*sqw(k2)) - (thl(k) + th1(k)*virt_temp_coef*sqw(k));
        dtheta_virt = amrex::max(dtheta_virt, Real(0.1));
        const Real tmp1    = lv_over_cp_v*sat_excess/(ex1(k)*dtheta_virt);
        const Real entrain_eff = Real(0.2) + Real(0.2)*Real(8.)*tmp1;

        Real rad_flux_sum = Real(0.);
        for (int kk = amrex::max(0, k_bltop-3); kk <= amrex::min(k_bltop+3, kte-1); ++kk) {
            Real rad_flux_k = rad_heating(kk)*ex1(kk);
            rad_flux_k = rad_flux_k*c.cp/c.gravitational_accel*(p1(kk) - p1(kk+1));
            if (rad_flux_k < Real(0.0)) { rad_flux_sum = std::abs(rad_flux_k) + rad_flux_sum; }
        }

        Real buoy_flux_pos;
        if ((land_water_flag - Real(1.5)) >= Real(0)) {
            rad_flux_sum = amrex::min(rad_flux_sum, Real(90.0));
            buoy_flux_pos = amrex::max(rad_flux_sum/rho1(k)/c.cp, Real(0.));
        } else {
            rad_flux_sum = amrex::min(Real(0.25)*rad_flux_sum, Real(30.0));
            buoy_flux_pos = amrex::max(rad_flux_sum/rho1(k)/c.cp - amrex::max(flux_tv, Real(0.0)), Real(0.));
        }

        const Real wm3    = c.gravitational_accel/virt_pot_temp(k)*buoy_flux_pos*amrex::min(bl_height, Real(1500.));
        const Real pbl_buoy_flux = -entrain_eff*buoy_flux_pos;
        dtheta_virt = amrex::max(virt_pot_temp(k+1) - virt_pot_temp(k), Real(0.1));
        const Real we = amrex::max(pbl_buoy_flux/dtheta_virt, -std::sqrt(std::pow(wm3, exp_frac_23)));
        amrex::ignore_unused(we);

        for (int kk = 0; kk <= amrex::min(k_bltop+3, kte); ++kk) {
            const Real zfac_val    = amrex::min(amrex::max((Real(1.) - (zw(kk+1) - zl1)/(z_min_rad - zl1)), zfac_floor), Real(1.));
            const Real entrain_shape = Real(10.)*amrex::max((z_min_rad - zw(kk+1))/z_min_rad, Real(0.0))
                               *std::pow(Real(1.) - zfac_val, Real(3));
            const Real wscale_sq = std::pow(wscale_coef*c.kappa_const*wm3*zfac_val, exp_frac_13);
            kh_topdown(kk) = wscale_sq*c.kappa_const*(z_min_rad - zw(kk+1))*std::pow(Real(1.) - zfac_val, Real(3));
            kh_topdown(kk) = amrex::max(kh_topdown(kk), Real(0.0));
            tke_topdown_prod(kk) = Real(2.)*entrain_eff*wm3/amrex::max(bl_height, Real(100.))*entrain_shape;
            tke_topdown_prod(kk) = amrex::max(tke_topdown_prod(kk), Real(0.0));
        }
    }

    for (int k = 0; k < nz; ++k) { kh_topdown_max = amrex::max(kh_topdown_max, kh_topdown(k)); }
}

}

#endif
