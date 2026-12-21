#include "ATMSIM_SingleMoment6.H"
#include "ATMSIM_SingleMoment6_Fortran_Iface.H"
#include "AtmSim_MicrophysicsConstants.H"
#include "ATMSIM_BulkIceNumber.H"
#include "AtmSim_Constants.H"
#include <AMReX_Reduce.H>
#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

using namespace amrex;



AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real wsm6_moist_cp (Real heat_cap_dry_arg, Real heat_cap_vapor_arg, Real mixratio_floor_arg, Real x) {
    return heat_cap_dry_arg*(Real(1.0)-amrex::max(x,mixratio_floor_arg))
          +amrex::max(x,mixratio_floor_arg)*heat_cap_vapor_arg;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real wsm6_latent_heat (Real latent_vapor_arg, Real latent_slope_arg, Real freezing_temp_arg, Real x) {
    return latent_vapor_arg - latent_slope_arg*(x - freezing_temp_arg);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real wsm6_vapor_diffusivity (Real x, Real y) {
    return Real(8.794e-5)*std::exp(std::log(x)*Real(1.81))/y;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real wsm6_air_viscosity (Real x, Real y) {
    return Real(1.496e-6)*(x*std::sqrt(x))/(x+Real(120.0))/y;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real wsm6_heat_conduct (Real x, Real y) {
    return Real(1.414e3)*wsm6_air_viscosity(x,y)*y;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real wsm6_growth_coef (Real a, Real b, Real c, Real d, Real e,
                   Real gas_const_vapor_arg) {
    return d*a*a/(wsm6_heat_conduct(c,d)*gas_const_vapor_arg*c*c)
          +Real(1.0)/(e*wsm6_vapor_diffusivity(c,b));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real wsm6_vent_factor (Real a, Real b, Real c, Real surface_density_arg) {
    return std::exp(std::log(wsm6_air_viscosity(b,c)/wsm6_vapor_diffusivity(b,a))
                   *Real(0.3333333))
          /std::sqrt(wsm6_air_viscosity(b,c))
          *std::sqrt(std::sqrt(surface_density_arg/c));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real wsm6_cond_amount (Real a, Real b, Real c, Real d, Real e,
                   Real mixratio_floor_arg, Real gas_const_vapor_arg) {
    return (amrex::max(b,mixratio_floor_arg)-c)
          /(Real(1.0)+d*d/(gas_const_vapor_arg*e)*c/(a*a));
}


AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real wsm6_dist_slope_r (Real x, Real y, Real pi_rho_n0_r_arg) {
    return std::sqrt(std::sqrt(pi_rho_n0_r_arg/(x*y)));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real wsm6_dist_slope_s (Real x, Real y, Real z, Real snow_intercept_coef_arg) {
    return std::sqrt(std::sqrt(snow_intercept_coef_arg*z/(x*y)));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real wsm6_dist_slope_g (Real x, Real y, Real graupel_intercept_coef_arg) {
    return std::sqrt(std::sqrt(graupel_intercept_coef_arg/(x*y)));
}


AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void wsm6_limit_cloud_water_sinks (int i, int j, int k, Real min_mixing_ratio, Real step_dt,
                                   Array4<Real> const& cloud_water,
                                   Array4<Real> const& autoconv_rate,
                                   Array4<Real> const& rain_accr_rate,
                                   Array4<Real> const& frozen_accr_rate)
{
    const Real value = amrex::max(min_mixing_ratio, cloud_water(i,j,k));
    const Real source = (autoconv_rate(i,j,k) + rain_accr_rate(i,j,k)
                       + frozen_accr_rate(i,j,k) + frozen_accr_rate(i,j,k)) * step_dt;
    if (source > value) {
        const Real factor = value / source;
        autoconv_rate(i,j,k) = autoconv_rate(i,j,k) * factor;
        rain_accr_rate(i,j,k) = rain_accr_rate(i,j,k) * factor;
        frozen_accr_rate(i,j,k) = frozen_accr_rate(i,j,k) * factor;
    }
}

namespace WSM6FallCellWork {
    enum {
        wd = 0,
        wa,
        wa2,
        qn,
        qn2,
        dz,
        ww,
        qq,
        qq2,
        was,
        den,
        density_factor,
        tk,
        qr,
        qr2,
        tmp,
        tmp1,
        tmp2,
        scr3,
        vel_r_col,
        vel_sg_col,
        rhoqprec1_col,
        rhoqprec2_col,
        rhoqprec3_col,
        sum_sg_col,
        fallspeed_c_col,
        rhoqice_col,
        NumComps
    };
}

namespace WSM6FallNodeWork {
    enum {
        wi = 0,
        zi,
        za,
        dza,
        qa,
        qa2,
        qmi,
        qpi,
        NumComps
    };
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void wsm6_fall_params_rain_cell (Real qr, Real den, Real density_factor,
                            Real pi_rho_n0_r_arg,
                            Real min_hydro_mixing_arg, Real invslopermax_arg,
                            Real invsloperbmax_arg, Real invsloper2max_arg,
                            Real invsloper3max_arg, Real vexpr_arg,
                            Real rain_vel_coef_arg,
                            Real& invslope, Real& invslopeb,
                            Real& invslope2, Real& invslope3, Real& vt)
{
    if (qr <= min_hydro_mixing_arg) {
        invslope  = invslopermax_arg;
        invslopeb = invsloperbmax_arg;
        invslope2 = invsloper2max_arg;
        invslope3 = invsloper3max_arg;
    } else {
        invslope  = Real(1.0)/wsm6_dist_slope_r(qr,den,pi_rho_n0_r_arg);
        invslopeb = std::pow(invslope,vexpr_arg);
        invslope2 = invslope*invslope;
        invslope3 = invslope2*invslope;
    }
    vt = rain_vel_coef_arg*invslopeb*density_factor;
    if (qr <= Real(0.0)) vt = Real(0.0);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void wsm6_fall_params_snow_cell (Real qs, Real den, Real density_factor, Real t,
                            Real snow_intercept_coef_arg, Real supcool_rate_arg,
                            Real snow_intercept_max_arg, Real snow_intercept_arg,
                            Real freezing_temp_arg, Real min_hydro_mixing_arg,
                            Real invslopesmax_arg, Real invslopesbmax_arg,
                            Real invslopes2max_arg, Real invslopes3max_arg,
                            Real vexps_arg, Real snow_vel_coef_arg,
                            Real& invslope, Real& invslopeb,
                            Real& invslope2, Real& invslope3, Real& vt,
                            Real& snow_intercept_factor)
{
    Real supercool = freezing_temp_arg - t;
    snow_intercept_factor = amrex::max(amrex::min(std::exp(supcool_rate_arg*supercool),
                                    snow_intercept_max_arg/snow_intercept_arg), Real(1.0));
    if (qs <= min_hydro_mixing_arg) {
        invslope  = invslopesmax_arg;
        invslopeb = invslopesbmax_arg;
        invslope2 = invslopes2max_arg;
        invslope3 = invslopes3max_arg;
    } else {
        invslope  = Real(1.0)/wsm6_dist_slope_s(qs,den,snow_intercept_factor,snow_intercept_coef_arg);
        invslopeb = std::pow(invslope,vexps_arg);
        invslope2 = invslope*invslope;
        invslope3 = invslope2*invslope;
    }
    vt = snow_vel_coef_arg*invslopeb*density_factor;
    if (qs <= Real(0.0)) vt = Real(0.0);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void wsm6_fall_params_graup_cell (Real qg, Real den, Real density_factor,
                             Real graupel_intercept_coef_arg, Real min_hydro_mixing_arg,
                             Real invslopegmax_arg, Real invslopegbmax_arg,
                             Real invslopeg2max_arg, Real invslopeg3max_arg,
                             Real vexpg_arg, Real graupel_vel_coef_arg,
                             Real& invslope, Real& invslopeb,
                             Real& invslope2, Real& invslope3, Real& vt)
{
    if (qg <= min_hydro_mixing_arg) {
        invslope  = invslopegmax_arg;
        invslopeb = invslopegbmax_arg;
        invslope2 = invslopeg2max_arg;
        invslope3 = invslopeg3max_arg;
    } else {
        invslope  = Real(1.0)/wsm6_dist_slope_g(qg,den,graupel_intercept_coef_arg);
        invslopeb = std::pow(invslope,vexpg_arg);
        invslope2 = invslope*invslope;
        invslope3 = invslope2*invslope;
    }
    vt = graupel_vel_coef_arg*invslopeb*density_factor;
    if (qg <= Real(0.0)) vt = Real(0.0);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void wsm6_remap_rain_plm_scratch (int km,
                                   int vel_comp,
                                   int rq_state_comp,
                                   Real* surface_precip_mf, Real dt,
                                   int iter,
                                   Array4<Real> const& sediment_cell,
                                   Array4<Real> const& sediment_node,
                                   int i_s, int j_s, int k_floor_s)
{
    auto DZ = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WSM6FallCellWork::dz);
    };
    auto WW = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WSM6FallCellWork::ww);
    };
    auto QQ = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WSM6FallCellWork::qq);
    };
    auto WD = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WSM6FallCellWork::wd);
    };
    auto WA = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WSM6FallCellWork::wa);
    };
    auto WAS = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WSM6FallCellWork::was);
    };
    auto DEN = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WSM6FallCellWork::den);
    };
    auto DENSITY_FACTOR = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WSM6FallCellWork::density_factor);
    };
    auto QN = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WSM6FallCellWork::qn);
    };
    auto QR = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WSM6FallCellWork::qr);
    };
    auto TMP = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WSM6FallCellWork::tmp);
    };
    auto DECAY_LO = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WSM6FallCellWork::tmp1);
    };
    auto DECAY_HI = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WSM6FallCellWork::tmp2);
    };
    auto SCRATCH_C = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WSM6FallCellWork::scr3);
    };

    auto WI = [&](int k) -> amrex::Real& {
        return sediment_node(i_s, j_s, k_floor_s + k, WSM6FallNodeWork::wi);
    };
    auto ZI = [&](int k) -> amrex::Real& {
        return sediment_node(i_s, j_s, k_floor_s + k, WSM6FallNodeWork::zi);
    };
    auto ZA = [&](int k) -> amrex::Real& {
        return sediment_node(i_s, j_s, k_floor_s + k, WSM6FallNodeWork::za);
    };
    auto DZA = [&](int k) -> amrex::Real& {
        return sediment_node(i_s, j_s, k_floor_s + k, WSM6FallNodeWork::dza);
    };
    auto QA = [&](int k) -> amrex::Real& {
        return sediment_node(i_s, j_s, k_floor_s + k, WSM6FallNodeWork::qa);
    };
    auto QMI = [&](int k) -> amrex::Real& {
        return sediment_node(i_s, j_s, k_floor_s + k, WSM6FallNodeWork::qmi);
    };
    auto QPI = [&](int k) -> amrex::Real& {
        return sediment_node(i_s, j_s, k_floor_s + k, WSM6FallNodeWork::qpi);
    };

    constexpr Real pi = Real(3.141592653589793238462643383279502884);
    auto gamma_fn = [](Real x) -> Real {
        if (x == Real(1.0)) return Real(0.0);
        constexpr Real euler = Real(0.577215664901532);
        Real rg = x * std::exp(euler * x);
        for (int ii = 1; ii <= 10000; ++ii) {
            const Real y = static_cast<Real>(ii);
            rg = rg * (Real(1.0) + x / y) * std::exp(-x / y);
        }
        return Real(1.0) / rg;
    };

    const Real pi_rho_n0_r = pi * Real(bulk_dens_water) * SNGLMOM6::n0r;
    const Real invslopermax = Real(1.0) / SNGLMOM6::slope_rmax;
    const Real invsloperbmax = std::pow(invslopermax, SNGLMOM6::vexpr);
    const Real invsloper2max = invslopermax * invslopermax;
    const Real invsloper3max = invsloper2max * invslopermax;
    const Real vel_mass_r = SNGLMOM6::vcoefr * gamma_fn(Real(4.0) + SNGLMOM6::vexpr) / Real(6.0);

    Real column_total_old = Real(0.0);
    for (int k = 0; k < km; ++k) {
        QQ(k) = sediment_cell(i_s, j_s, k_floor_s + k, rq_state_comp);
        WW(k) = sediment_cell(i_s, j_s, k_floor_s + k, vel_comp);
        WD(k) = WW(k);
        column_total_old += QQ(k);
    }

    surface_precip_mf[0] = Real(0.0);
    if (column_total_old <= Real(0.0)) {
        return;
    }

    ZI(0) = Real(0.0);
    for (int k = 0; k < km; ++k) {
        ZI(k + 1) = ZI(k) + DZ(k);
    }

    auto refresh_fall_state = [&](void) {
        WI(0) = WW(0);
        WI(km) = WW(km - 1);
        for (int k = 1; k < km; ++k) {
            WI(k) = (WW(k) * DZ(k - 1) + WW(k - 1) * DZ(k)) / (DZ(k - 1) + DZ(k));
        }

        WI(0) = WW(0);
        WI(1) = Real(0.5) * (WW(1) + WW(0));
        for (int k = 2; k < km - 1; ++k) {
            WI(k) = Real(9.0) / Real(16.0) * (WW(k) + WW(k - 1))
                  - Real(1.0) / Real(16.0) * (WW(k + 1) + WW(k - 2));
        }
        if (km > 1) {
            WI(km - 1) = Real(0.5) * (WW(km - 1) + WW(km - 2));
            WI(km) = WW(km - 1);
        }

        for (int k = 1; k < km; ++k) {
            if (WW(k) == Real(0.0)) WI(k) = WW(k - 1);
        }

        const Real cfl_limit = Real(0.05);
        for (int k = km - 1; k >= 0; --k) {
            const Real layer_cfl = (WI(k + 1) - WI(k)) * dt / DZ(k);
            if (layer_cfl > cfl_limit) {
                WI(k) = WI(k + 1) - cfl_limit * DZ(k) / dt;
            }
        }

        for (int k = 0; k <= km; ++k) {
            ZA(k) = ZI(k) - WI(k) * dt;
        }

        for (int k = 0; k < km; ++k) {
            DZA(k) = ZA(k + 1) - ZA(k);
            if (DZA(k) <= Real(0.0)) DZA(k) = DZ(k);
        }
        DZA(km) = ZI(km) - ZA(km);
        if (DZA(km) <= Real(0.0)) DZA(km) = DZ(km > 0 ? km - 1 : 0);
        for (int k = 0; k < km; ++k) {
            QA(k) = QQ(k) * DZ(k) / DZA(k);
            QR(k) = QA(k) / DEN(k);
        }
        QA(km) = Real(0.0);
    };

    refresh_fall_state();

    if (iter > 0) {
        for (int k = 0; k < km; ++k) {
            wsm6_fall_params_rain_cell(QR(k), DEN(k), DENSITY_FACTOR(k), pi_rho_n0_r,
                                 SNGLMOM6::min_hydro_mixing,
                                 invslopermax, invsloperbmax, invsloper2max,
                                 invsloper3max, SNGLMOM6::vexpr, vel_mass_r,
                                 TMP(k), DECAY_LO(k), DECAY_HI(k), SCRATCH_C(k), WA(k));
        }
        for (int k = 0; k < km; ++k) {
            WW(k) = Real(0.5) * (WD(k) + WA(k));
            WAS(k) = WA(k);
        }
        refresh_fall_state();
    }

    for (int k = 1; k < km; ++k) {
        const Real dip = (QA(k + 1) - QA(k)) / (DZA(k + 1) + DZA(k));
        const Real dim = (QA(k) - QA(k - 1)) / (DZA(k - 1) + DZA(k));
        if (dip * dim <= Real(0.0)) {
            QMI(k) = QA(k);
            QPI(k) = QA(k);
        } else {
            QPI(k) = QA(k) + Real(0.5) * (dip + dim) * DZA(k);
            QMI(k) = Real(2.0) * QA(k) - QPI(k);
            if (QPI(k) < Real(0.0) || QMI(k) < Real(0.0)) {
                QPI(k) = QA(k);
                QMI(k) = QA(k);
            }
        }
    }
    QPI(0) = QA(0);
    QMI(0) = QA(0);
    QMI(km) = QA(km);
    QPI(km) = QA(km);

    for (int k = 0; k < km; ++k) {
        QN(k) = Real(0.0);
    }

    int kb = 0;
    int kt = 0;
    for (int k = 0; k < km; ++k) {
        kb = amrex::max(kb - 1, 0);
        kt = amrex::max(kt - 1, 0);

        if (ZI(k) >= ZA(km)) {
            break;
        }

        for (int kk = kb; kk < km; ++kk) {
            if (ZI(k) <= ZA(kk + 1)) {
                kb = kk;
                break;
            }
        }

        bool level_found = false;
        for (int kk = kt; kk <= km; ++kk) {
            if (ZI(k + 1) <= ZA(kk)) {
                kt = kk;
                level_found = true;
                break;
            }
        }
        if (!level_found) { kt = km + 1; }
        kt = amrex::max(kt - 1, 0);

        if (kt == kb) {
            const Real tl = (ZI(k) - ZA(kb)) / DZA(kb);
            const Real th = (ZI(k + 1) - ZA(kb)) / DZA(kb);
            const Real tl2 = tl * tl;
            const Real th2 = th * th;
            const Real qqd = Real(0.5) * (QPI(kb) - QMI(kb));
            const Real qqh = qqd * th2 + QMI(kb) * th;
            const Real qql = qqd * tl2 + QMI(kb) * tl;
            QN(k) = (qqh - qql) / (th - tl);
        } else if (kt > kb) {
            const Real tl = (ZI(k) - ZA(kb)) / DZA(kb);
            const Real tl2 = tl * tl;
            const Real qqd = Real(0.5) * (QPI(kb) - QMI(kb));
            const Real qql = qqd * tl2 + QMI(kb) * tl;
            const Real dql = QA(kb) - qql;
            Real depth_sum = (Real(1.0) - tl) * DZA(kb);
            Real qcol_total = dql * DZA(kb);
            if (kt - kb > 1) {
                for (int m = kb + 1; m < kt; ++m) {
                    depth_sum += DZA(m);
                    qcol_total += QA(m) * DZA(m);
                }
            }
            const Real th = (ZI(k + 1) - ZA(kt)) / DZA(kt);
            const Real th2 = th * th;
            const Real dqh = Real(0.5) * (QPI(kt) - QMI(kt)) * th2 + QMI(kt) * th;
            depth_sum += th * DZA(kt);
            qcol_total += dqh * DZA(kt);
            QN(k) = qcol_total / depth_sum;
        }
    }

    for (int k = 0; k < km; ++k) {
        if (ZA(k) < Real(0.0) && ZA(k + 1) < Real(0.0)) {
            surface_precip_mf[0] += QA(k) * DZA(k);
        } else if (ZA(k) < Real(0.0) && ZA(k + 1) >= Real(0.0)) {
            surface_precip_mf[0] += QA(k) * (Real(0.0) - ZA(k));
            break;
        } else {
            break;
        }
    }

    for (int k = 0; k < km; ++k) {
        sediment_cell(i_s, j_s, k_floor_s + k, rq_state_comp) = QN(k);
        sediment_cell(i_s, j_s, k_floor_s + k, vel_comp) = WW(k);
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void wsm6_remap_rain_plm6_scratch (int km,
                                    int vel_comp,
                                    int rq_state_comp,
                                    int mix2_comp,
                                    Real* ground_flux1, Real* ground_flux2, Real dt,
                                    int iter,
                                    Array4<Real> const& sediment_cell,
                                    Array4<Real> const& sediment_node,
                                    int i_s, int j_s, int k_floor_s)
{
    auto DZ = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WSM6FallCellWork::dz);
    };
    auto WW = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WSM6FallCellWork::ww);
    };
    auto QQ = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WSM6FallCellWork::qq);
    };
    auto QQ2 = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WSM6FallCellWork::qq2);
    };
    auto WD = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WSM6FallCellWork::wd);
    };
    auto WA = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WSM6FallCellWork::wa);
    };
    auto WA2 = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WSM6FallCellWork::wa2);
    };
    auto WAS = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WSM6FallCellWork::was);
    };
    auto DEN = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WSM6FallCellWork::den);
    };
    auto DENSITY_FACTOR = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WSM6FallCellWork::density_factor);
    };
    auto TK = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WSM6FallCellWork::tk);
    };
    auto QN = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WSM6FallCellWork::qn);
    };
    auto QN2 = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WSM6FallCellWork::qn2);
    };
    auto QR = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WSM6FallCellWork::qr);
    };
    auto QR2 = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WSM6FallCellWork::qr2);
    };
    auto TMP = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WSM6FallCellWork::tmp);
    };
    auto DECAY_LO = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WSM6FallCellWork::tmp1);
    };
    auto DECAY_HI = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WSM6FallCellWork::tmp2);
    };
    auto SCRATCH_C = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WSM6FallCellWork::scr3);
    };

    auto WI = [&](int k) -> amrex::Real& {
        return sediment_node(i_s, j_s, k_floor_s + k, WSM6FallNodeWork::wi);
    };
    auto ZI = [&](int k) -> amrex::Real& {
        return sediment_node(i_s, j_s, k_floor_s + k, WSM6FallNodeWork::zi);
    };
    auto ZA = [&](int k) -> amrex::Real& {
        return sediment_node(i_s, j_s, k_floor_s + k, WSM6FallNodeWork::za);
    };
    auto DZA = [&](int k) -> amrex::Real& {
        return sediment_node(i_s, j_s, k_floor_s + k, WSM6FallNodeWork::dza);
    };
    auto QA = [&](int k) -> amrex::Real& {
        return sediment_node(i_s, j_s, k_floor_s + k, WSM6FallNodeWork::qa);
    };
    auto QA2 = [&](int k) -> amrex::Real& {
        return sediment_node(i_s, j_s, k_floor_s + k, WSM6FallNodeWork::qa2);
    };
    auto QMI = [&](int k) -> amrex::Real& {
        return sediment_node(i_s, j_s, k_floor_s + k, WSM6FallNodeWork::qmi);
    };
    auto QPI = [&](int k) -> amrex::Real& {
        return sediment_node(i_s, j_s, k_floor_s + k, WSM6FallNodeWork::qpi);
    };

    constexpr Real pi = Real(3.141592653589793238462643383279502884);
    auto gamma_fn = [](Real x) -> Real {
        if (x == Real(1.0)) return Real(0.0);
        constexpr Real euler = Real(0.577215664901532);
        Real rg = x * std::exp(euler * x);
        for (int ii = 1; ii <= 10000; ++ii) {
            const Real y = static_cast<Real>(ii);
            rg = rg * (Real(1.0) + x / y) * std::exp(-x / y);
        }
        return Real(1.0) / rg;
    };

    const Real dens = SNGLMOM6::snow_bulk_density;
    const Real n0g = Real(4.0e6);
    const Real graupel_bulk_density = Real(500.0);
    const Real vcoef_g = Real(330.0);
    const Real vexpg = Real(0.8);
    const Real dist_slope_g_cap = Real(6.0e4);

    const Real snow_intercept_coef = pi * dens * SNGLMOM6::n0s;
    const Real graupel_intercept_coef = pi * graupel_bulk_density * n0g;
    const Real invslopesmax = Real(1.0) / SNGLMOM6::slope_smax;
    const Real invslopesbmax = std::pow(invslopesmax, SNGLMOM6::vexps);
    const Real invslopes2max = invslopesmax * invslopesmax;
    const Real invslopes3max = invslopes2max * invslopesmax;
    const Real invslopegmax = Real(1.0) / dist_slope_g_cap;
    const Real invslopegbmax = std::pow(invslopegmax, vexpg);
    const Real invslopeg2max = invslopegmax * invslopegmax;
    const Real invslopeg3max = invslopeg2max * invslopegmax;
    const Real snow_vel_coef = SNGLMOM6::vcoefs * gamma_fn(Real(4.0) + SNGLMOM6::vexps) / Real(6.0);
    const Real graupel_vel_coef = vcoef_g * gamma_fn(Real(4.0) + vexpg) / Real(6.0);

    Real column_total_old = Real(0.0);
    for (int k = 0; k < km; ++k) {
        QQ(k) = sediment_cell(i_s, j_s, k_floor_s + k, rq_state_comp);
        QQ2(k) = sediment_cell(i_s, j_s, k_floor_s + k, mix2_comp);
        WW(k) = sediment_cell(i_s, j_s, k_floor_s + k, vel_comp);
        WD(k) = WW(k);
        column_total_old += QQ(k) + QQ2(k);
    }

    ground_flux1[0] = Real(0.0);
    ground_flux2[0] = Real(0.0);
    if (column_total_old <= Real(0.0)) {
        return;
    }

    ZI(0) = Real(0.0);
    for (int k = 0; k < km; ++k) {
        ZI(k + 1) = ZI(k) + DZ(k);
    }

    auto refresh_fall_state = [&](void) {
        WI(0) = WW(0);
        WI(km) = WW(km - 1);
        for (int k = 1; k < km; ++k) {
            WI(k) = (WW(k) * DZ(k - 1) + WW(k - 1) * DZ(k)) / (DZ(k - 1) + DZ(k));
        }

        WI(0) = WW(0);
        WI(1) = Real(0.5) * (WW(1) + WW(0));
        for (int k = 2; k < km - 1; ++k) {
            WI(k) = Real(9.0) / Real(16.0) * (WW(k) + WW(k - 1))
                  - Real(1.0) / Real(16.0) * (WW(k + 1) + WW(k - 2));
        }
        if (km > 1) {
            WI(km - 1) = Real(0.5) * (WW(km - 1) + WW(km - 2));
            WI(km) = WW(km - 1);
        }

        for (int k = 1; k < km; ++k) {
            if (WW(k) == Real(0.0)) WI(k) = WW(k - 1);
        }

        const Real cfl_limit = Real(0.05);
        for (int k = km - 1; k >= 0; --k) {
            const Real layer_cfl = (WI(k + 1) - WI(k)) * dt / DZ(k);
            if (layer_cfl > cfl_limit) {
                WI(k) = WI(k + 1) - cfl_limit * DZ(k) / dt;
            }
        }

        for (int k = 0; k <= km; ++k) {
            ZA(k) = ZI(k) - WI(k) * dt;
        }

        for (int k = 0; k < km; ++k) {
            DZA(k) = ZA(k + 1) - ZA(k);
            if (DZA(k) <= Real(0.0)) DZA(k) = DZ(k);
        }
        DZA(km) = ZI(km) - ZA(km);
        if (DZA(km) <= Real(0.0)) DZA(km) = DZ(km > 0 ? km - 1 : 0);
        for (int k = 0; k < km; ++k) {
            QA(k) = QQ(k) * DZ(k) / DZA(k);
            QA2(k) = QQ2(k) * DZ(k) / DZA(k);
            QR(k) = QA(k) / DEN(k);
            QR2(k) = QA2(k) / DEN(k);
        }
        QA(km) = Real(0.0);
        QA2(km) = Real(0.0);
    };

    refresh_fall_state();

    if (iter > 0) {
        Real unused_n0s_scale;
        for (int k = 0; k < km; ++k) {
            wsm6_fall_params_snow_cell(QR(k), DEN(k), DENSITY_FACTOR(k), TK(k), snow_intercept_coef,
                                 Real(0.12), Real(1.0e11), Real(2.0e6),
                                 Real(273.15), Real(SNGLMOM6::min_hydro_mixing),
                                 invslopesmax, invslopesbmax, invslopes2max,
                                 invslopes3max, SNGLMOM6::vexps, snow_vel_coef,
                                 TMP(k), DECAY_LO(k), DECAY_HI(k), SCRATCH_C(k),
                                 WA(k), unused_n0s_scale);
            wsm6_fall_params_graup_cell(QR2(k), DEN(k), DENSITY_FACTOR(k), graupel_intercept_coef,
                                  Real(SNGLMOM6::min_hydro_mixing), invslopegmax,
                                  invslopegbmax, invslopeg2max, invslopeg3max,
                                  Real(0.8), graupel_vel_coef,
                                  TMP(k), DECAY_LO(k), DECAY_HI(k), SCRATCH_C(k),
                                  WA2(k));
        }
        for (int k = 0; k < km; ++k) {
            const Real mass_sum = amrex::max(QR(k) + QR2(k), Real(1.0e-15));
            if (mass_sum > Real(1.0e-15)) {
                WA(k) = (WA(k) * QR(k) + WA2(k) * QR2(k)) / mass_sum;
            } else {
                WA(k) = Real(0.0);
            }
        }
        for (int k = 0; k < km; ++k) {
            WW(k) = Real(0.5) * (WD(k) + WA(k));
            WAS(k) = WA(k);
        }
        refresh_fall_state();
    }

    for (int ist = 0; ist < 2; ++ist) {
        const int new_mass_comp = (ist == 0)
            ? WSM6FallCellWork::qn
            : WSM6FallCellWork::qn2;
        const int node_mass_comp = (ist == 0)
            ? WSM6FallNodeWork::qa
            : WSM6FallNodeWork::qa2;
        auto CELL_MIX_OUT = [&](int k) -> Real& {
            return sediment_cell(i_s,j_s,k_floor_s+k,new_mass_comp);
        };
        auto NODE_MIX_IN = [&](int k) -> Real& {
            return sediment_node(i_s,j_s,k_floor_s+k,node_mass_comp);
        };
        Real* ground_flux_dst = (ist == 0) ? &ground_flux1[0] : &ground_flux2[0];

        for (int k = 1; k < km; ++k) {
            const Real dip = (NODE_MIX_IN(k + 1) - NODE_MIX_IN(k)) / (DZA(k + 1) + DZA(k));
            const Real dim = (NODE_MIX_IN(k) - NODE_MIX_IN(k - 1)) / (DZA(k - 1) + DZA(k));
            if (dip * dim <= Real(0.0)) {
                QMI(k) = NODE_MIX_IN(k);
                QPI(k) = NODE_MIX_IN(k);
            } else {
                QPI(k) = NODE_MIX_IN(k) + Real(0.5) * (dip + dim) * DZA(k);
                QMI(k) = Real(2.0) * NODE_MIX_IN(k) - QPI(k);
                if (QPI(k) < Real(0.0) || QMI(k) < Real(0.0)) {
                    QPI(k) = NODE_MIX_IN(k);
                    QMI(k) = NODE_MIX_IN(k);
                }
            }
        }
        QPI(0) = NODE_MIX_IN(0);
        QMI(0) = NODE_MIX_IN(0);
        QMI(km) = NODE_MIX_IN(km);
        QPI(km) = NODE_MIX_IN(km);

        for (int k = 0; k < km; ++k) {
            CELL_MIX_OUT(k) = Real(0.0);
        }

        int kb = 0;
        int kt = 0;
        for (int k = 0; k < km; ++k) {
            if (ZI(k) >= ZA(km)) {
                break;
            }

            for (int kk = kb; kk < km; ++kk) {
                if (ZI(k) <= ZA(kk + 1)) {
                    kb = kk;
                    break;
                }
            }

            bool level_found = false;
            for (int kk = kt; kk <= km; ++kk) {
                if (ZI(k + 1) <= ZA(kk)) {
                    kt = kk;
                    level_found = true;
                    break;
                }
            }
            if (!level_found) { kt = km + 1; }
            kt = amrex::max(kt - 1, 0);

            if (kt == kb) {
                const Real tl = (ZI(k) - ZA(kb)) / DZA(kb);
                const Real th = (ZI(k + 1) - ZA(kb)) / DZA(kb);
                const Real tl2 = tl * tl;
                const Real th2 = th * th;
                const Real qqd = Real(0.5) * (QPI(kb) - QMI(kb));
                const Real qqh = qqd * th2 + QMI(kb) * th;
                const Real qql = qqd * tl2 + QMI(kb) * tl;
                CELL_MIX_OUT(k) = (qqh - qql) / (th - tl);
            } else if (kt > kb) {
                const Real tl = (ZI(k) - ZA(kb)) / DZA(kb);
                const Real tl2 = tl * tl;
                const Real qqd = Real(0.5) * (QPI(kb) - QMI(kb));
                const Real qql = qqd * tl2 + QMI(kb) * tl;
                const Real dql = NODE_MIX_IN(kb) - qql;
                Real depth_sum = (Real(1.0) - tl) * DZA(kb);
                Real qcol_total = dql * DZA(kb);
                if (kt - kb > 1) {
                    for (int m = kb + 1; m < kt; ++m) {
                        depth_sum += DZA(m);
                        qcol_total += NODE_MIX_IN(m) * DZA(m);
                    }
                }
                const Real th = (ZI(k + 1) - ZA(kt)) / DZA(kt);
                const Real th2 = th * th;
                const Real dqh = Real(0.5) * (QPI(kt) - QMI(kt)) * th2 + QMI(kt) * th;
                depth_sum += th * DZA(kt);
                qcol_total += dqh * DZA(kt);
                CELL_MIX_OUT(k) = qcol_total / depth_sum;
            }
        }

        Real surface_precip_mf = Real(0.0);
        for (int k = 0; k < km; ++k) {
            if (ZA(k) < Real(0.0) && ZA(k + 1) < Real(0.0)) {
                surface_precip_mf += NODE_MIX_IN(k) * DZA(k);
            } else if (ZA(k) < Real(0.0) && ZA(k + 1) >= Real(0.0)) {
                surface_precip_mf += NODE_MIX_IN(k) * (Real(0.0) - ZA(k));
                break;
            } else {
                break;
            }
        }
        *ground_flux_dst = surface_precip_mf;
    }

    for (int k = 0; k < km; ++k) {
        sediment_cell(i_s, j_s, k_floor_s + k, rq_state_comp) = QN(k);
        sediment_cell(i_s, j_s, k_floor_s + k, mix2_comp) = QN2(k);
        sediment_cell(i_s, j_s, k_floor_s + k, vel_comp) = WW(k);
    }
}

void
SNGLMOM6::Advance (const Real& advance_timestep,
               const SolverSettings& sc)
{
    m_settling_flux.reset(advance_timestep);

    if (!m_column_layout.is_gather_required()) {
        StepColumns(advance_timestep, sc);
        return;
    }

    amrex::Array<SharedFabHandle, MicIndex_SingleMoment6::VarCount> saved;
    m_column_layout.gather(mic_field_ptrs, saved);
    MultiFab* z_nodes_saved = m_height_nodes;
    auto z_nodes_col = m_column_layout.gather_node_centered(m_height_nodes);
    m_height_nodes = z_nodes_col.get();
    auto sed_down_saved = m_settling_flux.down;
    m_settling_flux.down = m_column_layout.gather_single_field(*sed_down_saved);
    const MultiFab* sed_inflow_saved = m_sedimentation_inflow;
    auto sed_inflow_col = (m_sedimentation_inflow) ? m_column_layout.gather_single_field(*m_sedimentation_inflow) : nullptr;
    m_sedimentation_inflow = sed_inflow_col.get();

    StepColumns(advance_timestep, sc);

    m_sedimentation_inflow = sed_inflow_saved;
    sed_down_saved->ParallelCopy(*m_settling_flux.down);
    m_settling_flux.down = sed_down_saved;
    m_height_nodes = z_nodes_saved;
    m_column_layout.scatter(mic_field_ptrs, saved);
}

void
SNGLMOM6::StepColumns (const Real& advance_timestep,
                      const SolverSettings& solveConfig)
{
    dt = advance_timestep;

    int microphysics_trace_level = 0;
    std::string micro_probe_mode = "canonical";
    std::vector<std::string> micro_probe_tags = {"standing"};
    std::vector<std::string> micro_probe_expr = {"standing"};
    std::vector<std::string> micro_probe_store = {"standing"};
    std::vector<int> micro_debug_target_column;
    {
      amrex::ParmParse pp("sim");
      pp.queryAdd("microphysics_trace_level", microphysics_trace_level);
      pp.queryAdd("micro_probe_mode", micro_probe_mode);
      pp.queryarr("micro_probe_tags", micro_probe_tags);
      pp.queryarr("micro_probe_expr", micro_probe_expr);
      pp.queryarr("micro_probe_store", micro_probe_store);
      pp.queryarr("micro_debug_target_column", micro_debug_target_column);
    }
    microphysics_trace_level = std::max(0, std::min(2, microphysics_trace_level));

    const bool use_common_sat = solveConfig.force_shared_saturation;
    const SaturationFormula saturation_formula = solveConfig.saturation_scheme;

    constexpr double g = static_cast<double>(GRAVITY_ACCEL);
    constexpr double cpd = static_cast<double>(dry_spheat);
    constexpr double cpv = static_cast<double>(vapor_spheat);
    constexpr double rd = static_cast<double>(R_d);
    constexpr double rv = static_cast<double>(R_v);
    constexpr double t0c = 273.15;
    constexpr double ep1 = static_cast<double>(R_v / R_d - one);
    amrex::ignore_unused(g, rd, ep1);
    constexpr double ep2 = static_cast<double>(R_d / R_v);
    constexpr double wdm_qfloor = 1.0e-12;
    constexpr double xls = static_cast<double>(latent_sublim);
    constexpr double lat_vap_k = static_cast<double>(latent_vapor);
    constexpr double lat_fus_k = static_cast<double>(heat_fusion);
    constexpr double surface_density = 1.28;
    constexpr double liq_water_dens = static_cast<double>(bulk_dens_water);
    constexpr double heat_cap_liquid = static_cast<double>(liquid_spheat);
    constexpr double heat_cap_ice = 2106.0;
    constexpr double triple_point_pressure = 610.78;
    for (MFIter mfi(*mic_field_ptrs[MicIndex_SingleMoment6::qv], TileXYOnly()); mfi.isValid(); ++mfi) {
        const Box box = mfi.tilebox();
        const Box fab_box = mfi.fabbox();

        auto const& tstar_view = mic_field_ptrs[MicIndex_SingleMoment6::tabs]->array(mfi);
        auto const& vapor_arr = mic_field_ptrs[MicIndex_SingleMoment6::qv]->array(mfi);
        auto const& cond_water_view = mic_field_ptrs[MicIndex_SingleMoment6::qc]->array(mfi);
        auto const& ice_mixratio_arr = mic_field_ptrs[MicIndex_SingleMoment6::qi]->array(mfi);
        auto const& mix_ratio_arr = mic_field_ptrs[MicIndex_SingleMoment6::qr]->array(mfi);
        auto const& snow_view_qs = mic_field_ptrs[MicIndex_SingleMoment6::qs]->array(mfi);
        auto const& qg_view = mic_field_ptrs[MicIndex_SingleMoment6::qg]->array(mfi);
        auto const& air_rho_arr = mic_field_ptrs[MicIndex_SingleMoment6::rho]->array(mfi);
        auto const& scalar_view_arr = mic_field_ptrs[MicIndex_SingleMoment6::pres]->array(mfi);
        auto rain_src_view = mic_field_ptrs[MicIndex_SingleMoment6::rain_precip_sum]->array(mfi);
        auto snow_src_view = mic_field_ptrs[MicIndex_SingleMoment6::snow_precip_sum]->array(mfi);
        auto graupel_surface_arr = mic_field_ptrs[MicIndex_SingleMoment6::graupel_precip_sum]->array(mfi);
        auto rainfall_arr = mic_field_ptrs[MicIndex_SingleMoment6::total_precip_sum]->array(mfi);
        auto const& sed_down_arr = m_settling_flux.down->array(mfi);

        const int ilo = box.smallEnd(0);
        const int ihi = box.bigEnd(0);
        const int jlo = box.smallEnd(1);
        const int jhi = box.bigEnd(1);
        const int klo = box.smallEnd(2);
        const int khi = box.bigEnd(2);
        const bool has_target_column = (micro_debug_target_column.size() == 2);
        const int probe_i = has_target_column ? micro_debug_target_column[0] : ilo;
        const int probe_j = has_target_column ? micro_debug_target_column[1] : jlo;

        const int fab_i_lo = fab_box.smallEnd(0);
        const int fab_i_hi = fab_box.bigEnd(0);
        const int fab_j_lo = fab_box.smallEnd(1);
        const int fab_j_hi = fab_box.bigEnd(1);
        const int fab_k_lo = fab_box.smallEnd(2);
        const int fab_k_hi = fab_box.bigEnd(2);
        amrex::ignore_unused(ihi, jhi, probe_i, probe_j, fab_i_lo, fab_i_hi, fab_j_lo, fab_j_hi, fab_k_lo, fab_k_hi);

        Arena* Chosen_Arena = The_Async_Arena();

        const Real level_spacing = m_geom.CellSize(2);
        FArrayBox layer_depth_fab(fab_box, 1, Chosen_Arena);
        auto const& layer_depth_arr = layer_depth_fab.array();
        ParallelFor(fab_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            layer_depth_arr(i,j,k) = level_spacing;
        });

        const Array4<const Real> z_field_view = (m_height_nodes) ? m_height_nodes->const_array(mfi) : Array4<const Real> {};
        ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            layer_depth_arr(i,j,k) = (z_field_view) ? Real(0.25) * ( (z_field_view(i  ,j  ,k+1) - z_field_view(i  ,j  ,k))
                                                     + (z_field_view(i+1,j  ,k+1) - z_field_view(i+1,j  ,k))
                                                     + (z_field_view(i  ,j+1,k+1) - z_field_view(i  ,j+1,k))
                                                     + (z_field_view(i+1,j+1,k+1) - z_field_view(i+1,j+1,k)) ) : level_spacing;
        });

        Box bx_horiz(box);
        bx_horiz.makeSlab(2, 0);
        Box fab_slab_box(fab_box);
        fab_slab_box.makeSlab(2, 0);

        FArrayBox rain_step_fab(fab_slab_box, 1, Chosen_Arena);
        FArrayBox snow_frac_fab(fab_slab_box, 1, Chosen_Arena);
        FArrayBox snow_step_fab(fab_slab_box, 1, Chosen_Arena);
        FArrayBox graupel_step_fab(fab_slab_box, 1, Chosen_Arena);
        FArrayBox accum_r_fab(fab_slab_box, 1, Chosen_Arena);
        FArrayBox accum_s_fab(fab_slab_box, 1, Chosen_Arena);
        FArrayBox accum_g_fab(fab_slab_box, 1, Chosen_Arena);
        FArrayBox rain_only_fab(fab_slab_box, 1, Chosen_Arena);
        FArrayBox snow_only_fab(fab_slab_box, 1, Chosen_Arena);

        auto const& rain_step_arr = rain_step_fab.array();
        auto const& snow_frac_arr = snow_frac_fab.array();
        auto const& snow_step_arr = snow_step_fab.array();
        auto const& graupel_step_arr = graupel_step_fab.array();
        auto const& accum_r_arr = accum_r_fab.array();
        auto const& accum_s_arr = accum_s_fab.array();
        auto const& accum_g_arr = accum_g_fab.array();
        auto const& rain_only_arr = rain_only_fab.array();
        auto const& snow_only_arr = snow_only_fab.array();
        ParallelFor(fab_slab_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            rain_step_arr(i,j,k) = Real(0.0);
            snow_frac_arr(i,j,k) = Real(0.0);
            snow_step_arr(i,j,k) = Real(0.0);
            graupel_step_arr(i,j,k) = Real(0.0);
            accum_r_arr(i,j,k) = Real(0.0);
            accum_s_arr(i,j,k) = Real(0.0);
            accum_g_arr(i,j,k) = Real(0.0);
            rain_only_arr(i,j,k) = Real(0.0);
            snow_only_arr(i,j,k) = Real(0.0);
        });


        FArrayBox dqprec1_fab(bx_horiz,1, Chosen_Arena);
        FArrayBox dqprec2_fab(bx_horiz,1, Chosen_Arena);
        FArrayBox dqprec3_fab(bx_horiz,1, Chosen_Arena);
        FArrayBox dqice_fab(bx_horiz,1, Chosen_Arena);
        FArrayBox stepacc_s_fab(bx_horiz,1, Chosen_Arena);
        FArrayBox stepacc_g_fab(bx_horiz,1, Chosen_Arena);
        auto const& dqprec1_arr    = dqprec1_fab.array();
        auto const& dqprec2_arr    = dqprec2_fab.array();
        auto const& dqprec3_arr    = dqprec3_fab.array();
        auto const& dqice_arr      = dqice_fab.array();
        auto const& stepacc_s_arr   = stepacc_s_fab.array();
        auto const& stepacc_g_arr  = stepacc_g_fab.array();

        ParallelFor(bx_horiz, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            dqprec1_arr(i,j,k) = Real(0.0);
            dqprec2_arr(i,j,k) = Real(0.0);
            dqprec3_arr(i,j,k) = Real(0.0);
            dqice_arr(i,j,k) = Real(0.0);
            stepacc_s_arr(i,j,k) = Real(0.0);
            stepacc_g_arr(i,j,k) = Real(0.0);
        });
        FArrayBox density_factor_fab(fab_box,1, Chosen_Arena);  FArrayBox ice_num_fab(fab_box,1, Chosen_Arena);
        FArrayBox moist_heat_cap_fab(fab_box,1, Chosen_Arena);     FArrayBox latent_fab(fab_box,1, Chosen_Arena);
        FArrayBox qsat_water_fab(fab_box,1, Chosen_Arena);   FArrayBox qsat_ice_fab(fab_box,1, Chosen_Arena);
        FArrayBox rh_water_fab(fab_box,1, Chosen_Arena);     FArrayBox rh_ice_fab(fab_box,1, Chosen_Arena);
        FArrayBox den_copy_fab(fab_box,1, Chosen_Arena); FArrayBox dz_copy_fab(fab_box,1, Chosen_Arena);
        FArrayBox n0s_scale_fab(fab_box,1, Chosen_Arena);
        FArrayBox precip_copy_r_fab(fab_box,1, Chosen_Arena); FArrayBox precip_copy_s_fab(fab_box,1, Chosen_Arena);
        FArrayBox precip_copy_g_fab(fab_box,1, Chosen_Arena);
        FArrayBox invslope_r_fab(fab_box,1, Chosen_Arena);  FArrayBox invslope_s_fab(fab_box,1, Chosen_Arena);
        FArrayBox invslope_g_fab(fab_box,1, Chosen_Arena);
        FArrayBox invslope2_r_fab(fab_box,1, Chosen_Arena); FArrayBox invslope2_s_fab(fab_box,1, Chosen_Arena);
        FArrayBox invslope2_g_fab(fab_box,1, Chosen_Arena);
        FArrayBox invslope3_r_fab(fab_box,1, Chosen_Arena); FArrayBox invslope3_s_fab(fab_box,1, Chosen_Arena);
        FArrayBox invslope3_g_fab(fab_box,1, Chosen_Arena);
        FArrayBox invslopeb_r_fab(fab_box,1, Chosen_Arena); FArrayBox invslopeb_s_fab(fab_box,1, Chosen_Arena);
        FArrayBox invslopeb_g_fab(fab_box,1, Chosen_Arena);
        FArrayBox fallspeed_r_fab(fab_box,1, Chosen_Arena);   FArrayBox fallspeed_s_fab(fab_box,1, Chosen_Arena);
        FArrayBox fallspeed_g_fab(fab_box,1, Chosen_Arena);
        FArrayBox venting_factor_fab(fab_box,1, Chosen_Arena);     FArrayBox diffac_w_fab(fab_box,1, Chosen_Arena);
        FArrayBox diffac_i_fab(fab_box,1, Chosen_Arena);
        FArrayBox vel_r_fab(fab_box,1, Chosen_Arena);     FArrayBox vel_sg_fab(fab_box,1, Chosen_Arena);
        FArrayBox cloud_ice_vel_fab(fab_box,1, Chosen_Arena);
        FArrayBox rhoqprec1_fab(fab_box,1, Chosen_Arena);   FArrayBox rhoqprec2_fab(fab_box,1, Chosen_Arena);
        FArrayBox rhoqprec3_fab(fab_box,1, Chosen_Arena);   FArrayBox rhoqice_fab(fab_box,1, Chosen_Arena);
        FArrayBox sed_flux_r_fab(fab_box,1, Chosen_Arena);    FArrayBox sed_flux_s_fab(fab_box,1, Chosen_Arena);
        FArrayBox sed_flux_g_fab(fab_box,1, Chosen_Arena);    FArrayBox cloud_flux_fab(fab_box,1, Chosen_Arena);
        FArrayBox sum_sg_fab(fab_box,1, Chosen_Arena);
        FArrayBox remap_r_diag_fab(fab_box,6, Chosen_Arena);
        FArrayBox remap_sg_diag_fab(fab_box,6, Chosen_Arena);
        FArrayBox sediment_cell_slots_fab(fab_box, WSM6FallCellWork::NumComps, Chosen_Arena);
        Box sediment_node_box = amrex::surroundingNodes(fab_box, 2);
        FArrayBox sediment_node_slots_fab(sediment_node_box, WSM6FallNodeWork::NumComps, Chosen_Arena);
        FArrayBox rate_autoconv_fab(fab_box,1, Chosen_Arena); FArrayBox rate_cloud_rain_accr_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_rain_evap_fab(fab_box,1, Chosen_Arena); FArrayBox rate_snow_dep_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_graupel_dep_fab(fab_box,1, Chosen_Arena); FArrayBox rate_snow_autoconv_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_graupel_autoconv_fab(fab_box,1, Chosen_Arena); FArrayBox rate_rain_ice_accr_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_ice_rain_accr_fab(fab_box,1, Chosen_Arena); FArrayBox rate_snow_ice_accr_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_snow_cloud_accr_fab(fab_box,1, Chosen_Arena); FArrayBox rate_graupel_cloud_accr_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_graupel_ice_accr_fab(fab_box,1, Chosen_Arena); FArrayBox rate_frozen_cloud_accr_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_rain_snow_accr_fab(fab_box,1, Chosen_Arena); FArrayBox rate_snow_rain_accr_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_graupel_rain_accr_fab(fab_box,1, Chosen_Arena); FArrayBox rate_graupel_snow_accr_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_ice_gen_fab(fab_box,1, Chosen_Arena); FArrayBox rate_ice_dep_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_cloud_cond_fab(fab_box,1, Chosen_Arena); FArrayBox rate_melt_s_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_melt_g_fab(fab_box,1, Chosen_Arena); FArrayBox rate_snow_melt_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_graupel_melt_fab(fab_box,1, Chosen_Arena); FArrayBox rate_snow_evap_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_graupel_evap_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_melt_i_fab(fab_box,1, Chosen_Arena); FArrayBox rate_homfrz_c_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_hetfrz_c_fab(fab_box,1, Chosen_Arena); FArrayBox rate_frz_g_fab(fab_box,1, Chosen_Arena);

        auto const& density_factor_arr    = density_factor_fab.array();
        auto const& ice_num_view       = ice_num_fab.array();
        auto const& moist_heat_cap_arr       = moist_heat_cap_fab.array();
        auto const& latent_heat_arr        = latent_fab.array();
        auto const& qsat_water_arr     = qsat_water_fab.array();
        auto const& qsat_ice_arr     = qsat_ice_fab.array();
        auto const& rh_water_arr       = rh_water_fab.array();
        auto const& rh_ice_arr       = rh_ice_fab.array();
        auto const& den_copy_arr   = den_copy_fab.array();
        auto const& dz_copy_arr  = dz_copy_fab.array();
        auto const& n0s_scale_arr    = n0s_scale_fab.array();
        auto const& precip_copy_r_arr = precip_copy_r_fab.array();
        auto const& precip_copy_s_arr = precip_copy_s_fab.array();
        auto const& precip_copy_g_arr = precip_copy_g_fab.array();
        auto const& invslope_r_arr  = invslope_r_fab.array();
        auto const& invslope_s_arr  = invslope_s_fab.array();
        auto const& invslope_g_arr  = invslope_g_fab.array();
        auto const& invslope2_r_arr = invslope2_r_fab.array();
        auto const& invslope2_s_arr = invslope2_s_fab.array();
        auto const& invslope2_g_arr = invslope2_g_fab.array();
        auto const& invslope3_r_arr = invslope3_r_fab.array();
        auto const& invslope3_s_arr = invslope3_s_fab.array();
        auto const& invslope3_g_arr = invslope3_g_fab.array();
        auto const& invslopeb_r_arr = invslopeb_r_fab.array();
        auto const& invslopeb_s_arr = invslopeb_s_fab.array();
        auto const& invslopeb_g_arr = invslopeb_g_fab.array();
        auto const& fallspeed_r_arr   = fallspeed_r_fab.array();
        auto const& fallspeed_s_arr   = fallspeed_s_fab.array();
        auto const& fallspeed_g_arr   = fallspeed_g_fab.array();
        auto const& venting_factor_arr     = venting_factor_fab.array();
        auto const& diffac_w_arr = diffac_w_fab.array();
        auto const& diffac_i_arr = diffac_i_fab.array();
        auto const& vel_r_arr     = vel_r_fab.array();
        auto const& vel_sg_arr     = vel_sg_fab.array();
        auto const& cloud_ice_vel_arr    = cloud_ice_vel_fab.array();
        auto const& rhoqprec1_arr   = rhoqprec1_fab.array();
        auto const& rhoqprec2_arr   = rhoqprec2_fab.array();
        auto const& rhoqprec3_arr   = rhoqprec3_fab.array();
        auto const& rhoqice_arr    = rhoqice_fab.array();
        auto const& sed_flux_r_arr    = sed_flux_r_fab.array();
        auto const& sed_flux_s_arr    = sed_flux_s_fab.array();
        auto const& sed_flux_g_arr    = sed_flux_g_fab.array();
        auto const& cloud_flux_arr     = cloud_flux_fab.array();
        auto const& sum_sg_arr      = sum_sg_fab.array();
        auto const& remap_r_diag_arr = remap_r_diag_fab.array();
        auto const& remap_sg_diag_arr = remap_sg_diag_fab.array();
        auto const& sediment_cell_slots_arr = sediment_cell_slots_fab.array();
        auto const& sediment_node_slots_arr = sediment_node_slots_fab.array();

        ParallelFor(fab_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            cloud_ice_vel_arr(i,j,k) = Real(0.0);
        });
        ParallelFor(fab_box, remap_r_diag_fab.nComp(), [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) {
            remap_r_diag_arr(i,j,k,n) = Real(0.0);
            remap_sg_diag_arr(i,j,k,n) = Real(0.0);
        });
        auto const& rate_autoconv_arr     = rate_autoconv_fab.array();
        auto const& rate_cloud_rain_accr_arr     = rate_cloud_rain_accr_fab.array();
        auto const& rate_rain_evap_arr     = rate_rain_evap_fab.array();
        auto const& rate_snow_dep_arr     = rate_snow_dep_fab.array();
        auto const& rate_graupel_dep_arr     = rate_graupel_dep_fab.array();
        auto const& rate_snow_autoconv_arr     = rate_snow_autoconv_fab.array();
        auto const& rate_graupel_autoconv_arr     = rate_graupel_autoconv_fab.array();
        auto const& rate_rain_ice_accr_arr     = rate_rain_ice_accr_fab.array();
        auto const& rate_ice_rain_accr_arr     = rate_ice_rain_accr_fab.array();
        auto const& rate_snow_ice_accr_arr     = rate_snow_ice_accr_fab.array();
        auto const& rate_snow_cloud_accr_arr     = rate_snow_cloud_accr_fab.array();
        auto const& rate_graupel_cloud_accr_arr     = rate_graupel_cloud_accr_fab.array();
        auto const& rate_graupel_ice_accr_arr     = rate_graupel_ice_accr_fab.array();
        auto const& rate_frozen_cloud_accr_arr     = rate_frozen_cloud_accr_fab.array();
        auto const& rate_rain_snow_accr_arr     = rate_rain_snow_accr_fab.array();
        auto const& rate_snow_rain_accr_arr     = rate_snow_rain_accr_fab.array();
        auto const& rate_graupel_rain_accr_arr     = rate_graupel_rain_accr_fab.array();
        auto const& rate_graupel_snow_accr_arr     = rate_graupel_snow_accr_fab.array();
        auto const& rate_ice_gen_arr     = rate_ice_gen_fab.array();
        auto const& rate_ice_dep_arr     = rate_ice_dep_fab.array();
        auto const& rate_cloud_cond_arr     = rate_cloud_cond_fab.array();
        auto const& rate_melt_s_arr     = rate_melt_s_fab.array();
        auto const& rate_melt_g_arr     = rate_melt_g_fab.array();
        auto const& rate_snow_melt_arr     = rate_snow_melt_fab.array();
        auto const& rate_graupel_melt_arr     = rate_graupel_melt_fab.array();
        auto const& rate_snow_evap_arr     = rate_snow_evap_fab.array();
        auto const& rate_graupel_evap_arr     = rate_graupel_evap_fab.array();
        auto const& rate_melt_i_arr     = rate_melt_i_fab.array();
        auto const& rate_homfrz_c_arr     = rate_homfrz_c_fab.array();
        auto const& rate_hetfrz_c_arr     = rate_hetfrz_c_fab.array();
        auto const& rate_frz_g_arr     = rate_frz_g_fab.array();

        ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            cond_water_view(i,j,k) = amrex::max(cond_water_view(i,j,k), Real(0.0));
            mix_ratio_arr(i,j,k) = amrex::max(mix_ratio_arr(i,j,k), Real(0.0));
            ice_mixratio_arr(i,j,k) = amrex::max(ice_mixratio_arr(i,j,k), Real(0.0));
            snow_view_qs(i,j,k) = amrex::max(snow_view_qs(i,j,k), Real(0.0));
            qg_view(i,j,k) = amrex::max(qg_view(i,j,k), Real(0.0));
            den_copy_arr(i,j,k)  = air_rho_arr(i,j,k);
            dz_copy_arr(i,j,k) = layer_depth_arr(i,j,k);
        });

        const Real latent_slope_loc = m_latent_slope;
        ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            moist_heat_cap_arr(i,j,k) = wsm6_moist_cp(Real(cpd), Real(cpv), Real(wdm_qfloor), vapor_arr(i,j,k));
            latent_heat_arr(i,j,k)  = wsm6_latent_heat(Real(lat_vap_k), latent_slope_loc, Real(t0c), tstar_view(i,j,k));
        });

        const int wsm6_substeps = std::max(
            static_cast<int>(std::round(dt / dt_cloud_max)), 1);
        const Real micro_loop_timestep = dt / static_cast<Real>(wsm6_substeps);
        const Real qc0    = m_qc_ref;
        const Real auto_coef   = m_autoconv_coef;
        const Real vel_mass_r   = m_fallvel_r;
        const Real acr_coef_r  = m_accr_coef_r;
        const Real pcoefr1 = m_pcoefr1;
        const Real pcoefr2 = m_pcoefr2;
        const Real rhoqice_max= m_ice_mass_max;
        const Real snow_vel_coef   = m_fallvel_s;
        const Real acr_coef_c  = m_accretion_coef_c;
        const Real pcoefs1 = m_pcoefs1;
        const Real pcoefs2 = m_pcoefs2;
        const Real pbr_coef_g  = m_gamma6r;
        const Real graupel_vel_coef   = m_fallvel_g;
        const Real acr_coef_g  = m_accretion_coef_g;
        const Real pcoefg1 = m_pcoefg1;
        const Real pcoefg2 = m_pcoefg2;

        const auto precip_inflow_view = (m_sedimentation_inflow) ? m_sedimentation_inflow->const_array(mfi)
                                               : Array4<const Real>{};
        const Real inflow_fraction = Real(1) / static_cast<Real>(wsm6_substeps);

        for (int loop = 0; loop < wsm6_substeps; ++loop) {
            if (precip_inflow_view) {
                ParallelFor(bx_horiz, [=] AMREX_GPU_DEVICE (int i, int j, int) {
                    if (precip_inflow_view(i,j,khi+1,SingleMoment6Sed::NumComps) < Real(0.5)) { return; }
                    const Real fac = inflow_fraction / (air_rho_arr(i,j,khi) * layer_depth_arr(i,j,khi));
                    ice_mixratio_arr(i,j,khi) += precip_inflow_view(i,j,khi+1,SingleMoment6Sed::qi) * fac;
                    mix_ratio_arr(i,j,khi) += precip_inflow_view(i,j,khi+1,SingleMoment6Sed::qr) * fac;
                    snow_view_qs(i,j,khi) += precip_inflow_view(i,j,khi+1,SingleMoment6Sed::qs) * fac;
                    qg_view(i,j,khi) += precip_inflow_view(i,j,khi+1,SingleMoment6Sed::qg) * fac;
                    for (int n = 0; n < SingleMoment6Sed::NumComps; ++n) {
                        sed_down_arr(i,j,khi+1,n) += precip_inflow_view(i,j,khi+1,n) * inflow_fraction;
                    }
                });
            }
            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                const Real recip_rho = Real(1.0) / air_rho_arr(i,j,k);
                density_factor_arr(i,j,k) = std::sqrt(recip_rho * Real(surface_density));
            });
            {
                const Real ttp  = Real(t0c) + Real(0.01);
                const Real latent_slope = Real(cpv) - Real(heat_cap_liquid);
                const Real xa   = -latent_slope / Real(rv);
                const Real xb   =  xa + Real(lat_vap_k) / (Real(rv)*ttp);
                const Real latent_slope_ice= Real(cpv) - Real(heat_cap_ice);
                const Real xai  = -latent_slope_ice / Real(rv);
                const Real xbi  =  xai + Real(xls) / (Real(rv)*ttp);
                ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    const Real tr = ttp / tstar_view(i,j,k);
                    Real qsw = use_common_sat
                        ? Real(100.0)*atmsim_satvp_water(tstar_view(i,j,k), saturation_formula)
                        : Real(triple_point_pressure)*std::exp(std::log(tr)*xa)*std::exp(xb*(Real(1.0)-tr));
                    qsw = amrex::min(qsw, Real(0.99)*scalar_view_arr(i,j,k));
                    qsw = Real(ep2)*qsw / (scalar_view_arr(i,j,k) - qsw);
                    qsw = amrex::max(qsw, Real(wdm_qfloor));
                    qsat_water_arr(i,j,k) = qsw;
                    rh_water_arr(i,j,k)   = amrex::max(vapor_arr(i,j,k)/qsw, Real(wdm_qfloor));
                    Real qsi = use_common_sat
                        ? Real(100.0)*atmsim_satvp_mixed(tstar_view(i,j,k), saturation_formula)
                        : (tstar_view(i,j,k) < ttp)
                        ? Real(triple_point_pressure)*std::exp(std::log(tr)*xai)*std::exp(xbi*(Real(1.0)-tr))
                        : Real(triple_point_pressure)*std::exp(std::log(tr)*xa )*std::exp(xb *(Real(1.0)-tr));
                    qsi = amrex::min(qsi, Real(0.99)*scalar_view_arr(i,j,k));
                    qsi = Real(ep2)*qsi / (scalar_view_arr(i,j,k) - qsi);
                    qsi = amrex::max(qsi, Real(wdm_qfloor));
                    qsat_ice_arr(i,j,k) = qsi;
                    rh_ice_arr(i,j,k)   = amrex::max(vapor_arr(i,j,k)/qsi, Real(wdm_qfloor));
                });
            }
            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                rate_rain_evap_arr(i,j,k) = Real(0.0); rate_snow_dep_arr(i,j,k) = Real(0.0);
                rate_graupel_dep_arr(i,j,k) = Real(0.0); rate_autoconv_arr(i,j,k) = Real(0.0);
                rate_snow_autoconv_arr(i,j,k) = Real(0.0); rate_graupel_autoconv_arr(i,j,k) = Real(0.0);
                rate_cloud_rain_accr_arr(i,j,k) = Real(0.0); rate_rain_ice_accr_arr(i,j,k) = Real(0.0);
                rate_ice_rain_accr_arr(i,j,k) = Real(0.0); rate_snow_ice_accr_arr(i,j,k) = Real(0.0);
                rate_snow_cloud_accr_arr(i,j,k) = Real(0.0); rate_rain_snow_accr_arr(i,j,k) = Real(0.0);
                rate_snow_rain_accr_arr(i,j,k) = Real(0.0); rate_graupel_cloud_accr_arr(i,j,k) = Real(0.0);
                rate_frozen_cloud_accr_arr(i,j,k) = Real(0.0); rate_graupel_ice_accr_arr(i,j,k) = Real(0.0);
                rate_graupel_rain_accr_arr(i,j,k) = Real(0.0); rate_graupel_snow_accr_arr(i,j,k) = Real(0.0);
                rate_ice_gen_arr(i,j,k) = Real(0.0); rate_ice_dep_arr(i,j,k) = Real(0.0);
                rate_cloud_cond_arr(i,j,k) = Real(0.0); rate_melt_s_arr(i,j,k) = Real(0.0);
                rate_melt_g_arr(i,j,k) = Real(0.0); rate_snow_melt_arr(i,j,k) = Real(0.0);
                rate_graupel_melt_arr(i,j,k) = Real(0.0); rate_snow_evap_arr(i,j,k) = Real(0.0);
                rate_graupel_evap_arr(i,j,k) = Real(0.0);
                sed_flux_r_arr(i,j,k) = Real(0.0); sed_flux_s_arr(i,j,k) = Real(0.0);
                sed_flux_g_arr(i,j,k) = Real(0.0); cloud_flux_arr(i,j,k) = Real(0.0);
            });

            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                ice_num_view(i,j,k) = bulk_ice_number(ice_mixratio_arr(i,j,k), air_rho_arr(i,j,k), Real(wdm_qfloor));
            });

            const Real pi_rho_n0_r_loc      = m_pi_dens_n0r;
            const Real invslopermax_loc  = m_invslopermax;
            const Real invsloperbmax_loc = m_invsloperbmax;
            const Real invsloper2max_loc = m_invsloper2max;
            const Real invsloper3max_loc = m_invsloper3max;
            const Real snow_intercept_coef_loc      = m_pi_dens_n0s;
            const Real invslopesmax_loc  = m_invslopesmax;
            const Real invslopesbmax_loc = m_invslopesbmax;
            const Real invslopes2max_loc = m_invslopes2max;
            const Real invslopes3max_loc = m_invslopes3max;
            const Real graupel_intercept_coef_loc      = m_graupel_intercept_coef;
            const Real invslopegmax_loc  = m_invslopegmax;
            const Real invslopegbmax_loc = m_invslopegbmax;
            const Real invslopeg2max_loc = m_invslopeg2max;
            const Real invslopeg3max_loc = m_invslopeg3max;
            const Real vexp_g_loc        = m_vexpg;
            const Real circle_ratio_wsm6     = m_pi_const;
            const Real graupel_intercept_loc         = m_intercept_g;

            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                precip_copy_r_arr(i,j,k) = mix_ratio_arr(i,j,k);
                precip_copy_s_arr(i,j,k) = snow_view_qs(i,j,k);
                precip_copy_g_arr(i,j,k) = qg_view(i,j,k);
                Real discard_n0s_scale;
                wsm6_fall_params_rain_cell(
                    precip_copy_r_arr(i,j,k), air_rho_arr(i,j,k), density_factor_arr(i,j,k),
                    pi_rho_n0_r_loc, Real(min_hydro_mixing), invslopermax_loc, invsloperbmax_loc,
                    invsloper2max_loc, invsloper3max_loc, Real(vexpr), Real(vel_mass_r),
                    invslope_r_arr(i,j,k), invslopeb_r_arr(i,j,k),
                    invslope2_r_arr(i,j,k), invslope3_r_arr(i,j,k),
                    fallspeed_r_arr(i,j,k));
                wsm6_fall_params_snow_cell(
                    precip_copy_s_arr(i,j,k), air_rho_arr(i,j,k), density_factor_arr(i,j,k),
                    tstar_view(i,j,k), snow_intercept_coef_loc, Real(snow_psd_alpha),
                    Real(snow_intercept_max), Real(n0s), Real(t0c), Real(min_hydro_mixing),
                    invslopesmax_loc, invslopesbmax_loc,
                    invslopes2max_loc, invslopes3max_loc,
                    Real(vexps), Real(snow_vel_coef),
                    invslope_s_arr(i,j,k), invslopeb_s_arr(i,j,k),
                    invslope2_s_arr(i,j,k), invslope3_s_arr(i,j,k),
                    fallspeed_s_arr(i,j,k), discard_n0s_scale);
            wsm6_fall_params_graup_cell(
                    precip_copy_g_arr(i,j,k), air_rho_arr(i,j,k), density_factor_arr(i,j,k),
                    graupel_intercept_coef_loc, Real(min_hydro_mixing),
                    invslopegmax_loc, invslopegbmax_loc,
                    invslopeg2max_loc, invslopeg3max_loc,
                    vexp_g_loc, Real(graupel_vel_coef),
                    invslope_g_arr(i,j,k), invslopeb_g_arr(i,j,k),
                    invslope2_g_arr(i,j,k), invslope3_g_arr(i,j,k),
                    fallspeed_g_arr(i,j,k));
                n0s_scale_arr(i,j,k) = discard_n0s_scale;
            });
            ParallelFor(bx_horiz, [=] AMREX_GPU_DEVICE (int i, int j, int) {
                const int nz_local = khi - klo + 1;

                constexpr Real sum_sg_min = Real(1.0e-15);
                auto column_air_density = [&](int k) -> amrex::Real& {
                    return sediment_cell_slots_arr(i, j, klo + k, WSM6FallCellWork::den);
                };
                auto density_factor_col = [&](int k) -> amrex::Real& {
                    return sediment_cell_slots_arr(i, j, klo + k, WSM6FallCellWork::density_factor);
                };
                auto col_temp_fn = [&](int k) -> amrex::Real& {
                    return sediment_cell_slots_arr(i, j, klo + k, WSM6FallCellWork::tk);
                };
                auto layer_depth_col = [&](int k) -> amrex::Real& {
                    return sediment_cell_slots_arr(i, j, klo + k, WSM6FallCellWork::dz);
                };
                auto vel_r_col = [&](int k) -> amrex::Real& {
                    return sediment_cell_slots_arr(i, j, klo + k, WSM6FallCellWork::vel_r_col);
                };
                auto vel_sg_col = [&](int k) -> amrex::Real& {
                    return sediment_cell_slots_arr(i, j, klo + k, WSM6FallCellWork::vel_sg_col);
                };
                auto rhoqprec1_col = [&](int k) -> amrex::Real& {
                    return sediment_cell_slots_arr(i, j, klo + k, WSM6FallCellWork::rhoqprec1_col);
                };
                auto rhoqprec2_col = [&](int k) -> amrex::Real& {
                    return sediment_cell_slots_arr(i, j, klo + k, WSM6FallCellWork::rhoqprec2_col);
                };
                auto rhoqprec3_col = [&](int k) -> amrex::Real& {
                    return sediment_cell_slots_arr(i, j, klo + k, WSM6FallCellWork::rhoqprec3_col);
                };
                auto sum_sg_col = [&](int k) -> amrex::Real& {
                    return sediment_cell_slots_arr(i, j, klo + k, WSM6FallCellWork::sum_sg_col);
                };
                Real dqprec1_col = Real(0.0);
                Real dqprec2_col = Real(0.0);
                Real dqprec3_col = Real(0.0);

                for (int k = klo; k <= khi; ++k) {
                    const int kk = k - klo;
                    column_air_density(kk)    = air_rho_arr(i,j,k);
                    density_factor_col(kk) = density_factor_arr(i,j,k);
                    col_temp_fn(kk)      = tstar_view(i,j,k);
                    layer_depth_col(kk)     = dz_copy_arr(i,j,k);
                    vel_r_col(kk)  = fallspeed_r_arr(i,j,k);
                    sum_sg_col(kk)   = amrex::max(snow_view_qs(i,j,k) + qg_view(i,j,k), sum_sg_min);
                    if (sum_sg_col(kk) > sum_sg_min) {
                        vel_sg_col(kk) = (fallspeed_s_arr(i,j,k) * snow_view_qs(i,j,k)
                                       + fallspeed_g_arr(i,j,k) * qg_view(i,j,k))
                                      / sum_sg_col(kk);
                    } else {
                        vel_sg_col(kk) = Real(0.0);
                    }
                    rhoqprec1_col(kk) = column_air_density(kk) * mix_ratio_arr(i,j,k);
                    rhoqprec2_col(kk) = column_air_density(kk) * snow_view_qs(i,j,k);
                    rhoqprec3_col(kk) = column_air_density(kk) * qg_view(i,j,k);
                    if (mix_ratio_arr(i,j,k) <= Real(0.0)) {
                        vel_r_col(kk) = Real(0.0);
                    }
                }

                settling_add_column_sums(sed_down_arr, SingleMoment6Sed::qr, i, j, klo, khi, Real(1.0),
                    [&](int k) { return air_rho_arr(i,j,k) * mix_ratio_arr(i,j,k) * layer_depth_arr(i,j,k); });
                settling_add_column_sums(sed_down_arr, SingleMoment6Sed::qs, i, j, klo, khi, Real(1.0),
                    [&](int k) { return air_rho_arr(i,j,k) * snow_view_qs(i,j,k) * layer_depth_arr(i,j,k); });
                settling_add_column_sums(sed_down_arr, SingleMoment6Sed::qg, i, j, klo, khi, Real(1.0),
                    [&](int k) { return air_rho_arr(i,j,k) * qg_view(i,j,k) * layer_depth_arr(i,j,k); });

                wsm6_remap_rain_plm_scratch(
                    nz_local,
                    WSM6FallCellWork::vel_r_col,
                    WSM6FallCellWork::rhoqprec1_col,
                    &dqprec1_col, micro_loop_timestep, 1,
                    sediment_cell_slots_arr, sediment_node_slots_arr, i, j, klo);
                for (int k = klo; k <= khi; ++k) {
                    const int kk = k - klo;
                    remap_r_diag_arr(i,j,k,0) = amrex::max(rhoqprec1_col(kk) / column_air_density(kk), Real(0.0));
                    remap_r_diag_arr(i,j,k,1) = rhoqprec1_col(kk) * vel_r_col(kk) / layer_depth_arr(i,j,k);
                    remap_r_diag_arr(i,j,k,2) = vel_r_col(kk);
                    remap_r_diag_arr(i,j,k,3) = rhoqprec1_col(kk);
                    remap_r_diag_arr(i,j,k,4) = column_air_density(kk);
                    remap_r_diag_arr(i,j,k,5) = density_factor_col(kk);
                }

                wsm6_remap_rain_plm6_scratch(
                    nz_local,
                    WSM6FallCellWork::vel_sg_col,
                    WSM6FallCellWork::rhoqprec2_col,
                    WSM6FallCellWork::rhoqprec3_col,
                    &dqprec2_col, &dqprec3_col, micro_loop_timestep, 1,
                    sediment_cell_slots_arr, sediment_node_slots_arr, i, j, klo);
                for (int k = klo; k <= khi; ++k) {
                    const int kk = k - klo;
                    remap_sg_diag_arr(i,j,k,0) = amrex::max(rhoqprec2_col(kk) / column_air_density(kk), Real(0.0));
                    remap_sg_diag_arr(i,j,k,1) = amrex::max(rhoqprec3_col(kk) / column_air_density(kk), Real(0.0));
                    remap_sg_diag_arr(i,j,k,2) = rhoqprec2_col(kk) * vel_sg_col(kk) / layer_depth_arr(i,j,k);
                    remap_sg_diag_arr(i,j,k,3) = rhoqprec3_col(kk) * vel_sg_col(kk) / layer_depth_arr(i,j,k);
                    remap_sg_diag_arr(i,j,k,4) = rhoqprec2_col(kk);
                    remap_sg_diag_arr(i,j,k,5) = rhoqprec3_col(kk);
                }

                for (int k = klo; k <= khi; ++k) {
                    const int kk = k - klo;
                    sum_sg_arr(i,j,k) = sum_sg_col(kk);
                    vel_r_arr(i,j,k) = vel_r_col(kk);
                    vel_sg_arr(i,j,k) = vel_sg_col(kk);
                    rhoqprec1_arr(i,j,k) = rhoqprec1_col(kk);
                    rhoqprec2_arr(i,j,k) = rhoqprec2_col(kk);
                    rhoqprec3_arr(i,j,k) = rhoqprec3_col(kk);
                    mix_ratio_arr(i,j,k) = amrex::max(rhoqprec1_col(kk) / column_air_density(kk), Real(0.0));
                    snow_view_qs(i,j,k) = amrex::max(rhoqprec2_col(kk) / column_air_density(kk), Real(0.0));
                    qg_view(i,j,k) = amrex::max(rhoqprec3_col(kk) / column_air_density(kk), Real(0.0));
                    sed_flux_r_arr(i,j,k) = rhoqprec1_col(kk) * vel_r_col(kk) / layer_depth_arr(i,j,k);
                    sed_flux_s_arr(i,j,k) = rhoqprec2_col(kk) * vel_sg_col(kk) / layer_depth_arr(i,j,k);
                    sed_flux_g_arr(i,j,k) = rhoqprec3_col(kk) * vel_sg_col(kk) / layer_depth_arr(i,j,k);
                }

                settling_add_column_sums(sed_down_arr, SingleMoment6Sed::qr, i, j, klo, khi, Real(-1.0),
                    [&](int k) { return air_rho_arr(i,j,k) * mix_ratio_arr(i,j,k) * layer_depth_arr(i,j,k); });
                settling_add_column_sums(sed_down_arr, SingleMoment6Sed::qs, i, j, klo, khi, Real(-1.0),
                    [&](int k) { return air_rho_arr(i,j,k) * snow_view_qs(i,j,k) * layer_depth_arr(i,j,k); });
                settling_add_column_sums(sed_down_arr, SingleMoment6Sed::qg, i, j, klo, khi, Real(-1.0),
                    [&](int k) { return air_rho_arr(i,j,k) * qg_view(i,j,k) * layer_depth_arr(i,j,k); });

                dqprec1_arr(i,j,0) = dqprec1_col / layer_depth_arr(i,j,klo) / micro_loop_timestep;
                dqprec2_arr(i,j,0) = dqprec2_col / layer_depth_arr(i,j,klo) / micro_loop_timestep;
                dqprec3_arr(i,j,0) = dqprec3_col / layer_depth_arr(i,j,klo) / micro_loop_timestep;
                sed_flux_r_arr(i,j,klo) = dqprec1_arr(i,j,0);
                sed_flux_s_arr(i,j,klo) = dqprec2_arr(i,j,0);
                sed_flux_g_arr(i,j,klo) = dqprec3_arr(i,j,0);
            });

            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                precip_copy_r_arr(i,j,k) = mix_ratio_arr(i,j,k);
                precip_copy_s_arr(i,j,k) = snow_view_qs(i,j,k);
                precip_copy_g_arr(i,j,k) = qg_view(i,j,k);
                Real discard_n0s_scale;
                wsm6_fall_params_rain_cell(
                    precip_copy_r_arr(i,j,k), air_rho_arr(i,j,k), density_factor_arr(i,j,k),
                    pi_rho_n0_r_loc, Real(min_hydro_mixing), invslopermax_loc, invsloperbmax_loc,
                    invsloper2max_loc, invsloper3max_loc, Real(vexpr), Real(vel_mass_r),
                    invslope_r_arr(i,j,k), invslopeb_r_arr(i,j,k),
                    invslope2_r_arr(i,j,k), invslope3_r_arr(i,j,k),
                    fallspeed_r_arr(i,j,k));
                wsm6_fall_params_snow_cell(
                    precip_copy_s_arr(i,j,k), air_rho_arr(i,j,k), density_factor_arr(i,j,k),
                    tstar_view(i,j,k), snow_intercept_coef_loc, Real(snow_psd_alpha),
                    Real(snow_intercept_max), Real(n0s), Real(t0c), Real(min_hydro_mixing),
                    invslopesmax_loc, invslopesbmax_loc,
                    invslopes2max_loc, invslopes3max_loc,
                    Real(vexps), Real(snow_vel_coef),
                    invslope_s_arr(i,j,k), invslopeb_s_arr(i,j,k),
                    invslope2_s_arr(i,j,k), invslope3_s_arr(i,j,k),
                    fallspeed_s_arr(i,j,k), discard_n0s_scale);
                wsm6_fall_params_graup_cell(
                    precip_copy_g_arr(i,j,k), air_rho_arr(i,j,k), density_factor_arr(i,j,k),
                    graupel_intercept_coef_loc, Real(min_hydro_mixing),
                    invslopegmax_loc, invslopegbmax_loc,
                    invslopeg2max_loc, invslopeg3max_loc,
                    vexp_g_loc, Real(graupel_vel_coef),
                    invslope_g_arr(i,j,k), invslopeb_g_arr(i,j,k),
                    invslope2_g_arr(i,j,k), invslope3_g_arr(i,j,k),
                    fallspeed_g_arr(i,j,k));
            });

            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                const Real supercool = Real(t0c) - tstar_view(i,j,k);
                n0s_scale_arr(i,j,k) = amrex::max(
                    amrex::min(std::exp(Real(snow_psd_alpha) * supercool),
                               Real(snow_intercept_max) / Real(n0s)),
                    Real(1.0));

                if (tstar_view(i,j,k) > Real(t0c)) {
                    const Real xlf = Real(lat_fus_k);
                    venting_factor_arr(i,j,k) = wsm6_vent_factor(
                        scalar_view_arr(i,j,k), tstar_view(i,j,k), air_rho_arr(i,j,k), Real(surface_density));

                    if (snow_view_qs(i,j,k) > Real(0.0)) {
                        const Real ventilation_term =
                            invslope2_s_arr(i,j,k) *
                            std::sqrt(invslope_s_arr(i,j,k) * invslopeb_s_arr(i,j,k));
                        rate_melt_s_arr(i,j,k) =
                            wsm6_heat_conduct(tstar_view(i,j,k), air_rho_arr(i,j,k)) / xlf *
                            (Real(t0c) - tstar_view(i,j,k)) * circle_ratio_wsm6 * Real(0.5) *
                            n0s_scale_arr(i,j,k) *
                            (Real(pcoefs1) * invslope2_s_arr(i,j,k) +
                             Real(pcoefs2) * venting_factor_arr(i,j,k) * ventilation_term) /
                            air_rho_arr(i,j,k);
                        rate_melt_s_arr(i,j,k) = amrex::min(
                            amrex::max(rate_melt_s_arr(i,j,k) * micro_loop_timestep,
                                       -snow_view_qs(i,j,k)),
                            Real(0.0));
                        snow_view_qs(i,j,k) = snow_view_qs(i,j,k) + rate_melt_s_arr(i,j,k);
                        mix_ratio_arr(i,j,k) = mix_ratio_arr(i,j,k) - rate_melt_s_arr(i,j,k);
                        tstar_view(i,j,k) = tstar_view(i,j,k) + xlf / moist_heat_cap_arr(i,j,k) * rate_melt_s_arr(i,j,k);
                    }

                    if (qg_view(i,j,k) > Real(0.0)) {
                        const Real ventilation_term =
                            invslope2_g_arr(i,j,k) *
                            std::sqrt(invslope_g_arr(i,j,k) * invslopeb_g_arr(i,j,k));
                        rate_melt_g_arr(i,j,k) =
                            wsm6_heat_conduct(tstar_view(i,j,k), air_rho_arr(i,j,k)) / xlf *
                            (Real(t0c) - tstar_view(i,j,k)) *
                            (Real(pcoefg1) * invslope2_g_arr(i,j,k) +
                             Real(pcoefg2) * venting_factor_arr(i,j,k) * ventilation_term) /
                            air_rho_arr(i,j,k);
                        rate_melt_g_arr(i,j,k) = amrex::min(
                            amrex::max(rate_melt_g_arr(i,j,k) * micro_loop_timestep,
                                       -qg_view(i,j,k)),
                            Real(0.0));
                        qg_view(i,j,k) = qg_view(i,j,k) + rate_melt_g_arr(i,j,k);
                        mix_ratio_arr(i,j,k) = mix_ratio_arr(i,j,k) - rate_melt_g_arr(i,j,k);
                        tstar_view(i,j,k) = tstar_view(i,j,k) + xlf / moist_heat_cap_arr(i,j,k) * rate_melt_g_arr(i,j,k);
                    }
                }
            });

            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                if (ice_mixratio_arr(i,j,k) <= Real(0.0)) {
                    cloud_ice_vel_arr(i,j,k) = Real(0.0);
                } else {
                    const Real xni = bulk_ice_number(ice_mixratio_arr(i,j,k), air_rho_arr(i,j,k), Real(wdm_qfloor));
                    const Real xmi = air_rho_arr(i,j,k) * ice_mixratio_arr(i,j,k) / xni;
                    const Real diameter = amrex::max(
                        amrex::min(Real(ice_diam_scale) * std::sqrt(xmi), Real(ice_diam_max)),
                        Real(1.0e-25));
                    cloud_ice_vel_arr(i,j,k) = Real(1.49e4) *
                        std::exp(std::log(diameter) * Real(1.31));
                }
                rhoqice_arr(i,j,k) = air_rho_arr(i,j,k) * ice_mixratio_arr(i,j,k);
            });

            ParallelFor(bx_horiz, [=] AMREX_GPU_DEVICE (int i, int j, int) {
                const int nz_local = khi - klo + 1;
                auto column_air_density = [&](int k) -> amrex::Real& {
                    return sediment_cell_slots_arr(i, j, klo + k, WSM6FallCellWork::den);
                };
                auto density_factor_col = [&](int k) -> amrex::Real& {
                    return sediment_cell_slots_arr(i, j, klo + k, WSM6FallCellWork::density_factor);
                };
                auto col_temp_fn = [&](int k) -> amrex::Real& {
                    return sediment_cell_slots_arr(i, j, klo + k, WSM6FallCellWork::tk);
                };
                auto layer_depth_col = [&](int k) -> amrex::Real& {
                    return sediment_cell_slots_arr(i, j, klo + k, WSM6FallCellWork::dz);
                };
                auto fallspeed_c_col = [&](int k) -> amrex::Real& {
                    return sediment_cell_slots_arr(i, j, klo + k, WSM6FallCellWork::fallspeed_c_col);
                };
                auto rhoqice_col = [&](int k) -> amrex::Real& {
                    return sediment_cell_slots_arr(i, j, klo + k, WSM6FallCellWork::rhoqice_col);
                };
                Real dqice_col = Real(0.0);

                for (int k = klo; k <= khi; ++k) {
                    const int kk = k - klo;
                    column_air_density(kk)    = air_rho_arr(i,j,k);
                    density_factor_col(kk) = density_factor_arr(i,j,k);
                    col_temp_fn(kk)      = tstar_view(i,j,k);
                    layer_depth_col(kk)     = dz_copy_arr(i,j,k);
                    fallspeed_c_col(kk) = cloud_ice_vel_arr(i,j,k);
                    rhoqice_col(kk) = rhoqice_arr(i,j,k);
                }

                settling_add_column_sums(sed_down_arr, SingleMoment6Sed::qi, i, j, klo, khi, Real(1.0),
                    [&](int k) { return air_rho_arr(i,j,k) * ice_mixratio_arr(i,j,k) * layer_depth_arr(i,j,k); });

                wsm6_remap_rain_plm_scratch(
                    nz_local,
                    WSM6FallCellWork::fallspeed_c_col,
                    WSM6FallCellWork::rhoqice_col,
                    &dqice_col, micro_loop_timestep, 0,
                    sediment_cell_slots_arr, sediment_node_slots_arr, i, j, klo);

                for (int k = klo; k <= khi; ++k) {
                    const int kk = k - klo;
                    cloud_ice_vel_arr(i,j,k) = fallspeed_c_col(kk);
                    rhoqice_arr(i,j,k) = rhoqice_col(kk);
                    ice_mixratio_arr(i,j,k) = amrex::max(
                        rhoqice_col(kk) / column_air_density(kk), Real(0.0));
                }
                settling_add_column_sums(sed_down_arr, SingleMoment6Sed::qi, i, j, klo, khi, Real(-1.0),
                    [&](int k) { return air_rho_arr(i,j,k) * ice_mixratio_arr(i,j,k) * layer_depth_arr(i,j,k); });

                dqice_arr(i,j,0) = dqice_col / layer_depth_arr(i,j,klo) / micro_loop_timestep;
                cloud_flux_arr(i,j,klo) = dqice_arr(i,j,0);
            });

            ParallelFor(bx_horiz, [=] AMREX_GPU_DEVICE (int i, int j, int) {
                const Real flux_sum =
                    sed_flux_r_arr(i,j,klo) + sed_flux_s_arr(i,j,klo) +
                    sed_flux_g_arr(i,j,klo) + cloud_flux_arr(i,j,klo);
                const Real flux_sum_snow_ice = sed_flux_s_arr(i,j,klo) + cloud_flux_arr(i,j,klo);
                const Real flux_sum_graupel = sed_flux_g_arr(i,j,klo);
                const Real surface_precip_mf = layer_depth_arr(i,j,klo) / liq_water_dens * micro_loop_timestep * Real(1000.0);

                if (flux_sum > Real(0.0)) {
                    rain_step_arr(i,j,0) += flux_sum * surface_precip_mf;
                    accum_r_arr(i,j,0) += flux_sum * surface_precip_mf;
                }
                if (flux_sum_snow_ice > Real(0.0)) {
                    stepacc_s_arr(i,j,0) += flux_sum_snow_ice * surface_precip_mf;
                    snow_step_arr(i,j,0) += flux_sum_snow_ice * surface_precip_mf;
                    accum_s_arr(i,j,0) += flux_sum_snow_ice * surface_precip_mf;
                }
                if (flux_sum_graupel > Real(0.0)) {
                    stepacc_g_arr(i,j,0) += flux_sum_graupel * surface_precip_mf;
                    graupel_step_arr(i,j,0) += flux_sum_graupel * surface_precip_mf;
                    accum_g_arr(i,j,0) += flux_sum_graupel * surface_precip_mf;
                }
                rain_only_arr(i,j,0) += sed_flux_r_arr(i,j,klo) * surface_precip_mf;
                snow_only_arr(i,j,0) += sed_flux_s_arr(i,j,klo) * surface_precip_mf;
                if (flux_sum > Real(0.0)) {
                    snow_frac_arr(i,j,0) =
                        (snow_step_arr(i,j,0) + graupel_step_arr(i,j,0)) /
                        (rain_step_arr(i,j,0) + Real(1.0e-12));
                }
            });

            constexpr Real pi = Real(3.141592653589793238462643383279502884);

            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                const Real supercool = Real(t0c) - tstar_view(i,j,k);
                const Real xlf = (supercool < Real(0.0))
                    ? Real(lat_fus_k)
                    : Real(xls) - latent_heat_arr(i,j,k);
                rate_melt_i_arr(i,j,k) = Real(0.0);
                rate_homfrz_c_arr(i,j,k) = Real(0.0);
                rate_hetfrz_c_arr(i,j,k) = Real(0.0);
                rate_frz_g_arr(i,j,k) = Real(0.0);

                if (supercool < Real(0.0) && ice_mixratio_arr(i,j,k) > Real(0.0)) {
                    rate_melt_i_arr(i,j,k) = ice_mixratio_arr(i,j,k);
                    cond_water_view(i,j,k) = cond_water_view(i,j,k) + ice_mixratio_arr(i,j,k);
                    tstar_view(i,j,k) = tstar_view(i,j,k) - xlf / moist_heat_cap_arr(i,j,k) * ice_mixratio_arr(i,j,k);
                    ice_mixratio_arr(i,j,k) = Real(0.0);
                }

                if (supercool > Real(40.0) && cond_water_view(i,j,k) > Real(0.0)) {
                    rate_homfrz_c_arr(i,j,k) = cond_water_view(i,j,k);
                    ice_mixratio_arr(i,j,k) = ice_mixratio_arr(i,j,k) + cond_water_view(i,j,k);
                    tstar_view(i,j,k) = tstar_view(i,j,k) + xlf / moist_heat_cap_arr(i,j,k) * cond_water_view(i,j,k);
                    cond_water_view(i,j,k) = Real(0.0);
                }

                if (supercool > Real(0.0) && cond_water_view(i,j,k) > Real(wdm_qfloor)) {
                    const Real supercool_clamp = amrex::min(supercool, Real(50.0));
                    const Real freeze_amt_cloud = amrex::min(
                        Real(frz_coef1) *
                        (std::exp(Real(frz_coef2) * supercool_clamp) - Real(1.0)) *
                        air_rho_arr(i,j,k) / Real(liq_water_dens) / Real(SNGLMOM6::num_conc_ref) *
                        cond_water_view(i,j,k) * cond_water_view(i,j,k) * micro_loop_timestep,
                        cond_water_view(i,j,k));
                    rate_hetfrz_c_arr(i,j,k) = freeze_amt_cloud;
                    ice_mixratio_arr(i,j,k) = ice_mixratio_arr(i,j,k) + freeze_amt_cloud;
                    tstar_view(i,j,k) = tstar_view(i,j,k) + xlf / moist_heat_cap_arr(i,j,k) * freeze_amt_cloud;
                    cond_water_view(i,j,k) = cond_water_view(i,j,k) - freeze_amt_cloud;
                }

                if (supercool > Real(0.0) && mix_ratio_arr(i,j,k) > Real(0.0)) {
                    Real temp = invslope3_r_arr(i,j,k);
                    temp = temp * temp * invslope_r_arr(i,j,k);
                    const Real supercool_clamp = amrex::min(supercool, Real(50.0));
                    const Real freeze_amt_rain = amrex::min(
                        Real(20.0) * pi * pi * Real(frz_coef1) * Real(SNGLMOM6::n0r) *
                        Real(liq_water_dens) / air_rho_arr(i,j,k) *
                        (std::exp(Real(frz_coef2) * supercool_clamp) - Real(1.0)) *
                        temp * micro_loop_timestep,
                        mix_ratio_arr(i,j,k));
                    rate_frz_g_arr(i,j,k) = freeze_amt_rain;
                    qg_view(i,j,k) = qg_view(i,j,k) + freeze_amt_rain;
                    tstar_view(i,j,k) = tstar_view(i,j,k) + xlf / moist_heat_cap_arr(i,j,k) * freeze_amt_rain;
                    mix_ratio_arr(i,j,k) = mix_ratio_arr(i,j,k) - freeze_amt_rain;
                }
            });
            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                precip_copy_r_arr(i,j,k) = mix_ratio_arr(i,j,k);
                precip_copy_s_arr(i,j,k) = snow_view_qs(i,j,k);
                precip_copy_g_arr(i,j,k) = qg_view(i,j,k);
                Real discard_n0s_scale;
                wsm6_fall_params_rain_cell(
                    precip_copy_r_arr(i,j,k), air_rho_arr(i,j,k), density_factor_arr(i,j,k),
                    pi_rho_n0_r_loc, Real(min_hydro_mixing), invslopermax_loc, invsloperbmax_loc,
                    invsloper2max_loc, invsloper3max_loc, Real(vexpr), Real(vel_mass_r),
                    invslope_r_arr(i,j,k), invslopeb_r_arr(i,j,k),
                    invslope2_r_arr(i,j,k), invslope3_r_arr(i,j,k),
                    fallspeed_r_arr(i,j,k));
                wsm6_fall_params_snow_cell(
                    precip_copy_s_arr(i,j,k), air_rho_arr(i,j,k), density_factor_arr(i,j,k),
                    tstar_view(i,j,k), snow_intercept_coef_loc, Real(snow_psd_alpha),
                    Real(snow_intercept_max), Real(n0s), Real(t0c), Real(min_hydro_mixing),
                    invslopesmax_loc, invslopesbmax_loc,
                    invslopes2max_loc, invslopes3max_loc,
                    Real(vexps), Real(snow_vel_coef),
                    invslope_s_arr(i,j,k), invslopeb_s_arr(i,j,k),
                    invslope2_s_arr(i,j,k), invslope3_s_arr(i,j,k),
                    fallspeed_s_arr(i,j,k), discard_n0s_scale);
                wsm6_fall_params_graup_cell(
                    precip_copy_g_arr(i,j,k), air_rho_arr(i,j,k), density_factor_arr(i,j,k),
                    graupel_intercept_coef_loc, Real(min_hydro_mixing),
                    invslopegmax_loc, invslopegbmax_loc,
                    invslopeg2max_loc, invslopeg3max_loc,
                    vexp_g_loc, Real(graupel_vel_coef),
                    invslope_g_arr(i,j,k), invslopeb_g_arr(i,j,k),
                    invslope2_g_arr(i,j,k), invslope3_g_arr(i,j,k),
                    fallspeed_g_arr(i,j,k));
                n0s_scale_arr(i,j,k) = discard_n0s_scale;
            });
            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                diffac_w_arr(i,j,k) = wsm6_growth_coef(
                    latent_heat_arr(i,j,k), scalar_view_arr(i,j,k), tstar_view(i,j,k),
                    air_rho_arr(i,j,k), qsat_water_arr(i,j,k), Real(rv));
                diffac_i_arr(i,j,k) = wsm6_growth_coef(
                    Real(xls), scalar_view_arr(i,j,k), tstar_view(i,j,k),
                    air_rho_arr(i,j,k), qsat_ice_arr(i,j,k), Real(rv));
                venting_factor_arr(i,j,k) = wsm6_vent_factor(
                    scalar_view_arr(i,j,k), tstar_view(i,j,k), air_rho_arr(i,j,k), Real(surface_density));
            });

            {
                const Real dt_micro_l = micro_loop_timestep;
                const Real min_mixing_ratio_l  = Real(wdm_qfloor);
                const Real min_hydro_mixing_l= Real(min_hydro_mixing);
                ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    Real supersat = amrex::max(vapor_arr(i,j,k), min_mixing_ratio_l)
                                - qsat_water_arr(i,j,k);
                    Real sat_rate  = supersat / dt_micro_l;
                    if (cond_water_view(i,j,k) > Real(qc0)) {
                        rate_autoconv_arr(i,j,k) = amrex::min(
                            Real(auto_coef)*std::pow(cond_water_view(i,j,k), Real(7.0/3.0)),
                            cond_water_view(i,j,k)/dt_micro_l);
                    }
                    if (mix_ratio_arr(i,j,k) > min_hydro_mixing_l && cond_water_view(i,j,k) > min_mixing_ratio_l) {
                        rate_cloud_rain_accr_arr(i,j,k) = amrex::min(
                            Real(acr_coef_r)*invslope3_r_arr(i,j,k)
                            *invslopeb_r_arr(i,j,k)
                            *cond_water_view(i,j,k)*density_factor_arr(i,j,k),
                            cond_water_view(i,j,k)/dt_micro_l);
                    }
                    if (mix_ratio_arr(i,j,k) > Real(0.0)) {
                        Real ventilation_term = invslope2_r_arr(i,j,k)*std::sqrt(
                            invslope_r_arr(i,j,k)*invslopeb_r_arr(i,j,k));
                        Real rate = (rh_water_arr(i,j,k)-Real(1.0))
                            *(Real(pcoefr1)*invslope2_r_arr(i,j,k)
                            + Real(pcoefr2)*venting_factor_arr(i,j,k)*ventilation_term)
                            / diffac_w_arr(i,j,k);
                        if (rate < Real(0.0)) {
                            rate = amrex::max(rate, -mix_ratio_arr(i,j,k)/dt_micro_l);
                            rate = amrex::max(rate, sat_rate/Real(2.0));
                        } else {
                            rate = amrex::min(rate, sat_rate/Real(2.0));
                        }
                        rate_rain_evap_arr(i,j,k) = rate;
                    }
                });
            }
            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                const Real supercool = Real(t0c) - tstar_view(i,j,k);
                n0s_scale_arr(i,j,k) = amrex::max(
                    amrex::min(std::exp(Real(snow_psd_alpha) * supercool),
                               Real(snow_intercept_max) / Real(n0s)),
                    Real(1.0));

                const Real supersat = amrex::max(vapor_arr(i,j,k), Real(wdm_qfloor))
                                  - qsat_ice_arr(i,j,k);
                const Real sat_rate = supersat / micro_loop_timestep;
                int is_saturated = 0;

                ice_num_view(i,j,k) = bulk_ice_number(ice_mixratio_arr(i,j,k), air_rho_arr(i,j,k), Real(wdm_qfloor));

                const Real xni = ice_num_view(i,j,k);
                const Real collect_eff_snow = std::exp(Real(0.07) * (-supercool));

                const Real xmi = air_rho_arr(i,j,k) * ice_mixratio_arr(i,j,k) / xni;
                const Real diameter = amrex::min(
                    Real(ice_diam_scale) * std::sqrt(xmi), Real(ice_diam_max));
                const Real vel_ice = Real(1.49e4) * std::pow(diameter, Real(1.31));
                const Real rain_vt2_val = Real(vel_mass_r) * invslopeb_r_arr(i,j,k)
                                * density_factor_arr(i,j,k);
                const Real snow_vt2_val = Real(snow_vel_coef) * invslopeb_s_arr(i,j,k)
                                * density_factor_arr(i,j,k);
                const Real vel_graupel = Real(graupel_vel_coef) * invslopeb_g_arr(i,j,k)
                                * density_factor_arr(i,j,k);

                const Real qcol_total = amrex::max(snow_view_qs(i,j,k) + qg_view(i,j,k), Real(1.0e-15));
                sum_sg_arr(i,j,k) = qcol_total;
                const Real vel_mix_avg = (qcol_total > Real(1.0e-15))
                    ? (snow_vt2_val * snow_view_qs(i,j,k) + vel_graupel * qg_view(i,j,k)) / qcol_total
                    : Real(0.0);

                if (supercool > Real(0.0) && ice_mixratio_arr(i,j,k) > Real(wdm_qfloor)) {
                    if (mix_ratio_arr(i,j,k) > Real(min_hydro_mixing)) {
                        const Real accretion_factor =
                            Real(2.0) * invslope3_r_arr(i,j,k)
                          + Real(2.0) * diameter * invslope2_r_arr(i,j,k)
                          + diameter * diameter * invslope_r_arr(i,j,k);

                        rate_rain_ice_accr_arr(i,j,k) = Real(pi) * ice_mixratio_arr(i,j,k) * Real(n0r)
                            * std::abs(rain_vt2_val - vel_ice) * accretion_factor / Real(4.0);
                        rate_rain_ice_accr_arr(i,j,k) *= std::pow(
                            amrex::min(
                                amrex::max(Real(0.0), mix_ratio_arr(i,j,k) / ice_mixratio_arr(i,j,k)),
                                Real(1.0)),
                            Real(2.0));
                        rate_rain_ice_accr_arr(i,j,k) = amrex::min(
                            rate_rain_ice_accr_arr(i,j,k), ice_mixratio_arr(i,j,k) / micro_loop_timestep);

                        rate_ice_rain_accr_arr(i,j,k) = Real(pi) * Real(pi) * Real(vcoefr)
                            * Real(n0r) * Real(liq_water_dens) * xni * density_factor_arr(i,j,k)
                            * Real(pbr_coef_g) * invslope3_r_arr(i,j,k)
                            * invslope3_r_arr(i,j,k) * invslopeb_r_arr(i,j,k)
                            / Real(24.0) / air_rho_arr(i,j,k);
                        rate_ice_rain_accr_arr(i,j,k) *= std::pow(
                            amrex::min(
                                amrex::max(Real(0.0), ice_mixratio_arr(i,j,k) / mix_ratio_arr(i,j,k)),
                                Real(1.0)),
                            Real(2.0));
                        rate_ice_rain_accr_arr(i,j,k) = amrex::min(
                            rate_ice_rain_accr_arr(i,j,k), mix_ratio_arr(i,j,k) / micro_loop_timestep);
                    }

                    if (snow_view_qs(i,j,k) > Real(min_hydro_mixing)) {
                        const Real accretion_factor =
                            Real(2.0) * invslope3_s_arr(i,j,k)
                          + Real(2.0) * diameter * invslope2_s_arr(i,j,k)
                          + diameter * diameter * invslope_s_arr(i,j,k);
                        rate_snow_ice_accr_arr(i,j,k) = Real(pi) * ice_mixratio_arr(i,j,k) * collect_eff_snow
                            * Real(n0s) * n0s_scale_arr(i,j,k)
                            * std::abs(vel_mix_avg - vel_ice) * accretion_factor / Real(4.0);
                        rate_snow_ice_accr_arr(i,j,k) = amrex::min(
                            rate_snow_ice_accr_arr(i,j,k), ice_mixratio_arr(i,j,k) / micro_loop_timestep);
                    }

                    if (qg_view(i,j,k) > Real(min_hydro_mixing)) {
                        const Real egi = std::exp(Real(0.07) * (-supercool));
                        const Real accretion_factor =
                            Real(2.0) * invslope3_g_arr(i,j,k)
                          + Real(2.0) * diameter * invslope2_g_arr(i,j,k)
                          + diameter * diameter * invslope_g_arr(i,j,k);
                        rate_graupel_ice_accr_arr(i,j,k) = Real(pi) * egi * ice_mixratio_arr(i,j,k)
                              * graupel_intercept_loc * std::abs(vel_mix_avg - vel_ice) * accretion_factor
                             / Real(4.0);
                        rate_graupel_ice_accr_arr(i,j,k) = amrex::min(
                            rate_graupel_ice_accr_arr(i,j,k), ice_mixratio_arr(i,j,k) / micro_loop_timestep);
                    }
                }

                if (snow_view_qs(i,j,k) > Real(min_hydro_mixing) && cond_water_view(i,j,k) > Real(wdm_qfloor)) {
                    rate_snow_cloud_accr_arr(i,j,k) = amrex::min(
                        Real(acr_coef_c) * n0s_scale_arr(i,j,k) * invslope3_s_arr(i,j,k)
                        * invslopeb_s_arr(i,j,k)
                        * std::pow(
                            amrex::min(
                                amrex::max(Real(0.0), snow_view_qs(i,j,k) / cond_water_view(i,j,k)),
                                Real(1.0)),
                            Real(2.0))
                        * cond_water_view(i,j,k) * density_factor_arr(i,j,k),
                        cond_water_view(i,j,k) / micro_loop_timestep);
                }

                if (qg_view(i,j,k) > Real(min_hydro_mixing) && cond_water_view(i,j,k) > Real(wdm_qfloor)) {
                    rate_graupel_cloud_accr_arr(i,j,k) = amrex::min(
                        Real(acr_coef_g) * invslope3_g_arr(i,j,k) * invslopeb_g_arr(i,j,k)
                        * std::pow(
                            amrex::min(
                                amrex::max(Real(0.0), qg_view(i,j,k) / cond_water_view(i,j,k)),
                                Real(1.0)),
                            Real(2.0))
                        * cond_water_view(i,j,k) * density_factor_arr(i,j,k),
                        cond_water_view(i,j,k) / micro_loop_timestep);
                }

                if (qcol_total > Real(1.0e-15)) {
                    rate_frozen_cloud_accr_arr(i,j,k) = (snow_view_qs(i,j,k) * rate_snow_cloud_accr_arr(i,j,k)
                                      + qg_view(i,j,k) * rate_graupel_cloud_accr_arr(i,j,k))
                                     / qcol_total;
                }

                if (snow_view_qs(i,j,k) > Real(min_hydro_mixing) && mix_ratio_arr(i,j,k) > Real(min_hydro_mixing)) {
                    if (supercool > Real(0.0)) {
                        const Real accretion_factor =
                            Real(5.0) * invslope3_s_arr(i,j,k) * invslope3_s_arr(i,j,k)
                                * invslope_r_arr(i,j,k)
                          + Real(2.0) * invslope3_s_arr(i,j,k) * invslope2_s_arr(i,j,k)
                                * invslope2_r_arr(i,j,k)
                          + Real(0.5) * invslope2_s_arr(i,j,k) * invslope2_s_arr(i,j,k)
                                * invslope3_r_arr(i,j,k);
                        rate_rain_snow_accr_arr(i,j,k) = Real(pi) * Real(pi) * Real(n0r)
                            * Real(n0s) * n0s_scale_arr(i,j,k)
                            * std::abs(rain_vt2_val - vel_mix_avg) * (Real(snow_bulk_density) / air_rho_arr(i,j,k))
                            * accretion_factor;
                        rate_rain_snow_accr_arr(i,j,k) *= std::pow(
                            amrex::min(
                                amrex::max(Real(0.0), mix_ratio_arr(i,j,k) / snow_view_qs(i,j,k)),
                                Real(1.0)),
                            Real(2.0));
                        rate_rain_snow_accr_arr(i,j,k) = amrex::min(
                            rate_rain_snow_accr_arr(i,j,k), snow_view_qs(i,j,k) / micro_loop_timestep);
                    }

                    {
                        const Real accretion_factor =
                            Real(5.0) * invslope3_r_arr(i,j,k) * invslope3_r_arr(i,j,k)
                                * invslope_s_arr(i,j,k)
                          + Real(2.0) * invslope3_r_arr(i,j,k) * invslope2_r_arr(i,j,k)
                                * invslope2_s_arr(i,j,k)
                          + Real(0.5) * invslope2_r_arr(i,j,k) * invslope2_r_arr(i,j,k)
                                * invslope3_s_arr(i,j,k);
                        rate_snow_rain_accr_arr(i,j,k) = Real(pi) * Real(pi) * Real(n0r)
                            * Real(n0s) * n0s_scale_arr(i,j,k)
                            * std::abs(vel_mix_avg - rain_vt2_val) * (Real(liq_water_dens) / air_rho_arr(i,j,k))
                            * accretion_factor;
                        rate_snow_rain_accr_arr(i,j,k) *= std::pow(
                            amrex::min(
                                amrex::max(Real(0.0), snow_view_qs(i,j,k) / mix_ratio_arr(i,j,k)),
                                Real(1.0)),
                            Real(2.0));
                        rate_snow_rain_accr_arr(i,j,k) = amrex::min(
                            rate_snow_rain_accr_arr(i,j,k), mix_ratio_arr(i,j,k) / micro_loop_timestep);
                    }
                }

                if (qg_view(i,j,k) > Real(min_hydro_mixing) && mix_ratio_arr(i,j,k) > Real(min_hydro_mixing)) {
                    const Real accretion_factor =
                        Real(5.0) * invslope3_r_arr(i,j,k) * invslope3_r_arr(i,j,k)
                            * invslope_g_arr(i,j,k)
                      + Real(2.0) * invslope3_r_arr(i,j,k) * invslope2_r_arr(i,j,k)
                            * invslope2_g_arr(i,j,k)
                      + Real(0.5) * invslope2_r_arr(i,j,k) * invslope2_r_arr(i,j,k)
                            * invslope3_g_arr(i,j,k);
                    rate_graupel_rain_accr_arr(i,j,k) = Real(pi) * Real(pi) * Real(n0r)
                        * graupel_intercept_loc * std::abs(vel_mix_avg - rain_vt2_val)
                        * (Real(liq_water_dens) / air_rho_arr(i,j,k)) * accretion_factor;
                    rate_graupel_rain_accr_arr(i,j,k) *= std::pow(
                        amrex::min(
                            amrex::max(Real(0.0), qg_view(i,j,k) / mix_ratio_arr(i,j,k)),
                            Real(1.0)),
                        Real(2.0));
                    rate_graupel_rain_accr_arr(i,j,k) = amrex::min(
                        rate_graupel_rain_accr_arr(i,j,k), mix_ratio_arr(i,j,k) / micro_loop_timestep);
                }

                if (qg_view(i,j,k) > Real(min_hydro_mixing) && snow_view_qs(i,j,k) > Real(min_hydro_mixing)) {
                    rate_graupel_snow_accr_arr(i,j,k) = Real(0.0);
                }

                if (supercool <= Real(0.0)) {
                    const Real xlf = Real(lat_fus_k);
                    if (snow_view_qs(i,j,k) > Real(0.0)) {
                        rate_snow_melt_arr(i,j,k) = amrex::min(
                            amrex::max(
                                Real(heat_cap_liquid) * supercool
                                * (rate_frozen_cloud_accr_arr(i,j,k) + rate_snow_rain_accr_arr(i,j,k)) / xlf,
                                -snow_view_qs(i,j,k) / micro_loop_timestep),
                            Real(0.0));
                    }
                    if (qg_view(i,j,k) > Real(0.0)) {
                        rate_graupel_melt_arr(i,j,k) = amrex::min(
                            amrex::max(
                                Real(heat_cap_liquid) * supercool
                                * (rate_frozen_cloud_accr_arr(i,j,k) + rate_graupel_rain_accr_arr(i,j,k)) / xlf,
                                -qg_view(i,j,k) / micro_loop_timestep),
                            Real(0.0));
                    }
                }

                if (supercool > Real(0.0)) {
                    if (ice_mixratio_arr(i,j,k) > Real(0.0) && is_saturated != 1) {
                        rate_ice_dep_arr(i,j,k) = Real(4.0) * diameter * xni
                            * (rh_ice_arr(i,j,k) - Real(1.0))
                            / diffac_i_arr(i,j,k);
                        Real supersat_ice = sat_rate - rate_rain_evap_arr(i,j,k);
                        if (rate_ice_dep_arr(i,j,k) < Real(0.0)) {
                            rate_ice_dep_arr(i,j,k) = amrex::max(
                                amrex::max(rate_ice_dep_arr(i,j,k), sat_rate / Real(2.0)),
                                supersat_ice);
                            rate_ice_dep_arr(i,j,k) = amrex::max(
                                rate_ice_dep_arr(i,j,k), -ice_mixratio_arr(i,j,k) / micro_loop_timestep);
                        } else {
                            rate_ice_dep_arr(i,j,k) = amrex::min(
                                amrex::min(rate_ice_dep_arr(i,j,k), sat_rate / Real(2.0)),
                                supersat_ice);
                        }
                        if (std::abs(rate_rain_evap_arr(i,j,k) + rate_ice_dep_arr(i,j,k))
                            >= std::abs(sat_rate)) {
                            is_saturated = 1;
                        }
                    }

                    if (snow_view_qs(i,j,k) > Real(0.0) && is_saturated != 1) {
                        const Real ventilation_term = invslope2_s_arr(i,j,k)
                                          * std::sqrt(invslope_s_arr(i,j,k)
                                                      * invslopeb_s_arr(i,j,k));
                        rate_snow_dep_arr(i,j,k) = (rh_ice_arr(i,j,k) - Real(1.0))
                            * n0s_scale_arr(i,j,k)
                            * (Real(pcoefs1) * invslope2_s_arr(i,j,k)
                               + Real(pcoefs2) * venting_factor_arr(i,j,k) * ventilation_term)
                            / diffac_i_arr(i,j,k);
                        Real supersat_ice = sat_rate - rate_rain_evap_arr(i,j,k) - rate_ice_dep_arr(i,j,k);
                        if (rate_snow_dep_arr(i,j,k) < Real(0.0)) {
                            rate_snow_dep_arr(i,j,k) = amrex::max(
                                rate_snow_dep_arr(i,j,k), -snow_view_qs(i,j,k) / micro_loop_timestep);
                            rate_snow_dep_arr(i,j,k) = amrex::max(
                                amrex::max(rate_snow_dep_arr(i,j,k), sat_rate / Real(2.0)),
                                supersat_ice);
                        } else {
                            rate_snow_dep_arr(i,j,k) = amrex::min(
                                amrex::min(rate_snow_dep_arr(i,j,k), sat_rate / Real(2.0)),
                                supersat_ice);
                        }
                        if (std::abs(rate_rain_evap_arr(i,j,k) + rate_ice_dep_arr(i,j,k)
                                     + rate_snow_dep_arr(i,j,k))
                            >= std::abs(sat_rate)) {
                            is_saturated = 1;
                        }
                    }

                    if (qg_view(i,j,k) > Real(0.0) && is_saturated != 1) {
                        const Real ventilation_term = invslope2_g_arr(i,j,k)
                                          * std::sqrt(invslope_g_arr(i,j,k)
                                                      * invslopeb_g_arr(i,j,k));
                        rate_graupel_dep_arr(i,j,k) = (rh_ice_arr(i,j,k) - Real(1.0))
                            * (Real(pcoefg1) * invslope2_g_arr(i,j,k)
                               + Real(pcoefg2) * venting_factor_arr(i,j,k) * ventilation_term)
                            / diffac_i_arr(i,j,k);
                        Real supersat_ice = sat_rate - rate_rain_evap_arr(i,j,k)
                                    - rate_ice_dep_arr(i,j,k) - rate_snow_dep_arr(i,j,k);
                        if (rate_graupel_dep_arr(i,j,k) < Real(0.0)) {
                            rate_graupel_dep_arr(i,j,k) = amrex::max(
                                rate_graupel_dep_arr(i,j,k), -qg_view(i,j,k) / micro_loop_timestep);
                            rate_graupel_dep_arr(i,j,k) = amrex::max(
                                amrex::max(rate_graupel_dep_arr(i,j,k), sat_rate / Real(2.0)),
                                supersat_ice);
                        } else {
                            rate_graupel_dep_arr(i,j,k) = amrex::min(
                                amrex::min(rate_graupel_dep_arr(i,j,k), sat_rate / Real(2.0)),
                                supersat_ice);
                        }
                        if (std::abs(rate_rain_evap_arr(i,j,k) + rate_ice_dep_arr(i,j,k)
                                     + rate_snow_dep_arr(i,j,k) + rate_graupel_dep_arr(i,j,k))
                            >= std::abs(sat_rate)) {
                            is_saturated = 1;
                        }
                    }

                    if (supersat > Real(0.0) && is_saturated != 1) {
                        const Real supersat_ice = sat_rate - rate_rain_evap_arr(i,j,k)
                                           - rate_ice_dep_arr(i,j,k)
                                           - rate_snow_dep_arr(i,j,k)
                                           - rate_graupel_dep_arr(i,j,k);
                        const Real ice_num_ref = Real(1.0e3) * std::exp(Real(0.1) * supercool);
                        const Real ice_mass_ref = Real(4.92e-11) * std::pow(ice_num_ref, Real(1.33));
                        rate_ice_gen_arr(i,j,k) = amrex::max(
                            Real(0.0),
                            (ice_mass_ref / air_rho_arr(i,j,k)
                             - amrex::max(ice_mixratio_arr(i,j,k), Real(0.0))) / micro_loop_timestep);
                        rate_ice_gen_arr(i,j,k) = amrex::min(
                            amrex::min(rate_ice_gen_arr(i,j,k), sat_rate), supersat_ice);
                    }

                    if (ice_mixratio_arr(i,j,k) > Real(0.0)) {
                        const Real qi_limit = Real(rhoqice_max) / air_rho_arr(i,j,k);
                        rate_snow_autoconv_arr(i,j,k) = amrex::max(
                            Real(0.0), (ice_mixratio_arr(i,j,k) - qi_limit) / micro_loop_timestep);
                    }

                    if (snow_view_qs(i,j,k) > Real(0.0)) {
                        const Real supercool_coef = Real(1.0e-3)
                            * std::exp(Real(0.09) * (-supercool));
                        rate_graupel_autoconv_arr(i,j,k) = amrex::min(
                            amrex::max(
                                Real(0.0), supercool_coef * (snow_view_qs(i,j,k) - Real(qs0))),
                            snow_view_qs(i,j,k) / micro_loop_timestep);
                    }
                }

                if (supercool < Real(0.0)) {
                    if (snow_view_qs(i,j,k) > Real(0.0)
                        && rh_water_arr(i,j,k) < Real(1.0)) {
                        const Real ventilation_term = invslope2_s_arr(i,j,k)
                                          * std::sqrt(invslope_s_arr(i,j,k)
                                                      * invslopeb_s_arr(i,j,k));
                        rate_snow_evap_arr(i,j,k) = (rh_water_arr(i,j,k) - Real(1.0))
                            * n0s_scale_arr(i,j,k)
                            * (Real(pcoefs1) * invslope2_s_arr(i,j,k)
                               + Real(pcoefs2) * venting_factor_arr(i,j,k) * ventilation_term)
                            / diffac_w_arr(i,j,k);
                        rate_snow_evap_arr(i,j,k) = amrex::min(
                            amrex::max(rate_snow_evap_arr(i,j,k),
                                       -snow_view_qs(i,j,k) / micro_loop_timestep),
                            Real(0.0));
                    }

                    if (qg_view(i,j,k) > Real(0.0)
                        && rh_water_arr(i,j,k) < Real(1.0)) {
                        const Real ventilation_term = invslope2_g_arr(i,j,k)
                                          * std::sqrt(invslope_g_arr(i,j,k)
                                                      * invslopeb_g_arr(i,j,k));
                        rate_graupel_evap_arr(i,j,k) = (rh_water_arr(i,j,k) - Real(1.0))
                            * (Real(pcoefg1) * invslope2_g_arr(i,j,k)
                               + Real(pcoefg2) * venting_factor_arr(i,j,k) * ventilation_term)
                            / diffac_w_arr(i,j,k);
                        rate_graupel_evap_arr(i,j,k) = amrex::min(
                            amrex::max(rate_graupel_evap_arr(i,j,k),
                                       -qg_view(i,j,k) / micro_loop_timestep),
                            Real(0.0));
                    }
                }
            });
            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                const Real min_mixing_ratio_l  = Real(wdm_qfloor);
                const Real min_hydro_mixing_l= Real(min_hydro_mixing);
                const Real freezing_temp_l   = Real(t0c);

                const Real rain_snow_flag =
                    (mix_ratio_arr(i,j,k) < Real(1.0e-4) && snow_view_qs(i,j,k) < Real(1.0e-4))
                    ? Real(1.0) : Real(0.0);
                const Real rain_flag =
                    (mix_ratio_arr(i,j,k) < Real(1.0e-4)) ? Real(1.0) : Real(0.0);

                if (tstar_view(i,j,k) <= freezing_temp_l) {
                    Real value, source, factor, xlf, sublim_heat_term;

                    wsm6_limit_cloud_water_sinks(i, j, k, min_mixing_ratio_l, micro_loop_timestep,
                                                 cond_water_view, rate_autoconv_arr,
                                                 rate_cloud_rain_accr_arr, rate_frozen_cloud_accr_arr);

                    value = amrex::max(min_mixing_ratio_l, ice_mixratio_arr(i,j,k));
                    source = (rate_snow_autoconv_arr(i,j,k) - rate_ice_gen_arr(i,j,k)
                            - rate_ice_dep_arr(i,j,k) + rate_rain_ice_accr_arr(i,j,k)
                            + rate_snow_ice_accr_arr(i,j,k) + rate_graupel_ice_accr_arr(i,j,k)) * micro_loop_timestep;
                    if (source > value) {
                        factor = value / source;
                        rate_snow_autoconv_arr(i,j,k) = rate_snow_autoconv_arr(i,j,k) * factor;
                        rate_ice_gen_arr(i,j,k) = rate_ice_gen_arr(i,j,k) * factor;
                        rate_ice_dep_arr(i,j,k) = rate_ice_dep_arr(i,j,k) * factor;
                        rate_rain_ice_accr_arr(i,j,k) = rate_rain_ice_accr_arr(i,j,k) * factor;
                        rate_snow_ice_accr_arr(i,j,k) = rate_snow_ice_accr_arr(i,j,k) * factor;
                        rate_graupel_ice_accr_arr(i,j,k) = rate_graupel_ice_accr_arr(i,j,k) * factor;
                    }

                    value = amrex::max(min_mixing_ratio_l, mix_ratio_arr(i,j,k));
                    source = (-rate_autoconv_arr(i,j,k) - rate_rain_evap_arr(i,j,k)
                            - rate_cloud_rain_accr_arr(i,j,k) + rate_ice_rain_accr_arr(i,j,k)
                            + rate_snow_rain_accr_arr(i,j,k) + rate_graupel_rain_accr_arr(i,j,k)) * micro_loop_timestep;
                    if (source > value) {
                        factor = value / source;
                        rate_autoconv_arr(i,j,k) = rate_autoconv_arr(i,j,k) * factor;
                        rate_rain_evap_arr(i,j,k) = rate_rain_evap_arr(i,j,k) * factor;
                        rate_cloud_rain_accr_arr(i,j,k) = rate_cloud_rain_accr_arr(i,j,k) * factor;
                        rate_ice_rain_accr_arr(i,j,k) = rate_ice_rain_accr_arr(i,j,k) * factor;
                        rate_snow_rain_accr_arr(i,j,k) = rate_snow_rain_accr_arr(i,j,k) * factor;
                        rate_graupel_rain_accr_arr(i,j,k) = rate_graupel_rain_accr_arr(i,j,k) * factor;
                    }

                    value = amrex::max(min_mixing_ratio_l, snow_view_qs(i,j,k));
                    source = -(rate_snow_dep_arr(i,j,k) + rate_snow_autoconv_arr(i,j,k)
                             - rate_graupel_autoconv_arr(i,j,k) + rate_frozen_cloud_accr_arr(i,j,k)
                             + rate_ice_rain_accr_arr(i,j,k) * rain_flag
                             + rate_rain_ice_accr_arr(i,j,k) * rain_flag
                             - rate_rain_snow_accr_arr(i,j,k) * (Real(1.0) - rain_snow_flag)
                             + rate_snow_rain_accr_arr(i,j,k) * rain_snow_flag
                             + rate_snow_ice_accr_arr(i,j,k) - rate_graupel_snow_accr_arr(i,j,k)) * micro_loop_timestep;
                    if (source > value) {
                        factor = value / source;
                        rate_snow_dep_arr(i,j,k) = rate_snow_dep_arr(i,j,k) * factor;
                        rate_snow_autoconv_arr(i,j,k) = rate_snow_autoconv_arr(i,j,k) * factor;
                        rate_graupel_autoconv_arr(i,j,k) = rate_graupel_autoconv_arr(i,j,k) * factor;
                        rate_frozen_cloud_accr_arr(i,j,k) = rate_frozen_cloud_accr_arr(i,j,k) * factor;
                        rate_ice_rain_accr_arr(i,j,k) = rate_ice_rain_accr_arr(i,j,k) * factor;
                        rate_rain_ice_accr_arr(i,j,k) = rate_rain_ice_accr_arr(i,j,k) * factor;
                        rate_snow_ice_accr_arr(i,j,k) = rate_snow_ice_accr_arr(i,j,k) * factor;
                        rate_rain_snow_accr_arr(i,j,k) = rate_rain_snow_accr_arr(i,j,k) * factor;
                        rate_snow_rain_accr_arr(i,j,k) = rate_snow_rain_accr_arr(i,j,k) * factor;
                        rate_graupel_snow_accr_arr(i,j,k) = rate_graupel_snow_accr_arr(i,j,k) * factor;
                    }

                    value = amrex::max(min_mixing_ratio_l, qg_view(i,j,k));
                    source = -(rate_graupel_dep_arr(i,j,k) + rate_graupel_autoconv_arr(i,j,k)
                             + rate_ice_rain_accr_arr(i,j,k) * (Real(1.0) - rain_flag)
                             + rate_rain_ice_accr_arr(i,j,k) * (Real(1.0) - rain_flag)
                             + rate_snow_rain_accr_arr(i,j,k) * (Real(1.0) - rain_snow_flag)
                             + rate_rain_snow_accr_arr(i,j,k) * (Real(1.0) - rain_snow_flag)
                             + rate_graupel_ice_accr_arr(i,j,k) + rate_frozen_cloud_accr_arr(i,j,k)
                             + rate_graupel_rain_accr_arr(i,j,k) + rate_graupel_snow_accr_arr(i,j,k)) * micro_loop_timestep;
                    if (source > value) {
                        factor = value / source;
                        rate_graupel_dep_arr(i,j,k) = rate_graupel_dep_arr(i,j,k) * factor;
                        rate_graupel_autoconv_arr(i,j,k) = rate_graupel_autoconv_arr(i,j,k) * factor;
                        rate_ice_rain_accr_arr(i,j,k) = rate_ice_rain_accr_arr(i,j,k) * factor;
                        rate_rain_ice_accr_arr(i,j,k) = rate_rain_ice_accr_arr(i,j,k) * factor;
                        rate_snow_rain_accr_arr(i,j,k) = rate_snow_rain_accr_arr(i,j,k) * factor;
                        rate_rain_snow_accr_arr(i,j,k) = rate_rain_snow_accr_arr(i,j,k) * factor;
                        rate_frozen_cloud_accr_arr(i,j,k) = rate_frozen_cloud_accr_arr(i,j,k) * factor;
                        rate_graupel_ice_accr_arr(i,j,k) = rate_graupel_ice_accr_arr(i,j,k) * factor;
                        rate_graupel_rain_accr_arr(i,j,k) = rate_graupel_rain_accr_arr(i,j,k) * factor;
                        rate_graupel_snow_accr_arr(i,j,k) = rate_graupel_snow_accr_arr(i,j,k) * factor;
                    }

                    venting_factor_arr(i,j,k) = -(rate_rain_evap_arr(i,j,k) + rate_snow_dep_arr(i,j,k)
                                       + rate_graupel_dep_arr(i,j,k) + rate_ice_gen_arr(i,j,k)
                                       + rate_ice_dep_arr(i,j,k));
                    vapor_arr(i,j,k) = vapor_arr(i,j,k) + venting_factor_arr(i,j,k) * micro_loop_timestep;
                    cond_water_view(i,j,k) = amrex::max(
                        cond_water_view(i,j,k) - (rate_autoconv_arr(i,j,k) + rate_cloud_rain_accr_arr(i,j,k)
                                       + rate_frozen_cloud_accr_arr(i,j,k) + rate_frozen_cloud_accr_arr(i,j,k))
                                       * micro_loop_timestep,
                        Real(0.0));
                    mix_ratio_arr(i,j,k) = amrex::max(
                        mix_ratio_arr(i,j,k) + (rate_autoconv_arr(i,j,k) + rate_cloud_rain_accr_arr(i,j,k)
                                       + rate_rain_evap_arr(i,j,k) - rate_ice_rain_accr_arr(i,j,k)
                                       - rate_graupel_rain_accr_arr(i,j,k) - rate_snow_rain_accr_arr(i,j,k))
                                       * micro_loop_timestep,
                        Real(0.0));
                    ice_mixratio_arr(i,j,k) = amrex::max(
                        ice_mixratio_arr(i,j,k) - (rate_snow_autoconv_arr(i,j,k) + rate_rain_ice_accr_arr(i,j,k)
                                       + rate_snow_ice_accr_arr(i,j,k) + rate_graupel_ice_accr_arr(i,j,k)
                                       - rate_ice_gen_arr(i,j,k) - rate_ice_dep_arr(i,j,k))
                                       * micro_loop_timestep,
                        Real(0.0));
                    snow_view_qs(i,j,k) = amrex::max(
                        snow_view_qs(i,j,k) + (rate_snow_dep_arr(i,j,k) + rate_snow_autoconv_arr(i,j,k)
                                       + rate_frozen_cloud_accr_arr(i,j,k) - rate_graupel_autoconv_arr(i,j,k)
                                       + rate_ice_rain_accr_arr(i,j,k) * rain_flag
                                       + rate_rain_ice_accr_arr(i,j,k) * rain_flag
                                       + rate_snow_ice_accr_arr(i,j,k) - rate_graupel_snow_accr_arr(i,j,k)
                                       - rate_rain_snow_accr_arr(i,j,k) * (Real(1.0) - rain_snow_flag)
                                       + rate_snow_rain_accr_arr(i,j,k) * rain_snow_flag) * micro_loop_timestep,
                        Real(0.0));
                    qg_view(i,j,k) = amrex::max(
                        qg_view(i,j,k) + (rate_graupel_dep_arr(i,j,k) + rate_graupel_autoconv_arr(i,j,k)
                                       + rate_ice_rain_accr_arr(i,j,k) * (Real(1.0) - rain_flag)
                                       + rate_rain_ice_accr_arr(i,j,k) * (Real(1.0) - rain_flag)
                                       + rate_snow_rain_accr_arr(i,j,k) * (Real(1.0) - rain_snow_flag)
                                       + rate_rain_snow_accr_arr(i,j,k) * (Real(1.0) - rain_snow_flag)
                                       + rate_graupel_ice_accr_arr(i,j,k) + rate_frozen_cloud_accr_arr(i,j,k)
                                       + rate_graupel_rain_accr_arr(i,j,k) + rate_graupel_snow_accr_arr(i,j,k))
                                       * micro_loop_timestep,
                        Real(0.0));
                    xlf = Real(xls) - latent_heat_arr(i,j,k);
                    sublim_heat_term = -Real(xls) * (rate_snow_dep_arr(i,j,k) + rate_graupel_dep_arr(i,j,k)
                                          + rate_ice_dep_arr(i,j,k) + rate_ice_gen_arr(i,j,k))
                            - latent_heat_arr(i,j,k) * rate_rain_evap_arr(i,j,k)
                            - xlf * (rate_ice_rain_accr_arr(i,j,k) + rate_frozen_cloud_accr_arr(i,j,k)
                                   + rate_frozen_cloud_accr_arr(i,j,k) + rate_graupel_rain_accr_arr(i,j,k)
                                   + rate_snow_rain_accr_arr(i,j,k));
                    tstar_view(i,j,k) = tstar_view(i,j,k) - sublim_heat_term / moist_heat_cap_arr(i,j,k) * micro_loop_timestep;
                } else {
                    Real value, source, factor, xlf, sublim_heat_term;

                    wsm6_limit_cloud_water_sinks(i, j, k, min_mixing_ratio_l, micro_loop_timestep,
                                                 cond_water_view, rate_autoconv_arr,
                                                 rate_cloud_rain_accr_arr, rate_frozen_cloud_accr_arr);

                    value = amrex::max(min_mixing_ratio_l, mix_ratio_arr(i,j,k));
                    source = (-rate_frozen_cloud_accr_arr(i,j,k) - rate_autoconv_arr(i,j,k)
                            + rate_snow_melt_arr(i,j,k) + rate_graupel_melt_arr(i,j,k)
                            - rate_cloud_rain_accr_arr(i,j,k) - rate_frozen_cloud_accr_arr(i,j,k)
                            - rate_rain_evap_arr(i,j,k)) * micro_loop_timestep;
                    if (source > value) {
                        factor = value / source;
                        rate_autoconv_arr(i,j,k) = rate_autoconv_arr(i,j,k) * factor;
                        rate_rain_evap_arr(i,j,k) = rate_rain_evap_arr(i,j,k) * factor;
                        rate_cloud_rain_accr_arr(i,j,k) = rate_cloud_rain_accr_arr(i,j,k) * factor;
                        rate_frozen_cloud_accr_arr(i,j,k) = rate_frozen_cloud_accr_arr(i,j,k) * factor;
                        rate_snow_melt_arr(i,j,k) = rate_snow_melt_arr(i,j,k) * factor;
                        rate_graupel_melt_arr(i,j,k) = rate_graupel_melt_arr(i,j,k) * factor;
                    }

                    value = amrex::max(min_hydro_mixing_l, snow_view_qs(i,j,k));
                    source = (rate_graupel_snow_accr_arr(i,j,k) - rate_snow_melt_arr(i,j,k)
                            - rate_snow_evap_arr(i,j,k)) * micro_loop_timestep;
                    if (source > value) {
                        factor = value / source;
                        rate_graupel_snow_accr_arr(i,j,k) = rate_graupel_snow_accr_arr(i,j,k) * factor;
                        rate_snow_evap_arr(i,j,k) = rate_snow_evap_arr(i,j,k) * factor;
                        rate_snow_melt_arr(i,j,k) = rate_snow_melt_arr(i,j,k) * factor;
                    }

                    value = amrex::max(min_hydro_mixing_l, qg_view(i,j,k));
                    source = -(rate_graupel_snow_accr_arr(i,j,k) + rate_graupel_evap_arr(i,j,k)
                             + rate_graupel_melt_arr(i,j,k)) * micro_loop_timestep;
                    if (source > value) {
                        factor = value / source;
                        rate_graupel_snow_accr_arr(i,j,k) = rate_graupel_snow_accr_arr(i,j,k) * factor;
                        rate_graupel_evap_arr(i,j,k) = rate_graupel_evap_arr(i,j,k) * factor;
                        rate_graupel_melt_arr(i,j,k) = rate_graupel_melt_arr(i,j,k) * factor;
                    }

                    venting_factor_arr(i,j,k) = -(rate_rain_evap_arr(i,j,k) + rate_snow_evap_arr(i,j,k)
                                       + rate_graupel_evap_arr(i,j,k));
                    vapor_arr(i,j,k) = vapor_arr(i,j,k) + venting_factor_arr(i,j,k) * micro_loop_timestep;
                    cond_water_view(i,j,k) = amrex::max(
                        cond_water_view(i,j,k) - (rate_autoconv_arr(i,j,k) + rate_cloud_rain_accr_arr(i,j,k)
                                       + rate_frozen_cloud_accr_arr(i,j,k) + rate_frozen_cloud_accr_arr(i,j,k))
                                       * micro_loop_timestep,
                        Real(0.0));
                    mix_ratio_arr(i,j,k) = amrex::max(
                        mix_ratio_arr(i,j,k) + (rate_autoconv_arr(i,j,k) + rate_cloud_rain_accr_arr(i,j,k)
                                       + rate_rain_evap_arr(i,j,k) + rate_frozen_cloud_accr_arr(i,j,k)
                                       + rate_frozen_cloud_accr_arr(i,j,k) - rate_snow_melt_arr(i,j,k)
                                       - rate_graupel_melt_arr(i,j,k)) * micro_loop_timestep,
                        Real(0.0));
                    snow_view_qs(i,j,k) = amrex::max(
                        snow_view_qs(i,j,k) + (rate_snow_evap_arr(i,j,k) - rate_graupel_snow_accr_arr(i,j,k)
                                       + rate_snow_melt_arr(i,j,k)) * micro_loop_timestep,
                        Real(0.0));
                    qg_view(i,j,k) = amrex::max(
                        qg_view(i,j,k) + (rate_graupel_snow_accr_arr(i,j,k) + rate_graupel_evap_arr(i,j,k)
                                       + rate_graupel_melt_arr(i,j,k)) * micro_loop_timestep,
                        Real(0.0));
                    xlf = Real(xls) - latent_heat_arr(i,j,k);
                    sublim_heat_term = -latent_heat_arr(i,j,k) * (rate_rain_evap_arr(i,j,k)
                                              + rate_snow_evap_arr(i,j,k)
                                              + rate_graupel_evap_arr(i,j,k))
                            - xlf * (rate_snow_melt_arr(i,j,k) + rate_graupel_melt_arr(i,j,k));
                    tstar_view(i,j,k) = tstar_view(i,j,k) - sublim_heat_term / moist_heat_cap_arr(i,j,k) * micro_loop_timestep;
                }
            });
            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                const Real ttp   = Real(t0c) + Real(0.01);
                const Real latent_slope  = Real(cpv) - Real(heat_cap_liquid);
                const Real xa    = -latent_slope / Real(rv);
                const Real xb    = xa + Real(lat_vap_k) / (Real(rv) * ttp);

                Real tr = ttp / tstar_view(i,j,k);
                Real qsw = use_common_sat
                         ? Real(100.0) * atmsim_satvp_water(tstar_view(i,j,k), saturation_formula)
                         : Real(triple_point_pressure) * std::exp(std::log(tr) * xa)
                                     * std::exp(xb * (Real(1.0) - tr));
                qsw = amrex::min(qsw, Real(0.99) * scalar_view_arr(i,j,k));
                qsat_water_arr(i,j,k) = Real(ep2) * qsw / (scalar_view_arr(i,j,k) - qsw);
                qsat_water_arr(i,j,k) = amrex::max(qsat_water_arr(i,j,k), Real(wdm_qfloor));
            });
            if (m_allow_cond) {
                ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    const Real cond_rate_val = wsm6_cond_amount(
                        tstar_view(i,j,k), vapor_arr(i,j,k), qsat_water_arr(i,j,k),
                        latent_heat_arr(i,j,k), moist_heat_cap_arr(i,j,k), Real(wdm_qfloor), Real(rv));
                    const Real cloud_cond_loc = cond_water_view(i,j,k) + cond_rate_val;
                    static_cast<void>(cloud_cond_loc);
                    rate_cloud_cond_arr(i,j,k) = amrex::min(
                        amrex::max(cond_rate_val / micro_loop_timestep, Real(0.0)),
                        amrex::max(vapor_arr(i,j,k), Real(0.0)) / micro_loop_timestep);
                    if (cond_water_view(i,j,k) > Real(0.0) && cond_rate_val < Real(0.0)) {
                        rate_cloud_cond_arr(i,j,k) = amrex::max(cond_rate_val, -cond_water_view(i,j,k)) / micro_loop_timestep;
                    }
                    vapor_arr(i,j,k) = vapor_arr(i,j,k) - rate_cloud_cond_arr(i,j,k) * micro_loop_timestep;
                    cond_water_view(i,j,k) = amrex::max(
                        cond_water_view(i,j,k) + rate_cloud_cond_arr(i,j,k) * micro_loop_timestep,
                        Real(0.0));
                    tstar_view(i,j,k) = tstar_view(i,j,k)
                                 + rate_cloud_cond_arr(i,j,k) * latent_heat_arr(i,j,k)
                                 / moist_heat_cap_arr(i,j,k) * micro_loop_timestep;
                });
            }

            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                if (cond_water_view(i,j,k) <= Real(wdm_qfloor)) cond_water_view(i,j,k) = Real(0.0);
                if (ice_mixratio_arr(i,j,k) <= Real(wdm_qfloor)) ice_mixratio_arr(i,j,k) = Real(0.0);
            });

        }
        if (klo == m_geom.Domain().smallEnd(2)) {
            ParallelFor(bx_horiz, [=] AMREX_GPU_DEVICE (int i, int j, int) {
                rain_src_view(i,j,klo)    += rain_only_arr(i,j,0);
                snow_src_view(i,j,klo)    += snow_only_arr(i,j,0);
                graupel_surface_arr(i,j,klo) += accum_g_arr(i,j,0);
                rainfall_arr(i,j,klo)  += accum_r_arr(i,j,0);
            });
        }
    }
}
