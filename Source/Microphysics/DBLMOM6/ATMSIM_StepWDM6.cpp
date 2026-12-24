#include "ATMSIM_SixClassScheme.H"
#include "AtmSim_MicrophysicsConstants.H"
#include "ATMSIM_BulkIceNumber.H"
#include "AtmSim_Constants.H"
#include <AMReX_IArrayBox.H>
#include <AMReX_Reduce.H>
#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cmath>
#include <limits>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>


using namespace amrex;


AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real wdm6_moist_heat_cap (Real heat_cap_dry_arg, Real heat_cap_vapor_arg, Real mixratio_floor_arg, Real x) {
    return heat_cap_dry_arg*(Real(1.0)-amrex::max(x,mixratio_floor_arg))
          +amrex::max(x,mixratio_floor_arg)*heat_cap_vapor_arg;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real wdm6_latent_heat_calc (Real latent_vapor_arg, Real latent_slope_arg, Real freezing_temp_arg, Real x) {
    return latent_vapor_arg - latent_slope_arg*(x - freezing_temp_arg);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real wdm6_float_pow (double base, double exponent) {
    return Real(std::pow(static_cast<float>(base), static_cast<float>(exponent)));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real wdm6_vapor_diffusivity (Real x, Real y) {
    return (twomoment_literal(8.794e-5)*std::exp(std::log(x)*twomoment_literal(1.81)))/y;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real wdm6_air_viscosity (Real x, Real y) {
    return twomoment_literal(1.496e-6)*(x*std::sqrt(x))/(x+Real(120.0))/y;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real wdm6_air_conductivity (Real x, Real y) {
    return Real(1.414e3)*wdm6_air_viscosity(x,y)*y;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real wdm6_diffusion_factor (Real a, Real b, Real c, Real d, Real e,
                   Real gas_const_vapor_arg) {
    return d*a*a/(wdm6_air_conductivity(c,d)*gas_const_vapor_arg*c*c)
          + Real(1.0)/(e*wdm6_vapor_diffusivity(c,b));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real wdm6_venting_factor (Real a, Real b, Real c, Real surface_density_arg) {
    return std::exp(std::log(wdm6_air_viscosity(b,c)/wdm6_vapor_diffusivity(b,a))
                   *twomoment_literal(0.3333333))
          /std::sqrt(wdm6_air_viscosity(b,c))
          *std::sqrt(std::sqrt(surface_density_arg/c));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real wdm6_excess_vapor (Real a, Real b, Real c, Real d, Real e,
                   Real mixratio_floor_arg, Real gas_const_vapor_arg) {
    return (amrex::max(b,mixratio_floor_arg)-c)
          /(Real(1.0)+d*d/(gas_const_vapor_arg*e)*c/(a*a));
}


AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real wdm6_rain_lambda (Real qr, Real den, Real nr, Real rain_drop_coef_arg) {
    return std::exp(std::log((rain_drop_coef_arg * nr) / (qr * den)) * twomoment_literal(0.33333333));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real wdm6_cloud_lambda_exact (Real qc, Real den, Real nc, Real cloud_drop_coef_arg) {
    return std::exp(std::log((cloud_drop_coef_arg * nc) / (qc * den)) * twomoment_literal(0.33333333));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real wdm6_invslopec_exact (Real qc, Real den, Real nc, Real cloud_drop_coef_arg) {
    return Real(1.0) / wdm6_cloud_lambda_exact(qc, den, nc, cloud_drop_coef_arg);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void wdm6_store_by_species (Array4<Real> const& dest, int i, int j, int k,
                            Real rain_value, Real snow_value, Real graupel_value)
{
    dest(i,j,k,0) = rain_value;
    dest(i,j,k,1) = snow_value;
    dest(i,j,k,2) = graupel_value;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void wdm6_rain_cell_slopes (Real qr, Real nr, Real den, Real density_factor,
                           Real min_hydro_mixing_arg, Real min_rain_num_arg,
                           Real invslopermax_arg, Real invsloperbmax_arg,
                           Real invsloper2max_arg, Real invsloper3max_arg,
                           Real vexpr_arg, Real rain_vel_coef_arg, Real rain_vel_num_coef_arg,
                           Real rain_drop_coef_arg,
                           Real& invslope, Real& invslopeb,
                           Real& invslope2, Real& invslope3,
                           Real& vt, Real& vtn)
{
    if (qr <= min_hydro_mixing_arg || nr <= min_rain_num_arg) {
        invslope  = invslopermax_arg;
        invslopeb = invsloperbmax_arg;
        invslope2 = invsloper2max_arg;
        invslope3 = invsloper3max_arg;
    } else {
        invslope  = amrex::min(Real(1.0) / wdm6_rain_lambda(qr, den, nr, rain_drop_coef_arg),
                             twomoment_literal(1.e-3));
        invslopeb = std::pow(invslope, vexpr_arg);
        invslope2 = invslope  * invslope;
        invslope3 = invslope2 * invslope;
    }
    vt = rain_vel_coef_arg * invslopeb * density_factor;
    vtn = rain_vel_num_coef_arg * invslopeb * density_factor;
    if (qr <= Real(0.0)) { vt  = Real(0.0); }
    if (nr <= Real(0.0)) { vtn = Real(0.0); }
}


constexpr amrex::Real wdm6_freezing_temp = twomoment_literal(273.15);

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real wdm6_snow_lambda (Real x, Real y, Real z, Real snow_intercept_coef_arg) {
    return std::sqrt(std::sqrt(snow_intercept_coef_arg*z/(x*y)));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real wdm6_graupel_lambda (Real x, Real y, Real graupel_intercept_coef_arg) {
    return std::sqrt(std::sqrt(graupel_intercept_coef_arg/(x*y)));
}


AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void wdm6_snow_cell_slopes (Real qs, Real den, Real density_factor, Real t,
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
        invslope  = Real(1.0)/wdm6_snow_lambda(qs,den,snow_intercept_factor,snow_intercept_coef_arg);
        invslopeb = std::pow(invslope,vexps_arg);
        invslope2 = invslope*invslope;
        invslope3 = invslope2*invslope;
    }
    vt = snow_vel_coef_arg*invslopeb*density_factor;
    if (qs <= Real(0.0)) { vt = Real(0.0); }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void wdm6_graupel_cell_slopes (Real qg, Real den, Real density_factor,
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
        invslope  = Real(1.0)/wdm6_graupel_lambda(qg,den,graupel_intercept_coef_arg);
        invslopeb = std::pow(invslope,vexpg_arg);
        invslope2 = invslope*invslope;
        invslope3 = invslope2*invslope;
    }
    vt = graupel_vel_coef_arg*invslopeb*density_factor;
    if (qg <= Real(0.0)) { vt = Real(0.0); }
}

namespace WDM6SedimentCellSlots {
    enum { wd, wa, wa2, was, qn, qn2, qq, qq2, qr, qr2,
           dz, den, density_factor, tk, column_work, rhoq_col, rhoq2_col, NumComps };
}

namespace WDM6SedimentNodeSlots {
    enum { wi, zi, za, dza, qa, qa2, qmi, qpi, NumComps };
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void wdm6_column_sediment_step (
    int km,
    Real* ground_flux1,
    Real* ground_flux2,
    Real dt,
    int iter,
    Real snow_intercept_coef,
    Real graupel_intercept_coef,
    Real min_hydro_mixing,
    Real alpha,
    Real snow_intercept_max,
    Real n0s,
    Real t0c,
    Real invslopesmax,
    Real invslopesbmax,
    Real invslopes2max,
    Real invslopes3max,
    Real vexps,
    Real snow_vel_coef,
    Real invslopegmax,
    Real invslopegbmax,
    Real invslopeg2max,
    Real invslopeg3max,
    Real vexpg,
    Real graupel_vel_coef,
    Array4<Real> const& sediment_cell,
    Array4<Real> const& sediment_node,
    int i_s,
    int j_s,
    int k_floor_s)
{
    auto WD = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WDM6SedimentCellSlots::wd);
    };
    auto WA = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WDM6SedimentCellSlots::wa);
    };
    auto WA2 = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WDM6SedimentCellSlots::wa2);
    };
    auto WAS = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WDM6SedimentCellSlots::was);
    };
    auto QN = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WDM6SedimentCellSlots::qn);
    };
    auto QN2 = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WDM6SedimentCellSlots::qn2);
    };
    auto QQ = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WDM6SedimentCellSlots::qq);
    };
    auto QQ2 = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WDM6SedimentCellSlots::qq2);
    };
    auto QR = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WDM6SedimentCellSlots::qr);
    };
    auto QR2 = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WDM6SedimentCellSlots::qr2);
    };
    auto DZ = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WDM6SedimentCellSlots::dz);
    };
    auto DEN = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WDM6SedimentCellSlots::den);
    };
    auto DENSITY_FACTOR = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WDM6SedimentCellSlots::density_factor);
    };
    auto TK = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WDM6SedimentCellSlots::tk);
    };
    auto WW = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WDM6SedimentCellSlots::column_work);
    };
    auto RQL = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WDM6SedimentCellSlots::rhoq_col);
    };
    auto RHOQ_COL2 = [&](int k) -> amrex::Real& {
        return sediment_cell(i_s, j_s, k_floor_s + k, WDM6SedimentCellSlots::rhoq2_col);
    };

    auto WI = [&](int k) -> amrex::Real& {
        return sediment_node(i_s, j_s, k_floor_s + k, WDM6SedimentNodeSlots::wi);
    };
    auto ZI = [&](int k) -> amrex::Real& {
        return sediment_node(i_s, j_s, k_floor_s + k, WDM6SedimentNodeSlots::zi);
    };
    auto ZA = [&](int k) -> amrex::Real& {
        return sediment_node(i_s, j_s, k_floor_s + k, WDM6SedimentNodeSlots::za);
    };
    auto DZA = [&](int k) -> amrex::Real& {
        return sediment_node(i_s, j_s, k_floor_s + k, WDM6SedimentNodeSlots::dza);
    };
    auto QA = [&](int k) -> amrex::Real& {
        return sediment_node(i_s, j_s, k_floor_s + k, WDM6SedimentNodeSlots::qa);
    };
    auto QA2 = [&](int k) -> amrex::Real& {
        return sediment_node(i_s, j_s, k_floor_s + k, WDM6SedimentNodeSlots::qa2);
    };
    auto QMI = [&](int k) -> amrex::Real& {
        return sediment_node(i_s, j_s, k_floor_s + k, WDM6SedimentNodeSlots::qmi);
    };
    auto QPI = [&](int k) -> amrex::Real& {
        return sediment_node(i_s, j_s, k_floor_s + k, WDM6SedimentNodeSlots::qpi);
    };

    Real column_total_old = Real(0.0);
    for (int k = 0; k < km; ++k) {
        QQ(k) = RQL(k);
        QQ2(k) = RHOQ_COL2(k);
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

    auto rebuild = [&]() {
        WI(0) = WW(0);
        if (km > 1) {
            WI(1) = Real(0.5) * (WW(1) + WW(0));
            for (int k = 2; k < km - 1; ++k) {
                WI(k) = Real(9.0) / Real(16.0) * (WW(k) + WW(k - 1))
                      - Real(1.0) / Real(16.0) * (WW(k + 1) + WW(k - 2));
            }
            WI(km - 1) = Real(0.5) * (WW(km - 1) + WW(km - 2));
        }
        WI(km) = WW(km - 1);
        for (int k = 1; k < km; ++k) {
            if (WW(k) == Real(0.0)) WI(k) = WW(k - 1);
        }

        constexpr Real cfl_limit = twomoment_literal(0.05);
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
            QA(k) = QQ(k) * DZ(k) / DZA(k);
            QA2(k) = QQ2(k) * DZ(k) / DZA(k);
            QR(k) = QA(k) / DEN(k);
            QR2(k) = QA2(k) / DEN(k);
        }
        DZA(km) = ZI(km) - ZA(km);
        QA(km) = Real(0.0);
        QA2(km) = Real(0.0);
    };

    rebuild();

    if (iter > 0) {
        for (int k = 0; k < km; ++k) {
            Real invslope, invslopeb, invslope2, invslope3, vt, unused_n0s_scale;
            wdm6_snow_cell_slopes(QR(k), DEN(k), DENSITY_FACTOR(k), TK(k),
                                 snow_intercept_coef, alpha, snow_intercept_max, n0s, t0c, min_hydro_mixing,
                                 invslopesmax, invslopesbmax, invslopes2max, invslopes3max,
                                 vexps, snow_vel_coef, invslope, invslopeb, invslope2, invslope3, vt,
                                 unused_n0s_scale);
            WA(k) = vt;
            wdm6_graupel_cell_slopes(QR2(k), DEN(k), DENSITY_FACTOR(k),
                                  graupel_intercept_coef, min_hydro_mixing, invslopegmax, invslopegbmax,
                                  invslopeg2max, invslopeg3max, vexpg, graupel_vel_coef,
                                  invslope, invslopeb, invslope2, invslope3, vt);
            WA2(k) = vt;
        }
        for (int k = 0; k < km; ++k) {
            const Real mass_sum = amrex::max(QR(k) + QR2(k), twomoment_literal(1.0e-15));
            WA(k) = (mass_sum > twomoment_literal(1.0e-15))
                ? (WA(k) * QR(k) + WA2(k) * QR2(k)) / mass_sum
                : Real(0.0);
            WW(k) = Real(0.5) * (WD(k) + WA(k));
            WAS(k) = WA(k);
        }
        rebuild();
    }

    for (int ist = 0; ist < 2; ++ist) {
        const int new_mass_comp = (ist == 0)
            ? WDM6SedimentCellSlots::qn
            : WDM6SedimentCellSlots::qn2;
        const int node_mass_comp = (ist == 0)
            ? WDM6SedimentNodeSlots::qa
            : WDM6SedimentNodeSlots::qa2;
        auto new_mass_dst = [&](int k) -> amrex::Real& {
            return sediment_cell(i_s, j_s, k_floor_s + k, new_mass_comp);
        };
        auto node_mass_src = [&](int k) -> amrex::Real& {
            return sediment_node(i_s, j_s, k_floor_s + k, node_mass_comp);
        };
        Real* ground_flux_dst = (ist == 0) ? ground_flux1 : ground_flux2;

        QPI(0) = node_mass_src(0);
        QMI(0) = node_mass_src(0);
        QMI(km) = node_mass_src(km);
        QPI(km) = node_mass_src(km);
        for (int k = 1; k < km; ++k) {
            const Real dip = (node_mass_src(k + 1) - node_mass_src(k)) / (DZA(k + 1) + DZA(k));
            const Real dim = (node_mass_src(k) - node_mass_src(k - 1)) / (DZA(k - 1) + DZA(k));
            if (dip * dim <= Real(0.0)) {
                QMI(k) = node_mass_src(k);
                QPI(k) = node_mass_src(k);
            } else {
                QPI(k) = node_mass_src(k) + Real(0.5) * (dip + dim) * DZA(k);
                QMI(k) = Real(2.0) * node_mass_src(k) - QPI(k);
                if (QPI(k) < Real(0.0) || QMI(k) < Real(0.0)) {
                    QPI(k) = node_mass_src(k);
                    QMI(k) = node_mass_src(k);
                }
            }
        }

        for (int k = 0; k < km; ++k) {
            new_mass_dst(k) = Real(0.0);
        }
        int kb = 0;
        int kt = 0;
        for (int k = 0; k < km; ++k) {
            kb = amrex::max(kb - 1, 0);
            kt = amrex::max(kt - 1, 0);

            if (ZI(k) >= ZA(km)) break;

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
            kt = kt - 1;

            if (kt == kb) {
                const Real tl = (ZI(k) - ZA(kb)) / DZA(kb);
                const Real th = (ZI(k + 1) - ZA(kb)) / DZA(kb);
                const Real qqd = Real(0.5) * (QPI(kb) - QMI(kb));
                new_mass_dst(k) = (qqd * th * th + QMI(kb) * th
                           - qqd * tl * tl - QMI(kb) * tl) / (th - tl);
            } else if (kt > kb) {
                const Real tl = (ZI(k) - ZA(kb)) / DZA(kb);
                const Real qqd = Real(0.5) * (QPI(kb) - QMI(kb));
                const Real qql = qqd * tl * tl + QMI(kb) * tl;
                const Real dql = node_mass_src(kb) - qql;
                Real depth_sum = (Real(1.0) - tl) * DZA(kb);
                Real qcol_total = dql * DZA(kb);
                for (int m = kb + 1; m < kt; ++m) {
                    depth_sum += DZA(m);
                    qcol_total += node_mass_src(m) * DZA(m);
                }
                const Real th = (ZI(k + 1) - ZA(kt)) / DZA(kt);
                const Real dqh = Real(0.5) * (QPI(kt) - QMI(kt)) * th * th + QMI(kt) * th;
                depth_sum += th * DZA(kt);
                qcol_total += dqh * DZA(kt);
                new_mass_dst(k) = qcol_total / depth_sum;
            }
        }

        ground_flux_dst[0] = Real(0.0);
        for (int k = 0; k < km; ++k) {
            if (ZA(k) < Real(0.0) && ZA(k + 1) < Real(0.0)) {
                ground_flux_dst[0] += node_mass_src(k) * DZA(k);
            } else if (ZA(k) < Real(0.0) && ZA(k + 1) >= Real(0.0)) {
                ground_flux_dst[0] += node_mass_src(k) * (Real(0.0) - ZA(k));
                break;
            } else {
                break;
            }
        }
    }

    for (int k = 0; k < km; ++k) {
        RQL(k) = QN(k);
        RHOQ_COL2(k) = QN2(k);
    }
}


AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void wdm6_droplet_nucleation (
    Real& nc,
    Real& nn,
    const Real qv,
    const Real qc,
    const Real qvs,
    const Real  ,
    const Real w,
    const Real  ,
    const Real  ,
    const Real
) {
    if (qv <= qvs || qc < Real(1.e-8)) return;

    Real supersat_val = qv / qvs - Real(1.0);
    supersat_val = amrex::min(supersat_val, Real(0.0048));

    Real crit_sat = Real(0.6) * std::pow(amrex::max(w, Real(0.01)), Real(0.5));

    if (supersat_val > crit_sat && nn > Real(0.0)) {
        Real num_activated = amrex::min(nn, Real(0.1) * (supersat_val - crit_sat) / crit_sat * nn);

        nc += num_activated;
        nn -= num_activated;

        nc = amrex::max(nc, Real(1.e1));
        nn = amrex::max(nn, Real(0.0));
    }
}


void DBLMOM6::Advance (const Real& advance_timestep,
                    const SolverSettings& solveConfig)
{
    m_settling_flux.reset(advance_timestep);

    if (!m_column_layout.is_gather_required()) {
        StepColumns(advance_timestep, solveConfig);
        return;
    }

    amrex::Array<SharedFabHandle, MicVar_TWOMOMENT::VarCount> saved;
    m_column_layout.gather(mic_field_ptrs, saved);
    MultiFab* z_nodes_saved = m_height_nodes;
    auto z_nodes_col = m_column_layout.gather_node_centered(m_height_nodes);
    m_height_nodes = z_nodes_col.get();
    iMultiFab* lmask_backup = m_land_mask;
    auto land_mask_col = m_column_layout.gather_int_field(m_land_mask);
    m_land_mask = land_mask_col.get();
    auto sed_down_saved = m_settling_flux.down;
    m_settling_flux.down = m_column_layout.gather_single_field(*sed_down_saved);
    const MultiFab* sed_inflow_saved = m_sedimentation_inflow;
    auto sed_inflow_col = (m_sedimentation_inflow) ? m_column_layout.gather_single_field(*m_sedimentation_inflow) : nullptr;
    m_sedimentation_inflow = sed_inflow_col.get();

    StepColumns(advance_timestep, solveConfig);

    m_sedimentation_inflow = sed_inflow_saved;
    sed_down_saved->ParallelCopy(*m_settling_flux.down);
    m_settling_flux.down = sed_down_saved;
    m_land_mask = lmask_backup;
    m_height_nodes = z_nodes_saved;
    m_column_layout.scatter(mic_field_ptrs, saved);
}

void DBLMOM6::StepColumns (const Real& advance_timestep,
                           const SolverSettings& solveConfig)
{


    int microphysics_trace_level = 0;
    std::vector<int> micro_debug_target_column;
    {
        amrex::ParmParse pp("sim");
        pp.queryAdd("microphysics_trace_level", microphysics_trace_level);
        pp.queryarr("micro_debug_target_column", micro_debug_target_column);
    }
    microphysics_trace_level = std::max(0, std::min(2, microphysics_trace_level));

    const bool use_common_sat = solveConfig.force_shared_saturation;
    const SaturationFormula saturation_formula = solveConfig.saturation_scheme;

    [[maybe_unused]] constexpr double g = static_cast<double>(GRAVITY_ACCEL);
    constexpr double cpd = static_cast<double>(dry_spheat);
    constexpr double cpv = static_cast<double>(vapor_spheat);
    [[maybe_unused]] constexpr double rd = static_cast<double>(R_d);
    constexpr double rv = static_cast<double>(R_v);
    constexpr double t0c = 273.15;
    [[maybe_unused]] constexpr double ep1 = static_cast<double>(R_v / R_d - one);
    constexpr double ep2 = static_cast<double>(R_d / R_v);
    constexpr double wdm_qfloor = 1.0e-12;
    constexpr double xls = static_cast<double>(latent_sublim);
    constexpr double lat_vap_k = static_cast<double>(latent_vapor);
    constexpr double lat_fus_k = static_cast<double>(heat_fusion);
    constexpr double surface_density = 1.28;
    constexpr double liq_water_dens = static_cast<double>(bulk_dens_water);
    constexpr double dens = static_cast<double>(bulk_dens_snow);
    constexpr double heat_cap_liquid = static_cast<double>(liquid_spheat);
    constexpr double heat_cap_ice = 2106.0;
    constexpr double triple_point_pressure = 610.78;
    amrex::ignore_unused(g, rd, ep1);
    [[maybe_unused]] const double ccn_ref = static_cast<double>(m_ccn_base);

    const Real level_spacing = m_geom.CellSize(2);

    for (MFIter mfi(*mic_field_ptrs[MicVar_TWOMOMENT::qv], TileXYOnly()); mfi.isValid(); ++mfi) {
        const Box box = mfi.tilebox();
        const Box fab_box = mfi.fabbox();

        auto const& tstar_view = mic_field_ptrs[MicVar_TWOMOMENT::tabs]->array(mfi);
        auto const& vapor_arr = mic_field_ptrs[MicVar_TWOMOMENT::qv]->array(mfi);
        auto const& cond_water_view = mic_field_ptrs[MicVar_TWOMOMENT::qc]->array(mfi);
        auto const& ice_mixratio_arr = mic_field_ptrs[MicVar_TWOMOMENT::qi]->array(mfi);
        auto const& mix_ratio_arr = mic_field_ptrs[MicVar_TWOMOMENT::qr]->array(mfi);
        auto const& snow_view_qs = mic_field_ptrs[MicVar_TWOMOMENT::qs]->array(mfi);
        auto const& qg_view = mic_field_ptrs[MicVar_TWOMOMENT::qg]->array(mfi);
        auto const& aerosol_num_arr = mic_field_ptrs[MicVar_TWOMOMENT::nn]->array(mfi);
        auto const& cloud_num_arr = mic_field_ptrs[MicVar_TWOMOMENT::nc]->array(mfi);
        auto const& rain_num_arr = mic_field_ptrs[MicVar_TWOMOMENT::nr]->array(mfi);
        auto const& air_rho_arr = mic_field_ptrs[MicVar_TWOMOMENT::rho]->array(mfi);
        auto const& scalar_view_arr = mic_field_ptrs[MicVar_TWOMOMENT::pres]->array(mfi);
        auto rain_src_view = mic_field_ptrs[MicVar_TWOMOMENT::rain_precip_sum]->array(mfi);
        auto snow_src_view = mic_field_ptrs[MicVar_TWOMOMENT::snow_precip_sum]->array(mfi);
        auto graupel_surface_arr = mic_field_ptrs[MicVar_TWOMOMENT::graupel_precip_sum]->array(mfi);
        auto rainfall_arr = mic_field_ptrs[MicVar_TWOMOMENT::total_precip_sum]->array(mfi);
        auto const& sed_down_arr = m_settling_flux.down->array(mfi);

        const int ilo = box.smallEnd(0);
        const int ihi = box.bigEnd(0);
        const int jlo = box.smallEnd(1);
        const int jhi = box.bigEnd(1);
        const int klo = box.smallEnd(2);
        const int khi = box.bigEnd(2);

        [[maybe_unused]] const int fab_i_lo = fab_box.smallEnd(0);
        [[maybe_unused]] const int fab_i_hi = fab_box.bigEnd(0);
        [[maybe_unused]] const int fab_j_lo = fab_box.smallEnd(1);
        [[maybe_unused]] const int fab_j_hi = fab_box.bigEnd(1);
        [[maybe_unused]] const int fab_k_lo = fab_box.smallEnd(2);
        [[maybe_unused]] const int fab_k_hi = fab_box.bigEnd(2);
        const bool has_target_column = (micro_debug_target_column.size() == 2);
        const int probe_i = has_target_column ? micro_debug_target_column[0] : ilo;
        const int probe_j = has_target_column ? micro_debug_target_column[1] : jlo;

        auto const& theta_state_view = mic_field_ptrs[MicVar_TWOMOMENT::pottemp]->array(mfi);

        Arena* Chosen_Arena = The_Async_Arena();

        const Array4<const Real> z_field_view = (m_height_nodes) ? m_height_nodes->const_array(mfi) : Array4<const Real> {};
        FArrayBox layer_depth_fab(fab_box,1, Chosen_Arena);
        FArrayBox density_factor_fab(fab_box,1, Chosen_Arena);
        FArrayBox ice_num_fab(fab_box,1, Chosen_Arena);
        FArrayBox invslopec_fab(fab_box,1, Chosen_Arena);
        FArrayBox invslopec2_fab(fab_box,1, Chosen_Arena);
        FArrayBox invslopec3_fab(fab_box,1, Chosen_Arena);
        FArrayBox invslope_fab(fab_box,3, Chosen_Arena);
        FArrayBox invslopeb_fab(fab_box,3, Chosen_Arena);
        FArrayBox invslope2_fab(fab_box,3, Chosen_Arena);
        FArrayBox invslope3_fab(fab_box,3, Chosen_Arena);
        FArrayBox term_vel_fab(fab_box,3, Chosen_Arena);
        FArrayBox term_vel_num_fab(fab_box,1, Chosen_Arena);
        FArrayBox venting_factor_fab(fab_box,1, Chosen_Arena);
        Box bx_horiz(IntVect(ilo,jlo,klo), IntVect(ihi,jhi,klo));
        IArrayBox substep_fab(bx_horiz,1, Chosen_Arena);
        IArrayBox cell_substeps_fab(bx_horiz,1, Chosen_Arena);
        FArrayBox snow_frac_fab(bx_horiz, 1, Chosen_Arena);
        FArrayBox moist_heat_cap_fab(fab_box,1, Chosen_Arena);
        FArrayBox latent_fab(fab_box,1, Chosen_Arena);
        FArrayBox qsat_water_fab(fab_box,1, Chosen_Arena);
        FArrayBox qsat_ice_fab(fab_box,1, Chosen_Arena);
        FArrayBox rh_water_fab(fab_box,1, Chosen_Arena);
        FArrayBox rh_ice_fab(fab_box,1, Chosen_Arena);
        FArrayBox autoconv_threshold_fab(fab_box,1, Chosen_Arena);
        FArrayBox sediment_cell_slots_fab(fab_box, WDM6SedimentCellSlots::NumComps, Chosen_Arena);
        Box sediment_node_box = amrex::surroundingNodes(fab_box, 2);
        FArrayBox sediment_node_slots_fab(sediment_node_box, WDM6SedimentNodeSlots::NumComps, Chosen_Arena);

        FArrayBox rate_autoconv_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_cloud_rain_accr_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_rain_evap_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_ice_dep_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_snow_dep_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_graupel_dep_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_ice_gen_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_snow_autoconv_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_graupel_autoconv_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_cloud_activation_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_cloud_cond_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_rain_ice_accr_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_ice_rain_accr_fab(fab_box,1, Chosen_Arena);
        FArrayBox numrate_ice_rain_accr_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_snow_ice_accr_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_graupel_ice_accr_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_snow_cloud_accr_fab(fab_box,1, Chosen_Arena);
        FArrayBox numrate_snow_cloud_accr_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_graupel_cloud_accr_fab(fab_box,1, Chosen_Arena);
        FArrayBox numrate_graupel_cloud_accr_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_frozen_cloud_accr_fab(fab_box,1, Chosen_Arena);
        FArrayBox numrate_frozen_cloud_accr_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_rain_snow_accr_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_snow_rain_accr_fab(fab_box,1, Chosen_Arena);
        FArrayBox numrate_snow_rain_accr_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_graupel_rain_accr_fab(fab_box,1, Chosen_Arena);
        FArrayBox numrate_graupel_rain_accr_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_graupel_snow_accr_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_snow_melt_fab(fab_box,1, Chosen_Arena);
        FArrayBox numrate_snow_melt_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_graupel_melt_fab(fab_box,1, Chosen_Arena);
        FArrayBox numrate_graupel_melt_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_snow_evap_fab(fab_box,1, Chosen_Arena);
        FArrayBox rate_graupel_evap_fab(fab_box,1, Chosen_Arena);

        FArrayBox numrate_cloud_autoconv_fab(fab_box,1, Chosen_Arena);
        FArrayBox numrate_cloud_accr_fab(fab_box,1, Chosen_Arena);
        FArrayBox numrate_rain_autoconv_fab(fab_box,1, Chosen_Arena);
        FArrayBox numrate_rain_accr_fab(fab_box,1, Chosen_Arena);
        FArrayBox numrate_rain_evap_fab(fab_box,1, Chosen_Arena);
        FArrayBox numrate_cloud_activation_fab(fab_box,1, Chosen_Arena);
        FArrayBox activation_ratio_fab(fab_box,1, Chosen_Arena);
        FArrayBox activation_fraction_fab(fab_box,1, Chosen_Arena);
        FArrayBox activation_raw_fab(fab_box,1, Chosen_Arena);
        FArrayBox activation_limit_fab(fab_box,1, Chosen_Arena);
        FArrayBox numrate_collect_cloud_fab(fab_box,1, Chosen_Arena);
        FArrayBox numrate_collect_rain_fab(fab_box,1, Chosen_Arena);

        FArrayBox hydro_tmp_fab(fab_box,3, Chosen_Arena);
        FArrayBox rain_num_tmp_fab(fab_box,1, Chosen_Arena);

        FArrayBox mean_diameter_fab(fab_box,2, Chosen_Arena);

        FArrayBox cloud_ice_vel_fab(fab_box,1, Chosen_Arena);
        FArrayBox cloud_flux_fab(bx_horiz,1, Chosen_Arena);
        FArrayBox dqice_fab(bx_horiz,1, Chosen_Arena);

        FArrayBox precip_flux_fab(bx_horiz,3, Chosen_Arena);

        auto const& layer_depth_arr = layer_depth_fab.array();
        auto const& density_factor_arr = density_factor_fab.array();
        auto const& ice_num_view = ice_num_fab.array();
        auto const& invslopec_arr = invslopec_fab.array();
        auto const& invslopec2_arr = invslopec2_fab.array();
        auto const& invslopec3_arr = invslopec3_fab.array();
        auto const& invslope_arr = invslope_fab.array();
        auto const& invslopeb_arr = invslopeb_fab.array();
        auto const& invslope2_arr = invslope2_fab.array();
        auto const& invslope3_arr = invslope3_fab.array();
        auto const& term_vel_arr = term_vel_fab.array();
        auto const& term_vel_num_arr = term_vel_num_fab.array();
        auto const& venting_factor_arr = venting_factor_fab.array();
        auto const& substep_arr = substep_fab.array();
        auto const& cell_substeps_arr = cell_substeps_fab.array();
        auto const& snow_frac_arr = snow_frac_fab.array();
        auto const& moist_heat_cap_arr = moist_heat_cap_fab.array();
        auto const& latent_heat_arr = latent_fab.array();
        auto const& qsat_water_arr = qsat_water_fab.array();
        auto const& qsat_ice_arr = qsat_ice_fab.array();
        auto const& rh_water_arr = rh_water_fab.array();
        auto const& rh_ice_arr = rh_ice_fab.array();
        auto const& autoconv_threshold_arr = autoconv_threshold_fab.array();
        auto const& sediment_cell_slots_arr = sediment_cell_slots_fab.array();
        auto const& sediment_node_slots_arr = sediment_node_slots_fab.array();
        auto const& rate_autoconv_arr = rate_autoconv_fab.array();
        auto const& rate_cloud_rain_accr_arr = rate_cloud_rain_accr_fab.array();
        auto const& rate_rain_evap_arr = rate_rain_evap_fab.array();
        auto const& rate_ice_dep_arr = rate_ice_dep_fab.array();
        auto const& rate_snow_dep_arr = rate_snow_dep_fab.array();
        auto const& rate_graupel_dep_arr = rate_graupel_dep_fab.array();
        auto const& rate_ice_gen_arr = rate_ice_gen_fab.array();
        auto const& rate_snow_autoconv_arr = rate_snow_autoconv_fab.array();
        auto const& rate_graupel_autoconv_arr = rate_graupel_autoconv_fab.array();
        auto const& rate_cloud_activation_arr = rate_cloud_activation_fab.array();
        auto const& rate_cloud_cond_arr = rate_cloud_cond_fab.array();
        auto const& rate_rain_ice_accr_arr = rate_rain_ice_accr_fab.array();
        auto const& rate_ice_rain_accr_arr = rate_ice_rain_accr_fab.array();
        auto const& numrate_ice_rain_accr_arr = numrate_ice_rain_accr_fab.array();
        auto const& rate_snow_ice_accr_arr = rate_snow_ice_accr_fab.array();
        auto const& rate_graupel_ice_accr_arr = rate_graupel_ice_accr_fab.array();
        auto const& rate_snow_cloud_accr_arr = rate_snow_cloud_accr_fab.array();
        auto const& numrate_snow_cloud_accr_arr = numrate_snow_cloud_accr_fab.array();
        auto const& rate_graupel_cloud_accr_arr = rate_graupel_cloud_accr_fab.array();
        auto const& numrate_graupel_cloud_accr_arr = numrate_graupel_cloud_accr_fab.array();
        auto const& rate_frozen_cloud_accr_arr = rate_frozen_cloud_accr_fab.array();
        auto const& numrate_frozen_cloud_accr_arr = numrate_frozen_cloud_accr_fab.array();
        auto const& rate_rain_snow_accr_arr = rate_rain_snow_accr_fab.array();
        auto const& rate_snow_rain_accr_arr = rate_snow_rain_accr_fab.array();
        auto const& numrate_snow_rain_accr_arr = numrate_snow_rain_accr_fab.array();
        auto const& rate_graupel_rain_accr_arr = rate_graupel_rain_accr_fab.array();
        auto const& numrate_graupel_rain_accr_arr = numrate_graupel_rain_accr_fab.array();
        auto const& rate_graupel_snow_accr_arr = rate_graupel_snow_accr_fab.array();
        auto const& rate_snow_melt_arr = rate_snow_melt_fab.array();
        auto const& numrate_snow_melt_arr = numrate_snow_melt_fab.array();
        auto const& rate_graupel_melt_arr = rate_graupel_melt_fab.array();
        auto const& numrate_graupel_melt_arr = numrate_graupel_melt_fab.array();
        auto const& rate_snow_evap_arr = rate_snow_evap_fab.array();
        auto const& rate_graupel_evap_arr = rate_graupel_evap_fab.array();
        auto const& numrate_cloud_autoconv_arr = numrate_cloud_autoconv_fab.array();
        auto const& numrate_cloud_accr_arr = numrate_cloud_accr_fab.array();
        auto const& numrate_rain_autoconv_arr = numrate_rain_autoconv_fab.array();
        auto const& numrate_rain_accr_arr = numrate_rain_accr_fab.array();
        auto const& numrate_rain_evap_arr = numrate_rain_evap_fab.array();
        auto const& numrate_cloud_activation_arr = numrate_cloud_activation_fab.array();
        auto const& activation_ratio_arr = activation_ratio_fab.array();
        auto const& activation_fraction_arr = activation_fraction_fab.array();
        auto const& activation_raw_arr = activation_raw_fab.array();
        auto const& activation_limit_arr = activation_limit_fab.array();
        auto const& numrate_collect_cloud_arr = numrate_collect_cloud_fab.array();
        auto const& numrate_collect_rain_arr = numrate_collect_rain_fab.array();
        auto const& hydro_tmp_arr = hydro_tmp_fab.array();
        auto const& rain_num_tmp_arr = rain_num_tmp_fab.array();
        auto const& mean_diameter_arr = mean_diameter_fab.array();

        auto const& cloud_ice_vel_arr = cloud_ice_vel_fab.array();
        auto const& cloud_flux_arr = cloud_flux_fab.array();
        auto const& settling_flux_arr = precip_flux_fab.array();
        auto const& dqice_arr = dqice_fab.array();

        ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            layer_depth_arr(i,j,k) = (z_field_view) ? Real(0.25) * ( (z_field_view(i  ,j  ,k+1) - z_field_view(i  ,j  ,k))
                                                     + (z_field_view(i+1,j  ,k+1) - z_field_view(i+1,j  ,k))
                                                     + (z_field_view(i  ,j+1,k+1) - z_field_view(i  ,j+1,k))
                                                     + (z_field_view(i+1,j+1,k+1) - z_field_view(i+1,j+1,k)) ) : level_spacing;
            cond_water_view(i,j,k) = amrex::max(cond_water_view(i,j,k), Real(0.0));
            mix_ratio_arr(i,j,k) = amrex::max(mix_ratio_arr(i,j,k), Real(0.0));
            ice_mixratio_arr(i,j,k) = amrex::max(ice_mixratio_arr(i,j,k), Real(0.0));
            snow_view_qs(i,j,k) = amrex::max(snow_view_qs(i,j,k), Real(0.0));
            qg_view(i,j,k) = amrex::max(qg_view(i,j,k), Real(0.0));

            cloud_num_arr(i,j,k) = amrex::max(cloud_num_arr(i,j,k), Real(0.0));
            rain_num_arr(i,j,k) = amrex::max(rain_num_arr(i,j,k), Real(0.0));
            aerosol_num_arr(i,j,k) = amrex::min(amrex::max(aerosol_num_arr(i,j,k), twomoment_literal(1.0e8)),
                                       twomoment_literal(2.0e10));
        });

        const Real latent_slope_loc = m_latent_slope;
        ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            moist_heat_cap_arr(i,j,k) = wdm6_moist_heat_cap(Real(cpd), Real(cpv), Real(wdm_qfloor), vapor_arr(i,j,k));
            latent_heat_arr(i,j,k) = wdm6_latent_heat_calc(Real(lat_vap_k), latent_slope_loc, Real(t0c), tstar_view(i,j,k));
        });

        const int micro_loops = std::max(
            static_cast<int>(std::round(advance_timestep / Real(120.0))), 1);
        const Real micro_loop_timestep = advance_timestep / static_cast<Real>(micro_loops);

        const Real qc_threshold0_loc = m_qc_ref;
        const Real qc_threshold1_loc = m_qc_threshold1;
        const Real autoconv_coef_loc = m_autoconv_coef;
        const Real cloud_drop_coef_loc = m_cloud_drop_coef;
        const Real rain_drop_coef_loc = m_rain_drop_coef;
        const Real rain_vel_coef_loc = m_fallvel_r;
        const Real rain_vel_num_coef_loc = m_rain_vel_num_coef;
        const Real snow_vel_coef_loc = m_fallvel_s;
        const Real graupel_vel_coef_loc = m_fallvel_g;
        const Real vexpg_loc = m_vexpg;
        const Real snow_intercept_coef_loc = m_pi_dens_n0s;
        const Real graupel_intercept_coef_loc = m_graupel_intercept_coef;
        const Real invslopermax_loc = m_invslopermax;
        const Real invsloperbmax_loc = m_invsloperbmax;
        const Real invsloper2max_loc = m_invsloper2max;
        const Real invsloper3max_loc = m_invsloper3max;
        const Real invslopesmax_loc = m_invslopesmax;
        const Real invslopesbmax_loc = m_invslopesbmax;
        const Real invslopes2max_loc = m_invslopes2max;
        const Real invslopes3max_loc = m_invslopes3max;
        const Real invslopegmax_loc = m_invslopegmax;
        const Real invslopegbmax_loc = m_invslopegbmax;
        const Real invslopeg2max_loc = m_invslopeg2max;
        const Real invslopeg3max_loc = m_invslopeg3max;
        const Real invslopecmax_loc = m_invslopecmax;
        const Real invslopec2max_loc = m_invslopec2max;
        const Real invslopec3max_loc = m_invslopec3max;
        const Real pcoefs1_loc = m_pcoefs1;
        const Real pcoefs2_loc = m_pcoefs2;
        const Real pcoefg1_loc = m_pcoefg1;
        const Real pcoefg2_loc = m_pcoefg2;
        const Real pcoefr1_loc = m_pcoefr1;
        const Real pcoefr2_loc = m_pcoefr2;
        const Real graupel_intercept_loc = m_intercept_g;
        const Real circle_ratio_wdm6 = m_circle_ratio_wdm6;
        const Real accretion_coef_c_loc = m_accretion_coef_c;
        const Real accretion_coef_g_loc = m_accretion_coef_g;
        const Real rain_gamma4_loc = m_rain_gamma4;
        const Real rain_gamma7_loc = m_rain_gamma7;
        constexpr Real freeze_coef1_loc = frz_coef1;
        constexpr Real freeze_coef2_loc = frz_coef2;
        const int debug_col_k = klo;

        if (m_land_mask != nullptr) {
            auto const& land_cell_mask_arr = m_land_mask->const_array(mfi);
            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                autoconv_threshold_arr(i,j,k) = (land_cell_mask_arr(i,j,0) == 0) ? qc_threshold0_loc : qc_threshold1_loc;
            });
        } else {
            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                autoconv_threshold_arr(i,j,k) = qc_threshold1_loc;
            });
        }

        const auto precip_inflow_view = (m_sedimentation_inflow) ? m_sedimentation_inflow->const_array(mfi)
                                               : Array4<const Real>{};
        const Real inflow_fraction = Real(1) / static_cast<Real>(micro_loops);

        for (int loop = 0; loop < micro_loops; ++loop) {
            if (precip_inflow_view) {
                ParallelFor(bx_horiz, [=] AMREX_GPU_DEVICE (int i, int j, int) {
                    if (precip_inflow_view(i,j,khi+1,DBLMOM6Sed::NumComps) < Real(0.5)) { return; }
                    const Real fac = inflow_fraction / (air_rho_arr(i,j,khi) * layer_depth_arr(i,j,khi));
                    ice_mixratio_arr(i,j,khi) += precip_inflow_view(i,j,khi+1,DBLMOM6Sed::qi) * fac;
                    mix_ratio_arr(i,j,khi) += precip_inflow_view(i,j,khi+1,DBLMOM6Sed::qr) * fac;
                    snow_view_qs(i,j,khi) += precip_inflow_view(i,j,khi+1,DBLMOM6Sed::qs) * fac;
                    qg_view(i,j,khi) += precip_inflow_view(i,j,khi+1,DBLMOM6Sed::qg) * fac;
                    rain_num_arr(i,j,khi) += precip_inflow_view(i,j,khi+1,DBLMOM6Sed::nr) * inflow_fraction
                                     / layer_depth_arr(i,j,khi);
                    for (int n = 0; n < DBLMOM6Sed::NumComps; ++n) {
                        sed_down_arr(i,j,khi+1,n) += precip_inflow_view(i,j,khi+1,n) * inflow_fraction;
                    }
                });
            }

            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                density_factor_arr(i,j,k) = std::sqrt(Real(surface_density) / air_rho_arr(i,j,k));
            });


            {
                const Real ttp = Real(t0c) + twomoment_literal(0.01);
                const Real latent_slope = Real(cpv) - Real(heat_cap_liquid);
                const Real xa = -latent_slope / Real(rv);
                const Real xb = xa + Real(lat_vap_k) / (Real(rv) * ttp);
                const Real latent_slope_ice = Real(cpv) - Real(heat_cap_ice);
                const Real xai = -latent_slope_ice / Real(rv);
                const Real xbi = xai + Real(xls) / (Real(rv) * ttp);


                ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    const Real tr = ttp / tstar_view(i,j,k);

                    Real qsw = use_common_sat
                        ? Real(100.0) * atmsim_satvp_water(tstar_view(i,j,k), saturation_formula)
                        : Real(triple_point_pressure) * std::exp(std::log(tr) * xa) * std::exp(xb * (Real(1.0) - tr));
                    qsw = amrex::min(qsw, twomoment_literal(0.99) * scalar_view_arr(i,j,k));
                    qsw = Real(ep2) * qsw / (scalar_view_arr(i,j,k) - qsw);
                    qsw = amrex::max(qsw, Real(wdm_qfloor));
                    qsat_water_arr(i,j,k) = qsw;
                    rh_water_arr(i,j,k) = amrex::max(vapor_arr(i,j,k) / qsw, Real(wdm_qfloor));

                    Real qsi = use_common_sat
                        ? Real(100.0) * atmsim_satvp_mixed(tstar_view(i,j,k), saturation_formula)
                        : (tstar_view(i,j,k) < ttp)
                        ? Real(triple_point_pressure) * std::exp(std::log(tr) * xai) * std::exp(xbi * (Real(1.0) - tr))
                        : Real(triple_point_pressure) * std::exp(std::log(tr) * xa) * std::exp(xb * (Real(1.0) - tr));
                    qsi = amrex::min(qsi, twomoment_literal(0.99) * scalar_view_arr(i,j,k));
                    qsi = Real(ep2) * qsi / (scalar_view_arr(i,j,k) - qsi);
                    qsi = amrex::max(qsi, Real(wdm_qfloor));
                    qsat_ice_arr(i,j,k) = qsi;
                    rh_ice_arr(i,j,k) = amrex::max(vapor_arr(i,j,k) / qsi, Real(wdm_qfloor));
                });
            }



            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                rate_autoconv_arr(i,j,k) = Real(0.0);
                rate_cloud_rain_accr_arr(i,j,k) = Real(0.0);
                rate_rain_evap_arr(i,j,k) = Real(0.0);
                rate_ice_dep_arr(i,j,k) = Real(0.0);
                rate_snow_dep_arr(i,j,k) = Real(0.0);
                rate_graupel_dep_arr(i,j,k) = Real(0.0);
                rate_ice_gen_arr(i,j,k) = Real(0.0);
                rate_snow_autoconv_arr(i,j,k) = Real(0.0);
                rate_graupel_autoconv_arr(i,j,k) = Real(0.0);
                rate_cloud_activation_arr(i,j,k) = Real(0.0);
                rate_cloud_cond_arr(i,j,k) = Real(0.0);
                rate_rain_ice_accr_arr(i,j,k) = Real(0.0);
                rate_ice_rain_accr_arr(i,j,k) = Real(0.0);
                numrate_ice_rain_accr_arr(i,j,k) = Real(0.0);
                rate_snow_ice_accr_arr(i,j,k) = Real(0.0);
                rate_graupel_ice_accr_arr(i,j,k) = Real(0.0);
                rate_snow_cloud_accr_arr(i,j,k) = Real(0.0);
                numrate_snow_cloud_accr_arr(i,j,k) = Real(0.0);
                rate_graupel_cloud_accr_arr(i,j,k) = Real(0.0);
                numrate_graupel_cloud_accr_arr(i,j,k) = Real(0.0);
                rate_frozen_cloud_accr_arr(i,j,k) = Real(0.0);
                numrate_frozen_cloud_accr_arr(i,j,k) = Real(0.0);
                rate_rain_snow_accr_arr(i,j,k) = Real(0.0);
                rate_snow_rain_accr_arr(i,j,k) = Real(0.0);
                numrate_snow_rain_accr_arr(i,j,k) = Real(0.0);
                rate_graupel_rain_accr_arr(i,j,k) = Real(0.0);
                numrate_graupel_rain_accr_arr(i,j,k) = Real(0.0);
                rate_graupel_snow_accr_arr(i,j,k) = Real(0.0);
                rate_snow_melt_arr(i,j,k) = Real(0.0);
                numrate_snow_melt_arr(i,j,k) = Real(0.0);
                rate_graupel_melt_arr(i,j,k) = Real(0.0);
                numrate_graupel_melt_arr(i,j,k) = Real(0.0);
                rate_snow_evap_arr(i,j,k) = Real(0.0);
                rate_graupel_evap_arr(i,j,k) = Real(0.0);
                numrate_cloud_autoconv_arr(i,j,k) = Real(0.0);
                numrate_cloud_accr_arr(i,j,k) = Real(0.0);
                numrate_rain_autoconv_arr(i,j,k) = Real(0.0);
                numrate_rain_accr_arr(i,j,k) = Real(0.0);
                numrate_rain_evap_arr(i,j,k) = Real(0.0);
                numrate_cloud_activation_arr(i,j,k) = Real(0.0);
                activation_ratio_arr(i,j,k) = Real(0.0);
                activation_fraction_arr(i,j,k) = Real(0.0);
                activation_raw_arr(i,j,k) = Real(0.0);
                activation_limit_arr(i,j,k) = Real(0.0);
                numrate_collect_cloud_arr(i,j,k) = Real(0.0);
                numrate_collect_rain_arr(i,j,k) = Real(0.0);
            });


            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                if (cond_water_view(i,j,k) <= Real(wdm_qfloor) || cloud_num_arr(i,j,k) <= Real(1.e1)) {
                    invslopec_arr(i,j,k)  = invslopecmax_loc;
                    invslopec2_arr(i,j,k) = invslopec2max_loc;
                    invslopec3_arr(i,j,k) = invslopec3max_loc;
                } else {
                    invslopec_arr(i,j,k) = wdm6_invslopec_exact(cond_water_view(i,j,k), air_rho_arr(i,j,k),
                                                            cloud_num_arr(i,j,k), cloud_drop_coef_loc);
                    invslopec2_arr(i,j,k) = invslopec_arr(i,j,k) * invslopec_arr(i,j,k);
                    invslopec3_arr(i,j,k) = invslopec2_arr(i,j,k) * invslopec_arr(i,j,k);
                }
                ice_num_view(i,j,k) = bulk_ice_number(ice_mixratio_arr(i,j,k), air_rho_arr(i,j,k), Real(wdm_qfloor));
            });


            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                Real rain_invslope, rain_invslopeb, rain_invslope2, rain_invslope3, rain_term_vel, rain_term_vel_num;
                Real snow_invslope, snow_invslopeb, snow_invslope2, snow_invslope3, snow_term_vel, snow_intercept_factor_loc;
                Real graup_invslope, graup_invslopeb, graup_invslope2, graup_invslope3, graupel_term_vel;

                wdm6_rain_cell_slopes(mix_ratio_arr(i,j,k), rain_num_arr(i,j,k), air_rho_arr(i,j,k), density_factor_arr(i,j,k),
                                     Real(min_hydro_mixing), Real(rain_num_min),
                                     invslopermax_loc, invsloperbmax_loc, invsloper2max_loc, invsloper3max_loc,
                                     Real(vexpr), rain_vel_coef_loc, rain_vel_num_coef_loc, rain_drop_coef_loc,
                                     rain_invslope, rain_invslopeb, rain_invslope2, rain_invslope3,
                                     rain_term_vel, rain_term_vel_num);
                wdm6_snow_cell_slopes(snow_view_qs(i,j,k), air_rho_arr(i,j,k), density_factor_arr(i,j,k), tstar_view(i,j,k),
                                     snow_intercept_coef_loc, Real(snow_alpha), Real(snow_intercept_max), Real(n0s),
                                     wdm6_freezing_temp, Real(min_hydro_mixing),
                                     invslopesmax_loc, invslopesbmax_loc, invslopes2max_loc, invslopes3max_loc,
                                     Real(vexps), snow_vel_coef_loc,
                                     snow_invslope, snow_invslopeb, snow_invslope2, snow_invslope3, snow_term_vel,
                                     snow_intercept_factor_loc);
                wdm6_graupel_cell_slopes(qg_view(i,j,k), air_rho_arr(i,j,k), density_factor_arr(i,j,k),
                                      graupel_intercept_coef_loc, Real(min_hydro_mixing),
                                      invslopegmax_loc, invslopegbmax_loc, invslopeg2max_loc, invslopeg3max_loc,
                                      vexpg_loc, graupel_vel_coef_loc,
                                      graup_invslope, graup_invslopeb, graup_invslope2, graup_invslope3, graupel_term_vel);

                wdm6_store_by_species(invslope_arr, i, j, k, rain_invslope, snow_invslope, graup_invslope);
                wdm6_store_by_species(invslopeb_arr, i, j, k, rain_invslopeb, snow_invslopeb, graup_invslopeb);
                wdm6_store_by_species(invslope2_arr, i, j, k, rain_invslope2, snow_invslope2, graup_invslope2);
                wdm6_store_by_species(invslope3_arr, i, j, k, rain_invslope3, snow_invslope3, graup_invslope3);
                wdm6_store_by_species(term_vel_arr, i, j, k, rain_term_vel, snow_term_vel, graupel_term_vel);
                term_vel_num_arr(i,j,k) = rain_term_vel_num;
            });

            ParallelFor(bx_horiz, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                substep_arr(i,j,k) = 1;
                cell_substeps_arr(i,j,k) = 1;
                snow_frac_arr(i,j,k) = Real(0.0);
                settling_flux_arr(i,j,k,0) = Real(0.0);
                settling_flux_arr(i,j,k,1) = Real(0.0);
                settling_flux_arr(i,j,k,2) = Real(0.0);
            });
            ParallelFor(bx_horiz, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                int substep_loc = 1;
                int cell_substeps_loc = 1;
                for (int kk = khi; kk >= klo; --kk) {
                    term_vel_arr(i,j,kk,0) = term_vel_arr(i,j,kk,0) / layer_depth_arr(i,j,kk);
                    term_vel_num_arr(i,j,kk) = term_vel_num_arr(i,j,kk) / layer_depth_arr(i,j,kk);
                    const Real cfl_number = amrex::max(term_vel_arr(i,j,kk,0), term_vel_num_arr(i,j,kk)) * micro_loop_timestep;
                    cell_substeps_loc = amrex::max(static_cast<int>(std::floor(cfl_number)) + 1, 1);
                    if (cell_substeps_loc >= substep_loc) {
                        substep_loc = cell_substeps_loc;
                    }
                }
                substep_arr(i,j,k) = substep_loc;
                cell_substeps_arr(i,j,k) = cell_substeps_loc;
            });
            ReduceOps<ReduceOpMax> reduce_op;
            ReduceData<int> reduce_data(reduce_op);
            reduce_op.eval(bx_horiz, reduce_data,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) -> GpuTuple<int> {
                return {substep_arr(i,j,k)};
            });
            int substep_max = amrex::get<0>(reduce_data.value());
            amrex::ignore_unused(substep_max);

            ParallelFor(bx_horiz, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                amrex::ignore_unused(k);
                const int column_substeps = substep_arr(i,j,klo);

                settling_add_column_sums(sed_down_arr, DBLMOM6Sed::qr, i, j, klo, khi, Real(1.0),
                    [&](int kk) { return air_rho_arr(i,j,kk) * mix_ratio_arr(i,j,kk) * layer_depth_arr(i,j,kk); });
                settling_add_column_sums(sed_down_arr, DBLMOM6Sed::nr, i, j, klo, khi, Real(1.0),
                    [&](int kk) { return rain_num_arr(i,j,kk) * layer_depth_arr(i,j,kk); });

                for (int n = 1; n <= substep_max; ++n) {
                    if (n > column_substeps) {
                        continue;
                    }

                    const int k_col_head = khi;
                    const Real top_flux_rain_mass = air_rho_arr(i,j,k_col_head) * mix_ratio_arr(i,j,k_col_head)
                                           * term_vel_arr(i,j,k_col_head,0) / static_cast<Real>(column_substeps);
                    const Real top_flux_rain_num = rain_num_arr(i,j,k_col_head)
                                           * term_vel_num_arr(i,j,k_col_head) / static_cast<Real>(column_substeps);
                    if (k_col_head == klo) { settling_flux_arr(i,j,klo,0) += top_flux_rain_mass; }

                    mix_ratio_arr(i,j,k_col_head) = amrex::max(
                        mix_ratio_arr(i,j,k_col_head) - top_flux_rain_mass * micro_loop_timestep / air_rho_arr(i,j,k_col_head),
                        Real(0.0));
                    rain_num_arr(i,j,k_col_head) = amrex::max(
                        rain_num_arr(i,j,k_col_head) - top_flux_rain_num * micro_loop_timestep,
                        Real(0.0));

                    Real flux_rain_mass_above = top_flux_rain_mass;
                    Real flux_rain_num_above = top_flux_rain_num;
                    for (int kk = khi - 1; kk >= klo; --kk) {
                        const Real flux_rain_mass = air_rho_arr(i,j,kk) * mix_ratio_arr(i,j,kk)
                                           * term_vel_arr(i,j,kk,0) / static_cast<Real>(column_substeps);
                        const Real flux_rain_num = rain_num_arr(i,j,kk)
                                           * term_vel_num_arr(i,j,kk) / static_cast<Real>(column_substeps);
                        if (kk == klo) { settling_flux_arr(i,j,klo,0) += flux_rain_mass; }

                        const Real dqrain_self = amrex::min(
                            flux_rain_mass * micro_loop_timestep / air_rho_arr(i,j,kk),
                            mix_ratio_arr(i,j,kk));
                        const Real dqrain_from_above = amrex::min(
                            flux_rain_mass_above * layer_depth_arr(i,j,kk+1) / layer_depth_arr(i,j,kk)
                                * micro_loop_timestep / air_rho_arr(i,j,kk),
                            mix_ratio_arr(i,j,kk+1));
                        const Real dnrain_self = amrex::min(
                            flux_rain_num * micro_loop_timestep,
                            rain_num_arr(i,j,kk));
                        const Real dnrain_from_above = amrex::min(
                            flux_rain_num_above * layer_depth_arr(i,j,kk+1) / layer_depth_arr(i,j,kk)
                                * micro_loop_timestep,
                            rain_num_arr(i,j,kk+1));

                        mix_ratio_arr(i,j,kk) = amrex::max(
                            mix_ratio_arr(i,j,kk) - dqrain_self + dqrain_from_above,
                            Real(0.0));
                        rain_num_arr(i,j,kk) = amrex::max(
                            rain_num_arr(i,j,kk) - dnrain_self + dnrain_from_above,
                            Real(0.0));

                        flux_rain_mass_above = flux_rain_mass;
                        flux_rain_num_above = flux_rain_num;
                    }

                    for (int kk = klo; kk <= khi; ++kk) {
                        Real rain_invslope, rain_invslopeb, rain_invslope2, rain_invslope3;
                        Real rain_term_vel, rain_term_vel_num;
                        wdm6_rain_cell_slopes(
                            mix_ratio_arr(i,j,kk), rain_num_arr(i,j,kk),
                            air_rho_arr(i,j,kk), density_factor_arr(i,j,kk),
                            Real(min_hydro_mixing), Real(rain_num_min),
                            invslopermax_loc, invsloperbmax_loc,
                            invsloper2max_loc, invsloper3max_loc,
                            Real(vexpr), rain_vel_coef_loc, rain_vel_num_coef_loc, rain_drop_coef_loc,
                            rain_invslope, rain_invslopeb, rain_invslope2, rain_invslope3,
                            rain_term_vel, rain_term_vel_num);
                        invslope_arr(i,j,kk,0) = rain_invslope;
                        invslopeb_arr(i,j,kk,0) = rain_invslopeb;
                        invslope2_arr(i,j,kk,0) = rain_invslope2;
                        invslope3_arr(i,j,kk,0) = rain_invslope3;
                        term_vel_arr(i,j,kk,0) = rain_term_vel / layer_depth_arr(i,j,kk);
                        term_vel_num_arr(i,j,kk) = rain_term_vel_num / layer_depth_arr(i,j,kk);
                    }
                }

                settling_add_column_sums(sed_down_arr, DBLMOM6Sed::qr, i, j, klo, khi, Real(-1.0),
                    [&](int kk) { return air_rho_arr(i,j,kk) * mix_ratio_arr(i,j,kk) * layer_depth_arr(i,j,kk); });
                settling_add_column_sums(sed_down_arr, DBLMOM6Sed::nr, i, j, klo, khi, Real(-1.0),
                    [&](int kk) { return rain_num_arr(i,j,kk) * layer_depth_arr(i,j,kk); });
            });


            ParallelFor(bx_horiz, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                amrex::ignore_unused(k);
                const int km = khi - klo + 1;
                auto layer_depth_col = [&](int kk) -> amrex::Real& {
                    return sediment_cell_slots_arr(i, j, klo + kk, WDM6SedimentCellSlots::dz);
                };
                auto column_air_density = [&](int kk) -> amrex::Real& {
                    return sediment_cell_slots_arr(i, j, klo + kk, WDM6SedimentCellSlots::den);
                };
                auto density_factor_col = [&](int kk) -> amrex::Real& {
                    return sediment_cell_slots_arr(i, j, klo + kk, WDM6SedimentCellSlots::density_factor);
                };
                auto col_tk_fn = [&](int kk) -> amrex::Real& {
                    return sediment_cell_slots_arr(i, j, klo + kk, WDM6SedimentCellSlots::tk);
                };
                auto column_work = [&](int kk) -> amrex::Real& {
                    return sediment_cell_slots_arr(i, j, klo + kk, WDM6SedimentCellSlots::column_work);
                };
                auto rhoq_col = [&](int kk) -> amrex::Real& {
                    return sediment_cell_slots_arr(i, j, klo + kk, WDM6SedimentCellSlots::rhoq_col);
                };
                auto rhoq2_col = [&](int kk) -> amrex::Real& {
                    return sediment_cell_slots_arr(i, j, klo + kk, WDM6SedimentCellSlots::rhoq2_col);
                };
                for (int kk = 0; kk < km; ++kk) {
                    const int k3 = klo + kk;
                    layer_depth_col(kk) = layer_depth_arr(i,j,k3);
                    column_air_density(kk) = air_rho_arr(i,j,k3);
                    density_factor_col(kk) = density_factor_arr(i,j,k3);
                    col_tk_fn(kk) = tstar_view(i,j,k3);
                    rhoq_col(kk) = column_air_density(kk) * snow_view_qs(i,j,k3);
                    rhoq2_col(kk) = column_air_density(kk) * qg_view(i,j,k3);
                    const Real qcol_total = amrex::max(snow_view_qs(i,j,k3) + qg_view(i,j,k3), twomoment_literal(1.0e-15));
                    column_work(kk) = (qcol_total > twomoment_literal(1.0e-15))
                        ? (term_vel_arr(i,j,k3,1) * snow_view_qs(i,j,k3) + term_vel_arr(i,j,k3,2) * qg_view(i,j,k3)) / qcol_total
                        : Real(0.0);
                }

                settling_add_column_sums(sed_down_arr, DBLMOM6Sed::qs, i, j, klo, khi, Real(1.0),
                    [&](int kk) { return air_rho_arr(i,j,kk) * snow_view_qs(i,j,kk) * layer_depth_arr(i,j,kk); });
                settling_add_column_sums(sed_down_arr, DBLMOM6Sed::qg, i, j, klo, khi, Real(1.0),
                    [&](int kk) { return air_rho_arr(i,j,kk) * qg_view(i,j,kk) * layer_depth_arr(i,j,kk); });

                Real dqprec2 = Real(0.0);
                Real dqprec3 = Real(0.0);
                wdm6_column_sediment_step(
                    km, &dqprec2, &dqprec3, micro_loop_timestep, 1,
                    snow_intercept_coef_loc, graupel_intercept_coef_loc, Real(min_hydro_mixing), Real(snow_alpha), Real(snow_intercept_max), Real(n0s), wdm6_freezing_temp,
                    invslopesmax_loc, invslopesbmax_loc, invslopes2max_loc, invslopes3max_loc, Real(vexps), snow_vel_coef_loc,
                    invslopegmax_loc, invslopegbmax_loc, invslopeg2max_loc, invslopeg3max_loc, vexpg_loc, graupel_vel_coef_loc,
                    sediment_cell_slots_arr, sediment_node_slots_arr, i, j, klo);

                for (int kk = 0; kk < km; ++kk) {
                    const int k3 = klo + kk;
                    snow_view_qs(i,j,k3) = amrex::max(rhoq_col(kk) / column_air_density(kk), Real(0.0));
                    qg_view(i,j,k3) = amrex::max(rhoq2_col(kk) / column_air_density(kk), Real(0.0));
                }
                settling_add_column_sums(sed_down_arr, DBLMOM6Sed::qs, i, j, klo, khi, Real(-1.0),
                    [&](int kk) { return air_rho_arr(i,j,kk) * snow_view_qs(i,j,kk) * layer_depth_arr(i,j,kk); });
                settling_add_column_sums(sed_down_arr, DBLMOM6Sed::qg, i, j, klo, khi, Real(-1.0),
                    [&](int kk) { return air_rho_arr(i,j,kk) * qg_view(i,j,kk) * layer_depth_arr(i,j,kk); });

                settling_flux_arr(i,j,klo,1) = dqprec2 / layer_depth_col(0) / micro_loop_timestep;
                settling_flux_arr(i,j,klo,2) = dqprec3 / layer_depth_col(0) / micro_loop_timestep;
            });



            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                hydro_tmp_arr(i,j,k,0) = mix_ratio_arr(i,j,k);
                hydro_tmp_arr(i,j,k,1) = snow_view_qs(i,j,k);
                hydro_tmp_arr(i,j,k,2) = qg_view(i,j,k);
                rain_num_tmp_arr(i,j,k)   = rain_num_arr(i,j,k);
            });

            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                Real rain_invslope, rain_invslopeb, rain_invslope2, rain_invslope3, rain_term_vel, rain_term_vel_num;
                Real snow_invslope, snow_invslopeb, snow_invslope2, snow_invslope3, snow_term_vel, snow_intercept_factor_loc;
                Real graup_invslope, graup_invslopeb, graup_invslope2, graup_invslope3, graupel_term_vel;

                wdm6_rain_cell_slopes(hydro_tmp_arr(i,j,k,0), rain_num_tmp_arr(i,j,k), air_rho_arr(i,j,k), density_factor_arr(i,j,k),
                                     Real(min_hydro_mixing), Real(rain_num_min),
                                     invslopermax_loc, invsloperbmax_loc, invsloper2max_loc, invsloper3max_loc,
                                     Real(vexpr), rain_vel_coef_loc, rain_vel_num_coef_loc, rain_drop_coef_loc,
                                     rain_invslope, rain_invslopeb, rain_invslope2, rain_invslope3,
                                     rain_term_vel, rain_term_vel_num);
                wdm6_snow_cell_slopes(hydro_tmp_arr(i,j,k,1), air_rho_arr(i,j,k), density_factor_arr(i,j,k), tstar_view(i,j,k),
                                     snow_intercept_coef_loc, Real(snow_alpha), Real(snow_intercept_max), Real(n0s),
                                     wdm6_freezing_temp, Real(min_hydro_mixing),
                                     invslopesmax_loc, invslopesbmax_loc, invslopes2max_loc, invslopes3max_loc,
                                     Real(vexps), snow_vel_coef_loc,
                                     snow_invslope, snow_invslopeb, snow_invslope2, snow_invslope3, snow_term_vel,
                                     snow_intercept_factor_loc);
                wdm6_graupel_cell_slopes(hydro_tmp_arr(i,j,k,2), air_rho_arr(i,j,k), density_factor_arr(i,j,k),
                                      graupel_intercept_coef_loc, Real(min_hydro_mixing),
                                      invslopegmax_loc, invslopegbmax_loc, invslopeg2max_loc, invslopeg3max_loc,
                                      vexpg_loc, graupel_vel_coef_loc,
                                      graup_invslope, graup_invslopeb, graup_invslope2, graup_invslope3, graupel_term_vel);

                wdm6_store_by_species(invslope_arr, i, j, k, rain_invslope, snow_invslope, graup_invslope);
                wdm6_store_by_species(invslopeb_arr, i, j, k, rain_invslopeb, snow_invslopeb, graup_invslopeb);
                wdm6_store_by_species(invslope2_arr, i, j, k, rain_invslope2, snow_invslope2, graup_invslope2);
                wdm6_store_by_species(invslope3_arr, i, j, k, rain_invslope3, snow_invslope3, graup_invslope3);
                wdm6_store_by_species(term_vel_arr, i, j, k, rain_term_vel, snow_term_vel, graupel_term_vel);
                term_vel_num_arr(i,j,k) = rain_term_vel_num;
            });



            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                if (tstar_view(i,j,k) <= t0c) { return; }

                const Real supercool = t0c - tstar_view(i,j,k);
                const Real snow_intercept_factor = amrex::max(
                    amrex::min(std::exp(Real(snow_alpha) * supercool),
                               Real(snow_intercept_max) / Real(n0s)),
                    Real(1.0));

                const Real xlf = lat_fus_k;
                const Real work2 = wdm6_venting_factor(scalar_view_arr(i,j,k), tstar_view(i,j,k),
                                                air_rho_arr(i,j,k), Real(surface_density));

                if (snow_view_qs(i,j,k) > Real(0.0)) {
                    const Real ventilation_term_s = invslope2_arr(i,j,k,1) *
                        std::sqrt(invslope_arr(i,j,k,1) * invslopeb_arr(i,j,k,1));

                    Real melt_snow = wdm6_air_conductivity(tstar_view(i,j,k), air_rho_arr(i,j,k)) / xlf *
                        (t0c - tstar_view(i,j,k)) * circle_ratio_wdm6 * Real(0.5) * snow_intercept_factor *
                        (pcoefs1_loc * invslope2_arr(i,j,k,1) +
                         pcoefs2_loc * work2 * ventilation_term_s) / air_rho_arr(i,j,k);

                    melt_snow = amrex::min(amrex::max(melt_snow * micro_loop_timestep, -snow_view_qs(i,j,k)),
                                       Real(0.0));

                    if (snow_view_qs(i,j,k) > Real(min_hydro_mixing)) {
                        const Real snow_slope_fac = invslope_arr(i,j,k,1) * Real(n0s) * snow_intercept_factor /
                                          snow_view_qs(i,j,k);
                        rain_num_arr(i,j,k) = amrex::max(rain_num_arr(i,j,k) - snow_slope_fac * melt_snow, Real(0.0));
                    }

                    snow_view_qs(i,j,k) += melt_snow;
                    mix_ratio_arr(i,j,k) -= melt_snow;
                    tstar_view(i,j,k) += xlf / moist_heat_cap_arr(i,j,k) * melt_snow;
                }

                if (qg_view(i,j,k) > Real(0.0)) {
                    const Real ventilation_term_g = invslope2_arr(i,j,k,2) *
                        std::sqrt(invslope_arr(i,j,k,2) * invslopeb_arr(i,j,k,2));

                    Real melt_graup = wdm6_air_conductivity(tstar_view(i,j,k), air_rho_arr(i,j,k)) / xlf *
                        (t0c - tstar_view(i,j,k)) *
                        (pcoefg1_loc * invslope2_arr(i,j,k,2) +
                         pcoefg2_loc * work2 * ventilation_term_g) / air_rho_arr(i,j,k);

                    melt_graup = amrex::min(amrex::max(melt_graup * micro_loop_timestep, -qg_view(i,j,k)),
                                       Real(0.0));

                    if (qg_view(i,j,k) > Real(min_hydro_mixing)) {
                        const Real gfac = invslope_arr(i,j,k,2) * graupel_intercept_loc /
                                          qg_view(i,j,k);
                        rain_num_arr(i,j,k) = amrex::max(rain_num_arr(i,j,k) - gfac * melt_graup, Real(0.0));
                    }

                    qg_view(i,j,k) += melt_graup;
                    mix_ratio_arr(i,j,k) -= melt_graup;
                    tstar_view(i,j,k) += xlf / moist_heat_cap_arr(i,j,k) * melt_graup;
                }
            });



            constexpr Real ice_diam_coef_loc = ice_diam_scale;
            constexpr Real ice_diam_max_loc = ice_diam_max;
            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                Real cloud_ice_vel = Real(0.0);
                if (ice_mixratio_arr(i,j,k) > Real(0.0)) {
                    const Real ice_num_safe = amrex::max(ice_num_view(i,j,k), Real(1.0e-30));
                    const Real xmi = air_rho_arr(i,j,k) * ice_mixratio_arr(i,j,k) / ice_num_safe;
                    const Real diameter = amrex::max(amrex::min(ice_diam_coef_loc * std::sqrt(xmi), ice_diam_max_loc),
                                                     twomoment_literal(1.0e-25));
                    cloud_ice_vel = twomoment_literal(1.49e4) * std::exp(std::log(diameter) * twomoment_literal(1.31));
                }
                cloud_ice_vel_arr(i,j,k) = cloud_ice_vel;
            });

            ParallelFor(bx_horiz, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                amrex::ignore_unused(k);
                const int km = khi - klo + 1;
                auto layer_depth_col = [&](int kk) -> amrex::Real& {
                    return sediment_cell_slots_arr(i, j, klo + kk, WDM6SedimentCellSlots::dz);
                };
                auto column_air_density = [&](int kk) -> amrex::Real& {
                    return sediment_cell_slots_arr(i, j, klo + kk, WDM6SedimentCellSlots::den);
                };
                auto density_factor_col = [&](int kk) -> amrex::Real& {
                    return sediment_cell_slots_arr(i, j, klo + kk, WDM6SedimentCellSlots::density_factor);
                };
                auto col_tk_fn = [&](int kk) -> amrex::Real& {
                    return sediment_cell_slots_arr(i, j, klo + kk, WDM6SedimentCellSlots::tk);
                };
                auto column_work = [&](int kk) -> amrex::Real& {
                    return sediment_cell_slots_arr(i, j, klo + kk, WDM6SedimentCellSlots::column_work);
                };
                auto rhoq_col = [&](int kk) -> amrex::Real& {
                    return sediment_cell_slots_arr(i, j, klo + kk, WDM6SedimentCellSlots::rhoq_col);
                };
                auto rhoq2_col = [&](int kk) -> amrex::Real& {
                    return sediment_cell_slots_arr(i, j, klo + kk, WDM6SedimentCellSlots::rhoq2_col);
                };

                for (int kk = 0; kk < km; ++kk) {
                    const int k3 = klo + kk;
                    layer_depth_col(kk) = layer_depth_arr(i,j,k3);
                    column_air_density(kk) = air_rho_arr(i,j,k3);
                    density_factor_col(kk) = density_factor_arr(i,j,k3);
                    col_tk_fn(kk) = tstar_view(i,j,k3);
                    column_work(kk) = cloud_ice_vel_arr(i,j,k3);
                    rhoq_col(kk) = column_air_density(kk) * ice_mixratio_arr(i,j,k3);
                    rhoq2_col(kk) = column_air_density(kk) * ice_mixratio_arr(i,j,k3);
                }

                settling_add_column_sums(sed_down_arr, DBLMOM6Sed::qi, i, j, klo, khi, Real(1.0),
                    [&](int kk) { return air_rho_arr(i,j,kk) * ice_mixratio_arr(i,j,kk) * layer_depth_arr(i,j,kk); });

                Real dqice_col = Real(0.0);
                Real dqice2_col = Real(0.0);

                wdm6_column_sediment_step(
                    km, &dqice_col, &dqice2_col, micro_loop_timestep, 0,
                    snow_intercept_coef_loc, graupel_intercept_coef_loc, Real(min_hydro_mixing), Real(snow_alpha), Real(snow_intercept_max), Real(n0s), wdm6_freezing_temp,
                    invslopesmax_loc, invslopesbmax_loc, invslopes2max_loc, invslopes3max_loc, Real(vexps), snow_vel_coef_loc,
                    invslopegmax_loc, invslopegbmax_loc, invslopeg2max_loc, invslopeg3max_loc, vexpg_loc, graupel_vel_coef_loc,
                    sediment_cell_slots_arr, sediment_node_slots_arr, i, j, klo);

                for (int kk = 0; kk < km; ++kk) {
                    const int k3 = klo + kk;
                    ice_mixratio_arr(i,j,k3) = amrex::max(rhoq_col(kk) / column_air_density(kk), Real(0.0));
                }
                settling_add_column_sums(sed_down_arr, DBLMOM6Sed::qi, i, j, klo, khi, Real(-1.0),
                    [&](int kk) { return air_rho_arr(i,j,kk) * ice_mixratio_arr(i,j,kk) * layer_depth_arr(i,j,kk); });

                cloud_flux_arr(i,j,klo) = dqice_col / layer_depth_col(0) / micro_loop_timestep;
                dqice_arr(i,j,klo) = dqice_col;
            });



            const bool touches_bottom = (klo == m_geom.Domain().smallEnd(2));
            ParallelFor(bx_horiz, [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept
            {
                if (!touches_bottom) { return; }

                const Real rain_flux = settling_flux_arr(i,j,klo,0);
                const Real snow_flux = settling_flux_arr(i,j,klo,1);
                const Real graupel_flux = settling_flux_arr(i,j,klo,2);
                const Real cloud_flux = cloud_flux_arr(i,j,klo);

                const Real flux_sum     = rain_flux + snow_flux + graupel_flux + cloud_flux;
                const Real flux_sum_snow_ice = snow_flux + cloud_flux;
                const Real flux_sum_graupel  = graupel_flux;

                const Real use_convective_scale = layer_depth_arr(i,j,klo) / Real(bulk_dens_water) * micro_loop_timestep * Real(1000.0);

                rain_src_view(i,j,klo)    += rain_flux * use_convective_scale;
                snow_src_view(i,j,klo)    += snow_flux * use_convective_scale;
                graupel_surface_arr(i,j,klo) += flux_sum_graupel * use_convective_scale;
                rainfall_arr(i,j,klo)  += flux_sum * use_convective_scale;

                if (flux_sum > Real(0.0)) {
                    snow_frac_arr(i,j,klo) = (flux_sum_snow_ice + flux_sum_graupel)
                                    / (flux_sum + twomoment_literal(1.0e-12));
                }
            });



            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                const Real supercool = t0c - tstar_view(i,j,k);
                Real xlf = xls - latent_heat_arr(i,j,k);
                if (supercool < Real(0.0)) xlf = lat_fus_k;

                if (supercool < Real(0.0) && ice_mixratio_arr(i,j,k) > Real(0.0)) {
                    const Real qim = ice_mixratio_arr(i,j,k);

                    cond_water_view(i,j,k)   += qim;
                    if (qim > Real(wdm_qfloor)) {
                        cloud_num_arr(i,j,k) += ice_num_view(i,j,k);
                    }
                    tstar_view(i,j,k)    -= xlf / moist_heat_cap_arr(i,j,k) * qim;
                    ice_mixratio_arr(i,j,k)    = Real(0.0);
                }





                if (supercool > Real(40.0) && cond_water_view(i,j,k) > Real(0.0)) {
                    const Real qc_before = cond_water_view(i,j,k);

                    ice_mixratio_arr(i,j,k) += qc_before;

                    if (cloud_num_arr(i,j,k) > Real(0.0)) {
                        cloud_num_arr(i,j,k) = Real(0.0);
                    }

                    tstar_view(i,j,k) += xlf / moist_heat_cap_arr(i,j,k) * qc_before;
                    cond_water_view(i,j,k) = Real(0.0);
                }




                if (supercool > Real(0.0) && cond_water_view(i,j,k) > Real(wdm_qfloor)) {
                    const Real supercool_clamp = amrex::min(supercool, Real(70.0));
                    const Real freeze_expo = std::exp(freeze_coef2_loc * supercool_clamp) - Real(1.0);

                    const Real rs3 = invslopec3_arr(i,j,k);

                    Real freeze_amt_cloud = circle_ratio_wdm6 * circle_ratio_wdm6 * freeze_coef1_loc * freeze_expo
                                 * liq_water_dens / air_rho_arr(i,j,k) * cloud_num_arr(i,j,k) * rs3 * rs3
                                 / Real(18.0) * micro_loop_timestep;
                    freeze_amt_cloud = amrex::min(freeze_amt_cloud, cond_water_view(i,j,k));

                    Real freeze_num_cloud = circle_ratio_wdm6 * freeze_coef1_loc * freeze_expo
                                 * cloud_num_arr(i,j,k) * rs3
                                 / Real(6.0) * micro_loop_timestep;
                    freeze_num_cloud = amrex::min(freeze_num_cloud, cloud_num_arr(i,j,k));

                    if (cloud_num_arr(i,j,k) > Real(cloud_num_min)) {
                        cloud_num_arr(i,j,k) -= freeze_num_cloud;
                    }

                    ice_mixratio_arr(i,j,k) += freeze_amt_cloud;
                    tstar_view(i,j,k)  += xlf / moist_heat_cap_arr(i,j,k) * freeze_amt_cloud;
                    cond_water_view(i,j,k) -= freeze_amt_cloud;
                }




                if (supercool > Real(0.0) && mix_ratio_arr(i,j,k) > Real(0.0)) {
                    const Real supercool_clamp = amrex::min(supercool, Real(70.0));
                    const Real freeze_expo = std::exp(freeze_coef2_loc * supercool_clamp) - Real(1.0);

                    const Real rs3 = invslope3_arr(i,j,k,0);

                    Real freeze_amt_rain = Real(140.0) * (circle_ratio_wdm6 * circle_ratio_wdm6)
                                 * freeze_coef1_loc * rain_num_arr(i,j,k)
                                 * liq_water_dens / air_rho_arr(i,j,k)
                                 * freeze_expo * rs3 * rs3 * micro_loop_timestep;
                    freeze_amt_rain = amrex::min(freeze_amt_rain, mix_ratio_arr(i,j,k));


                    if (rain_num_arr(i,j,k) > Real(rain_num_min)) {
                        Real freeze_num_rain = Real(4.0) * circle_ratio_wdm6 * freeze_coef1_loc
                                     * rain_num_arr(i,j,k) * freeze_expo * rs3 * micro_loop_timestep;
                        freeze_num_rain = amrex::min(freeze_num_rain, rain_num_arr(i,j,k));
                        rain_num_arr(i,j,k) -= freeze_num_rain;
                    }

                    qg_view(i,j,k) += freeze_amt_rain;
                    tstar_view(i,j,k)  += xlf / moist_heat_cap_arr(i,j,k) * freeze_amt_rain;
                    mix_ratio_arr(i,j,k) -= freeze_amt_rain;
                }
            });



            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                cloud_num_arr(i,j,k) = amrex::max(cloud_num_arr(i,j,k), Real(0.0));
                rain_num_arr(i,j,k) = amrex::max(rain_num_arr(i,j,k), Real(0.0));
            });




            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                hydro_tmp_arr(i,j,k,0) = mix_ratio_arr(i,j,k);
                hydro_tmp_arr(i,j,k,1) = snow_view_qs(i,j,k);
                hydro_tmp_arr(i,j,k,2) = qg_view(i,j,k);
                rain_num_tmp_arr(i,j,k)   = rain_num_arr(i,j,k);
            });

            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                Real rain_invslope, rain_invslopeb, rain_invslope2, rain_invslope3, rain_term_vel, rain_term_vel_num;
                Real snow_invslope, snow_invslopeb, snow_invslope2, snow_invslope3, snow_term_vel, snow_intercept_factor_loc;
                Real graup_invslope, graup_invslopeb, graup_invslope2, graup_invslope3, graupel_term_vel;

                wdm6_rain_cell_slopes(hydro_tmp_arr(i,j,k,0), rain_num_tmp_arr(i,j,k), air_rho_arr(i,j,k), density_factor_arr(i,j,k),
                                     Real(min_hydro_mixing), Real(rain_num_min),
                                     invslopermax_loc, invsloperbmax_loc, invsloper2max_loc, invsloper3max_loc,
                                     Real(vexpr), rain_vel_coef_loc, rain_vel_num_coef_loc, rain_drop_coef_loc,
                                     rain_invslope, rain_invslopeb, rain_invslope2, rain_invslope3,
                                     rain_term_vel, rain_term_vel_num);
                wdm6_snow_cell_slopes(hydro_tmp_arr(i,j,k,1), air_rho_arr(i,j,k), density_factor_arr(i,j,k), tstar_view(i,j,k),
                                     snow_intercept_coef_loc, Real(snow_alpha), Real(snow_intercept_max), Real(n0s),
                                     wdm6_freezing_temp, Real(min_hydro_mixing),
                                     invslopesmax_loc, invslopesbmax_loc, invslopes2max_loc, invslopes3max_loc,
                                     Real(vexps), snow_vel_coef_loc,
                                     snow_invslope, snow_invslopeb, snow_invslope2, snow_invslope3, snow_term_vel,
                                     snow_intercept_factor_loc);
                wdm6_graupel_cell_slopes(hydro_tmp_arr(i,j,k,2), air_rho_arr(i,j,k), density_factor_arr(i,j,k),
                                      graupel_intercept_coef_loc, Real(min_hydro_mixing),
                                      invslopegmax_loc, invslopegbmax_loc, invslopeg2max_loc, invslopeg3max_loc,
                                      vexpg_loc, graupel_vel_coef_loc,
                                      graup_invslope, graup_invslopeb, graup_invslope2, graup_invslope3, graupel_term_vel);

                wdm6_store_by_species(invslope_arr, i, j, k, rain_invslope, snow_invslope, graup_invslope);
                wdm6_store_by_species(invslopeb_arr, i, j, k, rain_invslopeb, snow_invslopeb, graup_invslopeb);
                wdm6_store_by_species(invslope2_arr, i, j, k, rain_invslope2, snow_invslope2, graup_invslope2);
                wdm6_store_by_species(invslope3_arr, i, j, k, rain_invslope3, snow_invslope3, graup_invslope3);
                wdm6_store_by_species(term_vel_arr, i, j, k, rain_term_vel, snow_term_vel, graupel_term_vel);
                term_vel_num_arr(i,j,k) = rain_term_vel_num;
            });

            const Real cube_root_24 = wdm6_float_pow(24.0, 0.3333333);
            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                mean_diameter_arr(i,j,k,1) = invslope_arr(i,j,k,0) * cube_root_24;

                const Real qc_for_lambda = cond_water_view(i,j,k);
                const Real nc_for_lambda  = cloud_num_arr(i,j,k);

                if (qc_for_lambda <= Real(wdm_qfloor) || nc_for_lambda <= Real(cloud_num_min)) {
                    invslopec_arr(i,j,k)  = invslopecmax_loc;
                    invslopec2_arr(i,j,k) = invslopec2max_loc;
                    invslopec3_arr(i,j,k) = invslopec3max_loc;
                } else {
                    const Real invslope_local = wdm6_invslopec_exact(qc_for_lambda, air_rho_arr(i,j,k),
                                                         nc_for_lambda, cloud_drop_coef_loc);
                    invslopec_arr(i,j,k)  = invslope_local;
                    invslopec2_arr(i,j,k) = invslope_local * invslope_local;
                    invslopec3_arr(i,j,k) = invslopec2_arr(i,j,k) * invslope_local;
                }

                mean_diameter_arr(i,j,k,0) = invslopec_arr(i,j,k);
            });

            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                if (i == probe_i && j == probe_j && k == debug_col_k) {
                }
                term_vel_arr(i,j,k,0) = wdm6_diffusion_factor(latent_heat_arr(i,j,k),  scalar_view_arr(i,j,k), tstar_view(i,j,k),
                                                  air_rho_arr(i,j,k), qsat_water_arr(i,j,k), Real(rv));
                if (i == probe_i && j == probe_j && k == debug_col_k) {
                }
                if (i == probe_i && j == probe_j && k == debug_col_k) {
                }
                term_vel_arr(i,j,k,1) = wdm6_diffusion_factor(Real(xls),       scalar_view_arr(i,j,k), tstar_view(i,j,k),
                                                  air_rho_arr(i,j,k), qsat_ice_arr(i,j,k), Real(rv));
                if (i == probe_i && j == probe_j && k == debug_col_k) {
                }
                venting_factor_arr(i,j,k) = wdm6_venting_factor(scalar_view_arr(i,j,k), tstar_view(i,j,k), air_rho_arr(i,j,k), Real(surface_density));
            });




            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                const Real supersat = amrex::max(vapor_arr(i,j,k), Real(wdm_qfloor)) - qsat_water_arr(i,j,k);
                const Real sat_rate = supersat / micro_loop_timestep;
                const Real rain_onset = twomoment_literal(2.7e-2) * air_rho_arr(i,j,k) * cond_water_view(i,j,k)
                    * (twomoment_literal(1.0e20/16.0) * invslopec2_arr(i,j,k) * invslopec2_arr(i,j,k)
                       - twomoment_literal(0.4));
                const Real rain_onset_floor = amrex::max(twomoment_literal(1.2) * rain_onset, Real(min_hydro_mixing));

                if (cond_water_view(i,j,k) > autoconv_threshold_arr(i,j,k) && cloud_num_arr(i,j,k) > Real(cloud_num_min)) {
                    rate_autoconv_arr(i,j,k) = autoconv_coef_loc * std::pow(cond_water_view(i,j,k), twomoment_literal(7.0/3.0))
                        * std::pow(cloud_num_arr(i,j,k), twomoment_literal(-1.0/3.0));
                    rate_autoconv_arr(i,j,k) = amrex::min(rate_autoconv_arr(i,j,k), cond_water_view(i,j,k) / micro_loop_timestep);

                    numrate_rain_autoconv_arr(i,j,k) = Real(3.5e9) * air_rho_arr(i,j,k) * rate_autoconv_arr(i,j,k);
                    if (mix_ratio_arr(i,j,k) > rain_onset_floor) {
                        numrate_rain_autoconv_arr(i,j,k) = rain_num_arr(i,j,k) / mix_ratio_arr(i,j,k) * rate_autoconv_arr(i,j,k);
                    }
                    numrate_rain_autoconv_arr(i,j,k) = amrex::min(numrate_rain_autoconv_arr(i,j,k), cloud_num_arr(i,j,k) / micro_loop_timestep);
                }

                if (mix_ratio_arr(i,j,k) >= rain_onset_floor) {
                    if (mean_diameter_arr(i,j,k,1) >= Real(diam100um)) {
                        numrate_rain_accr_arr(i,j,k) = amrex::min(
                            Real(coll_kernel1) * cloud_num_arr(i,j,k) * rain_num_arr(i,j,k)
                                * (invslopec3_arr(i,j,k) + Real(24.0) * invslope3_arr(i,j,k,0)),
                            cloud_num_arr(i,j,k) / micro_loop_timestep);
                        rate_cloud_rain_accr_arr(i,j,k) = amrex::min(
                            circle_ratio_wdm6 / Real(6.0) * (Real(liq_water_dens) / air_rho_arr(i,j,k))
                                * Real(coll_kernel1) * cloud_num_arr(i,j,k) * rain_num_arr(i,j,k)
                                * invslopec3_arr(i,j,k)
                                * (Real(2.0) * invslopec3_arr(i,j,k) + Real(24.0) * invslope3_arr(i,j,k,0)),
                            cond_water_view(i,j,k) / micro_loop_timestep);
                    } else {
                        numrate_rain_accr_arr(i,j,k) = amrex::min(
                            Real(coll_kernel2) * cloud_num_arr(i,j,k) * rain_num_arr(i,j,k)
                                * (Real(2.0) * invslopec3_arr(i,j,k) * invslopec3_arr(i,j,k)
                                   + Real(5040.0) * invslope3_arr(i,j,k,0) * invslope3_arr(i,j,k,0)),
                            cloud_num_arr(i,j,k) / micro_loop_timestep);
                        rate_cloud_rain_accr_arr(i,j,k) = amrex::min(
                            circle_ratio_wdm6 / Real(6.0) * (Real(liq_water_dens) / air_rho_arr(i,j,k))
                                * Real(coll_kernel2) * cloud_num_arr(i,j,k) * rain_num_arr(i,j,k)
                                * invslopec3_arr(i,j,k)
                                * (Real(6.0) * invslopec3_arr(i,j,k) * invslopec3_arr(i,j,k)
                                   + Real(5040.0) * invslope3_arr(i,j,k,0) * invslope3_arr(i,j,k,0)),
                            cond_water_view(i,j,k) / micro_loop_timestep);
                    }
                }

                if (mean_diameter_arr(i,j,k,0) >= Real(diam100um)) {
                    numrate_collect_cloud_arr(i,j,k) = Real(coll_kernel1) * cloud_num_arr(i,j,k) * cloud_num_arr(i,j,k) * invslopec3_arr(i,j,k);
                } else {
                    numrate_collect_cloud_arr(i,j,k) = Real(2.0) * Real(coll_kernel2) * cloud_num_arr(i,j,k) * cloud_num_arr(i,j,k)
                        * invslopec3_arr(i,j,k) * invslopec3_arr(i,j,k);
                }

                if (mix_ratio_arr(i,j,k) >= rain_onset_floor) {
                    if (mean_diameter_arr(i,j,k,1) < Real(diam100um)) {
                        numrate_collect_rain_arr(i,j,k) = Real(5040.0) * Real(coll_kernel2) * rain_num_arr(i,j,k) * rain_num_arr(i,j,k)
                            * invslope3_arr(i,j,k,0) * invslope3_arr(i,j,k,0);
                    } else if (mean_diameter_arr(i,j,k,1) < Real(diam600um)) {
                        numrate_collect_rain_arr(i,j,k) = Real(24.0) * Real(coll_kernel1) * rain_num_arr(i,j,k) * rain_num_arr(i,j,k)
                            * invslope3_arr(i,j,k,0);
                    } else if (mean_diameter_arr(i,j,k,1) < Real(diam2000um)) {
                        const Real collection_coeff = -Real(2.5e3) * (mean_diameter_arr(i,j,k,1) - Real(diam600um));
                        numrate_collect_rain_arr(i,j,k) = Real(24.0) * std::exp(collection_coeff) * Real(coll_kernel1)
                            * rain_num_arr(i,j,k) * rain_num_arr(i,j,k) * invslope3_arr(i,j,k,0);
                    } else {
                        numrate_collect_rain_arr(i,j,k) = Real(0.0);
                    }
                }

                if (mix_ratio_arr(i,j,k) > Real(0.0)) {
                    const Real ventilation_term = invslope_arr(i,j,k,0)
                        * std::sqrt(invslope_arr(i,j,k,0) * invslopeb_arr(i,j,k,0));
                    rate_rain_evap_arr(i,j,k) = (rh_water_arr(i,j,k) - Real(1.0)) * rain_num_arr(i,j,k)
                        * (pcoefr1_loc * invslope_arr(i,j,k,0) + pcoefr2_loc * venting_factor_arr(i,j,k) * ventilation_term)
                        / term_vel_arr(i,j,k,0);
                    if (rate_rain_evap_arr(i,j,k) < Real(0.0)) {
                        rate_rain_evap_arr(i,j,k) = amrex::max(rate_rain_evap_arr(i,j,k), -mix_ratio_arr(i,j,k) / micro_loop_timestep);
                        rate_rain_evap_arr(i,j,k) = amrex::max(rate_rain_evap_arr(i,j,k), sat_rate / Real(2.0));

                        if (rate_rain_evap_arr(i,j,k) == -mix_ratio_arr(i,j,k) / micro_loop_timestep) {
                            aerosol_num_arr(i,j,k) = aerosol_num_arr(i,j,k) + rain_num_arr(i,j,k);
                            rain_num_arr(i,j,k) = Real(0.0);
                        }
                    } else if (rate_rain_evap_arr(i,j,k) == Real(0.0)) {
                        rate_rain_evap_arr(i,j,k) = Real(0.0);
                    } else {
                        rate_rain_evap_arr(i,j,k) = amrex::min(rate_rain_evap_arr(i,j,k), sat_rate / Real(2.0));
                    }
                }
            });



            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                const Real supercool = Real(t0c) - tstar_view(i,j,k);
                const Real snow_intercept_factor = amrex::max(
                    amrex::min(std::exp(Real(snow_alpha) * supercool),
                               Real(snow_intercept_max) / Real(n0s)),
                    Real(1.0));
                const Real supersat = amrex::max(vapor_arr(i,j,k), Real(wdm_qfloor)) - qsat_ice_arr(i,j,k);
                amrex::ignore_unused(supersat);
                const Real sat_rate = supersat / micro_loop_timestep;
                amrex::ignore_unused(sat_rate);

                const Real qi_local = ice_mixratio_arr(i,j,k);
                if (!(supercool > Real(0.0) && qi_local > Real(wdm_qfloor))) {
                    return;
                }

                ice_num_view(i,j,k) = bulk_ice_number(qi_local, air_rho_arr(i,j,k), Real(wdm_qfloor));

                const Real collect_eff_snow = std::exp(twomoment_literal(0.07) * (-supercool));
                const Real ice_num_safe = amrex::max(ice_num_view(i,j,k), Real(1.0e-30));
                const Real xmi = air_rho_arr(i,j,k) * qi_local / ice_num_safe;
                const Real diameter = amrex::min(Real(ice_diam_scale) * std::sqrt(xmi), Real(ice_diam_max));
                const Real vel_ice = Real(1.49e4) * std::pow(diameter, twomoment_literal(1.31));
                const Real rain_vt2_val = rain_vel_coef_loc * invslopeb_arr(i,j,k,0) * density_factor_arr(i,j,k);
                const Real snow_vt2_val = snow_vel_coef_loc * invslopeb_arr(i,j,k,1) * density_factor_arr(i,j,k);
                const Real vel_graupel = graupel_vel_coef_loc * invslopeb_arr(i,j,k,2) * density_factor_arr(i,j,k);
                const Real qcol_total = amrex::max(snow_view_qs(i,j,k) + qg_view(i,j,k), twomoment_literal(1.0e-15));
                const Real vel_mix_avg = (qcol_total > twomoment_literal(1.0e-15))
                    ? (snow_vt2_val * snow_view_qs(i,j,k) + vel_graupel * qg_view(i,j,k)) / qcol_total
                    : Real(0.0);

                if (mix_ratio_arr(i,j,k) > Real(min_hydro_mixing)) {
                    const Real accretion_factor = Real(6.0) * invslope2_arr(i,j,k,0)
                        + Real(4.0) * diameter * invslope_arr(i,j,k,0)
                        + diameter * diameter;
                    rate_rain_ice_accr_arr(i,j,k) = circle_ratio_wdm6 * qi_local * rain_num_arr(i,j,k)
                        * std::abs(rain_vt2_val - vel_ice) * accretion_factor / Real(4.0);
                    rate_rain_ice_accr_arr(i,j,k) *= std::pow(
                        amrex::min(amrex::max(Real(0.0), mix_ratio_arr(i,j,k) / qi_local), Real(1.0)),
                        Real(2.0));
                    rate_rain_ice_accr_arr(i,j,k) = amrex::min(rate_rain_ice_accr_arr(i,j,k), qi_local / micro_loop_timestep);

                    rate_ice_rain_accr_arr(i,j,k) = circle_ratio_wdm6 * circle_ratio_wdm6 * Real(DBLMOM6::vcoefr)
                        * rain_num_arr(i,j,k) * Real(liq_water_dens) * ice_num_view(i,j,k) * density_factor_arr(i,j,k)
                        * rain_gamma7_loc * invslope3_arr(i,j,k,0) * invslope2_arr(i,j,k,0)
                        * invslopeb_arr(i,j,k,0) / (Real(24.0) * air_rho_arr(i,j,k));
                    rate_ice_rain_accr_arr(i,j,k) *= std::pow(
                        amrex::min(amrex::max(Real(0.0), qi_local / mix_ratio_arr(i,j,k)), Real(1.0)),
                        Real(2.0));
                    rate_ice_rain_accr_arr(i,j,k) = amrex::min(rate_ice_rain_accr_arr(i,j,k), mix_ratio_arr(i,j,k) / micro_loop_timestep);
                }

                if (rain_num_arr(i,j,k) > Real(rain_num_min)) {
                    numrate_ice_rain_accr_arr(i,j,k) = circle_ratio_wdm6 * Real(DBLMOM6::vcoefr) * rain_num_arr(i,j,k)
                        * ice_num_view(i,j,k) * density_factor_arr(i,j,k) * rain_gamma4_loc
                        * invslope2_arr(i,j,k,0) * invslopeb_arr(i,j,k,0) / Real(4.0);
                    numrate_ice_rain_accr_arr(i,j,k) *= std::pow(
                        amrex::min(amrex::max(Real(0.0), qi_local / mix_ratio_arr(i,j,k)), Real(1.0)),
                        Real(2.0));
                    numrate_ice_rain_accr_arr(i,j,k) = amrex::min(numrate_ice_rain_accr_arr(i,j,k), rain_num_arr(i,j,k) / micro_loop_timestep);
                }

                if (snow_view_qs(i,j,k) > Real(min_hydro_mixing)) {
                    const Real accretion_factor = Real(2.0) * invslope3_arr(i,j,k,1)
                        + Real(2.0) * diameter * invslope2_arr(i,j,k,1)
                        + diameter * diameter * invslope_arr(i,j,k,1);
                    rate_snow_ice_accr_arr(i,j,k) = circle_ratio_wdm6 * qi_local * collect_eff_snow * Real(n0s) * snow_intercept_factor
                        * std::abs(vel_mix_avg - vel_ice) * accretion_factor / Real(4.0);
                    rate_snow_ice_accr_arr(i,j,k) = amrex::min(rate_snow_ice_accr_arr(i,j,k), qi_local / micro_loop_timestep);

                }

                if (qg_view(i,j,k) > Real(min_hydro_mixing)) {
                    const Real egi = std::exp(twomoment_literal(0.07) * (-supercool));
                    const Real accretion_factor = Real(2.0) * invslope3_arr(i,j,k,2)
                        + Real(2.0) * diameter * invslope2_arr(i,j,k,2)
                        + diameter * diameter * invslope_arr(i,j,k,2);
                    rate_graupel_ice_accr_arr(i,j,k) = circle_ratio_wdm6 * egi * qi_local * graupel_intercept_loc
                        * std::abs(vel_mix_avg - vel_ice) * accretion_factor / Real(4.0);
                    rate_graupel_ice_accr_arr(i,j,k) = amrex::min(rate_graupel_ice_accr_arr(i,j,k), qi_local / micro_loop_timestep);
                }
            });



            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                const Real supercool = Real(t0c) - tstar_view(i,j,k);
                const Real snow_intercept_factor = amrex::max(
                    amrex::min(std::exp(Real(snow_alpha) * supercool),
                               Real(snow_intercept_max) / Real(n0s)),
                    Real(1.0));
                const Real qs_local = snow_view_qs(i,j,k);
                const Real qg_local = qg_view(i,j,k);
                const Real qc_local = cond_water_view(i,j,k);
                const Real nc_local = cloud_num_arr(i,j,k);

                constexpr Real smallest_qc = std::numeric_limits<Real>::min();
                const Real qc_clamped = amrex::max(qc_local, smallest_qc);
                const Real ratio_snow = (qc_local > Real(0.0))
                    ? amrex::min(amrex::max(Real(0.0), qs_local / qc_clamped), Real(1.0))
                    : (qs_local > Real(0.0) ? Real(1.0) : Real(0.0));
                const Real ratio_graupel = (qc_local > Real(0.0))
                    ? amrex::min(amrex::max(Real(0.0), qg_local / qc_clamped), Real(1.0))
                    : (qg_local > Real(0.0) ? Real(1.0) : Real(0.0));

                if (qs_local > Real(min_hydro_mixing) && qc_local > Real(wdm_qfloor)) {
                    rate_snow_cloud_accr_arr(i,j,k) = amrex::min(
                        accretion_coef_c_loc * snow_intercept_factor * invslope3_arr(i,j,k,1) * invslopeb_arr(i,j,k,1)
                            * ratio_snow * ratio_snow * qc_local * density_factor_arr(i,j,k),
                        qc_local / micro_loop_timestep);
                }
                if (qs_local > Real(min_hydro_mixing) && nc_local > Real(cloud_num_min)) {
                    numrate_snow_cloud_accr_arr(i,j,k) = amrex::min(
                        accretion_coef_c_loc * snow_intercept_factor * invslope3_arr(i,j,k,1) * invslopeb_arr(i,j,k,1)
                            * ratio_snow * ratio_snow * nc_local * density_factor_arr(i,j,k),
                        nc_local / micro_loop_timestep);
                }
                if (qg_local > Real(min_hydro_mixing) && qc_local > Real(wdm_qfloor)) {
                    rate_graupel_cloud_accr_arr(i,j,k) = amrex::min(
                        accretion_coef_g_loc * invslope3_arr(i,j,k,2) * invslopeb_arr(i,j,k,2)
                            * qc_local * ratio_graupel * ratio_graupel * density_factor_arr(i,j,k),
                        qc_local / micro_loop_timestep);
                }
                if (qg_local > Real(min_hydro_mixing) && nc_local > Real(cloud_num_min)) {
                    numrate_graupel_cloud_accr_arr(i,j,k) = amrex::min(
                        accretion_coef_g_loc * invslope3_arr(i,j,k,2) * invslopeb_arr(i,j,k,2)
                            * nc_local * ratio_graupel * ratio_graupel * density_factor_arr(i,j,k),
                        nc_local / micro_loop_timestep);
                }

                const Real qcol_total = amrex::max(qs_local + qg_local, twomoment_literal(1.0e-15));
                if (qcol_total > twomoment_literal(1.0e-15)) {
                    rate_frozen_cloud_accr_arr(i,j,k) = (qs_local * rate_snow_cloud_accr_arr(i,j,k) + qg_local * rate_graupel_cloud_accr_arr(i,j,k)) / qcol_total;
                    numrate_frozen_cloud_accr_arr(i,j,k) = (qs_local * numrate_snow_cloud_accr_arr(i,j,k) + qg_local * numrate_graupel_cloud_accr_arr(i,j,k)) / qcol_total;
                }
            });



            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                const Real supercool = Real(t0c) - tstar_view(i,j,k);
                const Real snow_intercept_factor = amrex::max(
                    amrex::min(std::exp(Real(snow_alpha) * supercool),
                               Real(snow_intercept_max) / Real(n0s)),
                    Real(1.0));
                const Real qr_local = mix_ratio_arr(i,j,k);
                const Real qs_local = snow_view_qs(i,j,k);
                const Real qg_local = qg_view(i,j,k);
                const Real nr_local = rain_num_arr(i,j,k);
                const Real rain_vt2_val = rain_vel_coef_loc * invslopeb_arr(i,j,k,0) * density_factor_arr(i,j,k);
                const Real snow_vt2_val = snow_vel_coef_loc * invslopeb_arr(i,j,k,1) * density_factor_arr(i,j,k);
                const Real vel_graupel = graupel_vel_coef_loc * invslopeb_arr(i,j,k,2) * density_factor_arr(i,j,k);
                const Real qcol_total = qs_local + qg_local;
                const Real vel_mix_avg = (qcol_total > Real(0.0))
                    ? (snow_vt2_val * qs_local + vel_graupel * qg_local) / qcol_total
                    : Real(0.0);

                if (qs_local > Real(min_hydro_mixing) && qr_local > Real(min_hydro_mixing)) {
                    if (supercool > Real(0.0)) {
                        const Real accretion_factor =
                            Real(5.0) * invslope3_arr(i,j,k,1) * invslope3_arr(i,j,k,1)
                          + Real(4.0) * invslope3_arr(i,j,k,1) * invslope2_arr(i,j,k,1)
                                * invslope_arr(i,j,k,0)
                          + Real(1.5) * invslope2_arr(i,j,k,1) * invslope2_arr(i,j,k,1)
                                * invslope2_arr(i,j,k,0);
                        rate_rain_snow_accr_arr(i,j,k) = circle_ratio_wdm6 * circle_ratio_wdm6 * nr_local * Real(n0s)
                            * snow_intercept_factor * std::abs(rain_vt2_val - vel_mix_avg)
                            * (Real(dens) / air_rho_arr(i,j,k)) * accretion_factor;
                        const Real ratio = amrex::min(
                            amrex::max(Real(0.0), qr_local / qs_local), Real(1.0));
                        rate_rain_snow_accr_arr(i,j,k) *= ratio * ratio;
                        rate_rain_snow_accr_arr(i,j,k) = amrex::min(rate_rain_snow_accr_arr(i,j,k), qs_local / micro_loop_timestep);
                    }

                    const Real accretion_factor =
                        Real(30.0) * invslope3_arr(i,j,k,0) * invslope2_arr(i,j,k,0)
                            * invslope_arr(i,j,k,1)
                      + Real(10.0) * invslope2_arr(i,j,k,0) * invslope2_arr(i,j,k,0)
                            * invslope2_arr(i,j,k,1)
                      + Real(2.0) * invslope3_arr(i,j,k,0) * invslope3_arr(i,j,k,1);
                    rate_snow_rain_accr_arr(i,j,k) = circle_ratio_wdm6 * circle_ratio_wdm6 * nr_local * Real(n0s)
                        * snow_intercept_factor * std::abs(vel_mix_avg - rain_vt2_val)
                        * (Real(liq_water_dens) / air_rho_arr(i,j,k)) * accretion_factor;
                    const Real ratio = amrex::min(
                        amrex::max(Real(0.0), qs_local / qr_local), Real(1.0));
                    rate_snow_rain_accr_arr(i,j,k) *= ratio * ratio;
                    rate_snow_rain_accr_arr(i,j,k) = amrex::min(rate_snow_rain_accr_arr(i,j,k), qr_local / micro_loop_timestep);
                }

                if (qs_local > Real(min_hydro_mixing) && nr_local > Real(rain_num_min)) {
                    const Real accretion_factor =
                        Real(1.5) * invslope2_arr(i,j,k,0) * invslope_arr(i,j,k,1)
                      + invslope_arr(i,j,k,0) * invslope2_arr(i,j,k,1)
                      + Real(0.5) * invslope3_arr(i,j,k,1);
                    numrate_snow_rain_accr_arr(i,j,k) = circle_ratio_wdm6 * nr_local * Real(n0s) * snow_intercept_factor
                        * std::abs(vel_mix_avg - rain_vt2_val) * accretion_factor;
                    const Real ratio = amrex::min(
                        amrex::max(Real(0.0), qs_local / qr_local), Real(1.0));
                    numrate_snow_rain_accr_arr(i,j,k) *= ratio * ratio;
                    numrate_snow_rain_accr_arr(i,j,k) = amrex::min(numrate_snow_rain_accr_arr(i,j,k), nr_local / micro_loop_timestep);
                }

                if (qg_local > Real(min_hydro_mixing) && qr_local > Real(min_hydro_mixing)) {
                    const Real accretion_factor =
                        Real(30.0) * invslope3_arr(i,j,k,0) * invslope2_arr(i,j,k,0)
                            * invslope_arr(i,j,k,2)
                      + Real(10.0) * invslope2_arr(i,j,k,0) * invslope2_arr(i,j,k,0)
                            * invslope2_arr(i,j,k,2)
                      + Real(2.0) * invslope3_arr(i,j,k,0) * invslope3_arr(i,j,k,2);
                    rate_graupel_rain_accr_arr(i,j,k) = circle_ratio_wdm6 * circle_ratio_wdm6 * nr_local * graupel_intercept_loc
                        * std::abs(vel_mix_avg - rain_vt2_val) * (Real(liq_water_dens) / air_rho_arr(i,j,k))
                        * accretion_factor;
                    const Real ratio = amrex::min(
                        amrex::max(Real(0.0), qg_local / qr_local), Real(1.0));
                    rate_graupel_rain_accr_arr(i,j,k) *= ratio * ratio;
                    rate_graupel_rain_accr_arr(i,j,k) = amrex::min(rate_graupel_rain_accr_arr(i,j,k), qr_local / micro_loop_timestep);
                }

                if (qg_local > Real(min_hydro_mixing) && nr_local > Real(rain_num_min)) {
                    const Real accretion_factor =
                        Real(1.5) * invslope2_arr(i,j,k,0) * invslope_arr(i,j,k,2)
                      + invslope_arr(i,j,k,0) * invslope2_arr(i,j,k,2)
                      + Real(0.5) * invslope3_arr(i,j,k,2);
                    numrate_graupel_rain_accr_arr(i,j,k) = circle_ratio_wdm6 * nr_local * graupel_intercept_loc
                        * std::abs(vel_mix_avg - rain_vt2_val) * accretion_factor;
                    const Real ratio = amrex::min(
                        amrex::max(Real(0.0), qg_local / qr_local), Real(1.0));
                    numrate_graupel_rain_accr_arr(i,j,k) *= ratio * ratio;
                    numrate_graupel_rain_accr_arr(i,j,k) = amrex::min(numrate_graupel_rain_accr_arr(i,j,k), nr_local / micro_loop_timestep);
                }

                if (qg_local > Real(min_hydro_mixing) && qs_local > Real(min_hydro_mixing)) {
                    rate_graupel_snow_accr_arr(i,j,k) = Real(0.0);
                }

                if (supercool <= Real(0.0)) {
                    const Real xlf = Real(lat_fus_k);
                    if (qs_local > Real(0.0)) {
                        rate_snow_melt_arr(i,j,k) = amrex::min(
                            amrex::max(
                                Real(heat_cap_liquid) * supercool
                                    * (rate_frozen_cloud_accr_arr(i,j,k) + rate_snow_rain_accr_arr(i,j,k)) / xlf,
                                -qs_local / micro_loop_timestep),
                            Real(0.0));
                    }
                    if (qs_local > Real(min_hydro_mixing)) {
                        const Real snow_slope_fac = invslope_arr(i,j,k,1) * Real(n0s) * snow_intercept_factor / qs_local;
                        numrate_snow_melt_arr(i,j,k) = -snow_slope_fac * rate_snow_melt_arr(i,j,k);
                    }

                    if (qg_local > Real(0.0)) {
                        rate_graupel_melt_arr(i,j,k) = amrex::min(
                            amrex::max(
                                Real(heat_cap_liquid) * supercool
                                    * (rate_frozen_cloud_accr_arr(i,j,k) + rate_graupel_rain_accr_arr(i,j,k)) / xlf,
                                -qg_local / micro_loop_timestep),
                            Real(0.0));
                    }
                    if (qg_local > Real(min_hydro_mixing)) {
                        const Real gfac = invslope_arr(i,j,k,2) * graupel_intercept_loc / qg_local;
                        numrate_graupel_melt_arr(i,j,k) = -gfac * rate_graupel_melt_arr(i,j,k);
                    }
                }
            });



            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                const Real supercool = Real(t0c) - tstar_view(i,j,k);
                if (supercool <= Real(0.0)) {
                    return;
                }

                const Real snow_intercept_factor = amrex::max(
                    amrex::min(std::exp(Real(snow_alpha) * supercool),
                               Real(snow_intercept_max) / Real(n0s)),
                    Real(1.0));
                const Real supersat =
                    amrex::max(vapor_arr(i,j,k), Real(wdm_qfloor)) - qsat_ice_arr(i,j,k);
                const Real sat_rate = supersat / micro_loop_timestep;
                int is_saturated = 0;

                const Real qi_local = ice_mixratio_arr(i,j,k);
                const Real qs_local = snow_view_qs(i,j,k);
                const Real qg_local = qg_view(i,j,k);
                const Real xni = ice_num_view(i,j,k);
                const Real ice_num_safe = amrex::max(xni, Real(1.0e-30));
                const Real xmi = air_rho_arr(i,j,k) * qi_local / ice_num_safe;
                const Real diameter = amrex::min(
                    Real(ice_diam_scale) * std::sqrt(xmi), Real(ice_diam_max));
                const Real rhi = rh_ice_arr(i,j,k);
                const Real snow_term_vel_local = term_vel_arr(i,j,k,1);

                if (qi_local > Real(0.0) && is_saturated != 1) {
                    rate_ice_dep_arr(i,j,k) = Real(4.0) * diameter * xni
                        * (rhi - Real(1.0)) / snow_term_vel_local;
                    Real supersat_ice = sat_rate - rate_rain_evap_arr(i,j,k);
                    if (rate_ice_dep_arr(i,j,k) < Real(0.0)) {
                        rate_ice_dep_arr(i,j,k) = amrex::max(
                            amrex::max(rate_ice_dep_arr(i,j,k), sat_rate / Real(2.0)),
                            supersat_ice);
                        rate_ice_dep_arr(i,j,k) = amrex::max(
                            rate_ice_dep_arr(i,j,k), -qi_local / micro_loop_timestep);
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

                if (qs_local > Real(0.0) && is_saturated != 1) {
                    const Real ventilation_term_s = invslope2_arr(i,j,k,1)
                        * std::sqrt(invslope_arr(i,j,k,1) * invslopeb_arr(i,j,k,1));
                    rate_snow_dep_arr(i,j,k) = (rhi - Real(1.0)) * snow_intercept_factor
                        * (pcoefs1_loc * invslope2_arr(i,j,k,1)
                           + pcoefs2_loc * venting_factor_arr(i,j,k) * ventilation_term_s)
                        / snow_term_vel_local;
                    Real supersat_ice = sat_rate - rate_rain_evap_arr(i,j,k) - rate_ice_dep_arr(i,j,k);
                    if (rate_snow_dep_arr(i,j,k) < Real(0.0)) {
                        rate_snow_dep_arr(i,j,k) = amrex::max(
                            rate_snow_dep_arr(i,j,k), -qs_local / micro_loop_timestep);
                        rate_snow_dep_arr(i,j,k) = amrex::max(
                            amrex::max(rate_snow_dep_arr(i,j,k), sat_rate / Real(2.0)),
                            supersat_ice);
                    } else {
                        rate_snow_dep_arr(i,j,k) = amrex::min(
                            amrex::min(rate_snow_dep_arr(i,j,k), sat_rate / Real(2.0)),
                            supersat_ice);
                    }
                    if (std::abs(rate_rain_evap_arr(i,j,k) + rate_ice_dep_arr(i,j,k)
                                 + rate_snow_dep_arr(i,j,k)) >= std::abs(sat_rate)) {
                        is_saturated = 1;
                    }
                }

                if (qg_local > Real(0.0) && is_saturated != 1) {
                    const Real ventilation_term_g = invslope2_arr(i,j,k,2)
                        * std::sqrt(invslope_arr(i,j,k,2) * invslopeb_arr(i,j,k,2));
                    rate_graupel_dep_arr(i,j,k) = (rhi - Real(1.0))
                        * (pcoefg1_loc * invslope2_arr(i,j,k,2)
                           + pcoefg2_loc * venting_factor_arr(i,j,k) * ventilation_term_g)
                        / snow_term_vel_local;
                    Real supersat_ice = sat_rate - rate_rain_evap_arr(i,j,k) - rate_ice_dep_arr(i,j,k)
                                - rate_snow_dep_arr(i,j,k);
                    if (rate_graupel_dep_arr(i,j,k) < Real(0.0)) {
                        rate_graupel_dep_arr(i,j,k) = amrex::max(
                            rate_graupel_dep_arr(i,j,k), -qg_local / micro_loop_timestep);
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
                    const Real supersat_ice = sat_rate - rate_rain_evap_arr(i,j,k) - rate_ice_dep_arr(i,j,k)
                                      - rate_snow_dep_arr(i,j,k) - rate_graupel_dep_arr(i,j,k);
                    const Real ice_num_ref = twomoment_literal(1.0e3) * std::exp(twomoment_literal(0.1) * supercool);
                    const Real ice_mass_ref = twomoment_literal(4.92e-11) * std::pow(ice_num_ref, twomoment_literal(1.33));
                    const Real rate_ice_gen_raw = amrex::max(
                        Real(0.0),
                        (ice_mass_ref / air_rho_arr(i,j,k) - amrex::max(qi_local, Real(0.0))) / micro_loop_timestep);
                    rate_ice_gen_arr(i,j,k) = amrex::min(
                        amrex::min(rate_ice_gen_raw, sat_rate), supersat_ice);
                }
            });



            const Real ice_mass_max_loc = m_ice_mass_max;
            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                const Real supercool = Real(t0c) - tstar_view(i,j,k);

                if (ice_mixratio_arr(i,j,k) > Real(0.0)) {
                    const Real qi_limit = ice_mass_max_loc / air_rho_arr(i,j,k);
                    rate_snow_autoconv_arr(i,j,k) = amrex::max(
                        Real(0.0), (ice_mixratio_arr(i,j,k) - qi_limit) / micro_loop_timestep);
                }

                if (snow_view_qs(i,j,k) > Real(0.0)) {
                    const Real supercool_coef = twomoment_literal(1.e-3)
                        * std::exp(twomoment_literal(0.09) * (-supercool));
                    rate_graupel_autoconv_arr(i,j,k) = amrex::min(
                        amrex::max(
                            Real(0.0), supercool_coef * (snow_view_qs(i,j,k) - Real(qs0))),
                        snow_view_qs(i,j,k) / micro_loop_timestep);
                }
            });



            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                const Real supercool = Real(t0c) - tstar_view(i,j,k);
                if (supercool < Real(0.0)) {
                    const Real snow_intercept_factor = amrex::max(
                        amrex::min(std::exp(Real(snow_alpha) * supercool),
                                   Real(snow_intercept_max) / Real(n0s)),
                        Real(1.0));

                    if (snow_view_qs(i,j,k) > Real(0.0)
                        && rh_water_arr(i,j,k) < Real(1.0)) {
                        const Real ventilation_term = invslope2_arr(i,j,k,1)
                                          * std::sqrt(invslope_arr(i,j,k,1)
                                                      * invslopeb_arr(i,j,k,1));
                        rate_snow_evap_arr(i,j,k) = (rh_water_arr(i,j,k) - Real(1.0))
                            * snow_intercept_factor
                            * (pcoefs1_loc * invslope2_arr(i,j,k,1)
                               + pcoefs2_loc * venting_factor_arr(i,j,k) * ventilation_term)
                            / term_vel_arr(i,j,k,0);
                        rate_snow_evap_arr(i,j,k) = amrex::min(
                            amrex::max(rate_snow_evap_arr(i,j,k),
                                       -snow_view_qs(i,j,k) / micro_loop_timestep),
                            Real(0.0));
                    }

                    if (qg_view(i,j,k) > Real(0.0)
                        && rh_water_arr(i,j,k) < Real(1.0)) {
                        const Real ventilation_term = invslope2_arr(i,j,k,2)
                                          * std::sqrt(invslope_arr(i,j,k,2)
                                                      * invslopeb_arr(i,j,k,2));
                        rate_graupel_evap_arr(i,j,k) = (rh_water_arr(i,j,k) - Real(1.0))
                            * (pcoefg1_loc * invslope2_arr(i,j,k,2)
                               + pcoefg2_loc * venting_factor_arr(i,j,k) * ventilation_term)
                            / term_vel_arr(i,j,k,0);
                        rate_graupel_evap_arr(i,j,k) = amrex::min(
                            amrex::max(rate_graupel_evap_arr(i,j,k),
                                       -qg_view(i,j,k) / micro_loop_timestep),
                            Real(0.0));
                    }
                }
            });



            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                const Real min_mixing_ratio_l   = Real(wdm_qfloor);
                const Real min_hydro_mixing_l = Real(min_hydro_mixing);
                const Real min_cloud_num_l  = Real(cloud_num_min);
                const Real min_rain_num_l  = Real(rain_num_min);
                const Real freezing_temp_l    = Real(t0c);
                const Real one_local    = Real(1.0);
                const Real zero_lit   = Real(0.0);
                const Real rain_snow_flag   =
                    (mix_ratio_arr(i,j,k) < twomoment_literal(1.0e-4) && snow_view_qs(i,j,k) < twomoment_literal(1.0e-4))
                    ? one_local : zero_lit;
                const Real rain_flag =
                    (mix_ratio_arr(i,j,k) < twomoment_literal(1.0e-4)) ? one_local : zero_lit;

                if (tstar_view(i,j,k) <= freezing_temp_l) {
                    Real value, source, factor, xlf, sublim_heat_term;

                    value = amrex::max(min_mixing_ratio_l, cond_water_view(i,j,k));
                    source = (rate_autoconv_arr(i,j,k) + rate_cloud_rain_accr_arr(i,j,k)
                            + rate_frozen_cloud_accr_arr(i,j,k) + rate_frozen_cloud_accr_arr(i,j,k)) * micro_loop_timestep;
                    if (source > value) {
                        factor = value / source;
                        rate_autoconv_arr(i,j,k) = rate_autoconv_arr(i,j,k) * factor;
                        rate_cloud_rain_accr_arr(i,j,k) = rate_cloud_rain_accr_arr(i,j,k) * factor;
                        rate_frozen_cloud_accr_arr(i,j,k) = rate_frozen_cloud_accr_arr(i,j,k) * factor;
                    }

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
                             - rate_rain_snow_accr_arr(i,j,k) * (one_local - rain_snow_flag)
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
                             + rate_ice_rain_accr_arr(i,j,k) * (one_local - rain_flag)
                             + rate_rain_ice_accr_arr(i,j,k) * (one_local - rain_flag)
                             + rate_snow_rain_accr_arr(i,j,k) * (one_local - rain_snow_flag)
                             + rate_rain_snow_accr_arr(i,j,k) * (one_local - rain_snow_flag)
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

                    value = amrex::max(min_cloud_num_l, cloud_num_arr(i,j,k));
                    source = (numrate_rain_autoconv_arr(i,j,k) + numrate_collect_cloud_arr(i,j,k)
                            + numrate_rain_accr_arr(i,j,k) + numrate_frozen_cloud_accr_arr(i,j,k)
                            + numrate_frozen_cloud_accr_arr(i,j,k)) * micro_loop_timestep;
                    if (source > value) {
                        factor = value / source;
                        numrate_rain_autoconv_arr(i,j,k) = numrate_rain_autoconv_arr(i,j,k) * factor;
                        numrate_collect_cloud_arr(i,j,k) = numrate_collect_cloud_arr(i,j,k) * factor;
                        numrate_rain_accr_arr(i,j,k) = numrate_rain_accr_arr(i,j,k) * factor;
                        numrate_frozen_cloud_accr_arr(i,j,k) = numrate_frozen_cloud_accr_arr(i,j,k) * factor;
                    }

                    value = amrex::max(min_rain_num_l, rain_num_arr(i,j,k));
                    source = (-numrate_rain_autoconv_arr(i,j,k) + numrate_collect_rain_arr(i,j,k)
                            + numrate_ice_rain_accr_arr(i,j,k) + numrate_snow_rain_accr_arr(i,j,k)
                            + numrate_graupel_rain_accr_arr(i,j,k)) * micro_loop_timestep;
                    if (source > value) {
                        factor = value / source;
                        numrate_rain_autoconv_arr(i,j,k) = numrate_rain_autoconv_arr(i,j,k) * factor;
                        numrate_collect_rain_arr(i,j,k) = numrate_collect_rain_arr(i,j,k) * factor;
                        numrate_ice_rain_accr_arr(i,j,k) = numrate_ice_rain_accr_arr(i,j,k) * factor;
                        numrate_snow_rain_accr_arr(i,j,k) = numrate_snow_rain_accr_arr(i,j,k) * factor;
                        numrate_graupel_rain_accr_arr(i,j,k) = numrate_graupel_rain_accr_arr(i,j,k) * factor;
                    }

                    venting_factor_arr(i,j,k) = -(rate_rain_evap_arr(i,j,k) + rate_snow_dep_arr(i,j,k)
                                       + rate_graupel_dep_arr(i,j,k) + rate_ice_gen_arr(i,j,k)
                                       + rate_ice_dep_arr(i,j,k));
                    vapor_arr(i,j,k) = vapor_arr(i,j,k) + venting_factor_arr(i,j,k) * micro_loop_timestep;
                    cond_water_view(i,j,k) = amrex::max(
                        cond_water_view(i,j,k) - (rate_autoconv_arr(i,j,k) + rate_cloud_rain_accr_arr(i,j,k)
                                       + rate_frozen_cloud_accr_arr(i,j,k) + rate_frozen_cloud_accr_arr(i,j,k))
                                       * micro_loop_timestep,
                        zero_lit);
                    mix_ratio_arr(i,j,k) = amrex::max(
                        mix_ratio_arr(i,j,k) + (rate_autoconv_arr(i,j,k) + rate_cloud_rain_accr_arr(i,j,k)
                                       + rate_rain_evap_arr(i,j,k) - rate_ice_rain_accr_arr(i,j,k)
                                       - rate_graupel_rain_accr_arr(i,j,k) - rate_snow_rain_accr_arr(i,j,k))
                                       * micro_loop_timestep,
                        zero_lit);
                    ice_mixratio_arr(i,j,k) = amrex::max(
                        ice_mixratio_arr(i,j,k) - (rate_snow_autoconv_arr(i,j,k) + rate_rain_ice_accr_arr(i,j,k)
                                       + rate_snow_ice_accr_arr(i,j,k) + rate_graupel_ice_accr_arr(i,j,k)
                                       - rate_ice_gen_arr(i,j,k) - rate_ice_dep_arr(i,j,k))
                                       * micro_loop_timestep,
                        zero_lit);
                    snow_view_qs(i,j,k) = amrex::max(
                        snow_view_qs(i,j,k) + (rate_snow_dep_arr(i,j,k) + rate_snow_autoconv_arr(i,j,k)
                                       + rate_frozen_cloud_accr_arr(i,j,k) - rate_graupel_autoconv_arr(i,j,k)
                                       + rate_ice_rain_accr_arr(i,j,k) * rain_flag
                                       + rate_rain_ice_accr_arr(i,j,k) * rain_flag
                                       + rate_snow_ice_accr_arr(i,j,k) - rate_graupel_snow_accr_arr(i,j,k)
                                       - rate_rain_snow_accr_arr(i,j,k) * (one_local - rain_snow_flag)
                                       + rate_snow_rain_accr_arr(i,j,k) * rain_snow_flag) * micro_loop_timestep,
                        zero_lit);
                    qg_view(i,j,k) = amrex::max(
                        qg_view(i,j,k) + (rate_graupel_dep_arr(i,j,k) + rate_graupel_autoconv_arr(i,j,k)
                                       + rate_ice_rain_accr_arr(i,j,k) * (one_local - rain_flag)
                                       + rate_rain_ice_accr_arr(i,j,k) * (one_local - rain_flag)
                                       + rate_snow_rain_accr_arr(i,j,k) * (one_local - rain_snow_flag)
                                       + rate_rain_snow_accr_arr(i,j,k) * (one_local - rain_snow_flag)
                                       + rate_graupel_ice_accr_arr(i,j,k) + rate_frozen_cloud_accr_arr(i,j,k)
                                       + rate_graupel_rain_accr_arr(i,j,k) + rate_graupel_snow_accr_arr(i,j,k))
                                       * micro_loop_timestep,
                        zero_lit);
                    cloud_num_arr(i,j,k) = amrex::max(
                        cloud_num_arr(i,j,k) + (-numrate_rain_autoconv_arr(i,j,k) - numrate_collect_cloud_arr(i,j,k)
                                       - numrate_rain_accr_arr(i,j,k) - numrate_frozen_cloud_accr_arr(i,j,k)
                                       - numrate_frozen_cloud_accr_arr(i,j,k)) * micro_loop_timestep,
                        zero_lit);
                    rain_num_arr(i,j,k) = amrex::max(
                        rain_num_arr(i,j,k) + (numrate_rain_autoconv_arr(i,j,k) - numrate_collect_rain_arr(i,j,k)
                                       - numrate_ice_rain_accr_arr(i,j,k) - numrate_snow_rain_accr_arr(i,j,k)
                                       - numrate_graupel_rain_accr_arr(i,j,k)) * micro_loop_timestep,
                        zero_lit);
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

                    value = amrex::max(min_mixing_ratio_l, cond_water_view(i,j,k));
                    source = (rate_autoconv_arr(i,j,k) + rate_cloud_rain_accr_arr(i,j,k)
                            + rate_frozen_cloud_accr_arr(i,j,k) + rate_frozen_cloud_accr_arr(i,j,k)) * micro_loop_timestep;
                    if (source > value) {
                        factor = value / source;
                        rate_autoconv_arr(i,j,k) = rate_autoconv_arr(i,j,k) * factor;
                        rate_cloud_rain_accr_arr(i,j,k) = rate_cloud_rain_accr_arr(i,j,k) * factor;
                        rate_frozen_cloud_accr_arr(i,j,k) = rate_frozen_cloud_accr_arr(i,j,k) * factor;
                    }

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

                    value = amrex::max(min_cloud_num_l, cloud_num_arr(i,j,k));
                    source = (numrate_rain_autoconv_arr(i,j,k) + numrate_collect_cloud_arr(i,j,k)
                            + numrate_rain_accr_arr(i,j,k) + numrate_frozen_cloud_accr_arr(i,j,k)
                            + numrate_frozen_cloud_accr_arr(i,j,k)) * micro_loop_timestep;
                    if (source > value) {
                        factor = value / source;
                        numrate_rain_autoconv_arr(i,j,k) = numrate_rain_autoconv_arr(i,j,k) * factor;
                        numrate_collect_cloud_arr(i,j,k) = numrate_collect_cloud_arr(i,j,k) * factor;
                        numrate_rain_accr_arr(i,j,k) = numrate_rain_accr_arr(i,j,k) * factor;
                        numrate_frozen_cloud_accr_arr(i,j,k) = numrate_frozen_cloud_accr_arr(i,j,k) * factor;
                    }

                    value = amrex::max(min_rain_num_l, rain_num_arr(i,j,k));
                    source = (-numrate_rain_autoconv_arr(i,j,k) + numrate_collect_rain_arr(i,j,k)
                            - numrate_snow_melt_arr(i,j,k) - numrate_graupel_melt_arr(i,j,k)) * micro_loop_timestep;
                    if (source > value) {
                        factor = value / source;
                        numrate_rain_autoconv_arr(i,j,k) = numrate_rain_autoconv_arr(i,j,k) * factor;
                        numrate_collect_rain_arr(i,j,k) = numrate_collect_rain_arr(i,j,k) * factor;
                        numrate_snow_melt_arr(i,j,k) = numrate_snow_melt_arr(i,j,k) * factor;
                        numrate_graupel_melt_arr(i,j,k) = numrate_graupel_melt_arr(i,j,k) * factor;
                    }

                    venting_factor_arr(i,j,k) = -(rate_rain_evap_arr(i,j,k) + rate_snow_evap_arr(i,j,k)
                                       + rate_graupel_evap_arr(i,j,k));
                    vapor_arr(i,j,k) = vapor_arr(i,j,k) + venting_factor_arr(i,j,k) * micro_loop_timestep;
                    cond_water_view(i,j,k) = amrex::max(
                        cond_water_view(i,j,k) - (rate_autoconv_arr(i,j,k) + rate_cloud_rain_accr_arr(i,j,k)
                                       + rate_frozen_cloud_accr_arr(i,j,k) + rate_frozen_cloud_accr_arr(i,j,k))
                                       * micro_loop_timestep,
                        zero_lit);
                    mix_ratio_arr(i,j,k) = amrex::max(
                        mix_ratio_arr(i,j,k) + (rate_autoconv_arr(i,j,k) + rate_cloud_rain_accr_arr(i,j,k)
                                       + rate_rain_evap_arr(i,j,k) + rate_frozen_cloud_accr_arr(i,j,k)
                                       + rate_frozen_cloud_accr_arr(i,j,k) - rate_snow_melt_arr(i,j,k)
                                       - rate_graupel_melt_arr(i,j,k)) * micro_loop_timestep,
                        zero_lit);
                    snow_view_qs(i,j,k) = amrex::max(
                        snow_view_qs(i,j,k) + (rate_snow_evap_arr(i,j,k) - rate_graupel_snow_accr_arr(i,j,k)
                                       + rate_snow_melt_arr(i,j,k)) * micro_loop_timestep,
                        zero_lit);
                    qg_view(i,j,k) = amrex::max(
                        qg_view(i,j,k) + (rate_graupel_snow_accr_arr(i,j,k) + rate_graupel_evap_arr(i,j,k)
                                       + rate_graupel_melt_arr(i,j,k)) * micro_loop_timestep,
                        zero_lit);
                    cloud_num_arr(i,j,k) = amrex::max(
                        cloud_num_arr(i,j,k) + (-numrate_rain_autoconv_arr(i,j,k) - numrate_collect_cloud_arr(i,j,k)
                                       - numrate_rain_accr_arr(i,j,k) - numrate_frozen_cloud_accr_arr(i,j,k)
                                       - numrate_frozen_cloud_accr_arr(i,j,k)) * micro_loop_timestep,
                        zero_lit);
                    rain_num_arr(i,j,k) = amrex::max(
                        rain_num_arr(i,j,k) + (numrate_rain_autoconv_arr(i,j,k) - numrate_collect_rain_arr(i,j,k)
                                       + numrate_snow_melt_arr(i,j,k) + numrate_graupel_melt_arr(i,j,k))
                                       * micro_loop_timestep,
                        zero_lit);
                    xlf = Real(xls) - latent_heat_arr(i,j,k);
                    sublim_heat_term = -latent_heat_arr(i,j,k) * (rate_rain_evap_arr(i,j,k)
                                              + rate_snow_evap_arr(i,j,k)
                                              + rate_graupel_evap_arr(i,j,k))
                            - xlf * (rate_snow_melt_arr(i,j,k) + rate_graupel_melt_arr(i,j,k));
                    tstar_view(i,j,k) = tstar_view(i,j,k) - sublim_heat_term / moist_heat_cap_arr(i,j,k) * micro_loop_timestep;
                }
            });



            const Real sublim_heat = Real(xls);
            const Real vap_heat = Real(lat_vap_k);
            const Real heat_cap_vapor = Real(cpv);
            const Real ttp = Real(t0c) + twomoment_literal(0.01);
            const Real latent_slope = heat_cap_vapor - Real(heat_cap_liquid);
            const Real xa = -latent_slope / Real(rv);
            const Real xb = xa + vap_heat / (Real(rv) * ttp);
            const Real latent_slope_ice = heat_cap_vapor - Real(heat_cap_ice);
            const Real xai = -latent_slope_ice / Real(rv);
            const Real xbi = xai + sublim_heat / (Real(rv) * ttp);

            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                const Real tr = ttp / tstar_view(i,j,k);
                Real qsw = use_common_sat
                         ? Real(100.0) * atmsim_satvp_water(tstar_view(i,j,k), saturation_formula)
                         : Real(triple_point_pressure) * std::exp(std::log(tr) * xa)
                                     * std::exp(xb * (Real(1.) - tr));
                qsw = amrex::min(qsw, twomoment_literal(0.99) * scalar_view_arr(i,j,k));
                qsw = Real(ep2) * qsw / (scalar_view_arr(i,j,k) - qsw);
                qsw = amrex::max(qsw, Real(wdm_qfloor));
                qsat_water_arr(i,j,k) = qsw;

                Real qsi;
                if (use_common_sat) {
                    qsi = Real(100.0) * atmsim_satvp_mixed(tstar_view(i,j,k), saturation_formula);
                } else if (tstar_view(i,j,k) < ttp) {
                    qsi = Real(triple_point_pressure) * std::exp(std::log(tr) * xai)
                        * std::exp(xbi * (Real(1.) - tr));
                } else {
                    qsi = Real(triple_point_pressure) * std::exp(std::log(tr) * xa)
                        * std::exp(xb * (Real(1.) - tr));
                }
                qsi = amrex::min(qsi, twomoment_literal(0.99) * scalar_view_arr(i,j,k));
                qsi = Real(ep2) * qsi / (scalar_view_arr(i,j,k) - qsi);
                qsi = amrex::max(qsi, Real(wdm_qfloor));
                qsat_ice_arr(i,j,k) = qsi;

                rh_water_arr(i,j,k) = amrex::max(vapor_arr(i,j,k) / qsw, Real(wdm_qfloor));
            });


            const Real cube_root_24_second = wdm6_float_pow(24.0, 0.3333333);


            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                hydro_tmp_arr(i,j,k,0) = mix_ratio_arr(i,j,k);
                hydro_tmp_arr(i,j,k,1) = snow_view_qs(i,j,k);
                hydro_tmp_arr(i,j,k,2) = qg_view(i,j,k);
                rain_num_tmp_arr(i,j,k)   = rain_num_arr(i,j,k);
            });

            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                Real rain_invslope, rain_invslopeb, rain_invslope2, rain_invslope3, rain_term_vel, rain_term_vel_num;
                Real snow_invslope, snow_invslopeb, snow_invslope2, snow_invslope3, snow_term_vel, snow_intercept_factor_loc;
                Real graup_invslope, graup_invslopeb, graup_invslope2, graup_invslope3, graupel_term_vel;

                wdm6_rain_cell_slopes(hydro_tmp_arr(i,j,k,0), rain_num_tmp_arr(i,j,k),
                                     air_rho_arr(i,j,k), density_factor_arr(i,j,k),
                                     Real(min_hydro_mixing), Real(rain_num_min),
                                     invslopermax_loc, invsloperbmax_loc,
                                     invsloper2max_loc, invsloper3max_loc,
                                     Real(vexpr), rain_vel_coef_loc, rain_vel_num_coef_loc, rain_drop_coef_loc,
                                     rain_invslope, rain_invslopeb, rain_invslope2, rain_invslope3,
                                     rain_term_vel, rain_term_vel_num);
                wdm6_snow_cell_slopes(hydro_tmp_arr(i,j,k,1), air_rho_arr(i,j,k), density_factor_arr(i,j,k),
                                     tstar_view(i,j,k), snow_intercept_coef_loc, Real(snow_alpha),
                                     Real(snow_intercept_max), Real(n0s), wdm6_freezing_temp, Real(min_hydro_mixing),
                                     invslopesmax_loc, invslopesbmax_loc,
                                     invslopes2max_loc, invslopes3max_loc,
                                     Real(vexps), snow_vel_coef_loc,
                                     snow_invslope, snow_invslopeb, snow_invslope2, snow_invslope3,
                                     snow_term_vel, snow_intercept_factor_loc);
                wdm6_graupel_cell_slopes(hydro_tmp_arr(i,j,k,2), air_rho_arr(i,j,k), density_factor_arr(i,j,k),
                                      graupel_intercept_coef_loc, Real(min_hydro_mixing),
                                      invslopegmax_loc, invslopegbmax_loc,
                                      invslopeg2max_loc, invslopeg3max_loc,
                                      vexpg_loc, graupel_vel_coef_loc,
                                      graup_invslope, graup_invslopeb, graup_invslope2, graup_invslope3,
                                      graupel_term_vel);

                wdm6_store_by_species(invslope_arr, i, j, k, rain_invslope, snow_invslope, graup_invslope);
                wdm6_store_by_species(invslopeb_arr, i, j, k, rain_invslopeb, snow_invslopeb, graup_invslopeb);
                wdm6_store_by_species(invslope2_arr, i, j, k, rain_invslope2, snow_invslope2, graup_invslope2);
                wdm6_store_by_species(invslope3_arr, i, j, k, rain_invslope3, snow_invslope3, graup_invslope3);
                wdm6_store_by_species(term_vel_arr, i, j, k, rain_term_vel, snow_term_vel, graupel_term_vel);
                term_vel_num_arr(i,j,k) = rain_term_vel_num;

                mean_diameter_arr(i,j,k,1) = invslope_arr(i,j,k,0) * cube_root_24_second;
                if (mean_diameter_arr(i,j,k,1) <= Real(diam82um)) {
                    cloud_num_arr(i,j,k) += rain_num_arr(i,j,k);
                    rain_num_arr(i,j,k) = Real(0.0);
                    cond_water_view(i,j,k) += mix_ratio_arr(i,j,k);
                    mix_ratio_arr(i,j,k) = Real(0.0);
                }
            });



            const bool enable_condensation = m_allow_cond;
            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                if (rh_water_arr(i,j,k) > Real(1.0) && (enable_condensation || cond_water_view(i,j,k) > Real(wdm_qfloor))) {
                    const Real ratio = rh_water_arr(i,j,k) / Real(sat_ratio_max);
                    const Real fraction = amrex::min(Real(1.0),
                        std::exp(std::log(ratio) * Real(act_expo)));
                    Real numrate_activation_raw = (aerosol_num_arr(i,j,k) + cloud_num_arr(i,j,k)) * fraction - cloud_num_arr(i,j,k);
                    Real numrate_cloud_activation = amrex::max(Real(0.0), numrate_activation_raw);
                    numrate_cloud_activation /= micro_loop_timestep;
                    const Real numrate_activation_limit = amrex::max(aerosol_num_arr(i,j,k), Real(0.0)) / micro_loop_timestep;
                    numrate_cloud_activation = amrex::min(numrate_cloud_activation, numrate_activation_limit);
                    const Real activation_radius_um = Real(act_radius) * twomoment_literal(1.0e-6);
                    const Real rate_cloud_activation = amrex::min(
                        Real(4.0) * circle_ratio_wdm6 * Real(liq_water_dens)
                            * activation_radius_um * activation_radius_um * activation_radius_um * numrate_cloud_activation
                            / (Real(3.0) * air_rho_arr(i,j,k)),
                        amrex::max(vapor_arr(i,j,k), Real(0.0)) / micro_loop_timestep);

                    numrate_cloud_activation_arr(i,j,k) = numrate_cloud_activation;
                    activation_ratio_arr(i,j,k) = ratio;
                    activation_fraction_arr(i,j,k) = fraction;
                    activation_raw_arr(i,j,k) = numrate_activation_raw;
                    activation_limit_arr(i,j,k) = numrate_activation_limit;
                    aerosol_num_arr(i,j,k) = amrex::max(aerosol_num_arr(i,j,k) - numrate_cloud_activation * micro_loop_timestep, Real(0.0));
                    cloud_num_arr(i,j,k) = amrex::max(cloud_num_arr(i,j,k) + numrate_cloud_activation * micro_loop_timestep, Real(0.0));
                    if (enable_condensation) {
                        rate_cloud_activation_arr(i,j,k) = rate_cloud_activation;
                        vapor_arr(i,j,k) = amrex::max(vapor_arr(i,j,k) - rate_cloud_activation * micro_loop_timestep, Real(0.0));
                        cond_water_view(i,j,k) = amrex::max(cond_water_view(i,j,k) + rate_cloud_activation * micro_loop_timestep, Real(0.0));
                        tstar_view(i,j,k) += rate_cloud_activation * latent_heat_arr(i,j,k) / moist_heat_cap_arr(i,j,k) * micro_loop_timestep;
                    }
                }

                const Real tr = ttp / tstar_view(i,j,k);
                Real qsw = use_common_sat
                         ? Real(100.0) * atmsim_satvp_water(tstar_view(i,j,k), saturation_formula)
                         : Real(triple_point_pressure) * std::exp(std::log(tr) * xa)
                                     * std::exp(xb * (Real(1.0) - tr));
                qsw = amrex::min(qsw, twomoment_literal(0.99) * scalar_view_arr(i,j,k));
                qsw = Real(ep2) * qsw / (scalar_view_arr(i,j,k) - qsw);
                qsw = amrex::max(qsw, Real(wdm_qfloor));
                qsat_water_arr(i,j,k) = qsw;
            });

            if (m_allow_cond) {
                ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    term_vel_arr(i,j,k,0) = wdm6_excess_vapor(
                        tstar_view(i,j,k), vapor_arr(i,j,k), qsat_water_arr(i,j,k), latent_heat_arr(i,j,k), moist_heat_cap_arr(i,j,k),
                        Real(wdm_qfloor), Real(rv));
                    venting_factor_arr(i,j,k) = cond_water_view(i,j,k) + term_vel_arr(i,j,k,0);

                    Real rate_cloud_cond = amrex::min(
                        amrex::max(term_vel_arr(i,j,k,0) / micro_loop_timestep, Real(0.0)),
                        amrex::max(vapor_arr(i,j,k), Real(0.0)) / micro_loop_timestep);
                    if (cond_water_view(i,j,k) > Real(0.0) && term_vel_arr(i,j,k,0) < Real(0.0)) {
                        rate_cloud_cond = amrex::max(term_vel_arr(i,j,k,0), -cond_water_view(i,j,k)) / micro_loop_timestep;
                    }
                    rate_cloud_cond_arr(i,j,k) = rate_cloud_cond;

                    if (rate_cloud_cond == -cond_water_view(i,j,k) / micro_loop_timestep) {
                        aerosol_num_arr(i,j,k) += cloud_num_arr(i,j,k);
                        cloud_num_arr(i,j,k) = Real(0.0);
                    }

                    vapor_arr(i,j,k) = amrex::max(vapor_arr(i,j,k) - rate_cloud_cond * micro_loop_timestep, Real(0.0));
                    cond_water_view(i,j,k) = amrex::max(cond_water_view(i,j,k) + rate_cloud_cond * micro_loop_timestep, Real(0.0));
                    tstar_view(i,j,k) += rate_cloud_cond * latent_heat_arr(i,j,k) / moist_heat_cap_arr(i,j,k) * micro_loop_timestep;
                });
            } else {
                ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    if (cond_water_view(i,j,k) <= Real(wdm_qfloor)) {
                        aerosol_num_arr(i,j,k) += cloud_num_arr(i,j,k);
                        cloud_num_arr(i,j,k) = Real(0.0);
                    }
                });
            }


            const Real cloud_drop_coef = circle_ratio_wdm6 * Real(liq_water_dens) / Real(6.0);
            const Real rain_drop_coef = Real(4.0) * circle_ratio_wdm6 * Real(liq_water_dens);


            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                if (cond_water_view(i,j,k) <= Real(wdm_qfloor)) cond_water_view(i,j,k) = Real(0.0);
                if (ice_mixratio_arr(i,j,k) <= Real(wdm_qfloor)) ice_mixratio_arr(i,j,k) = Real(0.0);

                if (mix_ratio_arr(i,j,k) >= Real(min_hydro_mixing) && rain_num_arr(i,j,k) >= Real(rain_num_min)) {
                    Real rain_lambda = std::exp(std::log(
                        (rain_drop_coef * rain_num_arr(i,j,k)) / (air_rho_arr(i,j,k) * mix_ratio_arr(i,j,k))
                    ) * twomoment_literal(0.33333333));
                    if (rain_lambda <= Real(slope_rmin)) {
                        rain_lambda = Real(slope_rmin);
                        rain_num_arr(i,j,k) = air_rho_arr(i,j,k) * mix_ratio_arr(i,j,k)
                                      * std::pow(rain_lambda, Real(3.0)) / rain_drop_coef;
                    } else if (rain_lambda >= Real(slope_rmax)) {
                        rain_lambda = Real(slope_rmax);
                        rain_num_arr(i,j,k) = air_rho_arr(i,j,k) * mix_ratio_arr(i,j,k)
                                      * std::pow(rain_lambda, Real(3.0)) / rain_drop_coef;
                    }
                }

                if (cond_water_view(i,j,k) >= Real(wdm_qfloor) && cloud_num_arr(i,j,k) >= Real(cloud_num_min)) {
                    Real cloud_lambda = std::exp(std::log(
                        (cloud_drop_coef * cloud_num_arr(i,j,k)) / (air_rho_arr(i,j,k) * cond_water_view(i,j,k))
                    ) * twomoment_literal(0.33333333));
                    if (cloud_lambda <= Real(slope_cmin)) {
                        cloud_lambda = Real(slope_cmin);
                        cloud_num_arr(i,j,k) = air_rho_arr(i,j,k) * cond_water_view(i,j,k)
                                      * std::pow(cloud_lambda, Real(3.0)) / cloud_drop_coef;
                    } else if (cloud_lambda >= Real(slope_cmax)) {
                        cloud_lambda = Real(slope_cmax);
                        cloud_num_arr(i,j,k) = air_rho_arr(i,j,k) * cond_water_view(i,j,k)
                                      * std::pow(cloud_lambda, Real(3.0)) / cloud_drop_coef;
                    }
                }
            });




        }


        {
            const Real configured_rd_over_cp = m_rdOverCp;
            const bool anelastic_p0_flag =
                m_anelastic_pressure_mode;
            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                theta_state_view(i,j,k) = twomoment_theta_from_temperature_and_pressure(
                    tstar_view(i,j,k), scalar_view_arr(i,j,k), configured_rd_over_cp,
                    anelastic_p0_flag);
            });
        }


    }
}
