#ifndef ATMSIM_SATURATION_UTILS_H_
#define ATMSIM_SATURATION_UTILS_H_

#include <algorithm>
#include <cmath>
#include <AMReX_REAL.H>
#include <AMReX_Enum.H>
#include <AMReX_GpuQualifiers.H>
#include <AtmSim_Constants.H>

AMREX_ENUM(SaturationFormula, PolyFitVapor, LnTermFit, LogPolyFit, ExpCelsiusFit, FitCurve);

struct SatPressureDeriv {
    amrex::Real sat_vapor_pres;
    amrex::Real dsatvp;
};

struct SatMixRatioDeriv {
    amrex::Real mix_ratio;
    amrex::Real dmix_dt;
};

constexpr amrex::Real fit_min_t      = amrex::Real(110.0);
constexpr amrex::Real fit_warn_t         = amrex::Real(160.0);
constexpr amrex::Real ice_upper_t      = amrex::Real(273.16);
constexpr amrex::Real poly_water_min_dtt = -amrex::Real(70.0);
constexpr amrex::Real poly_water_max_dtt = amrex::Real(70.0);
constexpr amrex::Real poly_ice_min_dtt   = -amrex::Real(60.0);
constexpr amrex::Real logpoly_water_min_t = amrex::Real(203.15);
constexpr amrex::Real logpoly_ice_min_t   = amrex::Real(173.15);
constexpr amrex::Real expc_min_t            = amrex::Real(238.15);
constexpr amrex::Real param_water_min_t       = amrex::Real(193.15);
constexpr amrex::Real param_ice_min_t         = amrex::Real(173.15);

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real atmsim_satvp_water_polyval (amrex::Real dtt)
{
    amrex::Real const a0 = amrex::Real(6.11239921);
    amrex::Real const a1 = amrex::Real(0.443987641);
    amrex::Real const a2 = amrex::Real(0.142986287e-1);
    amrex::Real const a3 = amrex::Real(0.264847430e-3);
    amrex::Real const a4 = amrex::Real(0.302950461e-5);
    amrex::Real const a5 = amrex::Real(0.206739458e-7);
    amrex::Real const a6 = amrex::Real(0.640689451e-10);
    amrex::Real const a7 = -amrex::Real(0.952447341e-13);
    amrex::Real const a8 = -amrex::Real(0.976195544e-15);

    return a0 + dtt*(a1+dtt*(a2+dtt*(a3+dtt*(a4+dtt*(a5+dtt*(a6+dtt*(a7+a8*dtt)))))));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real atmsim_dsatvp_water_polyval (amrex::Real dtt)
{
    amrex::Real const a0 = amrex::Real(0.443956472);
    amrex::Real const a1 = amrex::Real(0.285976452e-1);
    amrex::Real const a2 = amrex::Real(0.794747212e-3);
    amrex::Real const a3 = amrex::Real(0.121167162e-4);
    amrex::Real const a4 = amrex::Real(0.103167413e-6);
    amrex::Real const a5 = amrex::Real(0.385208005e-9);
    amrex::Real const a6 = -amrex::Real(0.604119582e-12);
    amrex::Real const a7 = -amrex::Real(0.792933209e-14);
    amrex::Real const a8 = -amrex::Real(0.599634321e-17);

    return a0 + dtt*(a1+dtt*(a2+dtt*(a3+dtt*(a4+dtt*(a5+dtt*(a6+dtt*(a7+a8*dtt)))))));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real atmsim_satvp_ice_polyval (amrex::Real dtt)
{
    amrex::Real const a0 = amrex::Real(6.11147274);
    amrex::Real const a1 = amrex::Real(0.503160820);
    amrex::Real const a2 = amrex::Real(0.188439774e-1);
    amrex::Real const a3 = amrex::Real(0.420895665e-3);
    amrex::Real const a4 = amrex::Real(0.615021634e-5);
    amrex::Real const a5 = amrex::Real(0.602588177e-7);
    amrex::Real const a6 = amrex::Real(0.385852041e-9);
    amrex::Real const a7 = amrex::Real(0.146898966e-11);
    amrex::Real const a8 = amrex::Real(0.252751365e-14);

    return a0 + dtt*(a1+dtt*(a2+dtt*(a3+dtt*(a4+dtt*(a5+dtt*(a6+dtt*(a7+a8*dtt)))))));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real atmsim_dsatvp_ice_polyval (amrex::Real dtt)
{
    amrex::Real const a0 = amrex::Real(0.503223089);
    amrex::Real const a1 = amrex::Real(0.377174432e-1);
    amrex::Real const a2 = amrex::Real(0.126710138e-2);
    amrex::Real const a3 = amrex::Real(0.249065913e-4);
    amrex::Real const a4 = amrex::Real(0.312668753e-6);
    amrex::Real const a5 = amrex::Real(0.255653718e-8);
    amrex::Real const a6 = amrex::Real(0.132073448e-10);
    amrex::Real const a7 = amrex::Real(0.390204672e-13);
    amrex::Real const a8 = amrex::Real(0.497275778e-16);

    return a0 + dtt*(a1+dtt*(a2+dtt*(a3+dtt*(a4+dtt*(a5+dtt*(a6+dtt*(a7+a8*dtt)))))));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SatPressureDeriv atmsim_satvp_water_lnterm (amrex::Real t)
{
    amrex::Real const log_temp = std::log(t);
    amrex::Real const th    = std::tanh(amrex::Real(0.0415) * (t - amrex::Real(218.8)));
    amrex::Real const g     = amrex::Real(53.878) - amrex::Real(1331.22)/t
                            - amrex::Real(9.44523)*log_temp + amrex::Real(0.014025)*t;
    amrex::Real const fit_term_slope  = amrex::Real(1331.22)/(t*t) - amrex::Real(9.44523)/t + amrex::Real(0.014025);

    amrex::Real const ln_satvp  = amrex::Real(54.842763) - amrex::Real(6763.22)/t
                            - amrex::Real(4.210)*log_temp + amrex::Real(0.000367)*t + th*g;
    amrex::Real const dln_satvp_dt = amrex::Real(6763.22)/(t*t) - amrex::Real(4.210)/t + amrex::Real(0.000367)
                            + amrex::Real(0.0415)*(amrex::Real(1) - th*th)*g + th*fit_term_slope;

    amrex::Real const sat_vapor_pres = amrex::Real(0.01) * std::exp(ln_satvp);
    return {sat_vapor_pres, sat_vapor_pres * dln_satvp_dt};
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SatPressureDeriv atmsim_satvp_ice_lnterm (amrex::Real t)
{
    amrex::Real const ln_satvp  = amrex::Real(9.550426) - amrex::Real(5723.265)/t
                            + amrex::Real(3.53068)*std::log(t) - amrex::Real(0.00728332)*t;
    amrex::Real const dln_satvp_dt = amrex::Real(5723.265)/(t*t) + amrex::Real(3.53068)/t - amrex::Real(0.00728332);

    amrex::Real const sat_vapor_pres = amrex::Real(0.01) * std::exp(ln_satvp);
    return {sat_vapor_pres, sat_vapor_pres * dln_satvp_dt};
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SatPressureDeriv atmsim_satvp_water_logpoly (amrex::Real t)
{
    amrex::Real const ts   = amrex::Real(373.16);
    amrex::Real const ln10 = std::log(amrex::Real(10.0));
    amrex::Real const pa   = std::pow(amrex::Real(10.0), amrex::Real(11.344)*(amrex::Real(1) - t/ts));
    amrex::Real const pb   = std::pow(amrex::Real(10.0), -amrex::Real(3.49149)*(ts/t - amrex::Real(1)));

    amrex::Real const log10_satvp = -amrex::Real(7.90298)*(ts/t - amrex::Real(1))
                              + amrex::Real(5.02808)*std::log10(ts/t)
                              - amrex::Real(1.3816e-7)*(pa - amrex::Real(1))
                              + amrex::Real(8.1328e-3)*(pb - amrex::Real(1))
                              + std::log10(amrex::Real(1013.246));
    amrex::Real const dlog10_satvp_dt = amrex::Real(7.90298)*ts/(t*t)
                               - amrex::Real(5.02808)/(t*ln10)
                               + amrex::Real(1.3816e-7)*pa*ln10*amrex::Real(11.344)/ts
                               + amrex::Real(8.1328e-3)*pb*ln10*amrex::Real(3.49149)*ts/(t*t);

    amrex::Real const sat_vapor_pres = std::pow(amrex::Real(10.0), log10_satvp);
    return {sat_vapor_pres, sat_vapor_pres * ln10 * dlog10_satvp_dt};
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SatPressureDeriv atmsim_satvp_ice_logpoly (amrex::Real t)
{
    amrex::Real const t0   = amrex::Real(273.16);
    amrex::Real const ln10 = std::log(amrex::Real(10.0));

    amrex::Real const log10_satvp = -amrex::Real(9.09718)*(t0/t - amrex::Real(1))
                              - amrex::Real(3.56654)*std::log10(t0/t)
                              + amrex::Real(0.876793)*(amrex::Real(1) - t/t0)
                              + std::log10(amrex::Real(6.1071));
    amrex::Real const dlog10_satvp_dt = amrex::Real(9.09718)*t0/(t*t)
                               + amrex::Real(3.56654)/(t*ln10)
                               - amrex::Real(0.876793)/t0;

    amrex::Real const sat_vapor_pres = std::pow(amrex::Real(10.0), log10_satvp);
    return {sat_vapor_pres, sat_vapor_pres * ln10 * dlog10_satvp_dt};
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SatPressureDeriv atmsim_satvp_water_expc (amrex::Real t)
{
    constexpr amrex::Real esat_coef1  = amrex::Real(0.6112);
    constexpr amrex::Real esat_coef2  = amrex::Real(17.67);
    constexpr amrex::Real esat_coef3  = amrex::Real(29.65);
    constexpr amrex::Real esat_tref = amrex::Real(273.15);
    amrex::Real const sat_vapor_pres = amrex::Real(10.0) * esat_coef1 * std::exp(esat_coef2 * (t - esat_tref) / (t - esat_coef3));
    amrex::Real const dsatvp = amrex::Real(10.0) * esat_coef1 * esat_coef2 * std::exp(esat_coef2 * (t - esat_tref) / (t - esat_coef3))
                             * (esat_tref - esat_coef3) / ((t - esat_coef3) * (t - esat_coef3));
    return {sat_vapor_pres, dsatvp};
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SatPressureDeriv atmsim_satvp_param (amrex::Real t, amrex::Real a, amrex::Real b,
                                 amrex::Real c, amrex::Real d, amrex::Real n)
{
    amrex::Real const tc = t - amrex::Real(273.15);
    amrex::Real const sat_vapor_pres = amrex::Real(0.01) * std::exp(a - b/(tc + c)) / std::pow(tc + d, n);
    return {sat_vapor_pres, sat_vapor_pres * (b/((tc + c)*(tc + c)) - n/(tc + d))};
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SatPressureDeriv atmsim_satvp_water_param (amrex::Real t)
{
    return atmsim_satvp_param(t, amrex::Real(34.494), amrex::Real(4924.99), amrex::Real(237.1),
                          amrex::Real(105.0), amrex::Real(1.57));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SatPressureDeriv atmsim_satvp_ice_param (amrex::Real t)
{
    return atmsim_satvp_param(t, amrex::Real(43.494), amrex::Real(6545.8), amrex::Real(278.0),
                          amrex::Real(868.0), amrex::Real(2.0));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SatPressureDeriv atmsim_satvp_water_poly (amrex::Real t)
{
    amrex::Real const dtt = t - amrex::Real(273.16);
    if (dtt > poly_water_min_dtt && dtt < poly_water_max_dtt) {
        amrex::Real const sat_vapor_pres = atmsim_satvp_water_polyval(dtt);
        if (sat_vapor_pres > amrex::Real(0.0)) {
            return {sat_vapor_pres, atmsim_dsatvp_water_polyval(dtt)};
        }
    }
    return (dtt < amrex::Real(0.0)) ? atmsim_satvp_water_lnterm(t) : atmsim_satvp_water_expc(t);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SatPressureDeriv atmsim_satvp_ice_poly (amrex::Real t)
{
    amrex::Real const dtt = t - amrex::Real(273.16);
    if (dtt < poly_ice_min_dtt) {
        return atmsim_satvp_ice_lnterm(t);
    }
    return {atmsim_satvp_ice_polyval(dtt), atmsim_dsatvp_ice_polyval(dtt)};
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SatPressureDeriv atmsim_satvp_water_pair (amrex::Real t, SaturationFormula method = SaturationFormula::PolyFitVapor)
{
    switch (method) {
    case SaturationFormula::LnTermFit:
        return atmsim_satvp_water_lnterm(t);
    case SaturationFormula::LogPolyFit:
        return (t >= logpoly_water_min_t) ? atmsim_satvp_water_logpoly(t)
                                              : atmsim_satvp_water_lnterm(t);
    case SaturationFormula::ExpCelsiusFit:
        return (t >= expc_min_t) ? atmsim_satvp_water_expc(t)
                                   : atmsim_satvp_water_lnterm(t);
    case SaturationFormula::FitCurve:
        return (t >= param_water_min_t) ? atmsim_satvp_water_param(t)
                                  : atmsim_satvp_water_lnterm(t);
    default:
        return atmsim_satvp_water_poly(t);
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SatPressureDeriv atmsim_satvp_ice_pair (amrex::Real t, SaturationFormula method = SaturationFormula::PolyFitVapor)
{
    if (t > ice_upper_t) {
        return {amrex::Real(0), amrex::Real(0)};
    }
    switch (method) {
    case SaturationFormula::LnTermFit:
    case SaturationFormula::ExpCelsiusFit:
        return atmsim_satvp_ice_lnterm(t);
    case SaturationFormula::LogPolyFit:
        return (t >= logpoly_ice_min_t) ? atmsim_satvp_ice_logpoly(t)
                                            : atmsim_satvp_ice_lnterm(t);
    case SaturationFormula::FitCurve:
        return (t >= param_ice_min_t) ? atmsim_satvp_ice_param(t)
                                  : atmsim_satvp_ice_lnterm(t);
    default:
        return atmsim_satvp_ice_poly(t);
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real atmsim_satvp_water (amrex::Real t, SaturationFormula method = SaturationFormula::PolyFitVapor)
{
    return atmsim_satvp_water_pair(t, method).sat_vapor_pres;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real atmsim_satvp_ice (amrex::Real t, SaturationFormula method = SaturationFormula::PolyFitVapor)
{
    return atmsim_satvp_ice_pair(t, method).sat_vapor_pres;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real atmsim_dsatvp_water (amrex::Real t, SaturationFormula method = SaturationFormula::PolyFitVapor)
{
    return atmsim_satvp_water_pair(t, method).dsatvp;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real atmsim_dsatvp_ice (amrex::Real t, SaturationFormula method = SaturationFormula::PolyFitVapor)
{
    return atmsim_satvp_ice_pair(t, method).dsatvp;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real atmsim_satvp_mixed (amrex::Real t, SaturationFormula method = SaturationFormula::PolyFitVapor)
{
    return (t > ice_upper_t) ? atmsim_satvp_water(t, method) : atmsim_satvp_ice(t, method);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real atmsim_satq_from_vp (amrex::Real sat_vapor_pres, amrex::Real p)
{
    return dry_over_vapor_r * sat_vapor_pres / std::max(sat_vapor_pres, p - sat_vapor_pres);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real atmsim_dsatq_from_vp (amrex::Real sat_vapor_pres, amrex::Real dsatvp, amrex::Real p)
{
    if ((p - sat_vapor_pres) >= sat_vapor_pres) {
        amrex::Real const denom = p - sat_vapor_pres;
        return dry_over_vapor_r * dsatvp * p / (denom * denom);
    }

    return amrex::Real(0);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void atmsim_satq_ice (amrex::Real t, amrex::Real p, amrex::Real &sat_ice_mixratio,
                SaturationFormula method = SaturationFormula::PolyFitVapor)
{
    sat_ice_mixratio = atmsim_satq_from_vp(atmsim_satvp_ice(t, method), p);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void atmsim_satq_water (amrex::Real t, amrex::Real p, amrex::Real &q_sat_water,
                SaturationFormula method = SaturationFormula::PolyFitVapor)
{
    q_sat_water = atmsim_satq_from_vp(atmsim_satvp_water(t, method), p);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void atmsim_dsatq_ice (amrex::Real t, amrex::Real p, amrex::Real &dsatq_ice,
                  SaturationFormula method = SaturationFormula::PolyFitVapor)
{
    SatPressureDeriv const es = atmsim_satvp_ice_pair(t, method);
    dsatq_ice = atmsim_dsatq_from_vp(es.sat_vapor_pres, es.dsatvp, p);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void atmsim_dsatq_water (amrex::Real t, amrex::Real p, amrex::Real &dsatq_water,
                  SaturationFormula method = SaturationFormula::PolyFitVapor)
{
    SatPressureDeriv const es = atmsim_satvp_water_pair(t, method);
    dsatq_water = atmsim_dsatq_from_vp(es.sat_vapor_pres, es.dsatvp, p);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SatMixRatioDeriv atmsim_satq_ice_slope (amrex::Real t, amrex::Real p,
                                        SaturationFormula method = SaturationFormula::PolyFitVapor)
{
    SatPressureDeriv const es = atmsim_satvp_ice_pair(t, method);
    SatMixRatioDeriv q;
    q.mix_ratio = atmsim_satq_from_vp(es.sat_vapor_pres, p);
    q.dmix_dt   = atmsim_dsatq_from_vp(es.sat_vapor_pres, es.dsatvp, p);
    return q;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SatMixRatioDeriv atmsim_satq_water_slope (amrex::Real t, amrex::Real p,
                                          SaturationFormula method = SaturationFormula::PolyFitVapor)
{
    SatPressureDeriv const es = atmsim_satvp_water_pair(t, method);
    SatMixRatioDeriv q;
    q.mix_ratio = atmsim_satq_from_vp(es.sat_vapor_pres, p);
    q.dmix_dt   = atmsim_dsatq_from_vp(es.sat_vapor_pres, es.dsatvp, p);
    return q;
}
#endif
