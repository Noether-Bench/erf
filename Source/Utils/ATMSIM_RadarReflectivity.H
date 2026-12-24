#ifndef ATMSIM_RADAR_REFLECTIVITY_H_
#define ATMSIM_RADAR_REFLECTIVITY_H_

#include "AtmSim_StateData.H"



AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real peak_radar_dbz (amrex::Real rho_air_cell, amrex::Real tmk,
              amrex::Real qra, amrex::Real qsn, amrex::Real qgr,
              int rain_var_n0, int snow_var_n0, int graupel_var_n0, int use_liq_skin)
{
    using namespace amrex;

    qra = std::max(qra, Real(0.0));
    qsn = std::max(qsn, Real(0.0));
    qgr = std::max(qgr, Real(0.0));

    constexpr amrex::Real pi = Real(3.14159265358979323846);
    constexpr amrex::Real water_rho_const = Real(1000.0);
    constexpr amrex::Real rho_r  = Real(1000.0);
    constexpr amrex::Real snow_density  = Real(100.0);
    constexpr amrex::Real density_g  = Real(400.0);
    constexpr amrex::Real kelvin_offset = Real(273.15);
    constexpr amrex::Real alpha  = Real(0.224);
    constexpr amrex::Real gamma_z_moment = Real(720.0);

    constexpr amrex::Real rain_n0 = Real(8.e6);
    constexpr amrex::Real snow_n0 = Real(2.e7);
    constexpr amrex::Real graupel_n0 = Real(4.e6);

    constexpr amrex::Real r1 = Real(1.e-15);
    constexpr amrex::Real rain_n0_hi = Real(1.e10);
    constexpr amrex::Real gon  = Real(5.e7);
    constexpr amrex::Real rain_n0_lo    = Real(8.e6);
    constexpr amrex::Real rain_qr_ref    = Real(1.0e-4);
    constexpr amrex::Real rain_qr_width = fourth * rain_qr_ref;
    constexpr amrex::Real rain_n0_halfspan = (rain_n0_hi - rain_n0_lo) * Real(0.5);
    constexpr amrex::Real rain_n0_mid = (rain_n0_hi + rain_n0_lo) * Real(0.5);

    const amrex::Real rain_zcoef = gamma_z_moment * Real(1.e18) * std::pow(one / (pi * rho_r), Real(1.75));
    const amrex::Real snow_zcoef = gamma_z_moment * Real(1.e18) * std::pow(one / (pi * snow_density), Real(1.75))
                          * std::pow(snow_density / water_rho_const, two) * alpha;
    const amrex::Real graupel_zcoef = gamma_z_moment * Real(1.e18) * std::pow(one / (pi * density_g), Real(1.75))
                          * std::pow(density_g / water_rho_const, two) * alpha;

    amrex::Real snow_zcoef_liq = snow_zcoef;
    amrex::Real graupel_zcoef_liq = graupel_zcoef;
    if (use_liq_skin == 1 && tmk > kelvin_offset) {
        snow_zcoef_liq = snow_zcoef / alpha;
        graupel_zcoef_liq = graupel_zcoef / alpha;
    }

    amrex::Real snow_n0_eff = snow_n0;
    if (snow_var_n0 == 1) {
        amrex::Real celsius_temp_loc = std::min(-Real(0.001), tmk - kelvin_offset);
        snow_n0_eff = std::min(Real(2.0e8), Real(2.0e6) * std::exp(-Real(0.12) * celsius_temp_loc));
    }

    amrex::Real graupel_n0_eff = graupel_n0;
    if (graupel_var_n0 == 1) {
        if (qgr > r1) {
            graupel_n0_eff = Real(2.38) * std::pow(pi * density_g / (rho_air_cell * qgr), Real(0.92));
            graupel_n0_eff = std::max(Real(1.e4), std::min(graupel_n0_eff, gon));
        }
    }

    amrex::Real rain_n0_eff = rain_n0;
    if (rain_var_n0 == 1) {
        rain_n0_eff = rain_n0_hi;
        if (qra > r1) {
            rain_n0_eff = rain_n0_halfspan * std::tanh((rain_qr_ref - qra) / rain_qr_width) + rain_n0_mid;
        }
    }

    amrex::Real z_e = rain_zcoef  * std::pow(rho_air_cell * qra, Real(1.75)) / std::pow(rain_n0_eff, Real(0.75))
             + snow_zcoef_liq * std::pow(rho_air_cell * qsn, Real(1.75)) / std::pow(snow_n0_eff, Real(0.75))
             + graupel_zcoef_liq * std::pow(rho_air_cell * qgr, Real(1.75)) / std::pow(graupel_n0_eff, Real(0.75));

    z_e = std::max(z_e, Real(0.01));

    return Real(10.0) * std::log10(z_e);
}
#endif
