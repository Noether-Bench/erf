#ifndef ATMSIM_SIMPLIFIED_EBAL_H_
#define ATMSIM_SIMPLIFIED_EBAL_H_

#include <AMReX_GpuControl.H>
#include <AMReX_Math.H>
#include <AMReX_FArrayBox.H>
#include <cmath>

#include <AtmSim_Constants.H>
#include <AtmSim_MicrophysicsConstants.H>


AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real diagnose_ebal_residual (amrex::Real solar_net,
                                   amrex::Real thermal_net,
                                   amrex::Real hfx,
                                   amrex::Real lh,
                                   amrex::Real soil_heat_flux)
{
    if (!amrex::Math::isfinite(solar_net) || !amrex::Math::isfinite(thermal_net) ||
        !amrex::Math::isfinite(hfx) || !amrex::Math::isfinite(lh) || !amrex::Math::isfinite(soil_heat_flux)) {
        return 0.0;
    }

    amrex::Real net_radiation_flux = solar_net + thermal_net;

    amrex::Real ebal_residual = net_radiation_flux - hfx - lh - soil_heat_flux;

    return ebal_residual;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real compute_surface_temp_rate (amrex::Real ebal_residual,
                               amrex::Real t_s,
                               amrex::Real t_subsoil,
                               amrex::Real c_s,
                               amrex::Real tau)
{
    if (!amrex::Math::isfinite(ebal_residual) || !amrex::Math::isfinite(t_s) ||
        !amrex::Math::isfinite(t_subsoil) || !amrex::Math::isfinite(c_s) || !amrex::Math::isfinite(tau)) {
        return 0.0;
    }

    if (c_s <= 0.0 || tau <= 0.0) {
        return 0.0;
    }

    amrex::Real ebal_heat_rate = ebal_residual / c_s;
    amrex::Real restoring_term = (2.0 * PI / tau) * (t_s - t_subsoil);
    amrex::Real surf_temp_rate = ebal_heat_rate - restoring_term;

    return surf_temp_rate;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real ground_heat_flux_restoring (amrex::Real t_s,
                                            amrex::Real t_subsoil,
                                            amrex::Real c_s,
                                            amrex::Real tau)
{
    if (!amrex::Math::isfinite(t_s) || !amrex::Math::isfinite(t_subsoil) ||
        !amrex::Math::isfinite(c_s) || !amrex::Math::isfinite(tau)) {
        return amrex::Real(0.0);
    }
    if (c_s <= amrex::Real(0.0) || tau <= amrex::Real(0.0)) {
        return amrex::Real(0.0);
    }
    return c_s * (amrex::Real(2.0) * PI / tau) * (t_s - t_subsoil);
}

struct EbalMoistureTendency
{
    amrex::Real evap_total = amrex::Real(0.0);
    amrex::Real restore = amrex::Real(0.0);
    bool valid = false;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
EbalMoistureTendency split_surface_moisture_tendency (amrex::Real le,
                                          amrex::Real q_s,
                                          amrex::Real q_subsoil,
                                          amrex::Real d_s,
                                          amrex::Real moist_timescale)
{
    EbalMoistureTendency t;
    if (!amrex::Math::isfinite(le) || !amrex::Math::isfinite(q_s) ||
        !amrex::Math::isfinite(q_subsoil) || !amrex::Math::isfinite(d_s) || !amrex::Math::isfinite(moist_timescale)) {
        return t;
    }

    if (d_s <= 0.0 || moist_timescale <= 0.0) {
        return t;
    }


    t.evap_total = -(le / (L_v * bulk_dens_rain * d_s));
    t.restore = (1.0 / moist_timescale) * (q_s - q_subsoil);
    t.valid = true;
    return t;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real compute_surface_moisture_rate (amrex::Real le,
                               amrex::Real q_s,
                               amrex::Real q_subsoil,
                               amrex::Real d_s,
                               amrex::Real moist_timescale)
{
    const EbalMoistureTendency t = split_surface_moisture_tendency(le, q_s, q_subsoil, d_s, moist_timescale);
    return t.evap_total - t.restore;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real ebal_moisture_availability (amrex::Real q_s,
                                       amrex::Real wilt_limit,
                                       amrex::Real field_cap)
{
    if (!amrex::Math::isfinite(q_s) || !amrex::Math::isfinite(wilt_limit) ||
        !amrex::Math::isfinite(field_cap) || !(field_cap > wilt_limit)) {
        return amrex::Real(0.0);
    }
    const amrex::Real beta = (q_s - wilt_limit) / (field_cap - wilt_limit);
    return amrex::max(amrex::Real(0.0), amrex::min(amrex::Real(1.0), beta));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real ebal_canopy_resistance_no_vpd (amrex::Real stoma_res_min, amrex::Real stoma_res_max,
                                               amrex::Real rgl, amrex::Real opt_temp,
                                               amrex::Real lai, amrex::Real solar_down,
                                               amrex::Real canop_temp_val, amrex::Real soil_moist_factor)
{
    constexpr amrex::Real transp_resistance_cap = amrex::Real(1.0e6);
    if (!amrex::Math::isfinite(stoma_res_min) || !amrex::Math::isfinite(stoma_res_max) ||
        !amrex::Math::isfinite(rgl) || !amrex::Math::isfinite(opt_temp) ||
        !amrex::Math::isfinite(lai) || !amrex::Math::isfinite(solar_down) ||
        !amrex::Math::isfinite(canop_temp_val) || !amrex::Math::isfinite(soil_moist_factor) ||
        !(lai > amrex::Real(0.0)) || !(rgl > amrex::Real(0.0)) || !(stoma_res_max > amrex::Real(0.0))) {
        return transp_resistance_cap;
    }
    const amrex::Real f = amrex::Real(0.55) * amrex::Real(2.0) *
                          amrex::max(amrex::Real(0.0), solar_down) / (rgl * lai);
    const amrex::Real sw_stress = amrex::max(amrex::Real(1.0e-4), (f + stoma_res_min / stoma_res_max) / (amrex::Real(1.0) + f));
    const amrex::Real dt = opt_temp - canop_temp_val;
    const amrex::Real f_t = amrex::max(amrex::Real(1.0e-4), amrex::Real(1.0) - amrex::Real(0.0016) * dt * dt);
    const amrex::Real soil_stress = amrex::max(amrex::Real(1.0e-6), soil_moist_factor);
    return amrex::min(transp_resistance_cap, stoma_res_min / (lai * sw_stress * f_t * soil_stress));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real ebal_soil_evap_resistance (amrex::Real pottemp, amrex::Real sat_water_content,
                                             amrex::Real wilt_water_content, amrex::Real b,
                                             amrex::Real d1, amrex::Real p)
{
    constexpr amrex::Real evap_resistance_cap = amrex::Real(1.0e6);
    if (!amrex::Math::isfinite(pottemp) || !(pottemp >= amrex::Real(0.01)) ||
        !(sat_water_content > amrex::Real(0.0)) || !(b > amrex::Real(0.0)) || !(d1 > amrex::Real(0.0)) ||
        !(wilt_water_content < sat_water_content)) {
        return evap_resistance_cap;
    }
    const amrex::Real dry = amrex::Real(1.0) - amrex::min(amrex::Real(1.0), pottemp / sat_water_content);
    const amrex::Real dry_depth = d1 * (std::exp(std::pow(dry, p)) - amrex::Real(1.0)) /
                              (amrex::Real(2.71828) - amrex::Real(1.0));
    const amrex::Real soil_vapor_diffusivity = amrex::Real(2.2e-5) * sat_water_content * sat_water_content *
        std::pow(amrex::Real(1.0) - wilt_water_content / sat_water_content, amrex::Real(2.0) + amrex::Real(3.0) / b);
    return amrex::min(evap_resistance_cap, dry_depth / soil_vapor_diffusivity);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real ebal_soil_surface_humidity (amrex::Real pottemp, amrex::Real sat_water_content,
                                                amrex::Real sat_matric_pot, amrex::Real b,
                                                amrex::Real ground_temp)
{
    if (!amrex::Math::isfinite(pottemp) || !amrex::Math::isfinite(ground_temp) ||
        !(sat_water_content > amrex::Real(0.0)) || !(sat_matric_pot > amrex::Real(0.0)) ||
        !(b > amrex::Real(0.0)) || !(ground_temp > amrex::Real(0.0))) {
        return amrex::Real(1.0);
    }
    const amrex::Real psi = -sat_matric_pot * std::pow(amrex::max(amrex::Real(0.01), pottemp) / sat_water_content, -b);
    return std::exp(psi * amrex::Real(9.80616) / (amrex::Real(461.269) * ground_temp));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real ebal_soil_heat_capacity (amrex::Real pottemp, amrex::Real sat_water_content, amrex::Real soil_capacity)
{
    return pottemp * amrex::Real(4.188e6) + (amrex::Real(1.0) - sat_water_content) * soil_capacity +
           amrex::max(amrex::Real(0.0), sat_water_content - pottemp) * amrex::Real(1004.64);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real ebal_soil_thermal_conductivity (amrex::Real pottemp, amrex::Real sat_water_content, amrex::Real quartz_frac)
{
    const amrex::Real solid_conductivity = std::pow(amrex::Real(7.7), quartz_frac) *
                                     std::pow(amrex::Real(2.0), amrex::Real(1.0) - quartz_frac);
    const amrex::Real sat_conductivity = std::pow(solid_conductivity, amrex::Real(1.0) - sat_water_content) *
                                   std::pow(amrex::Real(0.57), sat_water_content);
    const amrex::Real gamma = (amrex::Real(1.0) - sat_water_content) * amrex::Real(2700.0);
    const amrex::Real dry_conductivity = (amrex::Real(0.135) * gamma + amrex::Real(64.7)) /
                                   (amrex::Real(2700.0) - amrex::Real(0.947) * gamma);
    const amrex::Real sat_frac_val = pottemp / sat_water_content;
    const amrex::Real wet_factor = (sat_frac_val > amrex::Real(0.1))
                              ? std::log10(sat_frac_val) + amrex::Real(1.0) : amrex::Real(0.0);
    return wet_factor * (sat_conductivity - dry_conductivity) + dry_conductivity;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real ebal_relax_heat_capacity (amrex::Real lambda, amrex::Real c, amrex::Real tau)
{
    return amrex::Real(0.5) * std::sqrt(lambda * c * tau / amrex::Real(3.14159265358979323846));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real ebal_soil_surface_heat_capacity (amrex::Real pottemp, amrex::Real sat_water_content,
                                            amrex::Real quartz_frac, amrex::Real soil_capacity,
                                            amrex::Real tau)
{
    const amrex::Real w = amrex::min(sat_water_content, amrex::max(amrex::Real(0.0), pottemp));
    return ebal_relax_heat_capacity(ebal_soil_thermal_conductivity(w, sat_water_content, quartz_frac),
                                           ebal_soil_heat_capacity(w, sat_water_content, soil_capacity), tau);
}

inline constexpr amrex::Real ebal_curve_ref_depth = amrex::Real(0.1);

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real ebal_soil_class_curve_sat (int category) noexcept
{
    switch (category) {
    case 1:  return amrex::Real(0.082);
    case 2:  return amrex::Real(0.098);
    case 3:  return amrex::Real(0.132);
    case 4:  return amrex::Real(0.153);
    case 6:  return amrex::Real(0.191);
    case 7:  return amrex::Real(0.213);
    case 8:  return amrex::Real(0.385);
    case 9:  return amrex::Real(0.227);
    case 10: return amrex::Real(0.421);
    case 11: return amrex::Real(0.375);
    case 12: return amrex::Real(0.342);
    default: return amrex::Real(0.0);
    }
}


struct EbalMoistureCurve
{
    amrex::Real k = amrex::Real(0.0);
    amrex::Real n = amrex::Real(1.0);
    amrex::Real wilt_mois_val = amrex::Real(0.0);
    amrex::Real sat_content = amrex::Real(1.0);

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static EbalMoistureCurve from_soil_params (amrex::Real sat_moisture_in, amrex::Real wilt_moisture_in, amrex::Real b,
                                  amrex::Real storage_at_sat, amrex::Real d_s) noexcept
    {
        EbalMoistureCurve c;
        if (!amrex::Math::isfinite(sat_moisture_in) || !amrex::Math::isfinite(wilt_moisture_in) ||
            !amrex::Math::isfinite(b) || !amrex::Math::isfinite(storage_at_sat) ||
            !amrex::Math::isfinite(d_s) || !(storage_at_sat > amrex::Real(0.0)) ||
            !(wilt_moisture_in > amrex::Real(0.0)) || !(sat_moisture_in > wilt_moisture_in) ||
            !(d_s > amrex::Real(0.0)) || b < amrex::Real(0.0)) {
            return c;
        }
        c.k = storage_at_sat * (d_s / ebal_curve_ref_depth);
        c.n = amrex::Real(0.5) * b + amrex::Real(1.0);
        c.wilt_mois_val = wilt_moisture_in;
        c.sat_content = sat_moisture_in;
        return c;
    }

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    bool active () const noexcept { return k > amrex::Real(0.0); }

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real at (amrex::Real q) const noexcept
    {
        if (!active()) { return amrex::Real(1.0); }
        const amrex::Real w = amrex::min(sat_content, amrex::max(wilt_mois_val, q));
        return k * std::pow(sat_content / w, n);
    }

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real phi (amrex::Real q) const noexcept
    {
        if (!active()) { return q; }
        if (q <= wilt_mois_val) { return (q - wilt_mois_val) / at(wilt_mois_val); }
        const amrex::Real scale = (n + amrex::Real(1.0)) * k * std::pow(sat_content, n);
        const amrex::Real n1 = n + amrex::Real(1.0);
        if (q <= sat_content) { return (std::pow(q, n1) - std::pow(wilt_mois_val, n1)) / scale; }
        return (std::pow(sat_content, n1) - std::pow(wilt_mois_val, n1)) / scale + (q - sat_content) / k;
    }

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real moist_from_phi (amrex::Real f) const noexcept
    {
        if (!active()) { return f; }
        if (f <= amrex::Real(0.0)) { return wilt_mois_val + f * at(wilt_mois_val); }
        const amrex::Real n1 = n + amrex::Real(1.0);
        const amrex::Real scale = n1 * k * std::pow(sat_content, n);
        const amrex::Real phi_sat = (std::pow(sat_content, n1) - std::pow(wilt_mois_val, n1)) / scale;
        if (f >= phi_sat) { return sat_content + (f - phi_sat) * k; }
        const amrex::Real q = std::pow(std::pow(wilt_mois_val, n1) + f * scale, amrex::Real(1.0) / n1);
        return amrex::min(sat_content, amrex::max(wilt_mois_val, q));
    }

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real advance (amrex::Real q, amrex::Real x) const noexcept
    {
        if (!active()) { return q + x; }
        if (!amrex::Math::isfinite(q) || !amrex::Math::isfinite(x) || x == amrex::Real(0.0)) {
            return q;
        }
        return moist_from_phi(phi(q) + x);
    }

    enum Component : int { K = 0, N, WiltWater, SatWater, MoistFieldCount };

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static EbalMoistureCurve read_from_field (const amrex::Array4<const amrex::Real>& a,
                                   int i, int j, int kk) noexcept
    {
        EbalMoistureCurve c;
        c.k = a(i, j, kk, K);
        c.n = a(i, j, kk, N);
        c.wilt_mois_val = a(i, j, kk, WiltWater);
        c.sat_content = a(i, j, kk, SatWater);
        return c;
    }
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real ebal_surface_moisture_curve (amrex::Real q_s, amrex::Real sat_content, amrex::Real wilt_mois_val,
                                     amrex::Real b, amrex::Real storage_at_sat, amrex::Real d_s) noexcept
{
    if (!amrex::Math::isfinite(q_s)) { return amrex::Real(1.0); }
    return EbalMoistureCurve::from_soil_params(sat_content, wilt_mois_val, b, storage_at_sat, d_s).at(q_s);
}

#endif
