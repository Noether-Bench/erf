#ifndef ATMSIM_SurfaceSimUtils_H
#define ATMSIM_SurfaceSimUtils_H

#include <AMReX_Algorithm.H>
#include <AMReX_BLassert.H>
#include <AMReX_Math.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <string>
#include "AtmSim_Constants.H"

struct surface_sim_data
{
public:
    amrex::Real fixed_roughness{amrex::Real(0.1)};
    amrex::Real kappa{VON_KARMAN};
    amrex::Real gravity{GRAVITY_ACCEL};
    amrex::Real boundary_temp_flux{zero};
    amrex::Real boundary_moist_flux{zero};

    amrex::Real charnock_coef_a{amrex::Real(0.0185)};
    amrex::Real charnock_coef_b1{one/amrex::Real(30.0)};
    amrex::Real charnock_coef_b2{amrex::Real(1260.0)};
    amrex::Real charnock_depth{amrex::Real(30.0)};
    amrex::Real charnock_coef_b = charnock_coef_b1 * std::log(charnock_coef_b2 / charnock_depth);
    bool viscous_correction{true};

    amrex::Real Cd{amrex::Real(0.001)};
    amrex::Real Ch{amrex::Real(0.001)};
    amrex::Real Cq{amrex::Real(0.001)};

    const amrex::Real convective_gust_coef = amrex::Real(1.2);
};


AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
surface_sim_bracket_floor (amrex::Real C)
{
    return amrex::max(amrex::min(amrex::Real(0.5) * C, amrex::Real(1.0)), amrex::Real(0.5));
}


inline constexpr amrex::Real surface_sim_zeta_lim = amrex::Real(100.0);

struct stability_funcs
{
    AMREX_GPU_HOST_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    calc_mom_psi_alt (amrex::Real zeta) const
    {
        if (zeta > 0) {
            amrex::Real x = std::pow(one + std::pow(zeta, amrex::Real(2.5)), one/amrex::Real(2.5));
            return ( -amrex::Real(6.1)*std::log(zeta + x) );
        } else {
            amrex::Real x = std::pow(one - amrex::Real(16.0)*zeta, fourth);
            amrex::Real psi_base_mom =  two * std::log(half_value * (one + x)) + std::log(half_value * (one + x * x)) -
                                   two * std::atan(x) + PiHalf;
            amrex::Real y = std::pow(one - amrex::Real(10.0)*zeta, one/three);
            amrex::Real psi_correction_mom = (three/two)*std::log((y*y + y + one)/three)
                                - std::sqrt(three)*std::atan((two*y + one)/std::sqrt(three))
                                + PI/std::sqrt(three);
            return ( (psi_base_mom + zeta*zeta*psi_correction_mom) / (one + zeta*zeta) );
        }
    }

    AMREX_GPU_HOST_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    calc_heat_psi_alt (amrex::Real zeta) const
    {
        if (zeta > 0) {
            amrex::Real x = std::pow(one + std::pow(zeta, amrex::Real(1.1)), one/amrex::Real(1.1));
            return ( -amrex::Real(5.3)*std::log(zeta + x) );
        } else {
            amrex::Real x = std::sqrt(one - amrex::Real(16.0)*zeta);
            amrex::Real psi_base_heat = two * std::log(half_value * (one + x));
            amrex::Real y = std::pow(one - amrex::Real(34.0)*zeta, one/three);
            amrex::Real psi_correction_heat = (three/two)*std::log((y*y + y + one)/three)
                                - std::sqrt(three)*std::atan((two*y + one)/std::sqrt(three))
                                + PI/std::sqrt(three);
            return ( (psi_base_heat + zeta*zeta*psi_correction_heat) / (one + zeta*zeta) );
        }
    }

    AMREX_GPU_HOST_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    calc_mom_gradient_alt (amrex::Real zeta) const
    {
        if (zeta >= 0) {
            const amrex::Real x    = std::pow(one + std::pow(zeta, amrex::Real(2.5)), one/amrex::Real(2.5));
            const amrex::Real x_zeta_slope = std::pow(one + std::pow(zeta, amrex::Real(2.5)), one/amrex::Real(2.5) - one)
                                   * std::pow(zeta, amrex::Real(1.5));
            return one + amrex::Real(6.1)*zeta*(one + x_zeta_slope)/(zeta + x);
        } else {
            const amrex::Real phi_base = one/std::pow(one - amrex::Real(16.0)*zeta, fourth);
            return blend_unstable_profile(zeta, phi_base, calc_mom_profile_fit(zeta), amrex::Real(10.0));
        }
    }

    AMREX_GPU_HOST_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    calc_heat_gradient_alt (amrex::Real zeta) const
    {
        if (zeta >= 0) {
            const amrex::Real x    = std::pow(one + std::pow(zeta, amrex::Real(1.1)), one/amrex::Real(1.1));
            const amrex::Real x_zeta_slope = std::pow(one + std::pow(zeta, amrex::Real(1.1)), one/amrex::Real(1.1) - one)
                                   * std::pow(zeta, amrex::Real(0.1));
            return one + amrex::Real(5.3)*zeta*(one + x_zeta_slope)/(zeta + x);
        } else {
            const amrex::Real x = std::sqrt(one - amrex::Real(16.0)*zeta);
            const amrex::Real phi_base = one/x;
            const amrex::Real psi_base = two * std::log(half_value * (one + x));
            return blend_unstable_profile(zeta, phi_base, psi_base, amrex::Real(34.0));
        }
    }

    AMREX_GPU_HOST_DEVICE
    AMREX_FORCE_INLINE
    static amrex::Real
    calc_mom_profile_fit (amrex::Real zeta)
    {
        const amrex::Real x = std::pow(one - amrex::Real(16.0)*zeta, fourth);
        return two * std::log(half_value * (one + x)) + std::log(half_value * (one + x * x)) -
               two * std::atan(x) + PiHalf;
    }

    AMREX_GPU_HOST_DEVICE
    AMREX_FORCE_INLINE
    static amrex::Real
    blend_unstable_profile (amrex::Real zeta, amrex::Real phi_base, amrex::Real psi_base, amrex::Real a)
    {
        const amrex::Real y     = std::pow(one - a*zeta, one/three);
        const amrex::Real yy    = y*y + y + one;
        const amrex::Real psi_correction = (three/two)*std::log(yy/three)
                                - std::sqrt(three)*std::atan((two*y + one)/std::sqrt(three))
                                + PI/std::sqrt(three);
        const amrex::Real psi_base_derivative = (one - phi_base)/zeta;
        const amrex::Real psi_correction_derivative = -a/(y*yy);
        const amrex::Real z2     = zeta*zeta;
        const amrex::Real den    = one + z2;
        const amrex::Real psi_derivative   = (psi_base_derivative + two*zeta*psi_correction + z2*psi_correction_derivative)/den
                                 - two*zeta*(psi_base + z2*psi_correction)/(den*den);
        return one - zeta*psi_derivative;
    }


    AMREX_GPU_HOST_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    calc_mom_psi (amrex::Real zeta) const
    {
        if (zeta > 0) {
            return m_quasi_normal ? quasi_normal_psi(zeta, m_quasi_normal_a_mom, m_quasi_normal_b_mom) : -stable_slope_mom * zeta;
        } else {
            amrex::Real x = std::sqrt(std::sqrt(one - unstable_coef_mom * zeta));
            return two * std::log(half_value * (one + x)) + std::log(half_value * (one + x * x)) -
                   two * std::atan(x) + PiHalf;
        }
    }

    AMREX_GPU_HOST_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    calc_heat_psi (amrex::Real zeta) const
    {
        if (zeta > 0) {
            return m_quasi_normal ? quasi_normal_psi(zeta, m_quasi_normal_a_heat, m_quasi_normal_b_heat) : -stable_slope_heat * zeta;
        } else {
            amrex::Real x = std::sqrt(one - unstable_coef_heat * zeta);
            return two * std::log(half_value * (one + x));
        }
    }

    AMREX_GPU_HOST_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    calc_mom_gradient (amrex::Real zeta) const
    {
        if (zeta > 0) {
            return m_quasi_normal ? quasi_normal_phi(zeta, m_quasi_normal_a_mom, m_quasi_normal_b_mom) : one + stable_slope_mom * zeta;
        } else {
            return one / std::sqrt(std::sqrt(one - unstable_coef_mom * zeta));
        }
    }

    AMREX_GPU_HOST_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    calc_heat_gradient (amrex::Real zeta) const
    {
        if (zeta > 0) {
            return m_quasi_normal ? quasi_normal_phi(zeta, m_quasi_normal_a_heat, m_quasi_normal_b_heat) : one + stable_slope_heat * zeta;
        } else {
            return one / std::sqrt(one - unstable_coef_heat * zeta);
        }
    }

    AMREX_GPU_HOST_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    calc_zeta_turning (amrex::Real C) const
    {
        if (!m_quasi_normal) {
            return amrex::max(C / (two * stable_slope_mom), (surface_sim_bracket_floor(C) - C) / stable_slope_mom);
        }
        if (!amrex::Math::isfinite(C)) { return C; }
        const amrex::Real b = m_quasi_normal_b_mom;
        const amrex::Real c = (m_quasi_normal_a_mom - m_quasi_normal_b_mom) / m_quasi_normal_b_mom;
        if (c <= zero) { return surface_sim_zeta_lim; }
        const amrex::Real bf = surface_sim_bracket_floor(C);
        amrex::Real lo = (C < bf) ? (std::exp((bf - C) / c) - one) / b : zero;
        auto f = [&] (amrex::Real z) {
            const amrex::Real s = one + b * z;
            return C + c * std::log(s) - three * c * b * z / s;
        };
        auto df = [&] (amrex::Real z) {
            const amrex::Real s = one + b * z;
            return c * b * (b * z - two) / (s * s);
        };
        const amrex::Real zeta_limit = surface_sim_zeta_lim;
        if (f(lo) <= zero) { return amrex::min(lo, zeta_limit); }
        amrex::Real hi = two / b;
        if (lo >= hi || f(hi) >= zero) { return zeta_limit; }
        amrex::Real z = half_value * (lo + hi);
        constexpr amrex::Real rtol = amrex::Real(1.0e-10);
        for (int n = 0; n < 30; ++n) {
            const amrex::Real fz = f(z);
            if (fz > zero) { lo = z; } else if (fz < zero) { hi = z; } else { break; }
            const amrex::Real d = df(z);
            amrex::Real zn = (d < zero) ? z - fz / d : half_value * (lo + hi);
            if (!(zn > lo && zn < hi)) { zn = half_value * (lo + hi); }
            const bool done = std::abs(zn - z) <= rtol * zn;
            z = zn;
            if (done) { break; }
        }
        return amrex::min(z, zeta_limit);
    }

    AMREX_GPU_HOST_DEVICE
    void
    configure_stable_branch (bool use_quasi_normal, amrex::Real am, amrex::Real bm,
                          amrex::Real ah, amrex::Real bh)
    {
        m_quasi_normal    = use_quasi_normal;
        m_quasi_normal_a_mom = am;
        m_quasi_normal_b_mom = bm;
        m_quasi_normal_a_heat = ah;
        m_quasi_normal_b_heat = bh;
    }

    AMREX_GPU_HOST_DEVICE
    bool uses_quasi_normal () const { return m_quasi_normal; }

private:
    AMREX_GPU_HOST_DEVICE
    AMREX_FORCE_INLINE
    static amrex::Real
    quasi_normal_psi (amrex::Real zeta, amrex::Real a, amrex::Real b)
    {
        return -((a - b) / b) * std::log(one + b * zeta);
    }

    AMREX_GPU_HOST_DEVICE
    AMREX_FORCE_INLINE
    static amrex::Real
    quasi_normal_phi (amrex::Real zeta, amrex::Real a, amrex::Real b)
    {
        return (one + a * zeta) / (one + b * zeta);
    }

    amrex::Real stable_slope_mom{amrex::Real(5.0)};
    amrex::Real stable_slope_heat{amrex::Real(5.0)};
    amrex::Real unstable_coef_mom{amrex::Real(16.0)};
    amrex::Real unstable_coef_heat{amrex::Real(16.0)};
    bool        m_quasi_normal{false};
    amrex::Real m_quasi_normal_a_mom{amrex::Real(2.5)};
    amrex::Real m_quasi_normal_b_mom{amrex::Real(0.2)};
    amrex::Real m_quasi_normal_a_heat{amrex::Real(2.5)};
    amrex::Real m_quasi_normal_b_heat{amrex::Real(0.2)};
};

inline stability_funcs
read_stability_funcs (amrex::ParmParse& pp, const std::string& who = "Surface layer")
{
    stability_funcs stab_fns;
    const std::string prefix = pp.getPrefix() + ".most.";
    std::string name = "businger_dyer";
    pp.queryAdd("most.stability_function_kind", name);
    const char* keys[4] = {"qnse_stab_a_mom", "qnse_stab_b_mom", "qnse_stab_a_heat", "qnse_stab_b_heat"};
    amrex::Real coef[4] = {amrex::Real(2.5), amrex::Real(0.2), amrex::Real(2.5), amrex::Real(0.2)};
    auto given = false;
    for (int n = 0; n < 4; ++n) {
        const std::string key = std::string("most.") + keys[n];
        given = pp.query(key.c_str(), coef[n]) || given;
    }
    if (name == "qnse") {
        for (int n = 0; n < 4; ++n) {
            if (!amrex::Math::isfinite(coef[n])) {
                amrex::Abort(prefix + keys[n] + " must be finite");
            }
        }
        for (int n = 1; n < 4; n += 2) {
            if (!(coef[n] > zero)) {
                amrex::Abort(prefix + keys[n] + " must be positive (phi = (1 + a zeta)/(1 + b zeta))");
            }
            if (coef[n-1] <= coef[n]) {
                amrex::Abort(prefix + keys[n-1] + " must exceed " + prefix + keys[n] +
                             " (phi > 1 on the stable side)");
            }
        }
        stab_fns.configure_stable_branch(true, coef[0], coef[1], coef[2], coef[3]);
        amrex::Print() << who << " stable-side similarity functions: qnse (a_m " << coef[0]
                       << ", b_m " << coef[1] << ", a_h " << coef[2] << ", b_h " << coef[3] << ")\n";
    } else if (!(name == "businger_dyer")) {
        amrex::Abort(prefix + "stability_function_kind must be businger_dyer or qnse, not " + name);
    } else {
        if (given) {
            amrex::Abort(prefix + "qnse_stab_a_mom, qnse_stab_b_mom, qnse_stab_a_heat and qnse_stab_b_heat belong to " + prefix +
                         "stability_function_kind = qnse");
        }
    }
    return stab_fns;
}


AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
similarity_bracket (amrex::Real C, amrex::Real psi)
{
    return amrex::max(C - psi, surface_sim_bracket_floor(C));
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
surface_sim_rib_resid (const stability_funcs& stab_fns, amrex::Real C, amrex::Real Rib, amrex::Real zeta)
{
    const amrex::Real mom_bracket = similarity_bracket(C, stab_fns.calc_mom_psi_alt(zeta));
    const amrex::Real heat_bracket = similarity_bracket(C, stab_fns.calc_heat_psi_alt(zeta));
    return zeta - Rib * mom_bracket * mom_bracket / heat_bracket;
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
bool
similarity_rib_zeta_is_root (const stability_funcs& stab_fns, amrex::Real C, amrex::Real Rib,
                       amrex::Real zeta, amrex::Real delta)
{
    const amrex::Real rlo = surface_sim_rib_resid(stab_fns, C, Rib, zeta - delta);
    const amrex::Real rhi = surface_sim_rib_resid(stab_fns, C, Rib, zeta + delta);
    return (rlo > zero) != (rhi > zero) || rlo == zero || rhi == zero;
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
similarity_rib_zeta_bracketed (const stability_funcs& stab_fns, amrex::Real C, amrex::Real Rib,
                         amrex::Real zeta_initial, amrex::Real tol)
{
    auto resid = [&] (amrex::Real zeta) { return surface_sim_rib_resid(stab_fns, C, Rib, zeta); };

    amrex::Real a  = zeta_initial;
    amrex::Real ra = resid(a);
    if (ra == zero) { return a; }

    if (!amrex::Math::isfinite(ra)) { return ra; }

    const amrex::Real dir  = (ra > zero) ? amrex::Real(-1.0) : amrex::Real(1.0);
    const amrex::Real zeta_limit = dir * surface_sim_zeta_lim;
    auto step = [&] (amrex::Real z, amrex::Real dz) {
        return (dir > zero) ? amrex::min(z + dz, zeta_limit) : amrex::max(z - dz, zeta_limit);
    };
    amrex::Real h  = amrex::max(amrex::min(std::abs(ra),
                                           amrex::Real(0.1) * amrex::max(amrex::Real(one), std::abs(a))),
                                tol);
    amrex::Real b  = step(a, h);
    amrex::Real rb = resid(b);
    int nstep = 0;
    while ((rb > zero) == (ra > zero) && b != zeta_limit && nstep < 200) {
        a  = b;
        ra = rb;
        h *= two;
        b  = step(a, h);
        rb = resid(b);
        ++nstep;
    }
    if ((rb > zero) == (ra > zero)) { return zeta_limit; }

    int n = 0;
    while (std::abs(b - a) > tol && n < 60) {
        const amrex::Real m  = half_value * (a + b);
        const amrex::Real rm = resid(m);
        if ((rm > zero) == (ra > zero)) {
            a  = m;
            ra = rm;
        } else {
            b = m;
        }
        ++n;
    }
    return half_value * (a + b);
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
similarity_clamp_zeta (amrex::Real zeta, amrex::Real zeta_turning, bool& at_turning)
{
    at_turning = (zeta >= zeta_turning);
    return amrex::max(amrex::min(zeta, zeta_turning), -surface_sim_zeta_lim);
}

struct surface_sim_flux_scale
{
    amrex::Real temp{amrex::Real(1.0)};
    amrex::Real moisture_flag{amrex::Real(1.0)};
};

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
surface_sim_flux_scale
surface_sim_fold_flux_scale (bool at_turning, amrex::Real zeta_turning, amrex::Real ustar,
                      amrex::Real thv, amrex::Real tflux_sens_val, amrex::Real moist_flux_part,
                      bool vapor_flux_fixed, amrex::Real kappa, amrex::Real gravity,
                      amrex::Real ref_height)
{
    surface_sim_flux_scale scale;
    const amrex::Real temp_flux_sum = tflux_sens_val + moist_flux_part;
    if (!at_turning || temp_flux_sum >= zero) { return scale; }
    const amrex::Real fold_flux = -ustar * ustar * ustar * thv * zeta_turning / (kappa * gravity * ref_height);
    if (fold_flux <= temp_flux_sum) { return scale; }
    const bool sensible_flux_down = (tflux_sens_val < zero);
    const bool moist_flux_down = (vapor_flux_fixed && moist_flux_part < zero);
    const amrex::Real down = (sensible_flux_down ? tflux_sens_val : zero) + (moist_flux_down ? moist_flux_part : zero);
    if (down >= zero) { return scale; }
    const amrex::Real r = amrex::max((down + fold_flux - temp_flux_sum) / down, amrex::Real(0.0));
    if (sensible_flux_down) { scale.temp  = r; }
    if (moist_flux_down) { scale.moisture_flag = r; }
    return scale;
}

inline constexpr amrex::Real surface_sim_min_ustar = amrex::Real(0.001);

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
void
similarity_flux_outputs (const surface_sim_data& surf_params, bool vapor_flux_fixed, bool at_turning,
                   amrex::Real zeta_turning, amrex::Real C, amrex::Real heat_psi,
                   amrex::Real ustar, amrex::Real ref_height, amrex::Real tm,
                   amrex::Real tvm, amrex::Real qvm, amrex::Real vapor_flux_mo,
                   amrex::Real& mo_len, amrex::Real& temp_surf, amrex::Real& tstar_mf,
                   amrex::Real& surface_moisture, amrex::Real& moisture_scale)
{
    ustar = amrex::max(ustar, amrex::Real(surface_sim_min_ustar));
    const surface_sim_flux_scale scale = surface_sim_fold_flux_scale(at_turning, zeta_turning, ustar, tvm,
                                                       surf_params.boundary_temp_flux * (one + virtual_temp_coef * qvm),
                                                       vapor_flux_mo * virtual_temp_coef * tm, vapor_flux_fixed,
                                                       surf_params.kappa, surf_params.gravity, ref_height);
    if (at_turning) { mo_len = ref_height / zeta_turning; }
    const amrex::Real heat_bracket = similarity_bracket(C, heat_psi);
    const amrex::Real scaled_heat_flux  = scale.temp * surf_params.boundary_temp_flux;
    temp_surf = scaled_heat_flux * heat_bracket / (ustar * surf_params.kappa) + tm;
    tstar_mf = -scaled_heat_flux / ustar;
    if (vapor_flux_fixed) {
        const amrex::Real scaled_moist_flux = scale.moisture_flag * surf_params.boundary_moist_flux;
        surface_moisture = scaled_moist_flux * heat_bracket / (ustar * surf_params.kappa) + qvm;
        moisture_scale = -scaled_moist_flux / ustar;
    } else {
        moisture_scale = surf_params.kappa * (qvm - surface_moisture) / heat_bracket;
    }
}

struct surface_sim_aitken
{
    AMREX_GPU_HOST_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    update (amrex::Real velocity_iterate, int iter)
    {
        extrapolated = false;
        if (iter < start) { return velocity_iterate; }
        u0 = u1;
        u1 = u2;
        u2 = velocity_iterate;
        if (++n < 3) { return velocity_iterate; }
        const amrex::Real d = u2 - two * u1 + u0;
        const amrex::Real ua = (d != zero) ? u2 - (u2 - u1) * (u2 - u1) / d : velocity_iterate;
        const amrex::Real lo = half_value * amrex::min(u0, amrex::min(u1, u2));
        const amrex::Real hi = two * amrex::max(u0, amrex::max(u1, u2));
        if (d == zero || !(ua > lo && ua < hi)) {
            n = 0;
            return velocity_iterate;
        }
        u2 = ua;
        n  = 1;
        extrapolated = true;
        return ua;
    }

    int start{25};
    bool extrapolated{false};
    int n{0};
    amrex::Real u0{zero};
    amrex::Real u1{zero};
    amrex::Real u2{zero};
};


AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
air_nu_from_temp (amrex::Real temp_kelvin)
{
    amrex::Real TC = temp_kelvin - amrex::Real(273.15);
    return amrex::Real(1.326e-5)*(one + amrex::Real(6.542e-3)*TC + amrex::Real(8.301e-6)*TC*TC - amrex::Real(4.84e-9)*TC*TC*TC);
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
ustar_scaled_roughness (amrex::Real ustar,
                    amrex::Real charnock_coef_a,
                    amrex::Real nu,
                    bool viscous_correction)
{
    amrex::Real z0 = (charnock_coef_a / GRAVITY_ACCEL) * ustar * ustar;
    if (viscous_correction) {
        z0 += amrex::Real(0.11) * nu / std::max(ustar, amrex::Real(0.01));
    }
    return std::min(std::max(z0, amrex::Real(1.27e-7)), amrex::Real(2.85e-3));
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
depth_scaled_roughness (amrex::Real ustar,
                        amrex::Real charnock_coef_b)
{
    amrex::Real z0 = std::exp( (amrex::Real(2.7)*ustar - amrex::Real(1.8)/charnock_coef_b) / (ustar + amrex::Real(0.17)/charnock_coef_b) );
    return std::min(std::max(z0, amrex::Real(1.27e-7)), amrex::Real(1.0e-2));
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
wind_dependent_sea_roughness (amrex::Real ref_height,
                  amrex::Real umm,
                  amrex::Real ustar,
                  amrex::Real nu,
                  bool viscous_correction)
{
    amrex::Real wind_speed_10m = umm*std::log(amrex::Real(10.)/amrex::Real(1e-4)) / std::log(ref_height/amrex::Real(1e-4));
    amrex::Real Czc = amrex::Real(0.011) + amrex::Real(0.007)*std::min(std::max((wind_speed_10m-amrex::Real(10.))/amrex::Real(8.), amrex::Real(0.0)), amrex::Real(1.0));
    amrex::Real z0 = (Czc / GRAVITY_ACCEL) * ustar * ustar;
    if (viscous_correction) {
        z0 += amrex::Real(0.11) * nu / std::max(ustar, amrex::Real(0.01));
    }
    return std::min(std::max(z0, amrex::Real(1.27e-7)), amrex::Real(2.85e-3));
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
viscous_ustar_roughness (amrex::Real ustar,
                   amrex::Real nu,
                   bool viscous_correction)
{
    constexpr amrex::Real ozo{amrex::Real(1.59e-5)};
    amrex::Real zw  = std::min(std::pow(ustar/amrex::Real(1.06), amrex::Real(0.3)),amrex::Real(1.0));
    amrex::Real zn1 = amrex::Real(0.011)*ustar*ustar/GRAVITY_ACCEL + ozo;
    amrex::Real zn2 = amrex::Real(10.)*std::exp(-amrex::Real(9.5)*std::pow(ustar, -amrex::Real(.3333)));
    if (viscous_correction) {
        zn2 += amrex::Real(0.11) * nu / std::max(ustar, amrex::Real(0.01));
    }
    amrex::Real z0 = (amrex::Real(1.0)-zw) * zn1 + zw * zn2;
    return std::min(std::max(z0, amrex::Real(1.27e-7)), amrex::Real(2.85e-3));
}


AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
wave_field_roughness (amrex::Real sig_wave_height,
                       amrex::Real WaveLength,
                       amrex::Real eps,
                       amrex::Real ustar,
                       amrex::Real nu,
                       bool viscous_correction)
{

    amrex::Real z0 = amrex::Real(1200.0) * sig_wave_height * std::pow( sig_wave_height/(WaveLength+eps), amrex::Real(4.5) );
    if (viscous_correction) {
        z0 += amrex::Real(0.11) * nu / std::max(ustar, amrex::Real(0.01));
    }
    return std::min(std::max(z0, amrex::Real(1.27e-7)), amrex::Real(1.0e-2));
}


constexpr amrex::Real roughness_floor = amrex::Real(1.0e-7);

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
clamp_roughness_range (amrex::Real z0, amrex::Real ref_height) noexcept
{
    const amrex::Real roughness_lower = roughness_floor;
    const amrex::Real roughness_upper = amrex::min(amrex::Real(1.5), amrex::Real(0.5) * ref_height);
    return amrex::min(amrex::max(z0, roughness_lower), roughness_upper);
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
Estimate_roughness_length (amrex::Real ref_height,
                   amrex::Real MoLen,
                   amrex::Real umm,
                   amrex::Real ustar)
{
    stability_funcs stab_fns;
    amrex::Real zeta  = ref_height / MoLen;
    amrex::Real mom_psi = stab_fns.calc_mom_psi_alt(zeta);
    const amrex::Real arg = VON_KARMAN*umm/ustar + mom_psi;
    if (arg > std::log(ref_height / roughness_floor)) {
        return clamp_roughness_range(roughness_floor, ref_height);
    }
    amrex::Real z0    = ref_height / std::exp(arg);
    return clamp_roughness_range(z0, ref_height);
}
#endif
