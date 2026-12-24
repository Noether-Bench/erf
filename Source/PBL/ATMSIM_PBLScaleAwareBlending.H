
#ifndef ATMSIM_PBL_SCALE_AWARE_BLENDING_H
#define ATMSIM_PBL_SCALE_AWARE_BLENDING_H

#include <AMReX_REAL.H>
#include <AMReX_GpuQualifiers.H>
#include <cmath>

template <typename FloatT>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
FloatT pbl_scale_weight (FloatT dx,
                         FloatT blend_transition_length) noexcept
{
    const FloatT L  = amrex::max(blend_transition_length, FloatT(0.0));
    const FloatT d2 = dx * dx;
    return d2 / (L * L + d2);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real pbl_smag_ceiling (amrex::Real dx,
                                  amrex::Real StrainRateSq,
                                  amrex::Real C_s) noexcept
{
    const amrex::Real mixing_length = C_s * dx;
    return mixing_length * mixing_length * std::sqrt(2.0 * amrex::max(StrainRateSq, amrex::Real(0.0)));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real pbl_powerlaw_ceiling (amrex::Real dx,
                                     amrex::Real powerlaw_coeff) noexcept
{
    return powerlaw_coeff * std::pow(dx, amrex::Real(4.0) / amrex::Real(3.0));
}

enum class BlendCeiling { PowerLaw, StrainRate };

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real pbl_blend_capped (amrex::Real K_h,
                                   amrex::Real dx,
                                   amrex::Real blend_transition_length,
                                   amrex::Real C_s,
                                   amrex::Real powerlaw_coeff,
                                   amrex::Real StrainRateSq,
                                   BlendCeiling ceiling) noexcept
{
    if (blend_transition_length <= 0.0) return K_h;

    const amrex::Real f       = pbl_scale_weight(dx, blend_transition_length);
    const amrex::Real eddy_blended = K_h * f;

    amrex::Real eddy_ceiling;
    if (ceiling == BlendCeiling::StrainRate && StrainRateSq >= 0.0) {
        eddy_ceiling = pbl_smag_ceiling(dx, StrainRateSq, C_s);
    } else {
        eddy_ceiling = pbl_powerlaw_ceiling(dx, powerlaw_coeff);
    }
    return amrex::min(eddy_blended, eddy_ceiling);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real pbl_map_corrected_dx (amrex::Real width_nom,
                         amrex::Real mf_x,
                         amrex::Real mf_y) noexcept
{
    return width_nom / std::sqrt(amrex::max(mf_x * mf_y, amrex::Real(1.0e-12)));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real scale_mix_coeff (amrex::Real ustar,
                           amrex::Real conv_vel) noexcept
{
    if (conv_vel <= amrex::Real(1.0e-6)) {
        return amrex::Real(1.0);
    }
    const amrex::Real ustar_wstar_gap  = std::abs(amrex::max(ustar, amrex::Real(0.0)) / conv_vel - amrex::Real(0.5));
    const amrex::Real gap_tanh_arg = amrex::Real(-80.0) * ustar_wstar_gap + amrex::Real(14.0);
    const amrex::Real len_coef  = amrex::Real(0.5) * (std::tanh(gap_tanh_arg) + amrex::Real(3.0));
    return amrex::min(amrex::max(len_coef, amrex::Real(1.0)), amrex::Real(2.0));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real scale_local_dx (amrex::Real dx,
                               amrex::Real bl_height,
                               amrex::Real z_above_ground) noexcept
{
    const amrex::Real safe_bl_depth = amrex::max(bl_height, amrex::Real(10.0));
    const amrex::Real z_floored = amrex::max(z_above_ground, amrex::Real(1.0e-4));
    const amrex::Real dx_stretch = amrex::max(amrex::Real(0.2) * safe_bl_depth / z_floored, amrex::Real(1.0));
    return amrex::max(dx, amrex::Real(0.0)) * dx_stretch;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real scale_nonlocal_theta_wt (amrex::Real d,
                             amrex::Real h) noexcept
{
    if (h <= amrex::Real(0.0)) {
        return amrex::Real(1.0);
    }
    const amrex::Real doh    = amrex::max(d, amrex::Real(0.0)) / h;
    const amrex::Real rel_depth_sq   = doh * doh;
    const amrex::Real rel_depth_pow875 = std::pow(doh, amrex::Real(0.875));
    const amrex::Real num    = rel_depth_sq + amrex::Real(0.936) * rel_depth_pow875 - amrex::Real(1.110);
    const amrex::Real den    = rel_depth_sq + amrex::Real(0.312) * rel_depth_pow875 + amrex::Real(0.329);
    const amrex::Real wt_theta_nonlocal  = amrex::Real(0.243) * (num / den) + amrex::Real(0.757);
    return amrex::min(amrex::max(wt_theta_nonlocal, amrex::Real(0.0)), amrex::Real(1.0));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real scale_local_theta_wt (amrex::Real d,
                            amrex::Real h) noexcept
{
    if (h <= amrex::Real(0.0)) {
        return amrex::Real(1.0);
    }
    const amrex::Real doh   = amrex::max(d, amrex::Real(0.0)) / h;
    const amrex::Real rel_depth_sq  = doh * doh;
    const amrex::Real rel_depth_sqrt = std::sqrt(doh);
    const amrex::Real num   = rel_depth_sq + amrex::Real(0.870) * rel_depth_sqrt - amrex::Real(0.913);
    const amrex::Real den   = rel_depth_sq + amrex::Real(0.153) * rel_depth_sqrt + amrex::Real(0.278);
    const amrex::Real wt_theta_local  = amrex::Real(0.280) * (num / den) + amrex::Real(0.720);
    return amrex::min(amrex::max(wt_theta_local, amrex::Real(0.0)), amrex::Real(1.0));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real scale_moisture_wt (amrex::Real d,
                          amrex::Real h) noexcept
{
    if (h <= amrex::Real(0.0)) {
        return amrex::Real(1.0);
    }
    const amrex::Real doh  = amrex::max(d, amrex::Real(0.0)) / h;
    const amrex::Real rel_depth_sq = doh * doh;
    const amrex::Real num  = rel_depth_sq - amrex::Real(0.098);
    const amrex::Real den  = rel_depth_sq + amrex::Real(0.106);
    const amrex::Real pq   = amrex::Real(0.5) * (num / den) + amrex::Real(0.5);
    return amrex::min(amrex::max(pq, amrex::Real(0.0)), amrex::Real(1.0));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real scale_momentum_wt (amrex::Real d,
                          amrex::Real h) noexcept
{
    if (h <= amrex::Real(0.0)) {
        return amrex::Real(1.0);
    }
    const amrex::Real doh   = amrex::max(d, amrex::Real(0.0)) / h;
    const amrex::Real rel_depth_sq  = doh * doh;
    const amrex::Real rel_depth_pow23 = std::pow(doh, amrex::Real(2.0) / amrex::Real(3.0));
    const amrex::Real num   = rel_depth_sq + amrex::Real(0.070) * rel_depth_pow23;
    const amrex::Real den   = rel_depth_sq + amrex::Real(0.142) * rel_depth_pow23 + amrex::Real(0.071);
    const amrex::Real pu    = num / den;
    return amrex::min(amrex::max(pu, amrex::Real(0.0)), amrex::Real(1.0));
}

#endif
