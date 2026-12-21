
#ifndef ATMSIM_TERRAIN_RATE_BOUNDS_H_
#define ATMSIM_TERRAIN_RATE_BOUNDS_H_

#include <AMReX_Array4.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Algorithm.H>
#include <AMReX_Array.H>
#include <AMReX_Math.H>
#include <AMReX_REAL.H>

#include "AtmSim_NumConst.H"
#include "AtmSim_IndexMap.H"

#include <cmath>

struct TerrainCellExtents
{
    amrex::Real dx_span;
    amrex::Real dy_span;
    amrex::Real dz;
};

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
TerrainCellExtents
ComputeTerrainCellDiffs (int i, int j, int k,
                         const amrex::Array4<const amrex::Real>& z_node_heights) noexcept
{
    using amrex::Math::abs;
    TerrainCellExtents d;
    d.dx_span = fourth * ( abs(z_node_heights(i+1,j  ,k  ) - z_node_heights(i,j  ,k  ))
                         + abs(z_node_heights(i+1,j+1,k  ) - z_node_heights(i,j+1,k  ))
                         + abs(z_node_heights(i+1,j  ,k+1) - z_node_heights(i,j  ,k+1))
                         + abs(z_node_heights(i+1,j+1,k+1) - z_node_heights(i,j+1,k+1)) );
    d.dy_span = fourth * ( abs(z_node_heights(i  ,j+1,k  ) - z_node_heights(i  ,j,k  ))
                         + abs(z_node_heights(i+1,j+1,k  ) - z_node_heights(i+1,j,k  ))
                         + abs(z_node_heights(i  ,j+1,k+1) - z_node_heights(i  ,j,k+1))
                         + abs(z_node_heights(i+1,j+1,k+1) - z_node_heights(i+1,j,k+1)) );
    d.dz      = fourth * ( (z_node_heights(i  ,j  ,k+1) - z_node_heights(i  ,j  ,k))
                         + (z_node_heights(i+1,j  ,k+1) - z_node_heights(i+1,j  ,k))
                         + (z_node_heights(i  ,j+1,k+1) - z_node_heights(i  ,j+1,k))
                         + (z_node_heights(i+1,j+1,k+1) - z_node_heights(i+1,j+1,k)) );
    return d;
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
SlopeLimitFactor (const TerrainCellExtents& d) noexcept
{
    const amrex::Real a = std::sqrt(d.dx_span*d.dx_span + d.dy_span*d.dy_span) / d.dz;
    return amrex::max(a, amrex::Real(1.0));
}

constexpr amrex::Real smag2d_ref_speed = amrex::Real(10.0);
constexpr amrex::Real smag2d_shear_min   = amrex::Real(1.0e-3);

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
TerrainLimitedViscosity (amrex::Real nu, amrex::Real shear_mag, amrex::Real FilterWidthH,
                        amrex::Real alpha, amrex::Real horiz_cap, bool slope_limiter_on) noexcept
{
    if (horiz_cap > zero) {
        const amrex::Real visc_cap = horiz_cap * FilterWidthH;
        nu = (nu < visc_cap) ? nu : visc_cap;
    }
    if (slope_limiter_on) {
        const amrex::Real shear_threshold = amrex::max(amrex::Real(smag2d_ref_speed) / FilterWidthH,
                                                 amrex::Real(smag2d_shear_min));
        nu = (shear_mag > shear_threshold) ? nu / (alpha*alpha) : nu / alpha;
    }
    return nu;
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
MomentumTransportRate (amrex::Real rho, amrex::Real visc_h, amrex::Real visc_v,
                       amrex::Real a, amrex::Real b, amrex::Real h2, amrex::Real inv_vert_spacing_sq,
                       amrex::Real expl_uv, amrex::Real metric_weight = one) noexcept
{
    const amrex::Real xa   = std::sqrt(a * inv_vert_spacing_sq);
    const amrex::Real xb   = std::sqrt(b * inv_vert_spacing_sq);
    const amrex::Real r_u  = visc_h * (two*a + b) + expl_uv * visc_v * inv_vert_spacing_sq + visc_v * xa;
    const amrex::Real r_v  = visc_h * (a + two*b) + expl_uv * visc_v * inv_vert_spacing_sq + visc_v * xb;
    const amrex::Real r_w  = visc_v * (a + b)     + two * visc_v * inv_vert_spacing_sq + visc_v * (xa + xb);
    const amrex::Real rate_uv = (r_u > r_v) ? r_u : r_v;
    const amrex::Real row  = (rate_uv > r_w) ? rate_uv : r_w;
    const amrex::Real visc_metric = metric_weight * visc_h;
    const amrex::Real visc_max  = (visc_metric > visc_v) ? visc_metric : visc_v;
    return ( row + two * visc_max * h2 * inv_vert_spacing_sq ) / rho;
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
StencilMaximum (int i, int j, int k, int n, const amrex::Array4<const amrex::Real>& a) noexcept
{
    amrex::Real m = a(i,j,k,n);
    for (int kk = -1; kk <= 1; ++kk) {
    for (int jj = -1; jj <= 1; ++jj) {
    for (int ii = -1; ii <= 1; ++ii) {
        const amrex::Real v = a(i+ii,j+jj,k+kk,n);
        m = (v > m) ? v : m;
    }}}
    return m;
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
StencilMinimumPositive (int i, int j, int k, int n, const amrex::Array4<const amrex::Real>& a,
                          amrex::Real fallback) noexcept
{
    amrex::Real m = fallback;
    bool found = false;
    for (int kk = -1; kk <= 1; ++kk) {
    for (int jj = -1; jj <= 1; ++jj) {
    for (int ii = -1; ii <= 1; ++ii) {
        const amrex::Real v = a(i+ii,j+jj,k+kk,n);
        if (v > zero && (!found || v < m)) { m = v; found = true; }
    }}}
    return m;
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
ScalarTransportRate (amrex::Real rho, amrex::Real K_h, amrex::Real K_v,
                     amrex::Real a, amrex::Real b, amrex::Real h2, amrex::Real inv_vert_spacing_sq,
                     amrex::Real expl_vert, amrex::Real metric_weight = one) noexcept
{
    return ( K_h * (a + b) + metric_weight * K_h * h2 * inv_vert_spacing_sq + expl_vert * K_v * inv_vert_spacing_sq ) / rho;
}

struct TransportRateOptions
{
    bool dz_varies = false;
    bool has_moisture_terms       = false;
    bool has_tke_diff      = false;
    bool has_tracer  = false;
    bool terrain_implicit = false;
    amrex::Real expl_uv = one, th_frac = one, e_q = one, ke_frac = one;
    bool eddy_present    = true;
    amrex::Real molec_mom = zero, molec_theta = zero, molec_conc = zero;
    bool molec_rho_scaled = false;
    bool x_multi_cell = true, y_multi_cell = true;
};

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
void
CellTransportRates (int i, int j, int k,
                    const amrex::Array4<const amrex::Real>& s_arr,
                    const amrex::Array4<const amrex::Real>& k_index_arr,
                    const amrex::Array4<const amrex::Real>& z_node_heights,
                    amrex::Real mf_scale_x, amrex::Real mf_scale_y,
                    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& dxinv,
                    const TransportRateOptions& set,
                    amrex::Real& diff_rate_mom, amrex::Real& diff_rate_scal) noexcept
{
    const amrex::Real ax = (set.x_multi_cell) ? mf_scale_x * dxinv[0] : zero;
    const amrex::Real ay = (set.y_multi_cell) ? mf_scale_y * dxinv[1] : zero;
    amrex::Real dzinv = dxinv[2];
    amrex::Real h2    = zero;
    if (set.dz_varies) {
        const TerrainCellExtents d = ComputeTerrainCellDiffs(i,j,k,z_node_heights);
        dzinv = one / d.dz;
        const amrex::Real hx = ax * d.dx_span;
        const amrex::Real hy = ay * d.dy_span;
        h2 = hx*hx + hy*hy;
    }
    const amrex::Real rho = s_arr(i,j,k,ConsDensity_comp);
    if (!(rho > zero)) { diff_rate_mom = zero; diff_rate_scal = zero; return; }
    const amrex::Real rdiv   = StencilMinimumPositive(i,j,k,ConsDensity_comp,s_arr,rho);
    const amrex::Real a2     = ax*ax;
    const amrex::Real b2     = ay*ay;
    const amrex::Real inv_vert_spacing_sq = dzinv*dzinv;
    auto K = [&] (int n) -> amrex::Real {
        return (set.eddy_present) ? StencilMaximum(i,j,k,n,k_index_arr) : zero;
    };
    const amrex::Real molec_dens = (set.molec_rho_scaled) ? StencilMaximum(i,j,k,ConsDensity_comp,s_arr) : one;
    const amrex::Real mom_molec = set.molec_mom * molec_dens;
    const amrex::Real th_molec  = set.molec_theta  * molec_dens;
    const amrex::Real m_c   = set.molec_conc   * molec_dens;
    diff_rate_mom = MomentumTransportRate(rdiv, K(EddyCoeffIds::Viscosity_h) + mom_molec, K(EddyCoeffIds::Viscosity_v) + mom_molec,
                                     a2, b2, h2, inv_vert_spacing_sq, set.expl_uv, (set.terrain_implicit ? set.expl_uv : one));
    amrex::Real rs = ScalarTransportRate(rdiv, K(EddyCoeffIds::PotTemp_h) + th_molec, K(EddyCoeffIds::PotTemp_v) + th_molec,
                                         a2, b2, h2, inv_vert_spacing_sq, set.th_frac, (set.terrain_implicit ? set.th_frac : one));
    if (set.has_moisture_terms) {
        rs = amrex::max(rs, ScalarTransportRate(rdiv, K(EddyCoeffIds::Q_h) + m_c, K(EddyCoeffIds::Q_v) + m_c,
                                                a2, b2, h2, inv_vert_spacing_sq, set.e_q, (set.terrain_implicit ? set.e_q : one)));
    }
    if (set.has_tke_diff) {
        rs = amrex::max(rs, ScalarTransportRate(rdiv, K(EddyCoeffIds::TurbEnergy_h), K(EddyCoeffIds::TurbEnergy_v),
                                                a2, b2, h2, inv_vert_spacing_sq, set.ke_frac, (set.terrain_implicit ? set.ke_frac : one)));
    }
    if (set.has_tracer) {
        rs = amrex::max(rs, ScalarTransportRate(rdiv, K(EddyCoeffIds::Tracer_h) + m_c, K(EddyCoeffIds::Tracer_v) + m_c,
                                                a2, b2, h2, inv_vert_spacing_sq, one));
    }
    diff_rate_scal = rs;
}

inline bool
SlopeLogDue (bool new_grids, bool terrain_in_motion)
{
    return new_grids || terrain_in_motion;
}

inline bool
SlopeLogPrint (bool force, amrex::Real slope_factor_max, amrex::Real slope_factor_last)
{
    return force || std::abs(slope_factor_max - slope_factor_last) > amrex::Real(0.01) * slope_factor_last;
}

template <typename V>
amrex::Real
ExplicitStageWeight (int rk_stage_total, const V& fac, bool implicit)
{
    if (!implicit || static_cast<int>(fac.size()) < rk_stage_total) { return one; }
    for (int k = 0; k < rk_stage_total; ++k) {
        const double fk = static_cast<double>(fac[k]);
        if (!(fk >= 0.0 && fk <= 1.0)) { return one; }
    }
    auto f = [&] (int k) { return static_cast<double>(fac[k]); };
    if (rk_stage_total == 3) {
        return (f(0) >= 0.5 && f(1) >= 1.0) ? zero : one;
    }
    if (rk_stage_total == 2) {
        return (f(0) >= 1.0) ? zero : one;
    }
    return one;
}

#endif
