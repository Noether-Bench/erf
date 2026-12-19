#ifndef ATMSIM_LOG_SHEAR_H_
#define ATMSIM_LOG_SHEAR_H_

#include <cmath>

#include <AMReX_Array4.H>
#include <AMReX_Box.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include "AtmSim_NumConst.H"

namespace log_law_fix {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
inv_height_xedge (const amrex::Array4<amrex::Real const>& z_node_heights, int i, int j, int k) noexcept
{
    return amrex::Real(4) / ( z_node_heights(i,j,k+1) + z_node_heights(i,j+1,k+1) - z_node_heights(i,j,k-1) - z_node_heights(i,j+1,k-1) );
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
inv_height_yedge (const amrex::Array4<amrex::Real const>& z_node_heights, int i, int j, int k) noexcept
{
    return amrex::Real(4) / ( z_node_heights(i,j,k+1) + z_node_heights(i+1,j,k+1) - z_node_heights(i,j,k-1) - z_node_heights(i+1,j,k-1) );
}

struct NearWallShearFields {
    amrex::Array4<amrex::Real const> u, v, s13, s23, wall_dist, z_node_heights;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
log_corrected_strain_rate_sq (int i, int j, int k, amrex::Real StrainRateSq,
                  const NearWallShearFields& fields, amrex::Real z0) noexcept
{
    const auto& u = fields.u;
    const auto& v = fields.v;
    const auto& s13 = fields.s13;
    const auto& s23 = fields.s23;
    const auto& d = fields.wall_dist;
    const auto& z_node_heights = fields.z_node_heights;
    const amrex::Real lower_spacing = amrex::Real(0.125) * ( z_node_heights(i,j,k+1) + z_node_heights(i+1,j,k+1) + z_node_heights(i,j+1,k+1) + z_node_heights(i+1,j+1,k+1)
                                                   - z_node_heights(i,j,k-1) - z_node_heights(i+1,j,k-1) - z_node_heights(i,j+1,k-1) - z_node_heights(i+1,j+1,k-1) );
    const amrex::Real upper_spacing = amrex::Real(0.125) * ( z_node_heights(i,j,k+2) + z_node_heights(i+1,j,k+2) + z_node_heights(i,j+1,k+2) + z_node_heights(i+1,j+1,k+2)
                                                   - z_node_heights(i,j,k  ) - z_node_heights(i+1,j,k  ) - z_node_heights(i,j+1,k  ) - z_node_heights(i+1,j+1,k  ) );
    const amrex::Real dc = d(i,j,k) + z0;
    const amrex::Real dm = dc - lower_spacing;
    const amrex::Real dp = dc + upper_spacing;
    if (!(dm > zero && dc > dm && dp > dc)) { return StrainRateSq; }
    const amrex::Real inv_log_slope = one / (dc * std::log(dp / dm));

    const amrex::Real u_grad_log = half_value * ( u(i,j,k+1) + u(i+1,j,k+1) - u(i,j,k-1) - u(i+1,j,k-1) ) * inv_log_slope;
    const amrex::Real v_grad_log = half_value * ( v(i,j,k+1) + v(i,j+1,k+1) - v(i,j,k-1) - v(i,j+1,k-1) ) * inv_log_slope;

    const amrex::Real u_grad_raw = fourth * ( (u(i  ,j,k  ) - u(i  ,j,k-1)) * inv_height_xedge(z_node_heights, i  ,j,k  )
                                        + (u(i  ,j,k+1) - u(i  ,j,k  )) * inv_height_xedge(z_node_heights, i  ,j,k+1)
                                        + (u(i+1,j,k  ) - u(i+1,j,k-1)) * inv_height_xedge(z_node_heights, i+1,j,k  )
                                        + (u(i+1,j,k+1) - u(i+1,j,k  )) * inv_height_xedge(z_node_heights, i+1,j,k+1) );
    const amrex::Real v_grad_raw = fourth * ( (v(i,j  ,k  ) - v(i,j  ,k-1)) * inv_height_yedge(z_node_heights, i,j  ,k  )
                                        + (v(i,j  ,k+1) - v(i,j  ,k  )) * inv_height_yedge(z_node_heights, i,j  ,k+1)
                                        + (v(i,j+1,k  ) - v(i,j+1,k-1)) * inv_height_yedge(z_node_heights, i,j+1,k  )
                                        + (v(i,j+1,k+1) - v(i,j+1,k  )) * inv_height_yedge(z_node_heights, i,j+1,k+1) );

    const amrex::Real strain_xz_raw = fourth * ( s13(i,j,k) + s13(i,j,k+1) + s13(i+1,j,k) + s13(i+1,j,k+1) );
    const amrex::Real strain_yz_raw = fourth * ( s23(i,j,k) + s23(i,j,k+1) + s23(i,j+1,k) + s23(i,j+1,k+1) );
    const amrex::Real strain_xz_corr = strain_xz_raw + half_value * (u_grad_log - u_grad_raw);
    const amrex::Real strain_yz_corr = strain_yz_raw + half_value * (v_grad_log - v_grad_raw);

    return amrex::max(amrex::Real(zero), StrainRateSq + two * (strain_xz_corr*strain_xz_corr - strain_xz_raw*strain_xz_raw)
                                   + two * (strain_yz_corr*strain_yz_corr - strain_yz_raw*strain_yz_raw));
}

inline void
fix_strain_in_box (const amrex::Box& bx, const amrex::Box& domain,
             const amrex::Array4<amrex::Real>& StrainRateSq,
             const NearWallShearFields& fields,
             const amrex::Array4<amrex::Real const>& z0)
{
    amrex::Box cbx = bx;
    cbx.setSmall(2, amrex::max(bx.smallEnd(2), domain.smallEnd(2) + 1));
    cbx.setBig  (2, amrex::min(bx.bigEnd(2)  , domain.bigEnd(2)   - 1));
    if (!cbx.ok()) { return; }
    amrex::ParallelFor(cbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        StrainRateSq(i,j,k) = log_corrected_strain_rate_sq(i, j, k, StrainRateSq(i,j,k), fields, z0(i,j,0));
    });
}

}

#endif
