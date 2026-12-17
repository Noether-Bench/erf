#ifndef ATMSIM_TERRAIN_METRIC_H_
#define ATMSIM_TERRAIN_METRIC_H_

#include <AMReX.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AtmSim_IndexMap.H>
#include <cmath>
#include <AtmSim_NumConst.H>

using RecipSpacing = amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>;

void
fill_base_heights (int lev, const amrex::Geometry& geom,
                    amrex::MultiFab& z_phys_nd, amrex::MultiFab& z_phys_center,
                    amrex::Real height_shift = zero);

amrex::BoxArray
merge_boxes_vertical (const amrex::BoxArray& ba);


void
build_z_levels (amrex::Vector<amrex::Vector<amrex::Real>>& level_heights_stag,
              amrex::Vector<amrex::Vector<amrex::Real>>& stretch_dz_host,
              amrex::Vector<amrex::Gpu::DeviceVector<amrex::Real>>& stretch_dz_dev,
              amrex::Vector<amrex::Geometry> const& geom,
              amrex::Vector<amrex::IntVect>  const& ref_ratio,
              const amrex::Real grid_expansion_ratio,
              const amrex::Real dz0);

enum struct FineGridMode {
    None,
    Interpolate,
    Transform
};

FineGridMode
pick_refine_mode ();

void
build_fitted_heights (int lev, const amrex::Geometry& geom,
                            amrex::MultiFab& z_phys_nd,
                            amrex::Vector<amrex::Real> const& height_levels_h,
                            amrex::GpuArray<ATMSIM_BC, AMREX_SPACEDIM*2>& physical_bc_kind,
                            FineGridMode refine_mode = FineGridMode::None,
                            amrex::MultiFab const* heights_interp = nullptr,
                            bool is_moving_grid = false);

void
check_no_relief (int lev,
                       const amrex::MultiFab& z_phys_nd,
                       const amrex::Vector<amrex::Real>& height_levels_h);

void
check_top_planar (int lev,
                   const amrex::Geometry& geom,
                   const amrex::MultiFab& z_phys_nd);

void
build_level_terrain_grid (int lev, const amrex::Geometry& geom,
                         amrex::MultiFab& z_phys_nd,
                         amrex::Vector<amrex::Real> const& height_levels_h,
                         FineGridMode refine_mode = FineGridMode::None,
                         amrex::MultiFab const* heights_interp = nullptr);

void
build_fine_terrain_grid (int lev, const amrex::Geometry& geom,
                        amrex::MultiFab& z_phys_nd,
                        amrex::Vector<amrex::Real> const& height_levels_h,
                        FineGridMode refine_mode,
                        amrex::MultiFab const* heights_interp);

amrex::Real
find_terrain_min_dz (amrex::MultiFab& z_phys_nd);

void
refresh_stretched_dz (int lev,
                     amrex::Vector<amrex::Vector<amrex::Real>> const& level_heights_stag,
                     amrex::Vector<amrex::Vector<amrex::Real>>& stretch_dz_host,
                     amrex::Vector<amrex::Gpu::DeviceVector<amrex::Real>>& stretch_dz_dev);

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
Evaluate_Metric_zeta_AtCellCenter (const int &i, const int &j, const int &k,
                             const RecipSpacing& reciprocalSpacing,
                             const amrex::Array4<const amrex::Real>& z_node_heights)
{
    amrex::Real invSpacingZ = reciprocalSpacing[2];
    amrex::Real metric_zeta = fourth * invSpacingZ *
      ( z_node_heights(i+1,j,k+1) + z_node_heights(i+1,j+1,k+1) + z_node_heights(i,j,k+1) + z_node_heights(i,j+1,k+1)
      - z_node_heights(i+1,j,k  ) - z_node_heights(i+1,j+1,k  ) - z_node_heights(i,j,k  ) - z_node_heights(i,j+1,k  ) );
    return metric_zeta;
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
Evaluate_Metric_xi_AtCellCenter (const int &i, const int &j, const int &k,
                           const RecipSpacing& reciprocalSpacing,
                           const amrex::Array4<const amrex::Real>& z_node_heights)
{
    amrex::Real dxInv = reciprocalSpacing[0];
    amrex::Real metric_xi   = fourth * dxInv *
      ( z_node_heights(i+1,j,k) + z_node_heights(i+1,j+1,k) + z_node_heights(i+1,j,k+1) + z_node_heights(i+1,j+1,k+1)
      - z_node_heights(i  ,j,k) - z_node_heights(i  ,j+1,k) - z_node_heights(i  ,j,k+1) - z_node_heights(i  ,j+1,k+1) );
    return metric_xi;
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
Evaluate_Metric_eta_AtCellCenter (const int &i, const int &j, const int &k,
                            const RecipSpacing& reciprocalSpacing,
                            const amrex::Array4<const amrex::Real>& z_node_heights)
{
    amrex::Real invSpacingY = reciprocalSpacing[1];
    amrex::Real metric_eta  = fourth * invSpacingY *
      ( z_node_heights(i,j+1,k) + z_node_heights(i+1,j+1,k) + z_node_heights(i,j+1,k+1) + z_node_heights(i+1,j+1,k+1)
      - z_node_heights(i,j  ,k) - z_node_heights(i+1,j  ,k) - z_node_heights(i,j  ,k+1) - z_node_heights(i+1,j  ,k+1) );
    return metric_eta;
}


AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
Evaluate_Metric_zeta_AtIface (const int &i, const int &j, const int &k,
                        const RecipSpacing& reciprocalSpacing,
                        const amrex::Array4<const amrex::Real>& z_node_heights)
{
    amrex::Real metric_zeta = half_value * reciprocalSpacing[2] * ( (z_node_heights(i,j  ,k+1) - z_node_heights(i,j  ,k))
                                                       + (z_node_heights(i,j+1,k+1) - z_node_heights(i,j+1,k)) );
    return metric_zeta;
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
Evaluate_Metric_xi_AtIface (const int &i, const int &j, const int &k,
                      const RecipSpacing& reciprocalSpacing,
                      const amrex::Array4<const amrex::Real>& z_node_heights)
{
    amrex::Real metric_xi   = amrex::Real(0.125) * reciprocalSpacing[0] * (
      (z_node_heights(i+1,j  ,k  ) - z_node_heights(i-1,j  ,k  )) + (z_node_heights(i+1,j  ,k+1) - z_node_heights(i-1,j  ,k+1)) +
      (z_node_heights(i+1,j+1,k  ) - z_node_heights(i-1,j+1,k  )) + (z_node_heights(i+1,j+1,k+1) - z_node_heights(i-1,j+1,k+1)) );
    return metric_xi;
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
Evaluate_Metric_eta_AtIface (const int &i, const int &j, const int &k,
                       const RecipSpacing& reciprocalSpacing,
                       const amrex::Array4<const amrex::Real>& z_node_heights)
{
    amrex::Real metric_eta  = half_value * reciprocalSpacing[1] * ( (z_node_heights(i,j+1,k  ) - z_node_heights(i,j,k  ))
                                                       + (z_node_heights(i,j+1,k+1) - z_node_heights(i,j,k+1)) );
    return metric_eta;
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
Evaluate_Metric_zeta_AtJface (const int &i, const int &j, const int &k,
                        const RecipSpacing& reciprocalSpacing,
                        const amrex::Array4<const amrex::Real>& z_node_heights)
{
    amrex::Real metric_zeta = half_value * reciprocalSpacing[2] * ( (z_node_heights(i  ,j,k+1) - z_node_heights(i  ,j,k  ))
                                                       + (z_node_heights(i+1,j,k+1) - z_node_heights(i+1,j,k  )) );
    return metric_zeta;
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
Evaluate_Metric_xi_AtJface (const int &i, const int &j, const int &k,
                      const RecipSpacing& reciprocalSpacing,
                      const amrex::Array4<const amrex::Real>& z_node_heights)
{
    amrex::Real metric_xi   = half_value * reciprocalSpacing[0] * ( (z_node_heights(i+1,j,k  ) - z_node_heights(i,j,k  ))
                                                       + (z_node_heights(i+1,j,k+1) - z_node_heights(i,j,k+1)) );
    return metric_xi;
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
Evaluate_Metric_eta_AtJface (const int &i, const int &j, const int &k,
                       const RecipSpacing& reciprocalSpacing,
                       const amrex::Array4<const amrex::Real>& z_node_heights)
{
    amrex::Real metric_eta  = amrex::Real(0.125) * reciprocalSpacing[1] *
      ( (z_node_heights(i  ,j+1,k  ) - z_node_heights(i  ,j-1,k  )) + (z_node_heights(i  ,j+1,k+1) - z_node_heights(i  ,j-1,k+1)) +
        (z_node_heights(i+1,j+1,k  ) - z_node_heights(i+1,j-1,k  )) + (z_node_heights(i+1,j+1,k+1) - z_node_heights(i+1,j-1,k+1)) );
    return metric_eta;
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
Compute_scale_zeta_AtKface (const int &i, const int &j, const int &k,
                        const RecipSpacing& reciprocalSpacing,
                        const amrex::Array4<const amrex::Real>& z_node_heights)
{
    amrex::Real metric_zeta = amrex::Real(0.125) * reciprocalSpacing[2] *
      ( (z_node_heights(i  ,j  ,k+1) - z_node_heights(i  ,j  ,k-1)) + (z_node_heights(i+1,j  ,k+1) - z_node_heights(i+1,j  ,k-1)) +
        (z_node_heights(i  ,j+1,k+1) - z_node_heights(i  ,j+1,k-1)) + (z_node_heights(i+1,j+1,k+1) - z_node_heights(i+1,j+1,k-1)) );
    return metric_zeta;
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
Compute_scale_xi_AtKface (const int &i, const int &j, const int &k,
                      const RecipSpacing& reciprocalSpacing,
                      const amrex::Array4<const amrex::Real>& z_node_heights)
{
    amrex::Real metric_xi   = half_value * reciprocalSpacing[0] * ( (z_node_heights(i+1,j  ,k) - z_node_heights(i,j  ,k))
                                                       + (z_node_heights(i+1,j+1,k) - z_node_heights(i,j+1,k)) );
    return metric_xi;
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
Compute_scale_eta_AtKface (const int &i, const int &j, const int &k,
                       const RecipSpacing& reciprocalSpacing,
                       const amrex::Array4<const amrex::Real>& z_node_heights)
{
    amrex::Real metric_eta  = half_value * reciprocalSpacing[1] * ( (z_node_heights(i  ,j+1,k) - z_node_heights(i  ,j,k))
                                                       + (z_node_heights(i+1,j+1,k) - z_node_heights(i+1,j,k)) );
    return metric_eta;
}



AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
Compute_metric_zeta_EdgeK (const int &i, const int &j, const int &k,
                              const RecipSpacing& reciprocalSpacing,
                              const amrex::Array4<const amrex::Real>& z_node_heights)
{
    amrex::Real invSpacingZ = reciprocalSpacing[2];
    amrex::Real metric_zeta = invSpacingZ * (z_node_heights(i,j,k+1) - z_node_heights(i,j,k));
    return metric_zeta;
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
Eval_metric_xi_K_edge (const int &i, const int &j, const int &k,
                            const RecipSpacing& reciprocalSpacing,
                            const amrex::Array4<const amrex::Real>& z_node_heights)
{
    amrex::Real dxInv = reciprocalSpacing[0];
    amrex::Real metric_xi  = fourth * dxInv *
      ( z_node_heights(i+1,j,k) + z_node_heights(i+1,j,k+1)
      - z_node_heights(i-1,j,k) - z_node_heights(i-1,j,k+1) );
    return metric_xi;
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
Eval_metric_eta_K_edge (const int &i, const int &j, const int &k,
                             const RecipSpacing& reciprocalSpacing,
                             const amrex::Array4<const amrex::Real>& z_node_heights)
{
    amrex::Real invSpacingY = reciprocalSpacing[1];
    amrex::Real metric_eta = fourth * invSpacingY *
      ( z_node_heights(i,j+1,k) + z_node_heights(i,j+1,k+1)
      - z_node_heights(i,j-1,k) - z_node_heights(i,j-1,k+1) );
    return metric_eta;
}


AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
Compute_metric_zeta_EdgeJ (const int &i, const int &j, const int &k,
                              const RecipSpacing& reciprocalSpacing,
                              const amrex::Array4<const amrex::Real>& z_node_heights)
{
    amrex::Real invSpacingZ = reciprocalSpacing[2];
    amrex::Real metric_zeta = fourth * invSpacingZ * ( z_node_heights(i,j,k+1) + z_node_heights(i,j+1,k+1)
                                              - z_node_heights(i,j,k-1) - z_node_heights(i,j+1,k-1) );
    return metric_zeta;
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
Eval_metric_xi_J_edge (const int &i, const int &j, const int &k,
                            const RecipSpacing& reciprocalSpacing,
                            const amrex::Array4<const amrex::Real>& z_node_heights)
{
    amrex::Real dxInv = reciprocalSpacing[0];
    amrex::Real metric_xi = fourth * dxInv *
      ( z_node_heights(i+1,j+1,k) + z_node_heights(i+1,j  ,k)
      - z_node_heights(i-1,j+1,k) - z_node_heights(i-1,j  ,k) );
    return metric_xi;
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
Eval_metric_eta_J_edge (const int &i, const int &j, const int &k,
                             const RecipSpacing& reciprocalSpacing,
                             const amrex::Array4<const amrex::Real>& z_node_heights)
{
    amrex::Real invSpacingY = reciprocalSpacing[1];
    amrex::Real metric_eta = invSpacingY * ( z_node_heights(i,j+1,k) - z_node_heights(i,j,k) );
    return metric_eta;
}


AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
Compute_metric_zeta_EdgeI (const int &i, const int &j, const int &k,
                              const RecipSpacing& reciprocalSpacing,
                              const amrex::Array4<const amrex::Real>& z_node_heights)
{
    amrex::Real invSpacingZ = reciprocalSpacing[2];
    amrex::Real metric_zeta = fourth * invSpacingZ * ( z_node_heights(i,j,k+1) + z_node_heights(i+1,j,k+1)
                                              - z_node_heights(i,j,k-1) - z_node_heights(i+1,j,k-1) );
    return metric_zeta;
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
Eval_metric_xi_I_edge (const int &i, const int &j, const int &k,
                            const RecipSpacing& reciprocalSpacing,
                            const amrex::Array4<const amrex::Real>& z_node_heights)
{
    amrex::Real dxInv = reciprocalSpacing[0];
    amrex::Real metric_xi  = dxInv * ( z_node_heights(i+1,j,k) - z_node_heights(i,j,k) );
    return metric_xi;
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
Eval_metric_eta_I_edge (const int &i, const int &j, const int &k,
                             const RecipSpacing& reciprocalSpacing,
                             const amrex::Array4<const amrex::Real>& z_node_heights)
{
    amrex::Real invSpacingY = reciprocalSpacing[1];
    amrex::Real metric_eta = fourth * invSpacingY *
      ( z_node_heights(i+1,j+1,k) + z_node_heights(i,j+1,k)
      - z_node_heights(i+1,j-1,k) - z_node_heights(i,j-1,k) );
    return metric_eta;
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
Evaluate_Height_AtCellCenter (const int &i, const int &j, const int &k,
                        const amrex::Array4<const amrex::Real>& z_node_heights)
{
    const amrex::Real z_cc_field = amrex::Real(0.125)*(  z_node_heights(i  ,j  ,k) + z_node_heights(i  ,j  ,k+1)
                                                 + z_node_heights(i+1,j  ,k) + z_node_heights(i+1,j  ,k+1)
                                                 + z_node_heights(i  ,j+1,k) + z_node_heights(i  ,j+1,k+1)
                                                 + z_node_heights(i+1,j+1,k) + z_node_heights(i+1,j+1,k+1));

    return z_cc_field;
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
Compute_Height_OnFace (const int &i, const int &j, const int &k,
                   const amrex::Array4<const amrex::Real>& z_node_heights)
{
    const amrex::Real z_wface_val = fourth*( z_node_heights(i  ,j  ,k) + z_node_heights(i+1,j  ,k)
                                    + z_node_heights(i  ,j+1,k) + z_node_heights(i+1,j+1,k) );

    return z_wface_val;
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
Compute_AGL_AtCellCenter (const int &i, const int &j, const int &k,
                           const amrex::Array4<const amrex::Real>& z_surface_node,
                           const amrex::Array4<const amrex::Real>& z_node_heights)
{
    const amrex::Real z_cc_field = amrex::Real(0.125)*(  z_node_heights(i  ,j  ,k) + z_node_heights(i  ,j  ,k+1) +
                                                 + z_node_heights(i+1,j  ,k) + z_node_heights(i+1,j  ,k+1)
                                                 + z_node_heights(i  ,j+1,k) + z_node_heights(i  ,j+1,k+1)
                                                 + z_node_heights(i+1,j+1,k) + z_node_heights(i+1,j+1,k+1));
    const amrex::Real terrain_height_face = fourth*( z_surface_node(i  ,j  ,0) + z_surface_node(i  ,j+1,0)
                                     + z_surface_node(i+1,j  ,0) + z_surface_node(i+1,j+1,0));

    return (z_cc_field - terrain_height_face);
}



AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
ContravariantVelFromW (int& i, int& j, int& k, amrex::Real w,
            const amrex::Array4<const amrex::Real>& u_comp_view,
            const amrex::Array4<const amrex::Real>& v_comp_view,
            const amrex::Array4<const amrex::Real>& mapfac_ux,
            const amrex::Array4<const amrex::Real>& mapfac_vy,
            const amrex::Array4<const amrex::Real>& z_node_heights,
            const RecipSpacing& dxInv)
{
    amrex::Real zx_plus2  = Compute_Height_OnFace(i+2,j,k,z_node_heights);
    amrex::Real zx_plus1  = Compute_Height_OnFace(i+1,j,k,z_node_heights);
    amrex::Real zx_minus1  = Compute_Height_OnFace(i-1,j,k,z_node_heights);
    amrex::Real zx_minus2  = Compute_Height_OnFace(i-2,j,k,z_node_heights);
    amrex::Real slope_x_metric  = (amrex::Real(1.0/amrex::Real(12.0))*(zx_minus2 - zx_plus2)
                         + amrex::Real(8.0/amrex::Real(12.0))*(zx_plus1 - zx_minus1)) * dxInv[0];

    amrex::Real zy_plus2   = Compute_Height_OnFace(i,j+2,k,z_node_heights);
    amrex::Real zy_plus1   = Compute_Height_OnFace(i,j+1,k,z_node_heights);
    amrex::Real zy_minus1   = Compute_Height_OnFace(i,j-1,k,z_node_heights);
    amrex::Real zy_minus2   = Compute_Height_OnFace(i,j-2,k,z_node_heights);
    amrex::Real slope_y_metric  = (amrex::Real(1.0/amrex::Real(12.0))*(zy_minus2 - zy_plus2)
                          + amrex::Real(8.0/amrex::Real(12.0))*(zy_plus1 - zy_minus1)) * dxInv[1];

    amrex::Real u_hi = (k == 0) ? amrex::Real(1.5) *   u_comp_view(i+1,j  ,k  ) - half_value * u_comp_view(i+1,j  ,k+1)  :
                                  half_value * ( u_comp_view(i+1,j  ,k-1) +       u_comp_view(i+1,j  ,k  ) );
    amrex::Real u_lo = (k == 0) ? amrex::Real(1.5) *   u_comp_view(i  ,j  ,k  ) - half_value * u_comp_view(i  ,j  ,k+1)  :
                                  half_value * ( u_comp_view(i  ,j  ,k-1) +       u_comp_view(i  ,j  ,k  ) );
    amrex::Real map_scale_x_hi = mapfac_ux(i+1,j,0);
    amrex::Real map_scale_x_lo = mapfac_ux(i  ,j,0);

    amrex::Real v_hi = (k == 0) ? amrex::Real(1.5) *   v_comp_view(i  ,j+1,k  ) - half_value * v_comp_view(i  ,j+1,k+1)  :
                                  half_value * ( v_comp_view(i  ,j+1,k-1) +       v_comp_view(i  ,j+1,k  ) );
    amrex::Real v_lo = (k == 0) ? amrex::Real(1.5) *   v_comp_view(i  ,j  ,k  ) - half_value * v_comp_view(i  ,j  ,k+1)  :
                                  half_value * ( v_comp_view(i  ,j  ,k-1) +       v_comp_view(i  ,j  ,k  ) );
    amrex::Real map_scale_y_hi = mapfac_vy(i,j+1,0);
    amrex::Real map_scale_y_lo = mapfac_vy(i,j  ,0);

    amrex::Real u_terrain_shift = slope_x_metric  * half_value * ( u_hi*map_scale_x_hi + u_lo*map_scale_x_lo );
    amrex::Real v_terrain_shift = slope_y_metric * half_value * ( v_hi*map_scale_y_hi + v_lo*map_scale_y_lo );

    amrex::Real omega =  w - u_terrain_shift - v_terrain_shift;
    return omega;
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
OmegaToWind (int& i, int& j, int& k, amrex::Real omega,
            const amrex::Array4<const amrex::Real>& u_comp_view,
            const amrex::Array4<const amrex::Real>& v_comp_view,
            const amrex::Array4<const amrex::Real>& mapfac_ux,
            const amrex::Array4<const amrex::Real>& mapfac_vy,
            const amrex::Array4<const amrex::Real>& z_node_heights,
            const RecipSpacing& dxInv)
{
    amrex::Real zx_plus2  = Compute_Height_OnFace(i+2,j,k,z_node_heights);
    amrex::Real zx_plus1  = Compute_Height_OnFace(i+1,j,k,z_node_heights);
    amrex::Real zx_minus1  = Compute_Height_OnFace(i-1,j,k,z_node_heights);
    amrex::Real zx_minus2  = Compute_Height_OnFace(i-2,j,k,z_node_heights);
    amrex::Real slope_x_metric  = (amrex::Real(1.0/amrex::Real(12.0))*(zx_minus2 - zx_plus2)
                         + amrex::Real(8.0/amrex::Real(12.0))*(zx_plus1 - zx_minus1)) * dxInv[0];

    amrex::Real zy_plus2   = Compute_Height_OnFace(i,j+2,k,z_node_heights);
    amrex::Real zy_plus1   = Compute_Height_OnFace(i,j+1,k,z_node_heights);
    amrex::Real zy_minus1   = Compute_Height_OnFace(i,j-1,k,z_node_heights);
    amrex::Real zy_minus2   = Compute_Height_OnFace(i,j-2,k,z_node_heights);
    amrex::Real slope_y_metric  = (amrex::Real(1.0/amrex::Real(12.0))*(zy_minus2 - zy_plus2)
                          + amrex::Real(8.0/amrex::Real(12.0))*(zy_plus1 - zy_minus1)) * dxInv[1];

    amrex::Real u_hi = (k == 0) ? amrex::Real(1.5) *   u_comp_view(i+1,j  ,k  ) - half_value * u_comp_view(i+1,j  ,k+1)  :
                                  half_value           * ( u_comp_view(i+1,j  ,k-1) +          u_comp_view(i+1,j  ,k  ) );
    amrex::Real u_lo = (k == 0) ? amrex::Real(1.5) *   u_comp_view(i  ,j  ,k  ) - half_value * u_comp_view(i  ,j  ,k+1)  :
                                  half_value           * ( u_comp_view(i  ,j  ,k-1) +          u_comp_view(i  ,j  ,k  ) );
    amrex::Real map_scale_x_hi = mapfac_ux(i+1,j,0);
    amrex::Real map_scale_x_lo = mapfac_ux(i  ,j,0);

    amrex::Real v_hi = (k == 0) ? amrex::Real(1.5) *   v_comp_view(i  ,j+1,k  ) - half_value * v_comp_view(i  ,j+1,k+1)  :
                                  half_value           * ( v_comp_view(i  ,j+1,k-1) +          v_comp_view(i  ,j+1,k  ) );
    amrex::Real v_lo = (k == 0) ? amrex::Real(1.5) *   v_comp_view(i  ,j  ,k  ) - half_value * v_comp_view(i  ,j  ,k+1)  :
                                  half_value           * ( v_comp_view(i  ,j  ,k-1) +          v_comp_view(i  ,j  ,k  ) );
    amrex::Real map_scale_y_hi = mapfac_vy(i,j+1,0);
    amrex::Real map_scale_y_lo = mapfac_vy(i,j  ,0);

    amrex::Real u_terrain_shift = slope_x_metric  * half_value * ( u_hi*map_scale_x_hi + u_lo*map_scale_x_lo );
    amrex::Real v_terrain_shift = slope_y_metric * half_value * ( v_hi*map_scale_y_hi + v_lo*map_scale_y_lo );

    amrex::Real w = omega + u_terrain_shift + v_terrain_shift;
    return w;
}




AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
void
turn_scalar_flux (const int& i,
                    const int& j,
                    const int& klo,
                    const int&  ,
                    const amrex::Real& flux,
                    const RecipSpacing& dxInv,
                    const amrex::Array4<const amrex::Real>& phys_height_arr,
                    const amrex::Array4<amrex::Real>& nflux_x_arr,
                    const amrex::Array4<amrex::Real>& nflux_y_arr,
                    const amrex::Array4<amrex::Real>& nflux_z_arr)
{
    amrex::Real h_xi  = Evaluate_Metric_xi_AtCellCenter(i, j, klo, dxInv, phys_height_arr);
    amrex::Real h_eta = Evaluate_Metric_eta_AtCellCenter(i, j, klo, dxInv, phys_height_arr);
    amrex::Real InvNormalCell  = one / std::sqrt(one + h_xi*h_xi + h_eta*h_eta);
    nflux_x_arr(i,j,klo) = -h_xi  * flux * InvNormalCell;
    nflux_y_arr(i,j,klo) = -h_eta * flux * InvNormalCell;
    nflux_z_arr(i,j,klo) =          flux * InvNormalCell;
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
void
turn_stress_tensor (const int& i,
                      const int& j,
                      const int& klo,
                      const int&  ,
                      const amrex::Real& flux,
                      const RecipSpacing& dxInv,
                      const amrex::Array4<const amrex::Real>& phys_height_arr,
                      const amrex::Array4<const amrex::Real>& u_comp_view,
                      const amrex::Array4<const amrex::Real>& v_comp_view,
                      const amrex::Array4<const amrex::Real>& w_comp_view,
                      const amrex::Array4<amrex::Real>&  ,
                      const amrex::Array4<amrex::Real>&  ,
                      const amrex::Array4<amrex::Real>&  ,
                      const amrex::Array4<amrex::Real>&  ,
                      const amrex::Array4<amrex::Real>&  ,
                      const amrex::Array4<amrex::Real>& stress13_arr,
                      const amrex::Array4<amrex::Real>& stress31_arr,
                      const amrex::Array4<amrex::Real>& stress23_arr,
                      const amrex::Array4<amrex::Real>& stress32_arr)
{
    amrex::Array1D<amrex::Real,0,2> normal_hat;

    amrex::Array1D<amrex::Real,0,2> tangent_vel;

    amrex::Array1D<amrex::Real,0,2> cross_hat;

    amrex::Array2D<amrex::Real,0,2,0,2> basis_mat;

    amrex::Real h_xi   =   Evaluate_Metric_xi_AtIface(i, j, klo, dxInv, phys_height_arr);
    amrex::Real h_eta  =  Evaluate_Metric_eta_AtIface(i, j, klo, dxInv, phys_height_arr);
    amrex::Real h_zeta = Evaluate_Metric_zeta_AtIface(i, j, klo, dxInv, phys_height_arr);

    amrex::Real InvNormalIface = one/std::sqrt(one + h_xi*h_xi + h_eta*h_eta);
    normal_hat(0) = -InvNormalIface*h_xi; normal_hat(1) = -InvNormalIface*h_eta; normal_hat(2) = InvNormalIface;

    amrex::Real u    = u_comp_view(i,j,klo);
    amrex::Real v    = fourth * ( v_comp_view(i  ,j,klo) + v_comp_view(i  ,j+1,klo)
                                + v_comp_view(i-1,j,klo) + v_comp_view(i-1,j+1,klo) );
    amrex::Real w    = half_value * ( w_comp_view(i  ,j,klo) + w_comp_view(i-1,j  ,klo) );
    amrex::Real vel_normal = normal_hat(0)*u + normal_hat(1)*v + normal_hat(2)*w;
    tangent_vel(0) = u - vel_normal*normal_hat(0);
    tangent_vel(1) = v - vel_normal*normal_hat(1);
    tangent_vel(2) = w - vel_normal*normal_hat(2);
    amrex::Real tangent_speed_sq = tangent_vel(0)*tangent_vel(0)
                         + tangent_vel(1)*tangent_vel(1)
                         + tangent_vel(2)*tangent_vel(2);

    amrex::Real inv_tangent_speed = (tangent_speed_sq > zero) ? one/std::sqrt(tangent_speed_sq) : zero;
    for (int icol(0); icol<3; ++icol) {
        tangent_vel(icol) *= inv_tangent_speed;
    }

    cross_hat(0) =   normal_hat(1)*tangent_vel(2) - normal_hat(2)*tangent_vel(1);
    cross_hat(1) = -(normal_hat(0)*tangent_vel(2) - normal_hat(2)*tangent_vel(0));
    cross_hat(2) =   normal_hat(0)*tangent_vel(1) - normal_hat(1)*tangent_vel(0);

    int icol = 0;
    for (int row_idx(0); row_idx<3; ++row_idx) {
        basis_mat(icol,row_idx) = tangent_vel(row_idx);
    }
    icol = 1;
    for (int row_idx(0); row_idx<3; ++row_idx) {
        basis_mat(icol,row_idx) = cross_hat(row_idx);
    }
    icol = 2;
    for (int row_idx(0); row_idx<3; ++row_idx) {
        basis_mat(icol,row_idx) = normal_hat(row_idx);
    }

    amrex::Real T11    = two*basis_mat(0,0)*basis_mat(2,0)*flux;
    amrex::Real T22    = two*basis_mat(0,1)*basis_mat(2,1)*flux;
    amrex::Real T12    = (basis_mat(0,0)*basis_mat(2,1) + basis_mat(2,0)*basis_mat(0,1))*flux;
    amrex::Real T13    = (basis_mat(0,0)*basis_mat(2,2) + basis_mat(0,2)*basis_mat(2,0))*flux;
    amrex::Real T23    = (basis_mat(0,2)*basis_mat(2,1) + basis_mat(0,1)*basis_mat(2,2))*flux;

    stress13_arr(i,j,klo) =  -h_xi*T11 - h_eta*T12 + T13;
    stress31_arr(i,j,klo) = h_zeta*T13;

    stress23_arr(i,j,klo) =  -h_xi*T12 - h_eta*T22 + T23;
    stress32_arr(i,j,klo) = h_zeta*T23;
}
#endif
