#include "AtmSim_IndexMap.H"
#include "AtmSim_Interpolation.H"
#include <ATMSIM_TerrainGeometry.H>

template<typename Scheme_H, typename Scheme_V>
AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
XMomentumFluxDivergence_N (int i, int j, int k,
                       const amrex::Array4<const amrex::Real>& x_momentum_arr,
                       const amrex::Array4<const amrex::Real>& y_momentum_arr,
                       const amrex::Array4<const amrex::Real>& rho_zface_store,
                       Scheme_H scheme_u_h,
                       Scheme_V scheme_u_v,
                       const amrex::Array4<const amrex::Real>& inv_map_scale_ux,
                       const amrex::Array4<const amrex::Real>& inv_map_scale_uy,
                       const amrex::Array4<const amrex::Real>& inv_map_scale_vx,
                       const amrex::Real dxInv, const amrex::Real invSpacingY, const amrex::Real invSpacingZ)
{
    amrex::Real convectiveTendency;

    amrex::Real rho_u_mean_lo, rho_u_mean_hi;
    amrex::Real rho_v_mean_lo, rho_v_mean_hi;
    amrex::Real rho_w_mean_lo, rho_w_mean_hi;

    amrex::Real xface_flux_hi; amrex::Real xface_flux_lo;
    amrex::Real yface_flux_hi; amrex::Real yface_flux_lo;
    amrex::Real zface_flux_hi; amrex::Real zface_flux_lo;

    amrex::Real face_val_hi(zero), face_val_lo(zero);

    rho_u_mean_hi = half_value * (x_momentum_arr(i+1, j, k) * inv_map_scale_uy(i+1,j,0) + x_momentum_arr(i, j, k) * inv_map_scale_uy(i,j,0));
    scheme_u_h.ReconstructInX(i+1,j,k,0,face_val_hi,rho_u_mean_hi);
    xface_flux_hi = rho_u_mean_hi * face_val_hi;

    rho_u_mean_lo = half_value * (x_momentum_arr(i-1, j, k) * inv_map_scale_uy(i-1,j,0) + x_momentum_arr(i, j, k) * inv_map_scale_uy(i,j,0));
    scheme_u_h.ReconstructInX(i,j,k,0,face_val_lo,rho_u_mean_lo);
    xface_flux_lo = rho_u_mean_lo * face_val_lo;

    rho_v_mean_hi = half_value * (y_momentum_arr(i, j+1, k) * inv_map_scale_vx(i,j+1,0) + y_momentum_arr(i-1, j+1, k) * inv_map_scale_vx(i-1,j+1,0));
    scheme_u_h.ReconstructInY(i,j+1,k,0,face_val_hi,rho_v_mean_hi);
    yface_flux_hi = rho_v_mean_hi * face_val_hi;

    rho_v_mean_lo = half_value * (y_momentum_arr(i, j  , k) * inv_map_scale_vx(i,j  ,0) + y_momentum_arr(i-1, j  , k) * inv_map_scale_vx(i-1,j  ,0));
    scheme_u_h.ReconstructInY(i,j,k,0,face_val_lo,rho_v_mean_lo);
    yface_flux_lo = rho_v_mean_lo * face_val_lo;

    rho_w_mean_hi = half_value * (rho_zface_store(i, j, k+1) + rho_zface_store(i-1, j, k+1));
    scheme_u_v.ReconstructInZ(i,j,k+1,0,face_val_hi,rho_w_mean_hi);
    zface_flux_hi = rho_w_mean_hi * face_val_hi;

    rho_w_mean_lo = half_value * (rho_zface_store(i, j, k  ) + rho_zface_store(i-1, j, k  ));
    scheme_u_v.ReconstructInZ(i,j,k,0,face_val_lo,rho_w_mean_lo);
    zface_flux_lo = rho_w_mean_lo * face_val_lo;

    amrex::Real map_area_factor = 1 / (inv_map_scale_ux(i,j,0) * inv_map_scale_uy(i,j,0));

    convectiveTendency = (xface_flux_hi - xface_flux_lo) * dxInv * map_area_factor
                 + (yface_flux_hi - yface_flux_lo) * invSpacingY * map_area_factor
                 + (zface_flux_hi - zface_flux_lo) * invSpacingZ;

    return convectiveTendency;
}

template<typename Scheme_H, typename Scheme_V>
AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
YMomentumFluxDivergence_N (int i, int j, int k,
                       const amrex::Array4<const amrex::Real>& x_momentum_arr,
                       const amrex::Array4<const amrex::Real>& y_momentum_arr,
                       const amrex::Array4<const amrex::Real>& rho_zface_store,
                       Scheme_H scheme_v_h,
                       Scheme_V scheme_v_v,
                       const amrex::Array4<const amrex::Real>& inv_map_scale_uy,
                       const amrex::Array4<const amrex::Real>& inv_map_scale_vx,
                       const amrex::Array4<const amrex::Real>& inv_map_scale_vy,
                       const amrex::Real dxInv, const amrex::Real invSpacingY, const amrex::Real invSpacingZ)
{
    amrex::Real convectiveTendency;

    amrex::Real rho_u_mean_lo, rho_u_mean_hi;
    amrex::Real rho_v_mean_lo, rho_v_mean_hi;
    amrex::Real rho_w_mean_lo, rho_w_mean_hi;

    amrex::Real xface_flux_hi; amrex::Real xface_flux_lo;
    amrex::Real yface_flux_hi; amrex::Real yface_flux_lo;
    amrex::Real zface_flux_hi; amrex::Real zface_flux_lo;

    amrex::Real face_val_hi(zero), face_val_lo(zero);

    rho_u_mean_hi = half_value * (x_momentum_arr(i+1, j, k) * inv_map_scale_uy(i+1,j  ,0) + x_momentum_arr(i+1, j-1, k) * inv_map_scale_uy(i+1,j-1,0));
    scheme_v_h.ReconstructInX(i+1,j,k,0,face_val_hi,rho_u_mean_hi);
    xface_flux_hi = rho_u_mean_hi * face_val_hi;

    rho_u_mean_lo = half_value * (x_momentum_arr(i  , j, k) * inv_map_scale_uy(i  ,j  ,0) + x_momentum_arr(i  , j-1, k) * inv_map_scale_uy(i  ,j-1,0));
    scheme_v_h.ReconstructInX(i,j,k,0,face_val_lo,rho_u_mean_lo);
    xface_flux_lo = rho_u_mean_lo * face_val_lo;

    rho_v_mean_hi = half_value * (y_momentum_arr(i, j, k) * inv_map_scale_vx(i  ,j  ,0) + y_momentum_arr(i, j+1, k) * inv_map_scale_vx(i  ,j+1,0));
    scheme_v_h.ReconstructInY(i,j+1,k,0,face_val_hi,rho_v_mean_hi);
    yface_flux_hi = rho_v_mean_hi * face_val_hi;

    rho_v_mean_lo = half_value * (y_momentum_arr(i, j, k) * inv_map_scale_vx(i  ,j  ,0) + y_momentum_arr(i, j-1, k) * inv_map_scale_vx(i  ,j-1,0));
    scheme_v_h.ReconstructInY(i,j,k,0,face_val_lo,rho_v_mean_lo);
    yface_flux_lo = rho_v_mean_lo * face_val_lo;

    rho_w_mean_hi = half_value * (rho_zface_store(i, j, k+1) + rho_zface_store(i, j-1, k+1));
    scheme_v_v.ReconstructInZ(i,j,k+1,0,face_val_hi,rho_w_mean_hi);
    zface_flux_hi = rho_w_mean_hi * face_val_hi;

    rho_w_mean_lo = half_value * (rho_zface_store(i, j, k  ) + rho_zface_store(i, j-1, k  ));
    scheme_v_v.ReconstructInZ(i,j,k  ,0,face_val_lo,rho_w_mean_lo);
    zface_flux_lo = rho_w_mean_lo * face_val_lo;

    amrex::Real map_area_factor = 1 / (inv_map_scale_vx(i,j,0) * inv_map_scale_vy(i,j,0));

    convectiveTendency = (xface_flux_hi - xface_flux_lo) * dxInv * map_area_factor
                 + (yface_flux_hi - yface_flux_lo) * invSpacingY * map_area_factor
                 + (zface_flux_hi - zface_flux_lo) * invSpacingZ;

    return convectiveTendency;
}

template<typename Scheme_H, typename Scheme_V, typename WallScheme>
AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
ZMomentumFluxDivergence_N (int i, int j, int k,
                       const amrex::Array4<const amrex::Real>& x_momentum_arr,
                       const amrex::Array4<const amrex::Real>& y_momentum_arr,
                       const amrex::Array4<const amrex::Real>& rho_zface_store,
                       const amrex::Array4<const amrex::Real>& w,
                       Scheme_H   scheme_w_h,
                       Scheme_V   scheme_w_v,
                       WallScheme scheme_w_wall,
                       const amrex::Array4<const amrex::Real>& mf_scale_x,
                       const amrex::Array4<const amrex::Real>& mf_scale_y,
                       const amrex::Array4<const amrex::Real>& inv_map_scale_uy,
                       const amrex::Array4<const amrex::Real>& inv_map_scale_vx,
                       const AdvectionMethod vert_transport_kind,
                       const int z_face_lo, const int z_face_hi,
                       const amrex::Real dxInv, const amrex::Real invSpacingY, const amrex::Real invSpacingZ)
{

    amrex::Real convectiveTendency;

    amrex::Real rho_u_mean_lo, rho_u_mean_hi;
    amrex::Real rho_v_mean_lo, rho_v_mean_hi;
    amrex::Real rho_w_mean_lo, rho_w_mean_hi;

    amrex::Real xface_flux_hi; amrex::Real xface_flux_lo;
    amrex::Real yface_flux_hi; amrex::Real yface_flux_lo;
    amrex::Real zface_flux_hi; amrex::Real zface_flux_lo;

    amrex::Real face_val_hi(zero), face_val_lo(zero);

    rho_u_mean_hi = half_value * (x_momentum_arr(i+1, j, k) + x_momentum_arr(i+1, j, k-1)) * inv_map_scale_uy(i+1,j  ,0);
    scheme_w_h.ReconstructInX(i+1,j,k,0,face_val_hi,rho_u_mean_hi);
    xface_flux_hi = rho_u_mean_hi * face_val_hi;

    rho_u_mean_lo = half_value * (x_momentum_arr(i  , j, k) + x_momentum_arr(i  , j, k-1)) * inv_map_scale_uy(i  ,j  ,0);
    scheme_w_h.ReconstructInX(i,j,k,0,face_val_lo,rho_u_mean_lo);
    xface_flux_lo = rho_u_mean_lo * face_val_lo;

    rho_v_mean_hi = half_value * (y_momentum_arr(i, j+1, k) + y_momentum_arr(i, j+1, k-1)) * inv_map_scale_vx(i  ,j+1,0);
    scheme_w_h.ReconstructInY(i,j+1,k,0,face_val_hi,rho_v_mean_hi);
    yface_flux_hi = rho_v_mean_hi * face_val_hi;

    rho_v_mean_lo = half_value * (y_momentum_arr(i, j  , k) + y_momentum_arr(i, j  , k-1)) * inv_map_scale_vx(i  ,j  ,0);
    scheme_w_h.ReconstructInY(i,j,k,0,face_val_lo,rho_v_mean_lo);
    yface_flux_lo = rho_v_mean_lo * face_val_lo;


    if (k == z_face_hi) {
        zface_flux_hi =  rho_zface_store(i,j,k) * w(i,j,k);
    } else {
        rho_w_mean_hi = half_value * (rho_zface_store(i,j,k) + rho_zface_store(i,j,k+1));
        if (k == z_face_hi-1 || k == z_face_lo) {
            scheme_w_wall.ReconstructInZ(i,j,k+1,0,face_val_hi,rho_w_mean_hi,AdvectionMethod::Symmetric_2nd);
        } else if (k == z_face_hi-2 || k == z_face_lo+1) {
            if (vert_transport_kind != AdvectionMethod::Symmetric_2nd && vert_transport_kind != AdvectionMethod::Upwind_Order3) {
               scheme_w_wall.ReconstructInZ(i,j,k+1,0,face_val_hi,rho_w_mean_hi,AdvectionMethod::Central_Order4);
            } else {
               scheme_w_wall.ReconstructInZ(i,j,k+1,0,face_val_hi,rho_w_mean_hi,vert_transport_kind);
            }
        } else {
            scheme_w_v.ReconstructInZ(i,j,k+1,0,face_val_hi,rho_w_mean_hi);
        }
        zface_flux_hi = rho_w_mean_hi * face_val_hi;
    }


    if (k == z_face_lo) {
        zface_flux_lo = rho_zface_store(i,j,k) * w(i,j,k);
    } else {
        rho_w_mean_lo = half_value * (rho_zface_store(i,j,k) + rho_zface_store(i,j,k-1));
        if (k == z_face_lo+1 || k == z_face_hi) {
            scheme_w_wall.ReconstructInZ(i,j,k,0,face_val_lo,rho_w_mean_lo,AdvectionMethod::Symmetric_2nd);
        } else if (k == z_face_lo+2 || k == z_face_hi-1) {
            if (vert_transport_kind != AdvectionMethod::Symmetric_2nd && vert_transport_kind != AdvectionMethod::Upwind_Order3) {
                scheme_w_wall.ReconstructInZ(i,j,k,0,face_val_lo,rho_w_mean_lo,AdvectionMethod::Central_Order4);
            } else {
                scheme_w_wall.ReconstructInZ(i,j,k,0,face_val_lo,rho_w_mean_lo,vert_transport_kind);
            }
        } else {
            scheme_w_v.ReconstructInZ(i,j,k,0,face_val_lo,rho_w_mean_lo);
        }
        zface_flux_lo = rho_w_mean_lo * face_val_lo;
    }

    amrex::Real map_area_factor = mf_scale_x(i,j,0) * mf_scale_y(i,j,0);

    convectiveTendency = (xface_flux_hi - xface_flux_lo) * dxInv * map_area_factor
                 + (yface_flux_hi - yface_flux_lo) * invSpacingY * map_area_factor
                 + (zface_flux_hi - zface_flux_lo) * invSpacingZ;

    return convectiveTendency;
}

template<typename Scheme_H, typename Scheme_V, typename WallScheme>
void
MomentumFluxDivergenceWrapper_N (const amrex::Box& bxx, const amrex::Box& bxy, const amrex::Box& bxz,
                             const amrex::Array4<amrex::Real>& x_momentum_tendency,
                             const amrex::Array4<amrex::Real>& y_momentum_tendency,
                             const amrex::Array4<amrex::Real>& z_momentum_tendency,
                             const amrex::Array4<const amrex::Real>& x_momentum_arr,
                             const amrex::Array4<const amrex::Real>& y_momentum_arr,
                             const amrex::Array4<const amrex::Real>& rho_zface_store,
                             const amrex::Array4<const amrex::Real>& u,
                             const amrex::Array4<const amrex::Real>& v,
                             const amrex::Array4<const amrex::Real>& w,
                             const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
                             const amrex::Gpu::DeviceVector<amrex::Real>& stretch_dz_dev,
                             const amrex::Array4<const amrex::Real>& mf_scale_x,
                             const amrex::Array4<const amrex::Real>& inv_map_scale_ux,
                             const amrex::Array4<const amrex::Real>& inv_map_scale_vx,
                             const amrex::Array4<const amrex::Real>& mf_scale_y,
                             const amrex::Array4<const amrex::Real>& inv_map_scale_uy,
                             const amrex::Array4<const amrex::Real>& inv_map_scale_vy,
                             const amrex::Real upwind_weight_h,
                             const amrex::Real upwind_weight_v,
                             const AdvectionMethod vert_transport_kind,
                             const int z_face_lo, const int z_face_hi)
{
    Scheme_H scheme_u_h(u, upwind_weight_h); Scheme_V scheme_u_v(u, upwind_weight_v);
    Scheme_H scheme_v_h(v, upwind_weight_h); Scheme_V scheme_v_v(v, upwind_weight_v);
    Scheme_H scheme_w_h(w, upwind_weight_h); Scheme_V scheme_w_v(w, upwind_weight_v);
    WallScheme scheme_w_wall(w, upwind_weight_v);

    auto dxInv = reciprocalSpacing[0];
    auto invSpacingY = reciprocalSpacing[1];

    auto z_spacing_ptr = stretch_dz_dev.data();

    amrex::ParallelFor(bxx,
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        auto invSpacingZ = one/z_spacing_ptr[k];
        x_momentum_tendency(i, j, k) = -XMomentumFluxDivergence_N(i, j, k, x_momentum_arr, y_momentum_arr, rho_zface_store,
                                                    scheme_u_h, scheme_u_v,
                                                    inv_map_scale_ux, inv_map_scale_uy, inv_map_scale_vx,
                                                    dxInv, invSpacingY, invSpacingZ);
    });

    amrex::ParallelFor(bxy,
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        auto invSpacingZ = one/z_spacing_ptr[k];
        y_momentum_tendency(i, j, k) = -YMomentumFluxDivergence_N(i, j, k, x_momentum_arr, y_momentum_arr, rho_zface_store,
                                                    scheme_v_h, scheme_v_v,
                                                    inv_map_scale_uy, inv_map_scale_vx, inv_map_scale_vy,
                                                    dxInv, invSpacingY, invSpacingZ);
    });

    const int num_z_spacing = static_cast<int>(stretch_dz_dev.size());
    amrex::ParallelFor(bxz,
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        auto invSpacingZ = (k <= 0)    ? ((z_face_lo < 0) ? two / (z_spacing_ptr[0] + z_spacing_ptr[num_z_spacing-1]) : one / z_spacing_ptr[0]) :
                     (k >= num_z_spacing) ? ((z_face_lo < 0) ? two / (z_spacing_ptr[0] + z_spacing_ptr[num_z_spacing-1]) : one / z_spacing_ptr[num_z_spacing-1]) :
                                   two / (z_spacing_ptr[k] + z_spacing_ptr[k-1]);
        z_momentum_tendency(i, j, k) = -ZMomentumFluxDivergence_N(i, j, k, x_momentum_arr, y_momentum_arr, rho_zface_store, w,
                                                    scheme_w_h, scheme_w_v, scheme_w_wall,
                                                    mf_scale_x, mf_scale_y, inv_map_scale_uy, inv_map_scale_vx,
                                                    vert_transport_kind, z_face_lo, z_face_hi,
                                                    dxInv, invSpacingY, invSpacingZ);
    });
}

template<typename Scheme_H>
void
MomentumFluxDivergenceVert_N (const amrex::Box& bxx, const amrex::Box& bxy, const amrex::Box& bxz,
                          const amrex::Array4<amrex::Real>& x_momentum_tendency,
                          const amrex::Array4<amrex::Real>& y_momentum_tendency,
                          const amrex::Array4<amrex::Real>& z_momentum_tendency,
                          const amrex::Array4<const amrex::Real>& x_momentum_arr,
                          const amrex::Array4<const amrex::Real>& y_momentum_arr,
                          const amrex::Array4<const amrex::Real>& rho_zface_store,
                          const amrex::Array4<const amrex::Real>& u,
                          const amrex::Array4<const amrex::Real>& v,
                          const amrex::Array4<const amrex::Real>& w,
                          const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
                          const amrex::Gpu::DeviceVector<amrex::Real>& stretch_dz_dev,
                          const amrex::Array4<const amrex::Real>& mf_scale_x,
                          const amrex::Array4<const amrex::Real>& inv_map_scale_ux,
                          const amrex::Array4<const amrex::Real>& inv_map_scale_vx,
                          const amrex::Array4<const amrex::Real>& mf_scale_y,
                          const amrex::Array4<const amrex::Real>& inv_map_scale_uy,
                          const amrex::Array4<const amrex::Real>& inv_map_scale_vy,
                          const amrex::Real upwind_weight_h,
                          const amrex::Real upwind_weight_v,
                          const AdvectionMethod vert_transport_kind,
                          const int z_face_lo, const int z_face_hi)
{
    if (vert_transport_kind == AdvectionMethod::Symmetric_2nd) {
        MomentumFluxDivergenceWrapper_N<Scheme_H,CENTRAL2,BIASEDALL>(bxx, bxy, bxz,
                                                                      x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                                      x_momentum_arr, y_momentum_arr, rho_zface_store, u, v, w,
                                                                      reciprocalSpacing, stretch_dz_dev,
                                                                      mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                                      mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                                      upwind_weight_h, upwind_weight_v,
                                                                      vert_transport_kind,
                                                                      z_face_lo, z_face_hi);
    } else if (vert_transport_kind == AdvectionMethod::Upwind_Order3) {
        MomentumFluxDivergenceWrapper_N<Scheme_H,BIASED3,BIASEDALL>(bxx, bxy, bxz,
                                                                    x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                                    x_momentum_arr, y_momentum_arr, rho_zface_store, u, v, w,
                                                                    reciprocalSpacing, stretch_dz_dev,
                                                                    mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                                    mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                                    upwind_weight_h, upwind_weight_v,
                                                                    vert_transport_kind,
                                                                    z_face_lo, z_face_hi);
    } else if (vert_transport_kind == AdvectionMethod::Central_Order4) {
        MomentumFluxDivergenceWrapper_N<Scheme_H,CENTRAL4,BIASEDALL>(bxx, bxy, bxz,
                                                                      x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                                      x_momentum_arr, y_momentum_arr, rho_zface_store, u, v, w,
                                                                      reciprocalSpacing, stretch_dz_dev,
                                                                      mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                                      mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                                      upwind_weight_h, upwind_weight_v,
                                                                      vert_transport_kind,
                                                                      z_face_lo, z_face_hi);
    } else if (vert_transport_kind == AdvectionMethod::Upwind_Quintic) {
        MomentumFluxDivergenceWrapper_N<Scheme_H,BIASED5,BIASEDALL>(bxx, bxy, bxz,
                                                                    x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                                    x_momentum_arr, y_momentum_arr, rho_zface_store, u, v, w,
                                                                    reciprocalSpacing, stretch_dz_dev,
                                                                    mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                                    mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                                    upwind_weight_h, upwind_weight_v,
                                                                    vert_transport_kind,
                                                                    z_face_lo, z_face_hi);
    } else if (vert_transport_kind == AdvectionMethod::Symmetric_6th) {
        MomentumFluxDivergenceWrapper_N<Scheme_H,CENTRAL6,BIASEDALL>(bxx, bxy, bxz,
                                                                      x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                                      x_momentum_arr, y_momentum_arr, rho_zface_store, u, v, w,
                                                                      reciprocalSpacing, stretch_dz_dev,
                                                                      mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                                      mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                                      upwind_weight_h, upwind_weight_v,
                                                                      vert_transport_kind,
                                                                      z_face_lo, z_face_hi);
    } else if (vert_transport_kind == AdvectionMethod::Weno_Order3) {
        MomentumFluxDivergenceWrapper_N<Scheme_H,NONOSCIL3,BIASEDALL>(bxx, bxy, bxz,
                                                                  x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                                  x_momentum_arr, y_momentum_arr, rho_zface_store, u, v, w,
                                                                  reciprocalSpacing, stretch_dz_dev,
                                                                  mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                                  mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                                  upwind_weight_h, upwind_weight_v,
                                                                  vert_transport_kind,
                                                                  z_face_lo, z_face_hi);
    } else if (vert_transport_kind == AdvectionMethod::Weno_Order3Z) {
        MomentumFluxDivergenceWrapper_N<Scheme_H,NONOSCIL_Z3,BIASEDALL>(bxx, bxy, bxz,
                                                                    x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                                    x_momentum_arr, y_momentum_arr, rho_zface_store, u, v, w,
                                                                    reciprocalSpacing, stretch_dz_dev,
                                                                    mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                                    mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                                    upwind_weight_h, upwind_weight_v,
                                                                    vert_transport_kind,
                                                                    z_face_lo, z_face_hi);
    } else if (vert_transport_kind == AdvectionMethod::Weno_Order3Mapped) {
        MomentumFluxDivergenceWrapper_N<Scheme_H,NONOSCIL_MZQ3,BIASEDALL>(bxx, bxy, bxz,
                                                                      x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                                      x_momentum_arr, y_momentum_arr, rho_zface_store, u, v, w,
                                                                      reciprocalSpacing, stretch_dz_dev,
                                                                      mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                                      mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                                      upwind_weight_h, upwind_weight_v,
                                                                      vert_transport_kind,
                                                                      z_face_lo, z_face_hi);
    } else if (vert_transport_kind == AdvectionMethod::Nonosc_5) {
        MomentumFluxDivergenceWrapper_N<Scheme_H,NONOSCIL5,BIASEDALL>(bxx, bxy, bxz,
                                                                  x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                                  x_momentum_arr, y_momentum_arr, rho_zface_store, u, v, w,
                                                                  reciprocalSpacing, stretch_dz_dev,
                                                                  mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                                  mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                                  upwind_weight_h, upwind_weight_v,
                                                                  vert_transport_kind,
                                                                  z_face_lo, z_face_hi);
    } else if (vert_transport_kind == AdvectionMethod::Nonosc_5Z) {
        MomentumFluxDivergenceWrapper_N<Scheme_H,NONOSCIL_Z5,BIASEDALL>(bxx, bxy, bxz,
                                                                    x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                                    x_momentum_arr, y_momentum_arr, rho_zface_store, u, v, w,
                                                                    reciprocalSpacing, stretch_dz_dev,
                                                                    mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                                    mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                                    upwind_weight_h, upwind_weight_v,
                                                                    vert_transport_kind,
                                                                    z_face_lo, z_face_hi);
    } else if (vert_transport_kind == AdvectionMethod::Nonosc_7) {
        MomentumFluxDivergenceWrapper_N<Scheme_H,NONOSCIL7,BIASEDALL>(bxx, bxy, bxz,
                                                                  x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                                  x_momentum_arr, y_momentum_arr, rho_zface_store, u, v, w,
                                                                  reciprocalSpacing, stretch_dz_dev,
                                                                  mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                                  mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                                  upwind_weight_h, upwind_weight_v,
                                                                  vert_transport_kind,
                                                                  z_face_lo, z_face_hi);
    } else if (vert_transport_kind == AdvectionMethod::Nonosc_7Z) {
        MomentumFluxDivergenceWrapper_N<Scheme_H,NONOSCIL_Z7,BIASEDALL>(bxx, bxy, bxz,
                                                                    x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                                    x_momentum_arr, y_momentum_arr, rho_zface_store, u, v, w,
                                                                    reciprocalSpacing, stretch_dz_dev,
                                                                    mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                                    mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                                    upwind_weight_h, upwind_weight_v,
                                                                    vert_transport_kind,
                                                                    z_face_lo, z_face_hi);
    } else {
        AMREX_ASSERT_WITH_MESSAGE(false, "Unknown advection scheme!");
    }
}

template<typename Scheme_H, typename Scheme_V>
AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
XMomentumFluxDivergence (int i, int j, int k,
                     const amrex::Array4<const amrex::Real>& x_momentum_arr,
                     const amrex::Array4<const amrex::Real>& y_momentum_arr,
                     const amrex::Array4<const amrex::Real>& Omega,
                     const amrex::Array4<const amrex::Real>& z_node_heights,
                     const amrex::Array4<const amrex::Real>& ax,
                     const amrex::Array4<const amrex::Real>&  ,
                     const amrex::Array4<const amrex::Real>& az,
                     const amrex::Array4<const amrex::Real>& detJ,
                     Scheme_H scheme_u_h,
                     Scheme_V scheme_u_v,
                     const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
                     const amrex::Array4<const amrex::Real>& inv_map_scale_ux,
                     const amrex::Array4<const amrex::Real>& inv_map_scale_uy,
                     const amrex::Array4<const amrex::Real>& inv_map_scale_vx)
{
    amrex::Real convectiveTendency;
    auto dxInv = reciprocalSpacing[0], invSpacingY = reciprocalSpacing[1], invSpacingZ = reciprocalSpacing[2];

    amrex::Real rho_u_mean_lo, rho_u_mean_hi;
    amrex::Real rho_v_mean_lo, rho_v_mean_hi;
    amrex::Real Vflux_mean_lo, Vflux_mean_hi;

    amrex::Real face_val_hi(zero), face_val_lo(zero);

    rho_u_mean_hi = half_value * (x_momentum_arr(i+1, j, k) * inv_map_scale_uy(i+1, j, 0) + x_momentum_arr(i, j, k) * inv_map_scale_uy(i, j, 0));
    rho_u_mean_lo = half_value * (x_momentum_arr(i-1, j, k) * inv_map_scale_uy(i-1, j, 0) + x_momentum_arr(i, j, k) * inv_map_scale_uy(i, j, 0));

    scheme_u_h.ReconstructInX(i+1,j,k,0,face_val_hi,rho_u_mean_hi);
    scheme_u_h.ReconstructInX(i  ,j,k,0,face_val_lo,rho_u_mean_lo);

    amrex::Real cellFluxXXHi = rho_u_mean_hi * face_val_hi * half_value * (ax(i,j,k) + ax(i+1,j,k));
    amrex::Real cellFluxXXLo = rho_u_mean_lo * face_val_lo * half_value * (ax(i,j,k) + ax(i-1,j,k));

    rho_v_mean_hi = half_value * (y_momentum_arr(i, j+1, k) * inv_map_scale_vx(i, j+1, 0) + y_momentum_arr(i-1, j+1, k) * inv_map_scale_vx(i-1, j+1, 0));
    rho_v_mean_lo = half_value * (y_momentum_arr(i, j  , k) * inv_map_scale_vx(i, j  , 0) + y_momentum_arr(i-1, j  , k) * inv_map_scale_vx(i-1, j  , 0));

    scheme_u_h.ReconstructInY(i,j+1,k,0,face_val_hi,rho_v_mean_hi);
    scheme_u_h.ReconstructInY(i,j  ,k,0,face_val_lo,rho_v_mean_lo);

    amrex::Real lineFluxXYHi = rho_v_mean_hi * face_val_hi * Compute_metric_zeta_EdgeK(i,j+1,k,reciprocalSpacing,z_node_heights);
    amrex::Real lineFluxXYLo = rho_v_mean_lo * face_val_lo * Compute_metric_zeta_EdgeK(i,j  ,k,reciprocalSpacing,z_node_heights);

    Vflux_mean_hi = half_value * (Omega(i, j, k+1) + Omega(i-1, j, k+1));
    Vflux_mean_lo = half_value * (Omega(i, j, k  ) + Omega(i-1, j, k  ));

    scheme_u_v.ReconstructInZ(i,j,k+1,0,face_val_hi,Vflux_mean_hi);
    scheme_u_v.ReconstructInZ(i,j,k  ,0,face_val_lo,Vflux_mean_lo);

    amrex::Real lineFluxXZHi = Vflux_mean_hi * face_val_hi * half_value * (az(i, j, k+1) + az(i-1, j, k+1));
    amrex::Real lineFluxXZLo = Vflux_mean_lo * face_val_lo * half_value * (az(i, j, k  ) + az(i-1, j, k  ));


    amrex::Real map_area_factor = one / (inv_map_scale_ux(i,j,0) * inv_map_scale_uy(i,j,0));

    convectiveTendency = (cellFluxXXHi - cellFluxXXLo) * dxInv * map_area_factor
                 + (lineFluxXYHi - lineFluxXYLo) * invSpacingY * map_area_factor
                 + (lineFluxXZHi - lineFluxXZLo) * invSpacingZ;
    convectiveTendency /= half_value*(detJ(i,j,k) + detJ(i-1,j,k));

    return convectiveTendency;
}

template<typename Scheme_H, typename Scheme_V>
AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
YMomentumFluxDivergence (int i, int j, int k,
                     const amrex::Array4<const amrex::Real>& x_momentum_arr,
                     const amrex::Array4<const amrex::Real>& y_momentum_arr,
                     const amrex::Array4<const amrex::Real>& Omega,
                     const amrex::Array4<const amrex::Real>& z_node_heights,
                     const amrex::Array4<const amrex::Real>&  ,
                     const amrex::Array4<const amrex::Real>& ay,
                     const amrex::Array4<const amrex::Real>& az,
                     const amrex::Array4<const amrex::Real>& detJ,
                     Scheme_H scheme_v_h,
                     Scheme_V scheme_v_v,
                     const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
                     const amrex::Array4<const amrex::Real>& inv_map_scale_uy,
                     const amrex::Array4<const amrex::Real>& inv_map_scale_vx,
                     const amrex::Array4<const amrex::Real>& inv_map_scale_vy)
{
    amrex::Real convectiveTendency;
    auto dxInv = reciprocalSpacing[0], invSpacingY = reciprocalSpacing[1], invSpacingZ = reciprocalSpacing[2];

    amrex::Real rho_u_mean_lo, rho_u_mean_hi;
    amrex::Real rho_v_mean_lo, rho_v_mean_hi;
    amrex::Real Vflux_mean_lo, Vflux_mean_hi;

    amrex::Real face_val_hi(zero), face_val_lo(zero);

    rho_u_mean_hi = half_value * (x_momentum_arr(i+1, j, k) * inv_map_scale_uy(i+1, j, 0) + x_momentum_arr(i+1, j-1, k) * inv_map_scale_uy(i+1, j-1, 0));
    rho_u_mean_lo = half_value * (x_momentum_arr(i  , j, k) * inv_map_scale_uy(i  , j, 0) + x_momentum_arr(i  , j-1, k) * inv_map_scale_uy(i  , j-1, 0));

    scheme_v_h.ReconstructInX(i+1,j,k,0,face_val_hi,rho_u_mean_hi);
    scheme_v_h.ReconstructInX(i  ,j,k,0,face_val_lo,rho_u_mean_lo);

    amrex::Real lineFluxYXHi = rho_u_mean_hi * face_val_hi * Compute_metric_zeta_EdgeK(i+1,j,k,reciprocalSpacing,z_node_heights);
    amrex::Real lineFluxYXLo = rho_u_mean_lo * face_val_lo * Compute_metric_zeta_EdgeK(i  ,j,k,reciprocalSpacing,z_node_heights);

    rho_v_mean_hi = half_value * (y_momentum_arr(i, j+1, k) * inv_map_scale_vx(i, j+1, 0) + y_momentum_arr(i, j, k) * inv_map_scale_vx(i, j, 0));
    rho_v_mean_lo = half_value * (y_momentum_arr(i, j-1, k) * inv_map_scale_vx(i, j-1, 0) + y_momentum_arr(i, j, k) * inv_map_scale_vx(i, j, 0));

    scheme_v_h.ReconstructInY(i,j+1,k,0,face_val_hi,rho_v_mean_hi);
    scheme_v_h.ReconstructInY(i,j  ,k,0,face_val_lo,rho_v_mean_lo);

    amrex::Real cellFluxYYHi = rho_v_mean_hi * face_val_hi * half_value * (ay(i,j,k) + ay(i,j+1,k));
    amrex::Real cellFluxYYLo = rho_v_mean_lo * face_val_lo * half_value * (ay(i,j,k) + ay(i,j-1,k));

    Vflux_mean_hi = half_value * (Omega(i, j, k+1) + Omega(i, j-1, k+1));
    Vflux_mean_lo = half_value * (Omega(i, j, k  ) + Omega(i, j-1, k  ));

    scheme_v_v.ReconstructInZ(i,j,k+1,0,face_val_hi,Vflux_mean_hi);
    scheme_v_v.ReconstructInZ(i,j,k  ,0,face_val_lo,Vflux_mean_lo);

    amrex::Real lineFluxYZHi = Vflux_mean_hi * face_val_hi * half_value * (az(i, j, k+1) + az(i, j-1, k+1));
    amrex::Real lineFluxYZLo = Vflux_mean_lo * face_val_lo * half_value * (az(i, j, k  ) + az(i, j-1, k  ));


    amrex::Real map_area_factor = one / (inv_map_scale_vx(i,j,0) * inv_map_scale_vy(i,j,0));

    convectiveTendency = (lineFluxYXHi - lineFluxYXLo) * dxInv * map_area_factor
                 + (cellFluxYYHi - cellFluxYYLo) * invSpacingY * map_area_factor
                 + (lineFluxYZHi - lineFluxYZLo) * invSpacingZ;
    convectiveTendency /= half_value*(detJ(i,j,k) + detJ(i,j-1,k));

    return convectiveTendency;
}

template<typename Scheme_H, typename Scheme_V, typename WallScheme>
AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
ZMomentumFluxDivergence (int i, int j, int k,
                     const amrex::Array4<const amrex::Real>& x_momentum_arr,
                     const amrex::Array4<const amrex::Real>& y_momentum_arr,
                     const amrex::Array4<const amrex::Real>& Omega,
                     const amrex::Array4<const amrex::Real>& w,
                     const amrex::Array4<const amrex::Real>& z_node_heights,
                     const amrex::Array4<const amrex::Real>&  ,
                     const amrex::Array4<const amrex::Real>&  ,
                     const amrex::Array4<const amrex::Real>& az,
                     const amrex::Array4<const amrex::Real>& detJ,
                     Scheme_H   scheme_omega_h,
                     Scheme_V   scheme_omega_v,
                     WallScheme scheme_omega_wall,
                     const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
                     const amrex::Array4<const amrex::Real>& mf_scale_x,
                     const amrex::Array4<const amrex::Real>& mf_scale_y,
                     const amrex::Array4<const amrex::Real>& inv_map_scale_uy,
                     const amrex::Array4<const amrex::Real>& inv_map_scale_vx,
                     const AdvectionMethod vert_transport_kind,
                     const int z_face_lo, const int z_face_hi)
{
    amrex::Real convectiveTendency;
    auto dxInv = reciprocalSpacing[0], invSpacingY = reciprocalSpacing[1], invSpacingZ = reciprocalSpacing[2];

    amrex::Real rho_u_mean_lo, rho_u_mean_hi;
    amrex::Real rho_v_mean_lo, rho_v_mean_hi;
    amrex::Real Vflux_mean_lo, Vflux_mean_hi;

    amrex::Real face_val_hi(zero), face_val_lo(zero);

    rho_u_mean_hi = half_value * (x_momentum_arr(i+1, j, k) + x_momentum_arr(i+1, j, k-1)) * inv_map_scale_uy(i+1,j  ,0);
    rho_u_mean_lo = half_value * (x_momentum_arr(i  , j, k) + x_momentum_arr(i  , j, k-1)) * inv_map_scale_uy(i  ,j  ,0);

    scheme_omega_h.ReconstructInX(i+1,j,k,0,face_val_hi,rho_u_mean_hi);
    scheme_omega_h.ReconstructInX(i  ,j,k,0,face_val_lo,rho_u_mean_lo);

    amrex::Real lineFluxZXHi = rho_u_mean_hi * face_val_hi * Compute_metric_zeta_EdgeJ(i+1,j,k,reciprocalSpacing,z_node_heights);
    amrex::Real lineFluxZXLo = rho_u_mean_lo * face_val_lo * Compute_metric_zeta_EdgeJ(i  ,j,k,reciprocalSpacing,z_node_heights);

    rho_v_mean_hi = half_value * (y_momentum_arr(i, j+1, k) + y_momentum_arr(i, j+1, k-1)) * inv_map_scale_vx(i  ,j+1,0);
    rho_v_mean_lo = half_value * (y_momentum_arr(i, j  , k) + y_momentum_arr(i, j  , k-1)) * inv_map_scale_vx(i  ,j  ,0);

    scheme_omega_h.ReconstructInY(i,j+1,k,0,face_val_hi,rho_v_mean_hi);
    scheme_omega_h.ReconstructInY(i,j  ,k,0,face_val_lo,rho_v_mean_lo);

    amrex::Real lineFluxZYHi = rho_v_mean_hi * face_val_hi * Compute_metric_zeta_EdgeI(i,j+1,k,reciprocalSpacing,z_node_heights);
    amrex::Real lineFluxZYLo = rho_v_mean_lo * face_val_lo * Compute_metric_zeta_EdgeI(i,j  ,k,reciprocalSpacing,z_node_heights);


    Vflux_mean_hi = (k == z_face_hi) ? Omega(i,j,k) * az(i,j,k) :
                              fourth * (Omega(i,j,k) + Omega(i,j,k+1)) * (az(i,j,k) + az(i,j,k+1));
    amrex::Real cellFluxZZHi = Vflux_mean_hi;

    if (k == z_face_hi) {
        cellFluxZZHi *=  w(i,j,k);
    } else {
        if (k == z_face_hi-1 || k == z_face_lo)
        {
            scheme_omega_wall.ReconstructInZ(i,j,k+1,0,face_val_hi,Vflux_mean_hi,AdvectionMethod::Symmetric_2nd);
        } else if (k == z_face_hi-2 || k == z_face_lo+1) {
            if (vert_transport_kind != AdvectionMethod::Symmetric_2nd && vert_transport_kind != AdvectionMethod::Upwind_Order3) {
                scheme_omega_wall.ReconstructInZ(i,j,k+1,0,face_val_hi,Vflux_mean_hi,AdvectionMethod::Central_Order4);
            } else {
                scheme_omega_wall.ReconstructInZ(i,j,k+1,0,face_val_hi,Vflux_mean_hi,vert_transport_kind);
            }
        } else {
            scheme_omega_v.ReconstructInZ(i,j,k+1,0,face_val_hi,Vflux_mean_hi);
        }
        cellFluxZZHi *=  face_val_hi;
    }


    Vflux_mean_lo = (k == z_face_lo) ? Omega(i,j,k) * az(i,j,k) :
                      fourth * (Omega(i,j,k) + Omega(i,j,k-1)) * (az(i,j,k) + az(i,j,k-1));
    amrex::Real cellFluxZZLo = Vflux_mean_lo;

    if (k == z_face_lo) {
        cellFluxZZLo *=  w(i,j,k);
    } else {
        if (k == z_face_lo+1 || k == z_face_hi) {
            scheme_omega_wall.ReconstructInZ(i,j,k,0,face_val_lo,Vflux_mean_lo,AdvectionMethod::Symmetric_2nd);
        } else if (k == z_face_lo+2 || k == z_face_hi-1) {
            if (vert_transport_kind != AdvectionMethod::Symmetric_2nd && vert_transport_kind != AdvectionMethod::Upwind_Order3) {
                scheme_omega_wall.ReconstructInZ(i,j,k,0,face_val_lo,Vflux_mean_lo,AdvectionMethod::Central_Order4);
            } else {
                scheme_omega_wall.ReconstructInZ(i,j,k,0,face_val_lo,Vflux_mean_lo,vert_transport_kind);
            }
        } else {
            scheme_omega_v.ReconstructInZ(i,j,k,0,face_val_lo,Vflux_mean_lo);
        }
        cellFluxZZLo *=  face_val_lo;
    }


    amrex::Real map_area_factor = mf_scale_x(i,j,0) * mf_scale_y(i,j,0);

    convectiveTendency = (lineFluxZXHi - lineFluxZXLo) * dxInv * map_area_factor
                 + (lineFluxZYHi - lineFluxZYLo) * invSpacingY * map_area_factor
                 + (cellFluxZZHi - cellFluxZZLo) * invSpacingZ;

    amrex::Real denom = half_value*(detJ(i,j,k) + detJ(i,j,k-1));
    convectiveTendency /= denom;

    return convectiveTendency;
}

template<typename Scheme_H, typename Scheme_V, typename WallScheme>
void
MomentumFluxDivergenceWrapper (const amrex::Box& bxx, const amrex::Box& bxy, const amrex::Box& bxz,
                           const amrex::Array4<amrex::Real>& x_momentum_tendency,
                           const amrex::Array4<amrex::Real>& y_momentum_tendency,
                           const amrex::Array4<amrex::Real>& z_momentum_tendency,
                           const amrex::Array4<const amrex::Real>& x_momentum_arr,
                           const amrex::Array4<const amrex::Real>& y_momentum_arr,
                           const amrex::Array4<const amrex::Real>& Omega,
                           const amrex::Array4<const amrex::Real>& u,
                           const amrex::Array4<const amrex::Real>& v,
                           const amrex::Array4<const amrex::Real>& w,
                           const amrex::Array4<const amrex::Real>& z_node_heights,
                           const amrex::Array4<const amrex::Real>& ax,
                           const amrex::Array4<const amrex::Real>& ay,
                           const amrex::Array4<const amrex::Real>& az,
                           const amrex::Array4<const amrex::Real>& detJ,
                           const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
                           const amrex::Array4<const amrex::Real>& mf_scale_x,
                           const amrex::Array4<const amrex::Real>& inv_map_scale_ux,
                           const amrex::Array4<const amrex::Real>& inv_map_scale_vx,
                           const amrex::Array4<const amrex::Real>& mf_scale_y,
                           const amrex::Array4<const amrex::Real>& inv_map_scale_uy,
                           const amrex::Array4<const amrex::Real>& inv_map_scale_vy,
                           const amrex::Real upwind_weight_h,
                           const amrex::Real upwind_weight_v,
                           const AdvectionMethod vert_transport_kind,
                           const int z_face_lo, const int z_face_hi)
{
    Scheme_H scheme_u_h(u, upwind_weight_h); Scheme_V scheme_u_v(u, upwind_weight_v);
    Scheme_H scheme_v_h(v, upwind_weight_h); Scheme_V scheme_v_v(v, upwind_weight_v);
    Scheme_H scheme_w_h(w, upwind_weight_h); Scheme_V scheme_w_v(w, upwind_weight_v);
    WallScheme scheme_w_wall(w, upwind_weight_v);

    amrex::ParallelFor(bxx,
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        x_momentum_tendency(i, j, k) = -XMomentumFluxDivergence(i, j, k, x_momentum_arr, y_momentum_arr, Omega, z_node_heights, ax, ay, az, detJ,
                                                  scheme_u_h, scheme_u_v,
                                                  reciprocalSpacing, inv_map_scale_ux, inv_map_scale_uy, inv_map_scale_vx);
    });

    amrex::ParallelFor(bxy,
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        y_momentum_tendency(i, j, k) = -YMomentumFluxDivergence(i, j, k, x_momentum_arr, y_momentum_arr, Omega, z_node_heights, ax, ay, az, detJ,
                                                  scheme_v_h, scheme_v_v,
                                                  reciprocalSpacing, inv_map_scale_uy, inv_map_scale_vx, inv_map_scale_vy);
    });

    amrex::ParallelFor(bxz,
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        z_momentum_tendency(i, j, k) = -ZMomentumFluxDivergence(i, j, k, x_momentum_arr, y_momentum_arr, Omega, w, z_node_heights, ax, ay, az, detJ,
                                                  scheme_w_h, scheme_w_v, scheme_w_wall,
                                                  reciprocalSpacing, mf_scale_x, mf_scale_y, inv_map_scale_uy, inv_map_scale_vx,
                                                  vert_transport_kind, z_face_lo, z_face_hi);
    });
}

template<typename Scheme_H>
void
MomentumFluxDivergenceVert (const amrex::Box& bxx, const amrex::Box& bxy, const amrex::Box& bxz,
                        const amrex::Array4<amrex::Real>& x_momentum_tendency,
                        const amrex::Array4<amrex::Real>& y_momentum_tendency,
                        const amrex::Array4<amrex::Real>& z_momentum_tendency,
                        const amrex::Array4<const amrex::Real>& x_momentum_arr,
                        const amrex::Array4<const amrex::Real>& y_momentum_arr,
                        const amrex::Array4<const amrex::Real>& Omega,
                        const amrex::Array4<const amrex::Real>& u,
                        const amrex::Array4<const amrex::Real>& v,
                        const amrex::Array4<const amrex::Real>& w,
                        const amrex::Array4<const amrex::Real>& z_node_heights,
                        const amrex::Array4<const amrex::Real>& ax,
                        const amrex::Array4<const amrex::Real>& ay,
                        const amrex::Array4<const amrex::Real>& az,
                        const amrex::Array4<const amrex::Real>& detJ,
                        const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
                        const amrex::Array4<const amrex::Real>& mf_scale_x,
                        const amrex::Array4<const amrex::Real>& inv_map_scale_ux,
                        const amrex::Array4<const amrex::Real>& inv_map_scale_vx,
                        const amrex::Array4<const amrex::Real>& mf_scale_y,
                        const amrex::Array4<const amrex::Real>& inv_map_scale_uy,
                        const amrex::Array4<const amrex::Real>& inv_map_scale_vy,
                        const amrex::Real upwind_weight_h,
                        const amrex::Real upwind_weight_v,
                        const AdvectionMethod vert_transport_kind,
                        const int z_face_lo, const int z_face_hi)
{
    if (vert_transport_kind == AdvectionMethod::Symmetric_2nd) {
        MomentumFluxDivergenceWrapper<Scheme_H,CENTRAL2,BIASEDALL>(bxx, bxy, bxz,
                                                                    x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                                    x_momentum_arr, y_momentum_arr, Omega, u, v, w, z_node_heights, ax, ay, az, detJ,
                                                                    reciprocalSpacing,
                                                                    mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                                    mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                                    upwind_weight_h, upwind_weight_v,
                                                                    vert_transport_kind, z_face_lo, z_face_hi);
    } else if (vert_transport_kind == AdvectionMethod::Upwind_Order3) {
        MomentumFluxDivergenceWrapper<Scheme_H,BIASED3,BIASEDALL>(bxx, bxy, bxz,
                                                                  x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                                  x_momentum_arr, y_momentum_arr, Omega, u, v, w, z_node_heights, ax, ay, az, detJ,
                                                                  reciprocalSpacing,
                                                                  mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                                  mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                                  upwind_weight_h, upwind_weight_v,
                                                                  vert_transport_kind, z_face_lo, z_face_hi);
    } else if (vert_transport_kind == AdvectionMethod::Central_Order4) {
        MomentumFluxDivergenceWrapper<Scheme_H,CENTRAL4,BIASEDALL>(bxx, bxy, bxz,
                                                                    x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                                    x_momentum_arr, y_momentum_arr, Omega, u, v, w, z_node_heights, ax, ay, az, detJ,
                                                                    reciprocalSpacing,
                                                                    mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                                    mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                                    upwind_weight_h, upwind_weight_v,
                                                                    vert_transport_kind, z_face_lo, z_face_hi);
    } else if (vert_transport_kind == AdvectionMethod::Upwind_Quintic) {
        MomentumFluxDivergenceWrapper<Scheme_H,BIASED5,BIASEDALL>(bxx, bxy, bxz,
                                                                  x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                                  x_momentum_arr, y_momentum_arr, Omega, u, v, w, z_node_heights, ax, ay, az, detJ,
                                                                  reciprocalSpacing,
                                                                  mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                                  mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                                  upwind_weight_h, upwind_weight_v,
                                                                  vert_transport_kind, z_face_lo, z_face_hi);
    } else if (vert_transport_kind == AdvectionMethod::Symmetric_6th) {
        MomentumFluxDivergenceWrapper<Scheme_H,CENTRAL6,BIASEDALL>(bxx, bxy, bxz,
                                                                    x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                                    x_momentum_arr, y_momentum_arr, Omega, u, v, w, z_node_heights, ax, ay, az, detJ,
                                                                    reciprocalSpacing,
                                                                    mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                                    mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                                    upwind_weight_h, upwind_weight_v,
                                                                    vert_transport_kind, z_face_lo, z_face_hi);

    } else if (vert_transport_kind == AdvectionMethod::Weno_Order3) {
        MomentumFluxDivergenceWrapper<Scheme_H,NONOSCIL3,BIASEDALL>(bxx, bxy, bxz,
                                                                x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                                x_momentum_arr, y_momentum_arr, Omega, u, v, w, z_node_heights, ax, ay, az, detJ,
                                                                reciprocalSpacing,
                                                                mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                                mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                                upwind_weight_h, upwind_weight_v,
                                                                vert_transport_kind, z_face_lo, z_face_hi);
    } else if (vert_transport_kind == AdvectionMethod::Weno_Order3Z) {
        MomentumFluxDivergenceWrapper<Scheme_H,NONOSCIL_Z3,BIASEDALL>(bxx, bxy, bxz,
                                                                  x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                                  x_momentum_arr, y_momentum_arr, Omega, u, v, w, z_node_heights, ax, ay, az, detJ,
                                                                  reciprocalSpacing,
                                                                  mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                                  mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                                  upwind_weight_h, upwind_weight_v,
                                                                  vert_transport_kind, z_face_lo, z_face_hi);
    } else if (vert_transport_kind == AdvectionMethod::Weno_Order3Mapped) {
        MomentumFluxDivergenceWrapper<Scheme_H,NONOSCIL_MZQ3,BIASEDALL>(bxx, bxy, bxz,
                                                                    x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                                    x_momentum_arr, y_momentum_arr, Omega, u, v, w, z_node_heights, ax, ay, az, detJ,
                                                                    reciprocalSpacing,
                                                                    mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                                    mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                                    upwind_weight_h, upwind_weight_v,
                                                                    vert_transport_kind, z_face_lo, z_face_hi);
    } else if (vert_transport_kind == AdvectionMethod::Nonosc_5) {
        MomentumFluxDivergenceWrapper<Scheme_H,NONOSCIL5,BIASEDALL>(bxx, bxy, bxz,
                                                                x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                                x_momentum_arr, y_momentum_arr, Omega, u, v, w, z_node_heights, ax, ay, az, detJ,
                                                                reciprocalSpacing,
                                                                mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                                mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                                upwind_weight_h, upwind_weight_v,
                                                                vert_transport_kind, z_face_lo, z_face_hi);
    } else if (vert_transport_kind == AdvectionMethod::Nonosc_5Z) {
        MomentumFluxDivergenceWrapper<Scheme_H,NONOSCIL_Z5,BIASEDALL>(bxx, bxy, bxz,
                                                                  x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                                  x_momentum_arr, y_momentum_arr, Omega, u, v, w, z_node_heights, ax, ay, az, detJ,
                                                                  reciprocalSpacing,
                                                                  mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                                  mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                                  upwind_weight_h, upwind_weight_v,
                                                                  vert_transport_kind, z_face_lo, z_face_hi);
    } else if (vert_transport_kind == AdvectionMethod::Nonosc_7) {
        MomentumFluxDivergenceWrapper<Scheme_H,NONOSCIL7,BIASEDALL>(bxx, bxy, bxz,
                                                                x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                                x_momentum_arr, y_momentum_arr, Omega, u, v, w, z_node_heights, ax, ay, az, detJ,
                                                                reciprocalSpacing,
                                                                mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                                mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                                upwind_weight_h, upwind_weight_v,
                                                                vert_transport_kind, z_face_lo, z_face_hi);
    } else if (vert_transport_kind == AdvectionMethod::Nonosc_7Z) {
        MomentumFluxDivergenceWrapper<Scheme_H,NONOSCIL_Z7,BIASEDALL>(bxx, bxy, bxz,
                                                                  x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                                  x_momentum_arr, y_momentum_arr, Omega, u, v, w, z_node_heights, ax, ay, az, detJ,
                                                                  reciprocalSpacing,
                                                                  mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                                  mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                                  upwind_weight_h, upwind_weight_v,
                                                                  vert_transport_kind, z_face_lo, z_face_hi);
    } else {
        AMREX_ASSERT_WITH_MESSAGE(false, "Unknown advection scheme!");
    }
}
