#include "AMReX_BCRec.H"

#include <AtmSim_Advection.H>
#include <AtmSim_MomentumFaceFluxes.H>

using namespace amrex;

void
TransportTendencyForMom_Curvilinear (const Box& bxx, const Box& bxy, const Box& bxz,
                       const Array4<      Real>& x_momentum_tendency,
                       const Array4<      Real>& y_momentum_tendency,
                       const Array4<      Real>& z_momentum_tendency,
                       const Array4<const Real>& u,
                       const Array4<const Real>& v,
                       const Array4<const Real>& w,
                       const Array4<const Real>& x_momentum_arr,
                       const Array4<const Real>& y_momentum_arr,
                       const Array4<const Real>& Omega,
                       const Array4<const Real>& z_node_heights,
                       const Array4<const Real>& ax,
                       const Array4<const Real>& ay,
                       const Array4<const Real>& az,
                       const Array4<const Real>& detJ,
                       const GpuArray<Real, AMREX_SPACEDIM>& reciprocalSpacing,
                       const Array4<const Real>& mf_scale_x,
                       const Array4<const Real>& mapfac_ux,
                       const Array4<const Real>& mf_v_xface,
                       const Array4<const Real>& mf_scale_y,
                       const Array4<const Real>& mf_u_yface,
                       const Array4<const Real>& mapfac_vy,
                       const AdvectionMethod horiz_transport_kind,
                       const AdvectionMethod vert_transport_kind,
                       const Real horiz_upwind_frac,
                       const Real vert_upwind_frac,
                       const int z_face_lo, const int z_face_hi)
{
    BL_PROFILE_VAR("TransportTendencyForMom_Curvilinear", TransportTendencyForMom_Curvilinear);

    AMREX_ALWAYS_ASSERT(bxz.smallEnd(2) > 0);

    auto dxInv = reciprocalSpacing[0], invSpacingY = reciprocalSpacing[1], invSpacingZ = reciprocalSpacing[2];

    Box plane_box_u(bxx);   plane_box_u.setRange(2,0);   plane_box_u.grow({3,3,0});
    Box plane_box_v(bxy);   plane_box_v.setRange(2,0);   plane_box_v.grow({3,3,0});

    FArrayBox inv_map_scale_ux_fab(plane_box_u,1,The_Async_Arena());
    FArrayBox inv_map_scale_uy_fab(plane_box_u,1,The_Async_Arena());
    const Array4<Real>& inv_map_scale_ux = inv_map_scale_ux_fab.array();
    const Array4<Real>& inv_map_scale_uy = inv_map_scale_uy_fab.array();

    FArrayBox inv_map_scale_vx_fab(plane_box_v,1,The_Async_Arena());
    FArrayBox inv_map_scale_vy_fab(plane_box_v,1,The_Async_Arena());
    const Array4<Real>& inv_map_scale_vx = inv_map_scale_vx_fab.array();
    const Array4<Real>& inv_map_scale_vy = inv_map_scale_vy_fab.array();

    ParallelFor(plane_box_u, plane_box_v,
    [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept
    {
        inv_map_scale_ux(i,j,0) = one / mapfac_ux(i,j,0);
        inv_map_scale_uy(i,j,0) = one / mf_u_yface(i,j,0);
    },
    [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept
    {
        inv_map_scale_vx(i,j,0) = one / mf_v_xface(i,j,0);
        inv_map_scale_vy(i,j,0) = one / mapfac_vy(i,j,0);
    });

    if (horiz_transport_kind == AdvectionMethod::Symmetric_2nd && vert_transport_kind == AdvectionMethod::Symmetric_2nd)
    {
            ParallelFor(bxx, bxy, bxz,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                Real xface_flux_hi = fourth * (x_momentum_arr(i,j,k) * inv_map_scale_uy(i,j,0) + x_momentum_arr(i+1,j,k) * inv_map_scale_uy(i+1,j,0)) *
                                         (u(i+1,j,k) + u(i,j,k)) * half_value * (ax(i,j,k) + ax(i+1,j,k));

                Real xface_flux_lo = fourth * (x_momentum_arr(i,j,k) * inv_map_scale_uy(i,j,0) + x_momentum_arr(i-1,j,k) * inv_map_scale_uy(i-1,j,0)) *
                                         (u(i-1,j,k) + u(i,j,k)) * half_value * (ax(i,j,k) + ax(i-1,j,k));

                Real metric_zeta_yhi = Compute_metric_zeta_EdgeK(i,j+1,k,reciprocalSpacing,z_node_heights);
                Real yface_flux_hi = fourth * (y_momentum_arr(i,j+1,k)*inv_map_scale_vx(i,j+1,0) + y_momentum_arr(i-1,j+1,k)*inv_map_scale_vx(i-1,j+1,0)) *
                                         (u(i,j+1,k) + u(i,j,k)) * metric_zeta_yhi;

                Real metric_zeta_ylo = Compute_metric_zeta_EdgeK(i,j  ,k,reciprocalSpacing,z_node_heights);
                Real yface_flux_lo = fourth * (y_momentum_arr(i,j  ,k)*inv_map_scale_vx(i,j  ,0) + y_momentum_arr(i-1,j  ,k)*inv_map_scale_vx(i-1,j  ,0)) *
                                         (u(i,j-1,k) + u(i,j,k)) * metric_zeta_ylo;

                Real zface_flux_hi = fourth * (Omega(i,j,k+1) + Omega(i-1,j,k+1)) * (u(i,j,k+1) + u(i,j,k)) *
                                half_value * (az(i,j,k+1) + az(i-1,j,k+1));
                Real zface_flux_lo = fourth * (Omega(i,j,k  ) + Omega(i-1,j,k  )) * (u(i,j,k-1) + u(i,j,k)) *
                                half_value * (az(i,j,k  ) + az(i-1,j,k  ));

                Real map_area_factor = mapfac_ux(i,j,0) * mf_u_yface(i,j,0);

                Real convectiveTendency = (xface_flux_hi - xface_flux_lo) * dxInv * map_area_factor
                                  + (yface_flux_hi - yface_flux_lo) * invSpacingY * map_area_factor
                                  + (zface_flux_hi - zface_flux_lo) * invSpacingZ;
                x_momentum_tendency(i, j, k) = -convectiveTendency / (half_value * (detJ(i,j,k) + detJ(i-1,j,k)));
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {

                Real metric_zeta_xhi = Compute_metric_zeta_EdgeK(i+1,j,k,reciprocalSpacing,z_node_heights);
                Real xface_flux_hi = fourth * (x_momentum_arr(i+1,j,k)*inv_map_scale_uy(i+1,j,0) + x_momentum_arr(i+1,j-1,k)*inv_map_scale_uy(i+1,j-1,0)) *
                                         (v(i+1,j,k) + v(i,j,k)) * metric_zeta_xhi;

                Real metric_zeta_xlo = Compute_metric_zeta_EdgeK(i  ,j,k,reciprocalSpacing,z_node_heights);
                Real xface_flux_lo = fourth * (x_momentum_arr(i, j, k)*inv_map_scale_uy(i  ,j,0) + x_momentum_arr(i  ,j-1,k)*inv_map_scale_uy(i  ,j-1,0)) *
                                         (v(i-1,j,k) + v(i,j,k)) * metric_zeta_xlo;

                Real yface_flux_hi = fourth * (y_momentum_arr(i,j+1,k)*inv_map_scale_vx(i,j+1,0) + y_momentum_arr(i,j  ,k) * inv_map_scale_vx(i,j  ,0)) *
                                         (v(i,j+1,k) + v(i,j,k)) * half_value * (ay(i,j,k) + ay(i,j+1,k));

                Real yface_flux_lo = fourth * (y_momentum_arr(i,j  ,k)*inv_map_scale_vx(i,j  ,0) + y_momentum_arr(i,j-1,k) * inv_map_scale_vx(i,j-1,0)) *
                                         (v(i,j-1,k) + v(i,j,k)) * half_value * (ay(i,j,k) + ay(i,j-1,k));

                Real zface_flux_hi = fourth * (Omega(i,j,k+1) + Omega(i, j-1, k+1)) * (v(i,j,k+1) + v(i,j,k)) *
                                half_value * (az(i,j,k+1) + az(i,j-1,k+1));
                Real zface_flux_lo = fourth * (Omega(i,j,k  ) + Omega(i, j-1, k  )) * (v(i,j,k-1) + v(i,j,k)) *
                                half_value * (az(i,j,k  ) + az(i,j-1,k  ));

                Real map_area_factor = mf_v_xface(i,j,0) * mapfac_vy(i,j,0);

                Real convectiveTendency = (xface_flux_hi - xface_flux_lo) * dxInv * map_area_factor
                                  + (yface_flux_hi - yface_flux_lo) * invSpacingY * map_area_factor
                                  + (zface_flux_hi - zface_flux_lo) * invSpacingZ;
                y_momentum_tendency(i, j, k) = -convectiveTendency / (half_value * (detJ(i,j,k) + detJ(i,j-1,k)));
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
                Real metric_zeta_xhi = Compute_metric_zeta_EdgeJ(i+1,j  ,k  ,reciprocalSpacing,z_node_heights);
                Real xface_flux_hi = fourth * (x_momentum_arr(i+1,j  ,k) + x_momentum_arr(i+1,j,k-1)) * inv_map_scale_uy(i+1,j,0) *
                                         (w(i+1,j,k) + w(i,j,k)) * metric_zeta_xhi;

                Real metric_zeta_xlo = Compute_metric_zeta_EdgeJ(i  ,j  ,k  ,reciprocalSpacing,z_node_heights);
                Real xface_flux_lo = fourth * (x_momentum_arr(i  ,j  ,k) + x_momentum_arr(i  ,j,k-1)) * inv_map_scale_uy(i  ,j,0) *
                                         (w(i-1,j,k) + w(i,j,k)) * metric_zeta_xlo;

                Real metric_zeta_yhi = Compute_metric_zeta_EdgeI(i  ,j+1,k  ,reciprocalSpacing,z_node_heights);
                Real yface_flux_hi = fourth * (y_momentum_arr(i,j+1,k) + y_momentum_arr(i,j+1,k-1)) * inv_map_scale_vx(i,j+1,0) *
                                         (w(i,j+1,k) + w(i,j,k)) * metric_zeta_yhi;

                Real metric_zeta_ylo = Compute_metric_zeta_EdgeI(i  ,j  ,k  ,reciprocalSpacing,z_node_heights);
                Real yface_flux_lo = fourth * (y_momentum_arr(i,j  ,k) + y_momentum_arr(i,j  ,k-1)) * inv_map_scale_vx(i,j  ,0) *
                                         (w(i,j-1,k) + w(i,j,k)) * metric_zeta_ylo;

                Real zface_flux_lo = fourth * (Omega(i,j,k) + Omega(i,j,k-1)) * (w(i,j,k) + w(i,j,k-1)) *
                                half_value * (az(i,j,k) + az(i,j,k-1));

                Real zface_flux_hi = (k == z_face_hi) ? Omega(i,j,k) * w(i,j,k)  * az(i,j,k):
                    fourth * (Omega(i,j,k) + Omega(i,j,k+1)) * (w(i,j,k) + w(i,j,k+1)) *
                    half_value * (az(i,j,k) + az(i,j,k+1));

                Real map_area_factor = mf_scale_x(i,j,0) * mf_scale_y(i,j,0);

                Real convectiveTendency = (xface_flux_hi - xface_flux_lo) * dxInv * map_area_factor
                                  + (yface_flux_hi - yface_flux_lo) * invSpacingY * map_area_factor
                                  + (zface_flux_hi - zface_flux_lo) * invSpacingZ;
                z_momentum_tendency(i, j, k) = -convectiveTendency / (half_value*(detJ(i,j,k) + detJ(i,j,k-1)));
            });

    } else {
        if (horiz_transport_kind == AdvectionMethod::Symmetric_2nd) {
                MomentumFluxDivergenceVert<CENTRAL2>(bxx, bxy, bxz,
                                                  x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                  x_momentum_arr, y_momentum_arr, Omega, u, v, w,
                                                  z_node_heights, ax, ay, az, detJ, reciprocalSpacing,
                                                  mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                  mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                  horiz_upwind_frac, vert_upwind_frac,
                                                  vert_transport_kind, z_face_lo, z_face_hi);
        } else if (horiz_transport_kind == AdvectionMethod::Upwind_Order3) {
                MomentumFluxDivergenceVert<BIASED3>(bxx, bxy, bxz,
                                                x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                x_momentum_arr, y_momentum_arr, Omega, u, v, w,
                                                z_node_heights, ax, ay, az, detJ, reciprocalSpacing,
                                                mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                horiz_upwind_frac, vert_upwind_frac,
                                                vert_transport_kind, z_face_lo, z_face_hi);
        } else if (horiz_transport_kind == AdvectionMethod::Central_Order4) {
                MomentumFluxDivergenceVert<CENTRAL4>(bxx, bxy, bxz,
                                                  x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                  x_momentum_arr, y_momentum_arr, Omega, u, v, w,
                                                  z_node_heights, ax, ay, az, detJ, reciprocalSpacing,
                                                  mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                  mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                  horiz_upwind_frac, vert_upwind_frac,
                                                  vert_transport_kind, z_face_lo, z_face_hi);
        } else if (horiz_transport_kind == AdvectionMethod::Upwind_Quintic) {
                MomentumFluxDivergenceVert<BIASED5>(bxx, bxy, bxz,
                                                x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                x_momentum_arr, y_momentum_arr, Omega, u, v, w,
                                                z_node_heights, ax, ay, az, detJ, reciprocalSpacing,
                                                mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                horiz_upwind_frac, vert_upwind_frac,
                                                vert_transport_kind, z_face_lo, z_face_hi);
        } else if (horiz_transport_kind == AdvectionMethod::Symmetric_6th) {
                MomentumFluxDivergenceVert<CENTRAL6>(bxx, bxy, bxz,
                                                  x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                  x_momentum_arr, y_momentum_arr, Omega, u, v, w,
                                                  z_node_heights, ax, ay, az, detJ, reciprocalSpacing,
                                                  mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                  mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                  horiz_upwind_frac, vert_upwind_frac,
                                                  vert_transport_kind, z_face_lo, z_face_hi);
        } else if (horiz_transport_kind == AdvectionMethod::Weno_Order3) {
                MomentumFluxDivergenceVert<NONOSCIL3>(bxx, bxy, bxz,
                                            x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                            x_momentum_arr, y_momentum_arr, Omega, u, v, w,
                                            z_node_heights, ax, ay, az, detJ, reciprocalSpacing,
                                            mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                            mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                            horiz_upwind_frac, vert_upwind_frac,
                                            vert_transport_kind, z_face_lo, z_face_hi);
        } else if (horiz_transport_kind == AdvectionMethod::Weno_Order3Z) {
                MomentumFluxDivergenceVert<NONOSCIL_Z3>(bxx, bxy, bxz,
                                                x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                x_momentum_arr, y_momentum_arr, Omega, u, v, w,
                                                z_node_heights, ax, ay, az, detJ, reciprocalSpacing,
                                                mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                horiz_upwind_frac, vert_upwind_frac,
                                                vert_transport_kind, z_face_lo, z_face_hi);
        } else if (horiz_transport_kind == AdvectionMethod::Weno_Order3Mapped) {
                MomentumFluxDivergenceVert<NONOSCIL_MZQ3>(bxx, bxy, bxz,
                                                x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                x_momentum_arr, y_momentum_arr, Omega, u, v, w,
                                                z_node_heights, ax, ay, az, detJ, reciprocalSpacing,
                                                mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                horiz_upwind_frac, vert_upwind_frac,
                                                vert_transport_kind, z_face_lo, z_face_hi);
        } else if (horiz_transport_kind == AdvectionMethod::Nonosc_5) {
                MomentumFluxDivergenceVert<NONOSCIL5>(bxx, bxy, bxz,
                                            x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                            x_momentum_arr, y_momentum_arr, Omega, u, v, w,
                                            z_node_heights, ax, ay, az, detJ, reciprocalSpacing,
                                            mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                            mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                            horiz_upwind_frac, vert_upwind_frac,
                                            vert_transport_kind, z_face_lo, z_face_hi);
        } else if (horiz_transport_kind == AdvectionMethod::Nonosc_5Z) {
                MomentumFluxDivergenceVert<NONOSCIL_Z5>(bxx, bxy, bxz,
                                                x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                x_momentum_arr, y_momentum_arr, Omega, u, v, w,
                                                z_node_heights, ax, ay, az, detJ, reciprocalSpacing,
                                                mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                horiz_upwind_frac, vert_upwind_frac,
                                                vert_transport_kind, z_face_lo, z_face_hi);
        } else if (horiz_transport_kind == AdvectionMethod::Nonosc_7) {
                MomentumFluxDivergenceVert<NONOSCIL7>(bxx, bxy, bxz,
                                            x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                            x_momentum_arr, y_momentum_arr, Omega, u, v, w,
                                            z_node_heights, ax, ay, az, detJ, reciprocalSpacing,
                                            mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                            mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                            horiz_upwind_frac, vert_upwind_frac,
                                            vert_transport_kind, z_face_lo, z_face_hi);
        } else if (horiz_transport_kind == AdvectionMethod::Nonosc_7Z) {
                MomentumFluxDivergenceVert<NONOSCIL_Z7>(bxx, bxy, bxz,
                                                x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                x_momentum_arr, y_momentum_arr, Omega, u, v, w,
                                                z_node_heights, ax, ay, az, detJ, reciprocalSpacing,
                                                mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                horiz_upwind_frac, vert_upwind_frac,
                                                vert_transport_kind, z_face_lo, z_face_hi);
        } else {
            AMREX_ASSERT_WITH_MESSAGE(false, "Unknown advection scheme!");
        }
    }
}
