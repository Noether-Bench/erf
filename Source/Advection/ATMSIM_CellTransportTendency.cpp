#include <AtmSim_IndexMap.H>
#include <ATMSIM_TerrainGeometry.H>
#include <AtmSim_Advection.H>
#include <AtmSim_AdvectionSrcForScalars.H>

using namespace amrex;

void
TransportTendencyForRho (const Box& bx,
                    const Array4<Real>& convectiveTendency,
                    const Array4<const Real>& x_momentum_arr,
                    const Array4<const Real>& y_momentum_arr,
                    const Array4<const Real>& Omega,
                    const Array4<      Real>& mean_xmom,
                    const Array4<      Real>& mean_ymom,
                    const Array4<      Real>& mean_zmom,
                    const Array4<const Real>& x_metric_arr,
                    const Array4<const Real>& y_metric_arr,
                    const Array4<const Real>& z_metric_arr,
                    const Array4<const Real>& detJ,
                    const GpuArray<Real, AMREX_SPACEDIM>& reciprocalSpacing,
                    const Array4<const Real>& mf_scale_x,
                    const Array4<const Real>& mf_scale_y,
                    const Array4<const Real>& mf_u_yface,
                    const Array4<const Real>& mf_v_xface,
                    const GpuArray<const Array4<Real>, AMREX_SPACEDIM>& face_flux_arr,
                    DensityTransport density_transport)
{
    BL_PROFILE_VAR("TransportTendencyForRho", TransportTendencyForRho);
    auto dxInv = reciprocalSpacing[0], invSpacingY = reciprocalSpacing[1], invSpacingZ = reciprocalSpacing[2];

    const Box xbx = surroundingNodes(bx,0);
    const Box ybx = surroundingNodes(bx,1);
    const Box zbx = surroundingNodes(bx,2);

    ParallelFor(xbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        (face_flux_arr[0])(i,j,k,0) = x_metric_arr(i,j,k) * x_momentum_arr(i,j,k) / mf_u_yface(i,j,0);
        mean_xmom(i,j,k) = (face_flux_arr[0])(i,j,k,0);
    });
    ParallelFor(ybx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        (face_flux_arr[1])(i,j,k,0) = y_metric_arr(i,j,k) * y_momentum_arr(i,j,k) / mf_v_xface(i,j,0);
        mean_ymom(i,j,k) = (face_flux_arr[1])(i,j,k,0);
    });
    ParallelFor(zbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        Real map_area_factor = mf_scale_x(i,j,0) * mf_scale_y(i,j,0);
        (face_flux_arr[2])(i,j,k,0) = z_metric_arr(i,j,k) * Omega(i,j,k) / map_area_factor;
        mean_zmom(i,j,k) = (face_flux_arr[2])(i,j,k,0);
    });

    if (density_transport == DensityTransport::Held) {
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            convectiveTendency(i,j,k,0) = zero;
        });
    } else
    {
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (detJ(i,j,k) > zero) {
                Real map_area_factor = mf_scale_x(i,j,0) * mf_scale_y(i,j,0);
                convectiveTendency(i,j,k,0) = - map_area_factor / detJ(i,j,k) * (
                  ( (face_flux_arr[0])(i+1,j,k,0) - (face_flux_arr[0])(i  ,j,k,0) ) * dxInv +
                  ( (face_flux_arr[1])(i,j+1,k,0) - (face_flux_arr[1])(i,j  ,k,0) ) * invSpacingY +
                  ( (face_flux_arr[2])(i,j,k+1,0) - (face_flux_arr[2])(i,j,k  ,0) ) * invSpacingZ );
            } else {
                convectiveTendency(i,j,k,0) = zero;
            }
        });
    }
}


void
TransportTendencyForScalars (const Box& bx,
                        const int icomp,
                        const int ncomp,
                        const Array4<const Real>& mean_xmom,
                        const Array4<const Real>& mean_ymom,
                        const Array4<const Real>& mean_zmom,
                        const Array4<const Real>& upwind_x,
                        const Array4<const Real>& upwind_y,
                        const Array4<const Real>& upwind_z,
                        const Array4<const Real>& cell_primitives,
                        const Array4<Real>& convectiveTendency,
                        const Array4<const Real>& detJ,
                        const GpuArray<Real, AMREX_SPACEDIM>& reciprocalSpacing,
                        const Array4<const Real>& mf_scale_x,
                        const Array4<const Real>& mf_scale_y,
                        const AdvectionMethod horiz_transport_kind,
                        const AdvectionMethod vert_transport_kind,
                        const Real horiz_upwind_frac,
                        const Real vert_upwind_frac,
                        const GpuArray<const Array4<Real>, AMREX_SPACEDIM>& face_flux_arr,
                        const Box& domain,
                        const BCRec* bc_host_ptr)
{
    BL_PROFILE_VAR("TransportTendencyForScalars", TransportTendencyForScalars);

    const bool xlo_is_open = (bc_host_ptr[BoundaryFieldIds::state_bc].lo(0) == AtmSimBCType::open);
    const bool xhi_is_open = (bc_host_ptr[BoundaryFieldIds::state_bc].hi(0) == AtmSimBCType::open);
    const bool ylo_is_open = (bc_host_ptr[BoundaryFieldIds::state_bc].lo(1) == AtmSimBCType::open);
    const bool yhi_is_open = (bc_host_ptr[BoundaryFieldIds::state_bc].hi(1) == AtmSimBCType::open);

    for (int n(0); n<ncomp; ++n) {
        const int conserved_comp = icomp + n;
        const int advected_comp = conserved_comp - 1;
        const int flux_evaluator = conserved_comp;

        MakeScalarFluxes(bx, cell_primitives, advected_comp, face_flux_arr, flux_evaluator,
                                   mean_xmom, mean_ymom, mean_zmom,
                                   upwind_x, upwind_y, upwind_z,
                                   horiz_transport_kind, vert_transport_kind,
                                   horiz_upwind_frac, vert_upwind_frac);

        ApplyFluxDivergence(bx, face_flux_arr, flux_evaluator,
                                           convectiveTendency, conserved_comp, detJ,
                                           reciprocalSpacing, mf_scale_x, mf_scale_y);

    }

    for (const OpenBCSegment& patch : OpenBCTangentSegments(bx, domain,
                                                         xlo_is_open, xhi_is_open, ylo_is_open, yhi_is_open))
    {
        TransportTendencyForOpenBC_Tangent_Conserved(patch.box, patch.x_edge, patch.y_edge,
                                           icomp, ncomp, convectiveTendency, cell_primitives,
                                           mean_xmom, mean_ymom, mean_zmom,
                                           detJ, mf_scale_x, mf_scale_y, reciprocalSpacing);
    }
}

void
TransportTendencyForOpenBC_Normal (const Array4<      Real>& rhs_arr,
                              const Box& bx,
                              const int& dir,
                              const Array4<const Real>& velocity_norm_arr,
                              const Array4<const Real>& cell_values_arr,
                              const Array4<const Real>& mapfac_norm,
                              const GpuArray<Real, AMREX_SPACEDIM>& dxInv,
                              const bool is_lo_edge)
{
    int sgn = 1; if (is_lo_edge) sgn = -1;
    const Real dir_sign = Real(sgn);
    const Real normal_inv_spacing = dxInv[dir];
    Real open_ref_speed = dir_sign*Real(30.0);
    ParallelFor(bx, [=,zero_dev=zero] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        IntVect vel_idx1(i,j,k); if ( is_lo_edge) vel_idx1[dir] -= sgn;
        IntVect vel_idx2(i,j,k); if (!is_lo_edge) vel_idx2[dir] -= sgn;

        IntVect density_idx1(i,j,k); if (!is_lo_edge) density_idx1[dir] -= sgn;
        IntVect density_idx2(i,j,k); if ( is_lo_edge) density_idx2[dir] += sgn;

        Real rho_stagger_val  = half_value * ( cell_values_arr(density_idx1,ConsDensity_comp) + cell_values_arr(density_idx2,ConsDensity_comp) );
        Real rhou_outflow  = rho_stagger_val * dir_sign * max( dir_sign*(velocity_norm_arr(vel_idx1) + open_ref_speed), zero_dev );
        Real normal_vel_gradient  =  ( velocity_norm_arr(vel_idx1) - velocity_norm_arr(vel_idx2) ) * normal_inv_spacing * mapfac_norm(density_idx1[0],density_idx1[1],0);
        Real flux      = -( rhou_outflow * normal_vel_gradient );
        rhs_arr(i,j,k) = flux;
    });
}

void
TransportTendencyForOpenBC_Tangent_XMomentum (const Array4<      Real>& x_momentum_tendency,
                                    const Box& bxx,
                                    const int& dir,
                                    const Array4<const Real>& u,
                                    const Array4<const Real>& x_momentum_arr,
                                    const Array4<const Real>& y_momentum_arr,
                                    const Array4<const Real>& Omega,
                                    const Array4<const Real>& ax,
                                    const Array4<const Real>& az,
                                    const Array4<const Real>& detJ,
                                    const Array4<const Real>& mapfac_ux,
                                    const Array4<const Real>& mf_u_yface,
                                    const Array4<const Real>& mf_v_xface,
                                    const GpuArray<Real, AMREX_SPACEDIM>& reciprocalSpacing,
                                    const bool is_lo_edge)
{
    AMREX_ALWAYS_ASSERT(dir==1);

    auto dxInv = reciprocalSpacing[0], invSpacingY = reciprocalSpacing[1], invSpacingZ = reciprocalSpacing[2];

    ParallelFor(bxx,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        if (ax(i,j,k) > zero) {
            Real xface_flux_hi = fourth * (x_momentum_arr(i, j  , k) / mf_u_yface(i,j,0) + x_momentum_arr(i+1, j  , k) / mf_u_yface(i+1,j,0)) *
                                     (u(i+1,j,k) + u(i,j,k)) * half_value * (ax(i,j,k) + ax(i+1,j,k));
            Real xface_flux_lo = fourth * (x_momentum_arr(i, j  , k) / mf_u_yface(i,j,0) + x_momentum_arr(i-1, j  , k) / mf_u_yface(i-1,j,0)) *
                                     (u(i-1,j,k) + u(i,j,k)) * half_value * (ax(i,j,k) + ax(i-1,j,k));

            Real zface_flux_hi = fourth * (Omega(i, j, k+1) + Omega(i-1, j, k+1)) * (u(i,j,k+1) + u(i,j,k)) * az(i,j,k+1);
            Real zface_flux_lo = fourth * (Omega(i, j, k  ) + Omega(i-1, j, k  )) * (u(i,j,k-1) + u(i,j,k)) * az(i,j,k  );

            Real map_area_factor = mapfac_ux(i,j,0) * mf_u_yface(i,j,0);

            bool average_in_x = true;
            bool average_in_y = false;
            bool average_in_z = false;

            Real x_source = (xface_flux_hi - xface_flux_lo) * dxInv;
            Real y_source = TransportTendencyForOpenBC_Tangent(i, j, k, 0, dir, u, y_momentum_arr, mf_v_xface, invSpacingY, is_lo_edge, average_in_x, average_in_y, average_in_z);
            Real z_source = (zface_flux_hi - zface_flux_lo) * invSpacingZ;
            Real convectiveTendency = (x_source + y_source) * map_area_factor + z_source;

            x_momentum_tendency(i, j, k) = -convectiveTendency / (half_value * (detJ(i,j,k) + detJ(i-1,j,k)));
        } else {
            x_momentum_tendency(i, j, k) = zero;
        }
    });
}

void
TransportTendencyForOpenBC_Tangent_YMomentum (const Array4<      Real>& y_momentum_tendency,
                                    const Box& bxy,
                                    const int& dir,
                                    const Array4<const Real>& v,
                                    const Array4<const Real>& x_momentum_arr,
                                    const Array4<const Real>& y_momentum_arr,
                                    const Array4<const Real>& Omega,
                                    const Array4<const Real>& ay,
                                    const Array4<const Real>& az,
                                    const Array4<const Real>& detJ,
                                    const Array4<const Real>& mf_v_xface,
                                    const Array4<const Real>& mapfac_vy,
                                    const Array4<const Real>& mf_u_yface,
                                    const GpuArray<Real, AMREX_SPACEDIM>& reciprocalSpacing,
                                    const bool is_lo_edge)
{
    AMREX_ALWAYS_ASSERT(dir==0);

    auto dxInv = reciprocalSpacing[0], invSpacingY = reciprocalSpacing[1], invSpacingZ = reciprocalSpacing[2];

    ParallelFor(bxy,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        if (ay(i,j,k) > zero) {
            Real yface_flux_hi = fourth * (y_momentum_arr(i  ,j+1,k) / mf_v_xface(i,j+1,0) + y_momentum_arr(i  ,j  ,k) / mf_v_xface(i,j  ,0)) *
                                     (v(i,j+1,k) + v(i,j,k)) * half_value * (ay(i,j,k) + ay(i,j+1,k));
            Real yface_flux_lo = fourth * (y_momentum_arr(i  ,j  ,k) / mf_v_xface(i,j  ,0) + y_momentum_arr(i  ,j-1,k) / mf_v_xface(i,j-1,0)) *
                                     (v(i,j-1,k) + v(i,j,k)) * half_value * (ay(i,j,k) + ay(i,j-1,k));

            Real zface_flux_hi = fourth * (Omega(i, j, k+1) + Omega(i, j-1, k+1)) * (v(i,j,k+1) + v(i,j,k)) * az(i,j,k+1);
            Real zface_flux_lo = fourth * (Omega(i, j, k  ) + Omega(i, j-1, k  )) * (v(i,j,k-1) + v(i,j,k)) * az(i,j,k  );

            Real map_area_factor = mf_v_xface(i,j,0) * mapfac_vy(i,j,0);

            bool average_in_x = false;
            bool average_in_y = true;
            bool average_in_z = false;

            Real x_source = TransportTendencyForOpenBC_Tangent(i, j, k, 0, dir, v, x_momentum_arr, mf_u_yface, dxInv, is_lo_edge, average_in_x, average_in_y, average_in_z);
            Real y_source = (yface_flux_hi - yface_flux_lo) * invSpacingY;
            Real z_source = (zface_flux_hi - zface_flux_lo) * invSpacingZ;
            Real convectiveTendency = (x_source + y_source) * map_area_factor + z_source;

            y_momentum_tendency(i, j, k) = -convectiveTendency / (half_value * (detJ(i,j,k) + detJ(i,j-1,k)));
        } else {
            y_momentum_tendency(i, j, k) = zero;
        }
    });
}

void
TransportTendencyForOpenBC_Tangent_ZMomentum (const Array4<      Real>& z_momentum_tendency,
                                    const Box& bxz,
                                    const OpenEdge x_edge,
                                    const OpenEdge y_edge,
                                    const Array4<const Real>& w,
                                    const Array4<const Real>& x_momentum_arr,
                                    const Array4<const Real>& y_momentum_arr,
                                    const Array4<const Real>& Omega,
                                    const Array4<const Real>& ax,
                                    const Array4<const Real>& ay,
                                    const Array4<const Real>& az,
                                    const Array4<const Real>& detJ,
                                    const Array4<const Real>& mf_scale_x,
                                    const Array4<const Real>& mf_scale_y,
                                    const Array4<const Real>& mf_u_yface,
                                    const Array4<const Real>& mf_v_xface,
                                    const GpuArray<Real, AMREX_SPACEDIM>& reciprocalSpacing,
                                    const int domhi_z)
{
    const bool x_is_open   = (x_edge != OpenEdge::none);
    const bool y_is_open   = (y_edge != OpenEdge::none);
    const bool x_side_is_lo = (x_edge == OpenEdge::lo);
    const bool y_side_is_lo = (y_edge == OpenEdge::lo);

    AMREX_ALWAYS_ASSERT(x_is_open || y_is_open);

    auto dxInv = reciprocalSpacing[0], invSpacingY = reciprocalSpacing[1], invSpacingZ = reciprocalSpacing[2];

    ParallelFor(bxz, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        if (az(i,j,k) > zero) {
            Real xface_flux_hi = fourth*(x_momentum_arr(i+1,j  ,k) + x_momentum_arr(i+1, j, k-1)) / mf_u_yface(i+1,j,0) * (w(i+1,j,k) + w(i,j,k)) *
                            half_value *(ax(i+1,j,k) + ax(i+1,j,k-1));

            Real xface_flux_lo = fourth*(x_momentum_arr(i  ,j  ,k) + x_momentum_arr(i  , j, k-1)) / mf_u_yface(i  ,j,0) * (w(i-1,j,k) + w(i,j,k)) *
                            half_value *(ax(i,j,k) + ax(i,j,k-1));

            Real yface_flux_hi = fourth*(y_momentum_arr(i  ,j+1,k) + y_momentum_arr(i, j+1, k-1)) / mf_v_xface(i,j+1,0) * (w(i,j+1,k) + w(i,j,k)) *
                            half_value *(ay(i,j+1,k) + ay(i,j+1,k-1));

            Real yface_flux_lo = fourth*(y_momentum_arr(i  ,j  ,k) + y_momentum_arr(i, j  , k-1)) / mf_v_xface(i,j  ,0) * (w(i,j-1,k) + w(i,j,k)) *
                            half_value *(ay(i,j,k) + ay(i,j,k-1));

            Real zface_flux_lo = fourth * (Omega(i,j,k) + Omega(i,j,k-1)) * (w(i,j,k) + w(i,j,k-1)) *
                            half_value *(az(i,j,k) + az(i,j,k-1));

            Real zface_flux_hi = (k == domhi_z+1) ? Omega(i,j,k) * w(i,j,k) * az(i,j,k):
                                               fourth * (Omega(i,j,k) + Omega(i,j,k+1)) * (w(i,j,k) + w(i,j,k+1)) *
                                               half_value  * (az(i,j,k) + az(i,j,k+1));

            Real map_area_factor = mf_scale_x(i,j,0) * mf_scale_y(i,j,0);

            bool average_in_x = false;
            bool average_in_y = false;
            bool average_in_z = true;

            Real x_source = (x_is_open) ? TransportTendencyForOpenBC_Tangent(i, j, k, 0, 0, w, x_momentum_arr, mf_u_yface, dxInv, x_side_is_lo, average_in_x, average_in_y, average_in_z) :
                                   (xface_flux_hi - xface_flux_lo) * dxInv;
            Real y_source = (y_is_open) ? TransportTendencyForOpenBC_Tangent(i, j, k, 0, 1, w, y_momentum_arr, mf_v_xface, invSpacingY, y_side_is_lo, average_in_x, average_in_y, average_in_z) :
                                   (yface_flux_hi - yface_flux_lo) * invSpacingY;
            Real z_source = (zface_flux_hi - zface_flux_lo) * invSpacingZ;
            Real convectiveTendency = (x_source + y_source) * map_area_factor + z_source;

            z_momentum_tendency(i, j, k) = -convectiveTendency / (half_value*(detJ(i,j,k) + detJ(i,j,k-1)));
        } else {
            z_momentum_tendency(i, j, k) = zero;
        }
    });
}

void
TransportTendencyForOpenBC_Tangent_Scalars (const Box& bx,
                                       const OpenEdge x_edge,
                                       const OpenEdge y_edge,
                                       const int scalar_first_comp,
                                       const int tendency_first_comp,
                                       const int ncomp,
                                       const Array4<      Real>& cell_tendency,
                                       const Array4<const Real>& cell_primitives,
                                       const Array4<const Real>& mean_xmom,
                                       const Array4<const Real>& mean_ymom,
                                       const Array4<const Real>& mean_zmom,
                                       const Array4<const Real>& detJ,
                                       const Array4<const Real>& mf_scale_x,
                                       const Array4<const Real>& mf_scale_y,
                                       const GpuArray<Real, AMREX_SPACEDIM>& reciprocalSpacing)
{
    const bool x_is_open   = (x_edge != OpenEdge::none);
    const bool y_is_open   = (y_edge != OpenEdge::none);
    const bool x_side_is_lo = (x_edge == OpenEdge::lo);
    const bool y_side_is_lo = (y_edge == OpenEdge::lo);

    AMREX_ALWAYS_ASSERT(x_is_open || y_is_open);

    auto dxInv = reciprocalSpacing[0], invSpacingY = reciprocalSpacing[1], invSpacingZ = reciprocalSpacing[2];

    ParallelFor(bx, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
    {
        if (detJ(i,j,k) > zero) {
            const int advected_comp = scalar_first_comp + n;
            const int rhs_comp = tendency_first_comp + n;
            Real scalar_face_xlo = half_value * (cell_primitives(i,j,k,advected_comp) + cell_primitives(i-1,j,k,advected_comp));
            Real scalar_face_xhi = half_value * (cell_primitives(i,j,k,advected_comp) + cell_primitives(i+1,j,k,advected_comp));
            Real xface_flux_lo = mean_xmom(i  ,j,k) * scalar_face_xlo;
            Real xface_flux_hi = mean_xmom(i+1,j,k) * scalar_face_xhi;

            Real scalar_face_ylo = half_value * (cell_primitives(i,j,k,advected_comp) + cell_primitives(i,j-1,k,advected_comp));
            Real scalar_face_yhi = half_value * (cell_primitives(i,j,k,advected_comp) + cell_primitives(i,j+1,k,advected_comp));
            Real yface_flux_lo = mean_ymom(i,j  ,k) * scalar_face_ylo;
            Real yface_flux_hi = mean_ymom(i,j+1,k) * scalar_face_yhi;

            Real scalar_face_zlo = half_value * (cell_primitives(i,j,k,advected_comp) + cell_primitives(i,j,k-1,advected_comp));
            Real scalar_face_zhi = half_value * (cell_primitives(i,j,k,advected_comp) + cell_primitives(i,j,k+1,advected_comp));
            Real zface_flux_lo = mean_zmom(i,j,k  ) * scalar_face_zlo;
            Real zface_flux_hi = mean_zmom(i,j,k+1) * scalar_face_zhi;

            bool average_in_x = false;
            bool average_in_y = false;
            bool average_in_z = false;

            Real x_source = (x_is_open) ? TransportTendencyForOpenBC_Tangent(i, j, k,
                                                                 advected_comp, 0, cell_primitives,
                                                                 mean_xmom, Array4<const Real>{},
                                                                 dxInv, x_side_is_lo, average_in_x, average_in_y, average_in_z) :
                                   (xface_flux_hi - xface_flux_lo) * dxInv;
            Real y_source = (y_is_open) ? TransportTendencyForOpenBC_Tangent(i, j, k,
                                                                 advected_comp, 1, cell_primitives,
                                                                 mean_ymom, Array4<const Real>{},
                                                                 invSpacingY, y_side_is_lo, average_in_x, average_in_y, average_in_z) :
                                   (yface_flux_hi - yface_flux_lo) * invSpacingY;
            Real z_source = (zface_flux_hi - zface_flux_lo) * invSpacingZ;
            Real map_area_factor = mf_scale_x(i,j,0) * mf_scale_y(i,j,0);
            Real convectiveTendency = (x_source + y_source + z_source) * map_area_factor;
            cell_tendency(i,j,k,rhs_comp) = -convectiveTendency / detJ(i,j,k);
        }
    });
}

void
TransportTendencyForOpenBC_Tangent_Conserved (const Box& bx,
                                    const OpenEdge x_edge,
                                    const OpenEdge y_edge,
                                    const int& icomp,
                                    const int& ncomp,
                                    const Array4<      Real>& cell_tendency,
                                    const Array4<const Real>& cell_primitives,
                                    const Array4<const Real>& mean_xmom,
                                    const Array4<const Real>& mean_ymom,
                                    const Array4<const Real>& mean_zmom,
                                    const Array4<const Real>& detJ,
                                    const Array4<const Real>& mf_scale_x,
                                    const Array4<const Real>& mf_scale_y,
                                    const GpuArray<Real, AMREX_SPACEDIM>& reciprocalSpacing)
{
    AMREX_ALWAYS_ASSERT(icomp > 0);
    TransportTendencyForOpenBC_Tangent_Scalars(bx, x_edge, y_edge,
                                          icomp - 1, icomp, ncomp,
                                          cell_tendency, cell_primitives,
                                          mean_xmom, mean_ymom, mean_zmom,
                                          detJ, mf_scale_x, mf_scale_y, reciprocalSpacing);
}


AMREX_FORCE_INLINE
AMREX_GPU_HOST_DEVICE
Real
TransportTendencyForOpenBC_Tangent (const int& i,
                               const int& j,
                               const int& k,
                               const int& nprim,
                               const int& dir,
                               const Array4<const Real>& primitive_tangent_arr,
                               const Array4<const Real>& momentum_norm_arr,
                               const Array4<const Real>& mapfac_norm,
                               const Real& dxInv,
                               const bool is_lo_edge,
                               const bool average_in_x,
                               const bool average_in_y,
                               const bool average_in_z)
{

    int sgn = 1; if (is_lo_edge) { sgn = -1; }

    IntVect rhou_idx1(i,j,k); rhou_idx1[dir] += 1;
    IntVect rhou_idx2(i,j,k);

    IntVect scalar_idx1(i,j,k); if ( is_lo_edge) { scalar_idx1[dir] -= sgn; }
    IntVect scalar_idx2(i,j,k); if (!is_lo_edge) { scalar_idx2[dir] -= sgn; }

    IntVect rhou_idx3 = rhou_idx1;
    IntVect rhou_idx4 = rhou_idx2;
    if (average_in_x) {
        rhou_idx3[0] -= 1;
        rhou_idx4[0] -= 1;
    }
    if (average_in_y) {
        rhou_idx3[1] -= 1;
        rhou_idx4[1] -= 1;
    }
    if (average_in_z) {
        rhou_idx3[2] -= 1;
        rhou_idx4[2] -= 1;
    }

    Real rhou_sample1 = momentum_norm_arr(rhou_idx1);
    Real rhou_sample2 = momentum_norm_arr(rhou_idx2);
    Real mom3 = momentum_norm_arr(rhou_idx3);
    Real mom4 = momentum_norm_arr(rhou_idx4);
    if (mapfac_norm) {
        rhou_sample1 /= mapfac_norm(rhou_idx1[0],rhou_idx1[1],0);
        rhou_sample2 /= mapfac_norm(rhou_idx2[0],rhou_idx2[1],0);
        mom3 /= mapfac_norm(rhou_idx3[0],rhou_idx3[1],0);
        mom4 /= mapfac_norm(rhou_idx4[0],rhou_idx4[1],0);
    }

    Real rhou_at_prim = fourth * (rhou_sample1 + rhou_sample2 + mom3 + mom4);
    Real rhou_outflow    = Real(sgn) * max( Real(sgn)*rhou_at_prim, zero );
    Real rhou_grad    = half_value * ( rhou_sample1 - rhou_sample2 + mom3 - mom4 ) * dxInv;
    Real scalar_tang_grad   = ( primitive_tangent_arr(scalar_idx1,nprim) - primitive_tangent_arr(scalar_idx2,nprim) ) * dxInv;

    Real src         = ( rhou_outflow*scalar_tang_grad + primitive_tangent_arr(i,j,k,nprim)*rhou_grad );
    return src;
}
