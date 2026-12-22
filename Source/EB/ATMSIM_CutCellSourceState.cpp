#include <AtmSim_EmbBoundAdvection.H>
#include <AtmSim_EmbBoundAdvectionSrcForScalars.H>
#include <AtmSim_IndexMap.H>
#include <ATMSIM_TerrainGeometry.H>
#include <AtmSim_Advection.H>
#include <AtmSim_AdvectionSrcForScalars.H>

using namespace amrex;


void
BoundaryAdvectionSrcForRho (const Box& bx,
                      const Array4<Real>& convectiveTendency,
                      const Array4<const Real>& x_momentum_arr,
                      const Array4<const Real>& y_momentum_arr,
                      const Array4<const Real>& Omega,
                      const Array4<      Real>& mean_xmom,
                      const Array4<      Real>& mean_ymom,
                      const Array4<      Real>& mean_zmom,
                      const Array4<const int>& mask_arr,
                      const Array4<const EBCellFlag>& cell_flags_arr,
                      const Array4<const Real>& x_metric_arr,
                      const Array4<const Real>& y_metric_arr,
                      const Array4<const Real>& z_metric_arr,
                      const Array4<const Real>& face_cent_x_arr,
                      const Array4<const Real>& face_cent_y_arr,
                      const Array4<const Real>& face_cent_z_arr,
                      const Array4<const Real>& detJ,
                      const GpuArray<Real, AMREX_SPACEDIM>& reciprocalSpacing,
                      const Array4<const Real>& mf_scale_x,
                      const Array4<const Real>& mf_scale_y,
                      const Array4<const Real>& mf_u_yface,
                      const Array4<const Real>& mf_v_xface,
                      const GpuArray<const Array4<Real>, AMREX_SPACEDIM>& face_flux_arr,
                      const bool hold_density,
                      bool already_on_centroids)
{
    BL_PROFILE_VAR("BoundaryAdvectionSrcForRho", BoundaryAdvectionSrcForRho);
    auto dxInv = reciprocalSpacing[0], invSpacingY = reciprocalSpacing[1], invSpacingZ = reciprocalSpacing[2];

    const Box xbx = surroundingNodes(bx,0).grow(IntVect(0, 1, 1));
    const Box ybx = surroundingNodes(bx,1).grow(IntVect(1, 0, 1));
    const Box zbx = surroundingNodes(bx,2).grow(IntVect(1, 1, 0));

    ParallelFor(xbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        face_flux_arr[0](i,j,k,0) = x_momentum_arr(i,j,k) / mf_u_yface(i,j,0);
        mean_xmom(i,j,k) = face_flux_arr[0](i,j,k,0);
    });
    ParallelFor(ybx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        face_flux_arr[1](i,j,k,0) = y_momentum_arr(i,j,k) / mf_v_xface(i,j,0);
        mean_ymom(i,j,k) = face_flux_arr[1](i,j,k,0);
    });
    ParallelFor(zbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        Real map_area_factor = mf_scale_x(i,j,0) * mf_scale_y(i,j,0);
        face_flux_arr[2](i,j,k,0) = Omega(i,j,k) / map_area_factor;
        mean_zmom(i,j,k) = face_flux_arr[2](i,j,k,0);
    });

    if (hold_density) {
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            convectiveTendency(i,j,k,0) = zero;
        });
    } else
    {
        if (already_on_centroids) {

            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                if (detJ(i,j,k) > zero) {
                    Real map_area_factor = mf_scale_x(i,j,0) * mf_scale_y(i,j,0);
                    convectiveTendency(i,j,k,0) = - map_area_factor / detJ(i,j,k) * (
                                            ( x_metric_arr(i+1,j,k) * face_flux_arr[0](i+1,j,k,0) - x_metric_arr(i,j,k) * face_flux_arr[0](i,j,k,0) ) * dxInv +
                                            ( y_metric_arr(i,j+1,k) * face_flux_arr[1](i,j+1,k,0) - y_metric_arr(i,j,k) * face_flux_arr[1](i,j,k,0) ) * invSpacingY +
                                            ( z_metric_arr(i,j,k+1) * face_flux_arr[2](i,j,k+1,0) - z_metric_arr(i,j,k) * face_flux_arr[2](i,j,k,0) ) * invSpacingZ );
                } else {
                    convectiveTendency(i,j,k,0) = zero;
                }
            });

        } else {

            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                if (detJ(i,j,k) > zero) {
                    Real map_area_factor = mf_scale_x(i,j,0) * mf_scale_y(i,j,0);
                    if (cell_flags_arr(i,j,k).isCovered())
                    {
                        convectiveTendency(i,j,k,0) = zero;
                    }
                    else if (cell_flags_arr(i,j,k).isRegular())
                    {
                        convectiveTendency(i,j,k,0) = - map_area_factor / detJ(i,j,k) * (
                                                ( x_metric_arr(i+1,j,k) * face_flux_arr[0](i+1,j,k,0) - x_metric_arr(i,j,k) * face_flux_arr[0](i,j,k,0) ) * dxInv +
                                                ( y_metric_arr(i,j+1,k) * face_flux_arr[1](i,j+1,k,0) - y_metric_arr(i,j,k) * face_flux_arr[1](i,j,k,0) ) * invSpacingY +
                                                ( z_metric_arr(i,j,k+1) * face_flux_arr[2](i,j,k+1,0) - z_metric_arr(i,j,k) * face_flux_arr[2](i,j,k,0) ) * invSpacingZ );
                    }
                    else
                    {
                    Real fxm = face_flux_arr[0](i,j,k,0);
                    if (x_metric_arr(i,j,k) != zero && x_metric_arr(i,j,k) != one) {
                        int jj = j + static_cast<int>(std::copysign(one, face_cent_x_arr(i,j,k,0)));
                        int kk = k + static_cast<int>(std::copysign(one, face_cent_x_arr(i,j,k,1)));
                        Real fracy = (mask_arr(i-1,jj,k) || mask_arr(i,jj,k)) ? std::abs(face_cent_x_arr(i,j,k,0)) : zero;
                        Real fracz = (mask_arr(i-1,j,kk) || mask_arr(i,j,kk)) ? std::abs(face_cent_x_arr(i,j,k,1)) : zero;
                        fxm = (one-fracy)*(one-fracz)*fxm
                            +      fracy *(one-fracz)*face_flux_arr[0](i,jj,k ,0)
                            +      fracz *(one-fracy)*face_flux_arr[0](i,j ,kk,0)
                            +      fracy *     fracz *face_flux_arr[0](i,jj,kk,0);
                    }

                    Real fxp = face_flux_arr[0](i+1,j,k,0);
                    if (x_metric_arr(i+1,j,k) != zero && x_metric_arr(i+1,j,k) != one) {
                        int jj = j + static_cast<int>(std::copysign(one,face_cent_x_arr(i+1,j,k,0)));
                        int kk = k + static_cast<int>(std::copysign(one,face_cent_x_arr(i+1,j,k,1)));
                        Real fracy = (mask_arr(i,jj,k) || mask_arr(i+1,jj,k)) ? std::abs(face_cent_x_arr(i+1,j,k,0)) : zero;
                        Real fracz = (mask_arr(i,j,kk) || mask_arr(i+1,j,kk)) ? std::abs(face_cent_x_arr(i+1,j,k,1)) : zero;
                        fxp = (one-fracy)*(one-fracz)*fxp
                            +      fracy *(one-fracz)*face_flux_arr[0](i+1,jj,k ,0)
                            +      fracz *(one-fracy)*face_flux_arr[0](i+1,j ,kk,0)
                            +      fracy *     fracz *face_flux_arr[0](i+1,jj,kk,0);
                    }

                    Real fym = face_flux_arr[1](i,j,k,0);
                    if (y_metric_arr(i,j,k) != zero && y_metric_arr(i,j,k) != one) {
                        int ii = i + static_cast<int>(std::copysign(one,face_cent_y_arr(i,j,k,0)));
                        int kk = k + static_cast<int>(std::copysign(one,face_cent_y_arr(i,j,k,1)));
                        Real fracx = (mask_arr(ii,j-1,k) || mask_arr(ii,j,k)) ? std::abs(face_cent_y_arr(i,j,k,0)) : zero;
                        Real fracz = (mask_arr(i,j-1,kk) || mask_arr(i,j,kk)) ? std::abs(face_cent_y_arr(i,j,k,1)) : zero;
                        fym = (one-fracx)*(one-fracz)*fym
                            +      fracx *(one-fracz)*face_flux_arr[1](ii,j,k ,0)
                            +      fracz *(one-fracx)*face_flux_arr[1](i ,j,kk,0)
                            +      fracx *     fracz *face_flux_arr[1](ii,j,kk,0);
                    }

                    Real fyp = face_flux_arr[1](i,j+1,k,0);
                    if (y_metric_arr(i,j+1,k) != zero && y_metric_arr(i,j+1,k) != one) {
                        int ii = i + static_cast<int>(std::copysign(one,face_cent_y_arr(i,j+1,k,0)));
                        int kk = k + static_cast<int>(std::copysign(one,face_cent_y_arr(i,j+1,k,1)));
                        Real fracx = (mask_arr(ii,j,k) || mask_arr(ii,j+1,k)) ? std::abs(face_cent_y_arr(i,j+1,k,0)) : zero;
                        Real fracz = (mask_arr(i,j,kk) || mask_arr(i,j+1,kk)) ? std::abs(face_cent_y_arr(i,j+1,k,1)) : zero;
                        fyp = (one-fracx)*(one-fracz)*fyp
                            +      fracx *(one-fracz)*face_flux_arr[1](ii,j+1,k ,0)
                            +      fracz *(one-fracx)*face_flux_arr[1](i ,j+1,kk,0)
                            +      fracx *     fracz *face_flux_arr[1](ii,j+1,kk,0);
                    }

                    Real fzm = face_flux_arr[2](i,j,k,0);
                    if (z_metric_arr(i,j,k) != zero && z_metric_arr(i,j,k) != one) {
                        int ii = i + static_cast<int>(std::copysign(one,face_cent_z_arr(i,j,k,0)));
                        int jj = j + static_cast<int>(std::copysign(one,face_cent_z_arr(i,j,k,1)));
                        Real fracx = (mask_arr(ii,j,k-1) || mask_arr(ii,j,k)) ? std::abs(face_cent_z_arr(i,j,k,0)) : zero;
                        Real fracy = (mask_arr(i,jj,k-1) || mask_arr(i,jj,k)) ? std::abs(face_cent_z_arr(i,j,k,1)) : zero;
                        fzm = (one-fracx)*(one-fracy)*fzm
                            +      fracx *(one-fracy)*face_flux_arr[2](ii,j ,k,0)
                            +      fracy *(one-fracx)*face_flux_arr[2](i ,jj,k,0)
                            +      fracx *     fracy *face_flux_arr[2](ii,jj,k,0);
                    }

                    Real fzp = face_flux_arr[2](i,j,k+1,0);
                    if (z_metric_arr(i,j,k+1) != zero && z_metric_arr(i,j,k+1) != one) {
                        int ii = i + static_cast<int>(std::copysign(one,face_cent_z_arr(i,j,k+1,0)));
                        int jj = j + static_cast<int>(std::copysign(one,face_cent_z_arr(i,j,k+1,1)));
                        Real fracx = (mask_arr(ii,j,k) || mask_arr(ii,j,k+1)) ? std::abs(face_cent_z_arr(i,j,k+1,0)) : zero;
                        Real fracy = (mask_arr(i,jj,k) || mask_arr(i,jj,k+1)) ? std::abs(face_cent_z_arr(i,j,k+1,1)) : zero;
                        fzp = (one-fracx)*(one-fracy)*fzp
                            +      fracx *(one-fracy)*face_flux_arr[2](ii,j ,k+1,0)
                            +      fracy *(one-fracx)*face_flux_arr[2](i ,jj,k+1,0)
                            +      fracx *     fracy *face_flux_arr[2](ii,jj,k+1,0);
                    }

                    convectiveTendency(i,j,k,0) = -  map_area_factor / detJ(i,j,k) * (
                                ( x_metric_arr(i+1,j,k) * fxp - x_metric_arr(i,j,k) * fxm ) * dxInv +
                                ( y_metric_arr(i,j+1,k) * fyp - y_metric_arr(i,j,k) * fym ) * invSpacingY +
                                ( z_metric_arr(i,j,k+1) * fzp - z_metric_arr(i,j,k) * fzm ) * invSpacingZ );
                    }
                } else {
                    convectiveTendency(i,j,k,0) = zero;
                }
            });

        }
    }
}


void
BoundaryAdvectionSrcForScalars (const Box& bx,
                        const int icomp,
                        const int ncomp,
                        const Array4<const Real>& mean_xmom,
                        const Array4<const Real>& mean_ymom,
                        const Array4<const Real>& mean_zmom,
                        const Array4<const Real>& cell_primitives,
                        const Array4<Real>& convectiveTendency,
                        const Array4<const int>& mask_arr,
                        const Array4<const EBCellFlag>& cell_flags_arr,
                        const Array4<const Real>& x_metric_arr,
                        const Array4<const Real>& y_metric_arr,
                        const Array4<const Real>& z_metric_arr,
                        const Array4<const Real>& face_cent_x_arr,
                        const Array4<const Real>& face_cent_y_arr,
                        const Array4<const Real>& face_cent_z_arr,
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
                        const BCRec* bc_host_ptr,
                        bool already_on_centroids)
{
    BL_PROFILE_VAR("BoundaryAdvectionSrcForScalars", BoundaryAdvectionSrcForScalars);
    auto dxInv = reciprocalSpacing[0], invSpacingY = reciprocalSpacing[1], invSpacingZ = reciprocalSpacing[2];

    const Box xbx = surroundingNodes(bx,0).grow(IntVect(0, 1, 1));
    const Box ybx = surroundingNodes(bx,1).grow(IntVect(1, 0, 1));
    const Box zbx = surroundingNodes(bx,2).grow(IntVect(1, 1, 0));

    const bool xlo_is_open = (bc_host_ptr[BoundaryFieldIds::state_bc].lo(0) == AtmSimBCType::open);
    const bool xhi_is_open = (bc_host_ptr[BoundaryFieldIds::state_bc].hi(0) == AtmSimBCType::open);
    const bool ylo_is_open = (bc_host_ptr[BoundaryFieldIds::state_bc].lo(1) == AtmSimBCType::open);
    const bool yhi_is_open = (bc_host_ptr[BoundaryFieldIds::state_bc].hi(1) == AtmSimBCType::open);

    if (horiz_transport_kind == AdvectionMethod::Symmetric_2nd && vert_transport_kind == AdvectionMethod::Symmetric_2nd)
    {
        ParallelFor(xbx, ncomp,[=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            const int cons_comp_id = icomp + n;
            const int prim_var_index = cons_comp_id - 1;
            const Real prim_face_avg = half_value * (cell_primitives(i,j,k,prim_var_index) + cell_primitives(i-1,j,k,prim_var_index));
            face_flux_arr[0](i,j,k,cons_comp_id) = mean_xmom(i,j,k) * prim_face_avg;
        });
        ParallelFor(ybx, ncomp,[=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            const int cons_comp_id = icomp + n;
            const int prim_var_index = cons_comp_id - 1;
            const Real prim_face_avg = half_value * (cell_primitives(i,j,k,prim_var_index) + cell_primitives(i,j-1,k,prim_var_index));
            face_flux_arr[1](i,j,k,cons_comp_id) = mean_ymom(i,j,k) * prim_face_avg;
        });
        ParallelFor(zbx, ncomp,[=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            const int cons_comp_id = icomp + n;
            const int prim_var_index = cons_comp_id - 1;
            const Real prim_face_avg = half_value * (cell_primitives(i,j,k,prim_var_index) + cell_primitives(i,j,k-1,prim_var_index));
            face_flux_arr[2](i,j,k,cons_comp_id) = mean_zmom(i,j,k) * prim_face_avg;
        });

    } else {
        switch(horiz_transport_kind) {
        case AdvectionMethod::Symmetric_2nd:
            CutCellScalarVertSource<CENTRAL2>(bx, ncomp, icomp, face_flux_arr, cell_primitives,
                                                mean_xmom, mean_ymom, mean_zmom, cell_flags_arr, x_metric_arr, y_metric_arr, z_metric_arr,
                                                horiz_upwind_frac, vert_upwind_frac, vert_transport_kind);
            break;
        case AdvectionMethod::Upwind_Order3:
            CutCellScalarVertSource<BIASED3>(bx, ncomp, icomp, face_flux_arr, cell_primitives,
                                                mean_xmom, mean_ymom, mean_zmom, cell_flags_arr, x_metric_arr, y_metric_arr, z_metric_arr,
                                                horiz_upwind_frac, vert_upwind_frac, vert_transport_kind);
            break;
        case AdvectionMethod::Central_Order4:
            CutCellScalarVertSource<CENTRAL4>(bx, ncomp, icomp, face_flux_arr, cell_primitives,
                                                mean_xmom, mean_ymom, mean_zmom, cell_flags_arr, x_metric_arr, y_metric_arr, z_metric_arr,
                                                horiz_upwind_frac, vert_upwind_frac, vert_transport_kind);
            break;
        case AdvectionMethod::Upwind_Quintic:
            CutCellScalarVertSource<BIASED5>(bx, ncomp, icomp, face_flux_arr, cell_primitives,
                                                mean_xmom, mean_ymom, mean_zmom, cell_flags_arr, x_metric_arr, y_metric_arr, z_metric_arr,
                                                horiz_upwind_frac, vert_upwind_frac, vert_transport_kind);
            break;
        case AdvectionMethod::Symmetric_6th:
            CutCellScalarVertSource<CENTRAL6>(bx, ncomp, icomp, face_flux_arr, cell_primitives,
                                                mean_xmom, mean_ymom, mean_zmom, cell_flags_arr, x_metric_arr, y_metric_arr, z_metric_arr,
                                                horiz_upwind_frac, vert_upwind_frac, vert_transport_kind);
            break;
        default:
            AMREX_ASSERT_WITH_MESSAGE(false, "Unknown advection scheme! WENO is currently not supported for EB.");
        }
    }


    if (already_on_centroids) {

        ParallelFor(bx, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            const int cons_comp_id = icomp + n;
            if (detJ(i,j,k) > zero)
            {
                Real recip_metric = one / detJ(i,j,k);
                Real map_area_factor    = mf_scale_x(i,j,0) * mf_scale_y(i,j,0);

                convectiveTendency(i,j,k,cons_comp_id) = - recip_metric * map_area_factor * (
                  ( x_metric_arr(i+1,j,k) * face_flux_arr[0](i+1,j,k,cons_comp_id) - x_metric_arr(i,j,k) * face_flux_arr[0](i  ,j,k,cons_comp_id) ) * dxInv +
                  ( y_metric_arr(i,j+1,k) * face_flux_arr[1](i,j+1,k,cons_comp_id) - y_metric_arr(i,j,k) * face_flux_arr[1](i,j  ,k,cons_comp_id) ) * invSpacingY +
                  ( z_metric_arr(i,j,k+1) * face_flux_arr[2](i,j,k+1,cons_comp_id) - z_metric_arr(i,j,k) * face_flux_arr[2](i,j,k  ,cons_comp_id) ) * invSpacingZ );
            } else {
                convectiveTendency(i,j,k,cons_comp_id) = zero;
            }
        });

    } else {

        AMREX_HOST_DEVICE_FOR_4D(bx,ncomp,i,j,k,n,
        {
            const int cons_comp_id = icomp + n;
            if (detJ(i,j,k) > zero)
            {
                Real recip_metric = one / detJ(i,j,k);
                Real map_area_factor    = mf_scale_x(i,j,0) * mf_scale_y(i,j,0);
                if (cell_flags_arr(i,j,k).isCovered())
                {
                    convectiveTendency(i,j,k,cons_comp_id) = zero;
                }
                else if (cell_flags_arr(i,j,k).isRegular())
                {
                    convectiveTendency(i,j,k,cons_comp_id) = - recip_metric * map_area_factor * (
                        ( x_metric_arr(i+1,j,k) * face_flux_arr[0](i+1,j,k,cons_comp_id) - x_metric_arr(i,j,k) * face_flux_arr[0](i  ,j,k,cons_comp_id) ) * dxInv +
                        ( y_metric_arr(i,j+1,k) * face_flux_arr[1](i,j+1,k,cons_comp_id) - y_metric_arr(i,j,k) * face_flux_arr[1](i,j  ,k,cons_comp_id) ) * invSpacingY +
                        ( z_metric_arr(i,j,k+1) * face_flux_arr[2](i,j,k+1,cons_comp_id) - z_metric_arr(i,j,k) * face_flux_arr[2](i,j,k  ,cons_comp_id) ) * invSpacingZ );
                }
                else
                {
                    Real fxm = face_flux_arr[0](i,j,k,cons_comp_id);
                    if (x_metric_arr(i,j,k) != zero && x_metric_arr(i,j,k) != one) {
                        int jj = j + static_cast<int>(std::copysign(one, face_cent_x_arr(i,j,k,0)));
                        int kk = k + static_cast<int>(std::copysign(one, face_cent_x_arr(i,j,k,1)));
                        Real fracy = (mask_arr(i-1,jj,k) || mask_arr(i,jj,k)) ? std::abs(face_cent_x_arr(i,j,k,0)) : zero;
                        Real fracz = (mask_arr(i-1,j,kk) || mask_arr(i,j,kk)) ? std::abs(face_cent_x_arr(i,j,k,1)) : zero;
                        fxm = (one-fracy)*(one-fracz)*fxm
                            +      fracy *(one-fracz)*face_flux_arr[0](i,jj,k ,cons_comp_id)
                            +      fracz *(one-fracy)*face_flux_arr[0](i,j ,kk,cons_comp_id)
                            +      fracy *     fracz *face_flux_arr[0](i,jj,kk,cons_comp_id);
                    }

                    Real fxp = face_flux_arr[0](i+1,j,k,cons_comp_id);
                    if (x_metric_arr(i+1,j,k) != zero && x_metric_arr(i+1,j,k) != one) {
                        int jj = j + static_cast<int>(std::copysign(one,face_cent_x_arr(i+1,j,k,0)));
                        int kk = k + static_cast<int>(std::copysign(one,face_cent_x_arr(i+1,j,k,1)));
                        Real fracy = (mask_arr(i,jj,k) || mask_arr(i+1,jj,k)) ? std::abs(face_cent_x_arr(i+1,j,k,0)) : zero;
                        Real fracz = (mask_arr(i,j,kk) || mask_arr(i+1,j,kk)) ? std::abs(face_cent_x_arr(i+1,j,k,1)) : zero;
                        fxp = (one-fracy)*(one-fracz)*fxp
                            +      fracy *(one-fracz)*face_flux_arr[0](i+1,jj,k ,cons_comp_id)
                            +      fracz *(one-fracy)*face_flux_arr[0](i+1,j ,kk,cons_comp_id)
                            +      fracy *     fracz *face_flux_arr[0](i+1,jj,kk,cons_comp_id);
                    }

                    Real fym = face_flux_arr[1](i,j,k,cons_comp_id);
                    if (y_metric_arr(i,j,k) != zero && y_metric_arr(i,j,k) != one) {
                        int ii = i + static_cast<int>(std::copysign(one,face_cent_y_arr(i,j,k,0)));
                        int kk = k + static_cast<int>(std::copysign(one,face_cent_y_arr(i,j,k,1)));
                        Real fracx = (mask_arr(ii,j-1,k) || mask_arr(ii,j,k)) ? std::abs(face_cent_y_arr(i,j,k,0)) : zero;
                        Real fracz = (mask_arr(i,j-1,kk) || mask_arr(i,j,kk)) ? std::abs(face_cent_y_arr(i,j,k,1)) : zero;
                        fym = (one-fracx)*(one-fracz)*fym
                            +      fracx *(one-fracz)*face_flux_arr[1](ii,j,k ,cons_comp_id)
                            +      fracz *(one-fracx)*face_flux_arr[1](i ,j,kk,cons_comp_id)
                            +      fracx *     fracz *face_flux_arr[1](ii,j,kk,cons_comp_id);
                    }

                    Real fyp = face_flux_arr[1](i,j+1,k,cons_comp_id);
                    if (y_metric_arr(i,j+1,k) != zero && y_metric_arr(i,j+1,k) != one) {
                        int ii = i + static_cast<int>(std::copysign(one,face_cent_y_arr(i,j+1,k,0)));
                        int kk = k + static_cast<int>(std::copysign(one,face_cent_y_arr(i,j+1,k,1)));
                        Real fracx = (mask_arr(ii,j,k) || mask_arr(ii,j+1,k)) ? std::abs(face_cent_y_arr(i,j+1,k,0)) : zero;
                        Real fracz = (mask_arr(i,j,kk) || mask_arr(i,j+1,kk)) ? std::abs(face_cent_y_arr(i,j+1,k,1)) : zero;
                        fyp = (one-fracx)*(one-fracz)*fyp
                            +      fracx *(one-fracz)*face_flux_arr[1](ii,j+1,k ,cons_comp_id)
                            +      fracz *(one-fracx)*face_flux_arr[1](i ,j+1,kk,cons_comp_id)
                            +      fracx *     fracz *face_flux_arr[1](ii,j+1,kk,cons_comp_id);
                    }

                    Real fzm = face_flux_arr[2](i,j,k,cons_comp_id);
                    if (z_metric_arr(i,j,k) != zero && z_metric_arr(i,j,k) != one) {
                        int ii = i + static_cast<int>(std::copysign(one,face_cent_z_arr(i,j,k,0)));
                        int jj = j + static_cast<int>(std::copysign(one,face_cent_z_arr(i,j,k,1)));
                        Real fracx = (mask_arr(ii,j,k-1) || mask_arr(ii,j,k)) ? std::abs(face_cent_z_arr(i,j,k,0)) : zero;
                        Real fracy = (mask_arr(i,jj,k-1) || mask_arr(i,jj,k)) ? std::abs(face_cent_z_arr(i,j,k,1)) : zero;
                        fzm = (one-fracx)*(one-fracy)*fzm
                            +      fracx *(one-fracy)*face_flux_arr[2](ii,j ,k,cons_comp_id)
                            +      fracy *(one-fracx)*face_flux_arr[2](i ,jj,k,cons_comp_id)
                            +      fracx *     fracy *face_flux_arr[2](ii,jj,k,cons_comp_id);
                    }

                    Real fzp = face_flux_arr[2](i,j,k+1,cons_comp_id);
                    if (z_metric_arr(i,j,k+1) != zero && z_metric_arr(i,j,k+1) != one) {
                        int ii = i + static_cast<int>(std::copysign(one,face_cent_z_arr(i,j,k+1,0)));
                        int jj = j + static_cast<int>(std::copysign(one,face_cent_z_arr(i,j,k+1,1)));
                        Real fracx = (mask_arr(ii,j,k) || mask_arr(ii,j,k+1)) ? std::abs(face_cent_z_arr(i,j,k+1,0)) : zero;
                        Real fracy = (mask_arr(i,jj,k) || mask_arr(i,jj,k+1)) ? std::abs(face_cent_z_arr(i,j,k+1,1)) : zero;
                        fzp = (one-fracx)*(one-fracy)*fzp
                            +      fracx *(one-fracy)*face_flux_arr[2](ii,j ,k+1,cons_comp_id)
                            +      fracy *(one-fracx)*face_flux_arr[2](i ,jj,k+1,cons_comp_id)
                            +      fracx *     fracy *face_flux_arr[2](ii,jj,k+1,cons_comp_id);
                    }

                    convectiveTendency(i,j,k,cons_comp_id) = - recip_metric * map_area_factor * (
                          ( x_metric_arr(i+1,j,k) * fxp - x_metric_arr(i,j,k) * fxm ) * dxInv
                        + ( y_metric_arr(i,j+1,k) * fyp - y_metric_arr(i,j,k) * fym ) * invSpacingY
                        + ( z_metric_arr(i,j,k+1) * fzp - z_metric_arr(i,j,k) * fzm ) * invSpacingZ );
                }



            } else {
                convectiveTendency(i,j,k,cons_comp_id) = zero;
            }
        });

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
