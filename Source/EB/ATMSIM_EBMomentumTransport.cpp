#include "AMReX_BCRec.H"

#include <AtmSim_Advection.H>
#include <AtmSim_MomentumFaceFluxes.H>
#include <AtmSim_EmbBoundAdvectionSrcForMom.H>

using namespace amrex;

void
TransportTendencyForMom_Embedded ( const MFIter& mfi,
                        const Box& bxx, const Box& bxy, const Box& bxz,
                        const Vector<Box>& x_face_grown_boxes,
                        const Vector<Box>& y_face_grown_boxes,
                        const Vector<Box>& z_face_grown_boxes,
                        const Array4<      Real>& x_momentum_tendency,
                        const Array4<      Real>& y_momentum_tendency,
                        const Array4<      Real>& z_momentum_tendency,
                        const Array4<const Real>& u,
                        const Array4<const Real>& v,
                        const Array4<const Real>& w,
                        const Array4<const Real>& x_momentum_arr,
                        const Array4<const Real>& y_momentum_arr,
                        const Array4<const Real>& omega,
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
                        const eb_& ebfact,
                              GpuArray<Array4<Real>, AMREX_SPACEDIM>& u_face_flux_arr,
                              GpuArray<Array4<Real>, AMREX_SPACEDIM>& v_face_flux_arr,
                              GpuArray<Array4<Real>, AMREX_SPACEDIM>& w_face_flux_arr,
                        const Vector<iMultiFab>& phys_boundary_mask,
                        const bool already_on_centroids,
                        const int z_face_lo, const int z_face_hi,
                        const Box&  )
{
    BL_PROFILE_VAR("TransportTendencyForMom_Embedded", TransportTendencyForMom_Embedded);

    AMREX_ALWAYS_ASSERT(bxz.smallEnd(2) > 0);

    auto dxInv = reciprocalSpacing[0], invSpacingY = reciprocalSpacing[1], invSpacingZ = reciprocalSpacing[2];

    Box plane_box_u(bxx);   plane_box_u.setRange(2,0);   plane_box_u.grow({3,3,0});
    Box plane_box_v(bxy);   plane_box_v.setRange(2,0);   plane_box_v.grow({3,3,0});

    FArrayBox inv_map_scale_uy_fab(plane_box_u,1,The_Async_Arena());
    FArrayBox inv_map_scale_vx_fab(plane_box_v,1,The_Async_Arena());
    const Array4<Real>& inv_map_scale_uy = inv_map_scale_uy_fab.array();
    const Array4<Real>& inv_map_scale_vx = inv_map_scale_vx_fab.array();

    ParallelFor(plane_box_u, plane_box_v,
    [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept
    {
        inv_map_scale_uy(i,j,0) = one / mf_u_yface(i,j,0);
    },
    [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept
    {
        inv_map_scale_vx(i,j,0) = one / mf_v_xface(i,j,0);
    });

    auto const* xface_factory = ebfact.get_xface_factory();
    Array4<const EBCellFlag> u_cell_flags = xface_factory->getMultiEBCellFlagFab()[mfi].const_array();
    Array4<const Real> u_volume_fraction = xface_factory->getVolFrac().const_array(mfi);
    Array4<const Real> u_aperture_x{};
    Array4<const Real> u_aperture_y{};
    Array4<const Real> u_aperture_z{};
    Array4<const Real> u_face_centroid_x{};
    Array4<const Real> u_face_centroid_y{};
    Array4<const Real> u_face_centroid_z{};
    FabType u_fab_kind = xface_factory->getMultiEBCellFlagFab()[mfi].getType(bxx);

    if (u_fab_kind == FabType::singlevalued) {
        u_aperture_x = xface_factory->getAreaFrac()[0]->const_array(mfi);
        u_aperture_y = xface_factory->getAreaFrac()[1]->const_array(mfi);
        u_aperture_z = xface_factory->getAreaFrac()[2]->const_array(mfi);
        u_face_centroid_x     = xface_factory->getFaceCent()[0]->const_array(mfi);
        u_face_centroid_y     = xface_factory->getFaceCent()[1]->const_array(mfi);
        u_face_centroid_z     = xface_factory->getFaceCent()[2]->const_array(mfi);
    }

    auto const* yface_factory = ebfact.get_yface_factory();
    Array4<const EBCellFlag> v_cell_flags = yface_factory->getMultiEBCellFlagFab()[mfi].const_array();
    Array4<const Real> v_volume_fraction = yface_factory->getVolFrac().const_array(mfi);
    Array4<const Real> v_aperture_x{};
    Array4<const Real> v_aperture_y{};
    Array4<const Real> v_aperture_z{};
    Array4<const Real> v_face_centroid_x{};
    Array4<const Real> v_face_centroid_y{};
    Array4<const Real> v_face_centroid_z{};
    FabType v_fab_kind = yface_factory->getMultiEBCellFlagFab()[mfi].getType();
    if (v_fab_kind == FabType::singlevalued) {
        v_aperture_x = yface_factory->getAreaFrac()[0]->const_array(mfi);
        v_aperture_y = yface_factory->getAreaFrac()[1]->const_array(mfi);
        v_aperture_z = yface_factory->getAreaFrac()[2]->const_array(mfi);
        v_face_centroid_x     = yface_factory->getFaceCent()[0]->const_array(mfi);
        v_face_centroid_y     = yface_factory->getFaceCent()[1]->const_array(mfi);
        v_face_centroid_z     = yface_factory->getFaceCent()[2]->const_array(mfi);
    }

    auto const* zface_factory = ebfact.fetch_w_face_factory();
    Array4<const EBCellFlag> w_cell_flags = zface_factory->getMultiEBCellFlagFab()[mfi].const_array();
    Array4<const Real> w_volume_fraction = zface_factory->getVolFrac().const_array(mfi);
    Array4<const Real> w_aperture_x{};
    Array4<const Real> w_aperture_y{};
    Array4<const Real> w_aperture_z{};
    Array4<const Real> w_face_centroid_x{};
    Array4<const Real> w_face_centroid_y{};
    Array4<const Real> w_face_centroid_z{};
    FabType w_type = zface_factory->getMultiEBCellFlagFab()[mfi].getType();
    if (w_type == FabType::singlevalued) {
        w_aperture_x = zface_factory->getAreaFrac()[0]->const_array(mfi);
        w_aperture_y = zface_factory->getAreaFrac()[1]->const_array(mfi);
        w_aperture_z = zface_factory->getAreaFrac()[2]->const_array(mfi);
        w_face_centroid_x     = zface_factory->getFaceCent()[0]->const_array(mfi);
        w_face_centroid_y     = zface_factory->getFaceCent()[1]->const_array(mfi);
        w_face_centroid_z     = zface_factory->getFaceCent()[2]->const_array(mfi);
    }

    if (horiz_transport_kind == AdvectionMethod::Symmetric_2nd && vert_transport_kind == AdvectionMethod::Symmetric_2nd)
    {
        ParallelFor(x_face_grown_boxes[0], x_face_grown_boxes[1], x_face_grown_boxes[2],
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (u_fab_kind != FabType::covered) {
                Real unscaled_face_flux = fourth * (x_momentum_arr(i,j,k) * inv_map_scale_uy(i,j,0) + x_momentum_arr(i-1,j,k) * inv_map_scale_uy(i-1,j,0))
                                        * (u(i-1,j,k) + u(i,j,k));
                if (u_fab_kind == FabType::regular) {
                    u_face_flux_arr[0](i,j,k) = unscaled_face_flux;
                } else {
                    u_face_flux_arr[0](i,j,k) = (u_aperture_x(i,j,k) > zero) ? unscaled_face_flux : zero;
                }
            } else {
                u_face_flux_arr[0](i,j,k) = zero;
            }
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (u_fab_kind != FabType::covered) {
                Real unscaled_face_flux = fourth * (y_momentum_arr(i,j,k) * inv_map_scale_vx(i,j,0) + y_momentum_arr(i-1,j,k) * inv_map_scale_vx(i-1,j,0))
                                        * (u(i,j-1,k) + u(i,j,k));
                if (u_fab_kind == FabType::regular) {
                    u_face_flux_arr[1](i,j,k) = unscaled_face_flux;
                } else {
                    u_face_flux_arr[1](i,j,k) = (u_aperture_y(i,j,k) > zero) ? unscaled_face_flux : zero;
                }
            } else {
                u_face_flux_arr[1](i,j,k) = zero;
            }
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (u_fab_kind != FabType::covered) {
                Real unscaled_face_flux = fourth * (omega(i,j,k) + omega(i-1,j,k)) * (u(i,j,k-1) + u(i,j,k));
                if (u_fab_kind == FabType::regular) {
                    u_face_flux_arr[2](i,j,k) = unscaled_face_flux;
                } else {
                    u_face_flux_arr[2](i,j,k) = (u_aperture_z(i,j,k) > zero) ? unscaled_face_flux : zero;
                }
            } else {
                u_face_flux_arr[2](i,j,k) = zero;
            }
        });
        ParallelFor(y_face_grown_boxes[0], y_face_grown_boxes[1], y_face_grown_boxes[2],
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (v_fab_kind != FabType::covered) {
                Real unscaled_face_flux = fourth * (x_momentum_arr(i,j,k) * inv_map_scale_uy(i,j,0) + x_momentum_arr(i,j-1,k) * inv_map_scale_uy(i,j-1,0))
                                        * (v(i-1,j,k) + v(i,j,k));
                if (v_fab_kind == FabType::regular) {
                    v_face_flux_arr[0](i,j,k) = unscaled_face_flux;
                } else {
                    v_face_flux_arr[0](i,j,k) = (v_aperture_x(i,j,k) > zero) ? unscaled_face_flux : zero;
                }
            } else {
                v_face_flux_arr[0](i,j,k) = zero;
            }
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (v_fab_kind != FabType::covered) {
                Real unscaled_face_flux = fourth * (y_momentum_arr(i,j,k) * inv_map_scale_vx(i,j,0) + y_momentum_arr(i,j-1,k) * inv_map_scale_vx(i,j-1,0))
                                        * (v(i,j-1,k) + v(i,j,k));
                if (v_fab_kind == FabType::regular) {
                    v_face_flux_arr[1](i,j,k) = unscaled_face_flux;
                } else {
                    v_face_flux_arr[1](i,j,k) = (v_aperture_y(i,j,k) > zero) ? unscaled_face_flux : zero;
                }
            } else {
                v_face_flux_arr[1](i,j,k) = zero;
            }
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (v_fab_kind != FabType::covered) {
                Real unscaled_face_flux = fourth * (omega(i,j,k) + omega(i,j-1,k)) * (v(i,j,k-1) + v(i,j,k));
                if (v_fab_kind == FabType::regular) {
                    v_face_flux_arr[2](i,j,k) = unscaled_face_flux;
                } else {
                    v_face_flux_arr[2](i,j,k) = (v_aperture_z(i,j,k) > zero) ? unscaled_face_flux : zero;
                }
            } else {
                v_face_flux_arr[2](i,j,k) = zero;
            }
        });
        ParallelFor(z_face_grown_boxes[0], z_face_grown_boxes[1], z_face_grown_boxes[2],
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (w_type != FabType::covered) {
                Real unscaled_face_flux = fourth * (x_momentum_arr(i,j,k) + x_momentum_arr(i,j, k-1)) * inv_map_scale_uy(i,j,0)
                                        * (w(i-1,j,k) + w(i,j,k));
                if (w_type == FabType::regular) {
                    w_face_flux_arr[0](i,j,k) = unscaled_face_flux;
                } else {
                    w_face_flux_arr[0](i,j,k) = (w_aperture_x(i,j,k) > zero) ? unscaled_face_flux : zero;
                }
            } else {
                w_face_flux_arr[0](i,j,k) = zero;
            }
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (w_type != FabType::covered) {
                Real unscaled_face_flux = fourth * (y_momentum_arr(i,j,k) + y_momentum_arr(i,j,k-1)) * inv_map_scale_vx(i,j,0)
                                        * (w(i,j-1,k) + w(i,j,k));
                if (w_type == FabType::regular) {
                    w_face_flux_arr[1](i,j,k) = unscaled_face_flux;
                } else {
                    w_face_flux_arr[1](i,j,k) = (w_aperture_y(i,j,k) > zero) ? unscaled_face_flux : zero;
                }
            } else {
                w_face_flux_arr[1](i,j,k) = zero;
            }
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (w_type != FabType::covered) {
                Real unscaled_face_flux = (k==z_face_hi+1) ? omega(i,j,k) * w(i,j,k) :
                                                    fourth * (omega(i,j,k) + omega(i,j,k-1)) * (w(i,j,k) + w(i,j,k-1));
                if (w_type == FabType::regular) {
                    w_face_flux_arr[2](i,j,k) = unscaled_face_flux;
                } else {
                    w_face_flux_arr[2](i,j,k) = (w_aperture_z(i,j,k) > zero) ? unscaled_face_flux : zero;
                }
            } else {
                w_face_flux_arr[2](i,j,k) = zero;
            }
        });

    } else {

        if (horiz_transport_kind == AdvectionMethod::Symmetric_2nd) {
            EBMomentumFluxDivergenceVert<CENTRAL2>(x_face_grown_boxes, y_face_grown_boxes, z_face_grown_boxes,
                                                x_momentum_arr, y_momentum_arr, omega, u, v, w,
                                                u_fab_kind, v_fab_kind, w_type,
                                                u_cell_flags, u_aperture_x, u_aperture_y, u_aperture_z,
                                                v_cell_flags, v_aperture_x, v_aperture_y, v_aperture_z,
                                                w_cell_flags, w_aperture_x, w_aperture_y, w_aperture_z,
                                                inv_map_scale_uy, inv_map_scale_vx,
                                                horiz_upwind_frac, vert_upwind_frac, vert_transport_kind,
                                                u_face_flux_arr, v_face_flux_arr, w_face_flux_arr,
                                                z_face_lo, z_face_hi);
        } else if (horiz_transport_kind == AdvectionMethod::Upwind_Order3) {
            EBMomentumFluxDivergenceVert<BIASED3>(  x_face_grown_boxes, y_face_grown_boxes, z_face_grown_boxes,
                                                x_momentum_arr, y_momentum_arr, omega, u, v, w,
                                                u_fab_kind, v_fab_kind, w_type,
                                                u_cell_flags, u_aperture_x, u_aperture_y, u_aperture_z,
                                                v_cell_flags, v_aperture_x, v_aperture_y, v_aperture_z,
                                                w_cell_flags, w_aperture_x, w_aperture_y, w_aperture_z,
                                                inv_map_scale_uy, inv_map_scale_vx,
                                                horiz_upwind_frac, vert_upwind_frac, vert_transport_kind,
                                                u_face_flux_arr, v_face_flux_arr, w_face_flux_arr,
                                                z_face_lo, z_face_hi);
        } else if (horiz_transport_kind == AdvectionMethod::Central_Order4) {
            EBMomentumFluxDivergenceVert<CENTRAL4>(x_face_grown_boxes, y_face_grown_boxes, z_face_grown_boxes,
                                                x_momentum_arr, y_momentum_arr, omega, u, v, w,
                                                u_fab_kind, v_fab_kind, w_type,
                                                u_cell_flags, u_aperture_x, u_aperture_y, u_aperture_z,
                                                v_cell_flags, v_aperture_x, v_aperture_y, v_aperture_z,
                                                w_cell_flags, w_aperture_x, w_aperture_y, w_aperture_z,
                                                inv_map_scale_uy, inv_map_scale_vx,
                                                horiz_upwind_frac, vert_upwind_frac, vert_transport_kind,
                                                u_face_flux_arr, v_face_flux_arr, w_face_flux_arr,
                                                z_face_lo, z_face_hi);
        } else if (horiz_transport_kind == AdvectionMethod::Upwind_Quintic) {
            EBMomentumFluxDivergenceVert<BIASED5>(  x_face_grown_boxes, y_face_grown_boxes, z_face_grown_boxes,
                                                x_momentum_arr, y_momentum_arr, omega, u, v, w,
                                                u_fab_kind, v_fab_kind, w_type,
                                                u_cell_flags, u_aperture_x, u_aperture_y, u_aperture_z,
                                                v_cell_flags, v_aperture_x, v_aperture_y, v_aperture_z,
                                                w_cell_flags, w_aperture_x, w_aperture_y, w_aperture_z,
                                                inv_map_scale_uy, inv_map_scale_vx,
                                                horiz_upwind_frac, vert_upwind_frac, vert_transport_kind,
                                                u_face_flux_arr, v_face_flux_arr, w_face_flux_arr,
                                                z_face_lo, z_face_hi);
        } else if (horiz_transport_kind == AdvectionMethod::Symmetric_6th) {
            EBMomentumFluxDivergenceVert<CENTRAL6>(x_face_grown_boxes, y_face_grown_boxes, z_face_grown_boxes,
                                                x_momentum_arr, y_momentum_arr, omega, u, v, w,
                                                u_fab_kind, v_fab_kind, w_type,
                                                u_cell_flags, u_aperture_x, u_aperture_y, u_aperture_z,
                                                v_cell_flags, v_aperture_x, v_aperture_y, v_aperture_z,
                                                w_cell_flags, w_aperture_x, w_aperture_y, w_aperture_z,
                                                inv_map_scale_uy, inv_map_scale_vx,
                                                horiz_upwind_frac, vert_upwind_frac, vert_transport_kind,
                                                u_face_flux_arr, v_face_flux_arr, w_face_flux_arr,
                                                z_face_lo, z_face_hi);
        } else {
            AMREX_ASSERT_WITH_MESSAGE(false, "Unknown advection scheme!");
        }
    }

    if (already_on_centroids) {

        ParallelFor(bxx,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (u_volume_fraction(i,j,k)>zero) {
                Real map_area_factor = mapfac_ux(i,j,0) * mf_u_yface(i,j,0);

                Real axm = (u_fab_kind == FabType::singlevalued) ? u_aperture_x(i,j,k) : one;
                Real axp = (u_fab_kind == FabType::singlevalued) ? u_aperture_x(i+1,j,k) : one;
                Real aym = (u_fab_kind == FabType::singlevalued) ? u_aperture_y(i,j,k) : one;
                Real ayp = (u_fab_kind == FabType::singlevalued) ? u_aperture_y(i,j+1,k) : one;
                Real azm = (u_fab_kind == FabType::singlevalued) ? u_aperture_z(i,j,k) : one;
                Real azp = (u_fab_kind == FabType::singlevalued) ? u_aperture_z(i,j,k+1) : one;

                Real convectiveTendency = ( (axp * u_face_flux_arr[0](i+1, j  , k  ) - axm * u_face_flux_arr[0](i, j, k)) * dxInv * map_area_factor
                                    + (ayp * u_face_flux_arr[1](i  , j+1, k  ) - aym * u_face_flux_arr[1](i, j, k)) * invSpacingY * map_area_factor
                                    + (azp * u_face_flux_arr[2](i  , j  , k+1) - azm * u_face_flux_arr[2](i, j, k)) * invSpacingZ ) / u_volume_fraction(i,j,k);
                x_momentum_tendency(i, j, k) = -convectiveTendency;
            } else {
                x_momentum_tendency(i, j, k) = zero;
            }
        });

        ParallelFor(bxy,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (v_volume_fraction(i,j,k)>zero) {
                Real map_area_factor = mf_v_xface(i,j,0) * mapfac_vy(i,j,0);

                Real axm = (v_fab_kind == FabType::singlevalued) ? v_aperture_x(i,j,k) : one;
                Real axp = (v_fab_kind == FabType::singlevalued) ? v_aperture_x(i+1,j,k) : one;
                Real aym = (v_fab_kind == FabType::singlevalued) ? v_aperture_y(i,j,k) : one;
                Real ayp = (v_fab_kind == FabType::singlevalued) ? v_aperture_y(i,j+1,k) : one;
                Real azm = (v_fab_kind == FabType::singlevalued) ? v_aperture_z(i,j,k) : one;
                Real azp = (v_fab_kind == FabType::singlevalued) ? v_aperture_z(i,j,k+1) : one;

                Real convectiveTendency = ( (axp * v_face_flux_arr[0](i+1, j  , k  ) - axm * v_face_flux_arr[0](i, j, k)) * dxInv * map_area_factor
                                    + (ayp * v_face_flux_arr[1](i  , j+1, k  ) - aym * v_face_flux_arr[1](i, j, k)) * invSpacingY * map_area_factor
                                    + (azp * v_face_flux_arr[2](i  , j  , k+1) - azm * v_face_flux_arr[2](i, j, k)) * invSpacingZ ) / v_volume_fraction(i,j,k);
                y_momentum_tendency(i, j, k) = -convectiveTendency;
            } else {
                y_momentum_tendency(i, j, k) = zero;
            }
        });

        ParallelFor(bxz,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (w_volume_fraction(i,j,k)>zero) {
                Real map_area_factor = mf_scale_x(i,j,0) * mf_scale_y(i,j,0);

                Real axm = (w_type == FabType::singlevalued) ? w_aperture_x(i,j,k) : one;
                Real axp = (w_type == FabType::singlevalued) ? w_aperture_x(i+1,j,k) : one;
                Real aym = (w_type == FabType::singlevalued) ? w_aperture_y(i,j,k) : one;
                Real ayp = (w_type == FabType::singlevalued) ? w_aperture_y(i,j+1,k) : one;
                Real azm = (w_type == FabType::singlevalued) ? w_aperture_z(i,j,k) : one;
                Real azp = (w_type == FabType::singlevalued) ? w_aperture_z(i,j,k+1) : one;

                Real convectiveTendency = ( (axp * w_face_flux_arr[0](i+1, j  , k  ) - axm * w_face_flux_arr[0](i, j, k)) * dxInv * map_area_factor
                                    + (ayp * w_face_flux_arr[1](i  , j+1, k  ) - aym * w_face_flux_arr[1](i, j, k)) * invSpacingY * map_area_factor
                                    + (azp * w_face_flux_arr[2](i  , j  , k+1) - azm * w_face_flux_arr[2](i, j, k)) * invSpacingZ ) / w_volume_fraction(i,j,k);
                z_momentum_tendency(i, j, k) = -convectiveTendency;
            } else {
                z_momentum_tendency(i, j, k) = zero;
            }
        });

    } else {

        Array4<const int> u_boundary_mask = phys_boundary_mask[InteriorVarIds::xmom].const_array(mfi);
        Array4<const int> v_boundary_mask = phys_boundary_mask[InteriorVarIds::ymom].const_array(mfi);
        Array4<const int> w_boundary_mask = phys_boundary_mask[InteriorVarIds::zmom].const_array(mfi);

        if (u_fab_kind == FabType::covered) {

            ParallelFor(bxx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                x_momentum_tendency(i, j, k) = zero;
            });

        } else if (u_fab_kind == FabType::regular) {

            ParallelFor(bxx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                Real map_area_factor = mapfac_ux(i,j,0) * mf_u_yface(i,j,0);
                x_momentum_tendency(i, j, k) = - ( (u_face_flux_arr[0](i+1, j  , k  ) - u_face_flux_arr[0](i, j, k)) * dxInv * map_area_factor
                                        + (u_face_flux_arr[1](i  , j+1, k  ) - u_face_flux_arr[1](i, j, k)) * invSpacingY * map_area_factor
                                        + (u_face_flux_arr[2](i  , j  , k+1) - u_face_flux_arr[2](i, j, k)) * invSpacingZ );
            });

        } else if (u_fab_kind == FabType::singlevalued) {

            ParallelFor(bxx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {

                if (u_volume_fraction(i,j,k)>zero) {
                    Real map_area_factor = mapfac_ux(i,j,0) * mf_u_yface(i,j,0);

                    if (u_cell_flags(i,j,k).isCovered()) {

                        x_momentum_tendency(i, j, k) = zero;

                    } else if (u_cell_flags(i,j,k).isRegular()) {

                        x_momentum_tendency(i, j, k) = - ( (u_aperture_x(i+1, j  , k  ) * u_face_flux_arr[0](i+1, j  , k  ) - u_aperture_x(i, j, k) * u_face_flux_arr[0](i, j, k)) * dxInv * map_area_factor
                                            + (u_aperture_y(i  , j+1, k  ) * u_face_flux_arr[1](i  , j+1, k  ) - u_aperture_y(i, j, k) * u_face_flux_arr[1](i, j, k)) * invSpacingY * map_area_factor
                                            + (u_aperture_z(i  , j  , k+1) * u_face_flux_arr[2](i  , j  , k+1) - u_aperture_z(i, j, k) * u_face_flux_arr[2](i, j, k)) * invSpacingZ ) / u_volume_fraction(i,j,k);
                    } else {

                        Real fxm = u_face_flux_arr[0](i,j,k);
                        if (u_aperture_x(i,j,k) != zero && u_aperture_x(i,j,k) != one) {
                            int jj = j + static_cast<int>(std::copysign(one, u_face_centroid_x(i,j,k,0)));
                            int kk = k + static_cast<int>(std::copysign(one, u_face_centroid_x(i,j,k,1)));
                            Real fracy = (u_boundary_mask(i-1,jj,k) || u_boundary_mask(i,jj,k)) ? std::abs(u_face_centroid_x(i,j,k,0)) : zero;
                            Real fracz = (u_boundary_mask(i-1,j,kk) || u_boundary_mask(i,j,kk)) ? std::abs(u_face_centroid_x(i,j,k,1)) : zero;
                            fxm = (one-fracy)*(one-fracz)*fxm
                                +      fracy *(one-fracz)*u_face_flux_arr[0](i,jj,k )
                                +      fracz *(one-fracy)*u_face_flux_arr[0](i,j ,kk)
                                +      fracy *           fracz *u_face_flux_arr[0](i,jj,kk);
                        }

                        Real fxp = u_face_flux_arr[0](i+1,j,k);
                        if (u_aperture_x(i+1,j,k) != zero && u_aperture_x(i+1,j,k) != one) {
                            int jj = j + static_cast<int>(std::copysign(one,u_face_centroid_x(i+1,j,k,0)));
                            int kk = k + static_cast<int>(std::copysign(one,u_face_centroid_x(i+1,j,k,1)));
                            Real fracy = (u_boundary_mask(i,jj,k) || u_boundary_mask(i+1,jj,k)) ? std::abs(u_face_centroid_x(i+1,j,k,0)) : zero;
                            Real fracz = (u_boundary_mask(i,j,kk) || u_boundary_mask(i+1,j,kk)) ? std::abs(u_face_centroid_x(i+1,j,k,1)) : zero;
                            fxp = (one-fracy)*(one-fracz)*fxp
                                +      fracy *(one-fracz)*u_face_flux_arr[0](i+1,jj,k )
                                +      fracz *(one-fracy)*u_face_flux_arr[0](i+1,j ,kk)
                                +      fracy *     fracz *u_face_flux_arr[0](i+1,jj,kk);
                        }

                        Real fym = u_face_flux_arr[1](i,j,k);
                        if (u_aperture_y(i,j,k) != zero && u_aperture_y(i,j,k) != one) {
                            int ii = i + static_cast<int>(std::copysign(one,u_face_centroid_y(i,j,k,0)));
                            int kk = k + static_cast<int>(std::copysign(one,u_face_centroid_y(i,j,k,1)));
                            Real fracx = (u_boundary_mask(ii,j-1,k) || u_boundary_mask(ii,j,k)) ? std::abs(u_face_centroid_y(i,j,k,0)) : zero;
                            Real fracz = (u_boundary_mask(i,j-1,kk) || u_boundary_mask(i,j,kk)) ? std::abs(u_face_centroid_y(i,j,k,1)) : zero;
                            fym = (one-fracx)*(one-fracz)*fym
                                +      fracx *(one-fracz)*u_face_flux_arr[1](ii,j,k )
                                +      fracz *(one-fracx)*u_face_flux_arr[1](i ,j,kk)
                                +      fracx *     fracz *u_face_flux_arr[1](ii,j,kk);
                        }

                        Real fyp = u_face_flux_arr[1](i,j+1,k);
                        if (u_aperture_y(i,j+1,k) != zero && u_aperture_y(i,j+1,k) != one) {
                            int ii = i + static_cast<int>(std::copysign(one,u_face_centroid_y(i,j+1,k,0)));
                            int kk = k + static_cast<int>(std::copysign(one,u_face_centroid_y(i,j+1,k,1)));
                            Real fracx = (u_boundary_mask(ii,j,k) || u_boundary_mask(ii,j+1,k)) ? std::abs(u_face_centroid_y(i,j+1,k,0)) : zero;
                            Real fracz = (u_boundary_mask(i,j,kk) || u_boundary_mask(i,j+1,kk)) ? std::abs(u_face_centroid_y(i,j+1,k,1)) : zero;
                            fyp = (one-fracx)*(one-fracz)*fyp
                                +      fracx *(one-fracz)*u_face_flux_arr[1](ii,j+1,k )
                                +      fracz *(one-fracx)*u_face_flux_arr[1](i ,j+1,kk)
                                +      fracx *     fracz *u_face_flux_arr[1](ii,j+1,kk);
                        }

                        Real fzm = u_face_flux_arr[2](i,j,k);
                        if (u_aperture_z(i,j,k) != zero && u_aperture_z(i,j,k) != one) {
                            int ii = i + static_cast<int>(std::copysign(one,u_face_centroid_z(i,j,k,0)));
                            int jj = j + static_cast<int>(std::copysign(one,u_face_centroid_z(i,j,k,1)));
                            Real fracx = (u_boundary_mask(ii,j,k-1) || u_boundary_mask(ii,j,k)) ? std::abs(u_face_centroid_z(i,j,k,0)) : zero;
                            Real fracy = (u_boundary_mask(i,jj,k-1) || u_boundary_mask(i,jj,k)) ? std::abs(u_face_centroid_z(i,j,k,1)) : zero;
                            fzm = (one-fracx)*(one-fracy)*fzm
                                +      fracx *(one-fracy)*u_face_flux_arr[2](ii,j ,k)
                                +      fracy *(one-fracx)*u_face_flux_arr[2](i ,jj,k)
                                +      fracx *     fracy *u_face_flux_arr[2](ii,jj,k);
                        }

                        Real fzp = u_face_flux_arr[2](i,j,k+1);
                        if (u_aperture_z(i,j,k+1) != zero && u_aperture_z(i,j,k+1) != one) {
                            int ii = i + static_cast<int>(std::copysign(one,u_face_centroid_z(i,j,k+1,0)));
                            int jj = j + static_cast<int>(std::copysign(one,u_face_centroid_z(i,j,k+1,1)));
                            Real fracx = (u_boundary_mask(ii,j,k) || u_boundary_mask(ii,j,k+1)) ? std::abs(u_face_centroid_z(i,j,k+1,0)) : zero;
                            Real fracy = (u_boundary_mask(i,jj,k) || u_boundary_mask(i,jj,k+1)) ? std::abs(u_face_centroid_z(i,j,k+1,1)) : zero;
                            fzp = (one-fracx)*(one-fracy)*fzp
                                +      fracx *(one-fracy)*u_face_flux_arr[2](ii,j ,k+1)
                                +      fracy *(one-fracx)*u_face_flux_arr[2](i ,jj,k+1)
                                +      fracx *     fracy *u_face_flux_arr[2](ii,jj,k+1);
                        }

                        x_momentum_tendency(i, j, k) = - ( (u_aperture_x(i+1, j  , k  ) * fxp - u_aperture_x(i, j, k) * fxm) * dxInv * map_area_factor
                                            + (u_aperture_y(i  , j+1, k  ) * fyp - u_aperture_y(i, j, k) * fym) * invSpacingY * map_area_factor
                                            + (u_aperture_z(i  , j  , k+1) * fzp - u_aperture_z(i, j, k) * fzm) * invSpacingZ ) / u_volume_fraction(i,j,k);
                    }

                } else {
                    x_momentum_tendency(i, j, k) = zero;
                }
            });
        }

        if (v_fab_kind == FabType::covered) {

            ParallelFor(bxy, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                y_momentum_tendency(i, j, k) = zero;
            });

        } else if (v_fab_kind == FabType::regular) {

            ParallelFor(bxy, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                Real map_area_factor = mf_v_xface(i,j,0) * mapfac_vy(i,j,0);
                y_momentum_tendency(i, j, k) = - ( (v_face_flux_arr[0](i+1, j  , k  ) - v_face_flux_arr[0](i, j, k)) * dxInv * map_area_factor
                                        + (v_face_flux_arr[1](i  , j+1, k  ) - v_face_flux_arr[1](i, j, k)) * invSpacingY * map_area_factor
                                        + (v_face_flux_arr[2](i  , j  , k+1) - v_face_flux_arr[2](i, j, k)) * invSpacingZ );
            });

        } else if (v_fab_kind == FabType::singlevalued) {

            ParallelFor(bxy, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {

                if (v_volume_fraction(i,j,k)>zero) {
                    Real map_area_factor = mf_v_xface(i,j,0) * mapfac_vy(i,j,0);

                    if (v_cell_flags(i,j,k).isCovered()) {

                        y_momentum_tendency(i, j, k) = zero;

                    } else if (v_cell_flags(i,j,k).isRegular()) {

                        y_momentum_tendency(i, j, k) = - ( (v_aperture_x(i+1, j  , k  ) * v_face_flux_arr[0](i+1, j  , k  ) - v_aperture_x(i, j, k) * v_face_flux_arr[0](i, j, k)) * dxInv * map_area_factor
                                            + (v_aperture_y(i  , j+1, k  ) * v_face_flux_arr[1](i  , j+1, k  ) - v_aperture_y(i, j, k) * v_face_flux_arr[1](i, j, k)) * invSpacingY * map_area_factor
                                            + (v_aperture_z(i  , j  , k+1) * v_face_flux_arr[2](i  , j  , k+1) - v_aperture_z(i, j, k) * v_face_flux_arr[2](i, j, k)) * invSpacingZ ) / v_volume_fraction(i,j,k);
                    } else {
                        Real fxm = v_face_flux_arr[0](i,j,k);
                        if (v_aperture_x(i,j,k) != zero && v_aperture_x(i,j,k) != one) {
                            int jj = j + static_cast<int>(std::copysign(one, v_face_centroid_x(i,j,k,0)));
                            int kk = k + static_cast<int>(std::copysign(one, v_face_centroid_x(i,j,k,1)));
                            Real fracy = (v_boundary_mask(i-1,jj,k) || v_boundary_mask(i,jj,k)) ? std::abs(v_face_centroid_x(i,j,k,0)) : zero;
                            Real fracz = (v_boundary_mask(i-1,j,kk) || v_boundary_mask(i,j,kk)) ? std::abs(v_face_centroid_x(i,j,k,1)) : zero;
                            fxm = (one-fracy)*(one-fracz)*fxm
                                +      fracy *(one-fracz)*v_face_flux_arr[0](i,jj,k )
                                +      fracz *(one-fracy)*v_face_flux_arr[0](i,j ,kk)
                                +      fracy *     fracz *v_face_flux_arr[0](i,jj,kk);
                        }

                        Real fxp = v_face_flux_arr[0](i+1,j,k);
                        if (v_aperture_x(i+1,j,k) != zero && v_aperture_x(i+1,j,k) != one) {
                            int jj = j + static_cast<int>(std::copysign(one,v_face_centroid_x(i+1,j,k,0)));
                            int kk = k + static_cast<int>(std::copysign(one,v_face_centroid_x(i+1,j,k,1)));
                            Real fracy = (v_boundary_mask(i,jj,k) || v_boundary_mask(i+1,jj,k)) ? std::abs(v_face_centroid_x(i+1,j,k,0)) : zero;
                            Real fracz = (v_boundary_mask(i,j,kk) || v_boundary_mask(i+1,j,kk)) ? std::abs(v_face_centroid_x(i+1,j,k,1)) : zero;
                            fxp = (one-fracy)*(one-fracz)*fxp
                                +      fracy *(one-fracz)*v_face_flux_arr[0](i+1,jj,k )
                                +      fracz *(one-fracy)*v_face_flux_arr[0](i+1,j ,kk)
                                +      fracy *     fracz *v_face_flux_arr[0](i+1,jj,kk);
                        }

                        Real fym = v_face_flux_arr[1](i,j,k);
                        if (v_aperture_y(i,j,k) != zero && v_aperture_y(i,j,k) != one) {
                            int ii = i + static_cast<int>(std::copysign(one,v_face_centroid_y(i,j,k,0)));
                            int kk = k + static_cast<int>(std::copysign(one,v_face_centroid_y(i,j,k,1)));
                            Real fracx = (v_boundary_mask(ii,j-1,k) || v_boundary_mask(ii,j,k)) ? std::abs(v_face_centroid_y(i,j,k,0)) : zero;
                            Real fracz = (v_boundary_mask(i,j-1,kk) || v_boundary_mask(i,j,kk)) ? std::abs(v_face_centroid_y(i,j,k,1)) : zero;
                            fym = (one-fracx)*(one-fracz)*fym
                                +      fracx *(one-fracz)*v_face_flux_arr[1](ii,j,k )
                                +      fracz *(one-fracx)*v_face_flux_arr[1](i ,j,kk)
                                +      fracx *           fracz *v_face_flux_arr[1](ii,j,kk);
                        }

                        Real fyp = v_face_flux_arr[1](i,j+1,k);
                        if (v_aperture_y(i,j+1,k) != zero && v_aperture_y(i,j+1,k) != one) {
                            int ii = i + static_cast<int>(std::copysign(one,v_face_centroid_y(i,j+1,k,0)));
                            int kk = k + static_cast<int>(std::copysign(one,v_face_centroid_y(i,j+1,k,1)));
                            Real fracx = (v_boundary_mask(ii,j,k) || v_boundary_mask(ii,j+1,k)) ? std::abs(v_face_centroid_y(i,j+1,k,0)) : zero;
                            Real fracz = (v_boundary_mask(i,j,kk) || v_boundary_mask(i,j+1,kk)) ? std::abs(v_face_centroid_y(i,j+1,k,1)) : zero;
                            fyp = (one-fracx)*(one-fracz)*fyp
                                +      fracx *(one-fracz)*v_face_flux_arr[1](ii,j+1,k )
                                +      fracz *(one-fracx)*v_face_flux_arr[1](i ,j+1,kk)
                                +      fracx *     fracz *v_face_flux_arr[1](ii,j+1,kk);
                        }

                        Real fzm = v_face_flux_arr[2](i,j,k);
                        if (v_aperture_z(i,j,k) != zero && v_aperture_z(i,j,k) != one) {
                            int ii = i + static_cast<int>(std::copysign(one,v_face_centroid_z(i,j,k,0)));
                            int jj = j + static_cast<int>(std::copysign(one,v_face_centroid_z(i,j,k,1)));
                            Real fracx = (v_boundary_mask(ii,j,k-1) || v_boundary_mask(ii,j,k)) ? std::abs(v_face_centroid_z(i,j,k,0)) : zero;
                            Real fracy = (v_boundary_mask(i,jj,k-1) || v_boundary_mask(i,jj,k)) ? std::abs(v_face_centroid_z(i,j,k,1)) : zero;
                            fzm = (one-fracx)*(one-fracy)*fzm
                                +      fracx *(one-fracy)*v_face_flux_arr[2](ii,j ,k)
                                +      fracy *(one-fracx)*v_face_flux_arr[2](i ,jj,k)
                                +      fracx *     fracy *v_face_flux_arr[2](ii,jj,k);
                        }

                        Real fzp = v_face_flux_arr[2](i,j,k+1);
                        if (v_aperture_z(i,j,k+1) != zero && v_aperture_z(i,j,k+1) != one) {
                            int ii = i + static_cast<int>(std::copysign(one,v_face_centroid_z(i,j,k+1,0)));
                            int jj = j + static_cast<int>(std::copysign(one,v_face_centroid_z(i,j,k+1,1)));
                            Real fracx = (v_boundary_mask(ii,j,k) || v_boundary_mask(ii,j,k+1)) ? std::abs(v_face_centroid_z(i,j,k+1,0)) : zero;
                            Real fracy = (v_boundary_mask(i,jj,k) || v_boundary_mask(i,jj,k+1)) ? std::abs(v_face_centroid_z(i,j,k+1,1)) : zero;
                            fzp = (one-fracx)*(one-fracy)*fzp
                                +      fracx *(one-fracy)*v_face_flux_arr[2](ii,j ,k+1)
                                +      fracy *(one-fracx)*v_face_flux_arr[2](i ,jj,k+1)
                                +      fracx *     fracy *v_face_flux_arr[2](ii,jj,k+1);
                        }

                        y_momentum_tendency(i, j, k) = - ( (v_aperture_x(i+1, j  , k  ) * fxp - v_aperture_x(i, j, k) * fxm) * dxInv * map_area_factor
                                            + (v_aperture_y(i  , j+1, k  ) * fyp - v_aperture_y(i, j, k) * fym) * invSpacingY * map_area_factor
                                            + (v_aperture_z(i  , j  , k+1) * fzp - v_aperture_z(i, j, k) * fzm) * invSpacingZ ) / v_volume_fraction(i,j,k);
                    }

                } else {
                    y_momentum_tendency(i, j, k) = zero;
                }
            });
        }

        if (w_type == FabType::covered) {

            ParallelFor(bxz, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                z_momentum_tendency(i, j, k) = zero;
            });

        } else if (w_type == FabType::regular) {

            ParallelFor(bxz, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                Real map_area_factor = mf_scale_x(i,j,0) * mf_scale_y(i,j,0);
                z_momentum_tendency(i, j, k) = - ( (w_face_flux_arr[0](i+1, j  , k  ) - w_face_flux_arr[0](i, j, k)) * dxInv * map_area_factor
                                        + (w_face_flux_arr[1](i  , j+1, k  ) - w_face_flux_arr[1](i, j, k)) * invSpacingY * map_area_factor
                                        + (w_face_flux_arr[2](i  , j  , k+1) - w_face_flux_arr[2](i, j, k)) * invSpacingZ );
            });

        } else if (w_type == FabType::singlevalued) {

            ParallelFor(bxz, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                if (w_volume_fraction(i,j,k)>zero) {
                    Real map_area_factor = mf_scale_x(i,j,0) * mf_scale_y(i,j,0);

                    if (w_cell_flags(i,j,k).isCovered())
                    {
                        z_momentum_tendency(i, j, k) = zero;
                    }
                    else if (w_cell_flags(i,j,k).isRegular())
                    {
                        z_momentum_tendency(i, j, k) = - ( (w_aperture_x(i+1, j  , k  ) * w_face_flux_arr[0](i+1, j  , k  ) - w_aperture_x(i, j, k) * w_face_flux_arr[0](i, j, k)) * dxInv * map_area_factor
                                            + (w_aperture_y(i  , j+1, k  ) * w_face_flux_arr[1](i  , j+1, k  ) - w_aperture_y(i, j, k) * w_face_flux_arr[1](i, j, k)) * invSpacingY * map_area_factor
                                            + (w_aperture_z(i  , j  , k+1) * w_face_flux_arr[2](i  , j  , k+1) - w_aperture_z(i, j, k) * w_face_flux_arr[2](i, j, k)) * invSpacingZ ) / w_volume_fraction(i,j,k);
                    }
                    else
                    {
                        Real fxm = w_face_flux_arr[0](i,j,k);
                        if (w_aperture_x(i,j,k) != zero && w_aperture_x(i,j,k) != one) {
                            int jj = j + static_cast<int>(std::copysign(one, w_face_centroid_x(i,j,k,0)));
                            int kk = k + static_cast<int>(std::copysign(one, w_face_centroid_x(i,j,k,1)));
                            Real fracy = (w_boundary_mask(i-1,jj,k) || w_boundary_mask(i,jj,k)) ? std::abs(w_face_centroid_x(i,j,k,0)) : zero;
                            Real fracz = (w_boundary_mask(i-1,j,kk) || w_boundary_mask(i,j,kk)) ? std::abs(w_face_centroid_x(i,j,k,1)) : zero;
                            fxm = (one-fracy)*(one-fracz)*fxm
                                +      fracy *(one-fracz)*w_face_flux_arr[0](i,jj,k )
                                +      fracz *(one-fracy)*w_face_flux_arr[0](i,j ,kk)
                                +      fracy *     fracz *w_face_flux_arr[0](i,jj,kk);
                        }

                        Real fxp = w_face_flux_arr[0](i+1,j,k);
                        if (w_aperture_x(i+1,j,k) != zero && w_aperture_x(i+1,j,k) != one) {
                            int jj = j + static_cast<int>(std::copysign(one,w_face_centroid_x(i+1,j,k,0)));
                            int kk = k + static_cast<int>(std::copysign(one,w_face_centroid_x(i+1,j,k,1)));
                            Real fracy = (w_boundary_mask(i,jj,k) || w_boundary_mask(i+1,jj,k)) ? std::abs(w_face_centroid_x(i+1,j,k,0)) : zero;
                            Real fracz = (w_boundary_mask(i,j,kk) || w_boundary_mask(i+1,j,kk)) ? std::abs(w_face_centroid_x(i+1,j,k,1)) : zero;
                            fxp = (one-fracy)*(one-fracz)*fxp
                                +      fracy *(one-fracz)*w_face_flux_arr[0](i+1,jj,k )
                                +      fracz *(one-fracy)*w_face_flux_arr[0](i+1,j ,kk)
                                +      fracy *     fracz *w_face_flux_arr[0](i+1,jj,kk);
                        }

                        Real fym = w_face_flux_arr[1](i,j,k);
                        if (w_aperture_y(i,j,k) != zero && w_aperture_y(i,j,k) != one) {
                            int ii = i + static_cast<int>(std::copysign(one,w_face_centroid_y(i,j,k,0)));
                            int kk = k + static_cast<int>(std::copysign(one,w_face_centroid_y(i,j,k,1)));
                            Real fracx = (w_boundary_mask(ii,j-1,k) || w_boundary_mask(ii,j,k)) ? std::abs(w_face_centroid_y(i,j,k,0)) : zero;
                            Real fracz = (w_boundary_mask(i,j-1,kk) || w_boundary_mask(i,j,kk)) ? std::abs(w_face_centroid_y(i,j,k,1)) : zero;
                            fym = (one-fracx)*(one-fracz)*fym
                                +      fracx *(one-fracz)*w_face_flux_arr[1](ii,j,k )
                                +      fracz *(one-fracx)*w_face_flux_arr[1](i ,j,kk)
                                +      fracx *     fracz *w_face_flux_arr[1](ii,j,kk);
                        }

                        Real fyp = w_face_flux_arr[1](i,j+1,k);
                        if (w_aperture_y(i,j+1,k) != zero && w_aperture_y(i,j+1,k) != one) {
                            int ii = i + static_cast<int>(std::copysign(one,w_face_centroid_y(i,j+1,k,0)));
                            int kk = k + static_cast<int>(std::copysign(one,w_face_centroid_y(i,j+1,k,1)));
                            Real fracx = (w_boundary_mask(ii,j,k) || w_boundary_mask(ii,j+1,k)) ? std::abs(w_face_centroid_y(i,j+1,k,0)) : zero;
                            Real fracz = (w_boundary_mask(i,j,kk) || w_boundary_mask(i,j+1,kk)) ? std::abs(w_face_centroid_y(i,j+1,k,1)) : zero;
                            fyp = (one-fracx)*(one-fracz)*fyp
                                +      fracx *(one-fracz)*w_face_flux_arr[1](ii,j+1,k )
                                +      fracz *(one-fracx)*w_face_flux_arr[1](i ,j+1,kk)
                                +      fracx *     fracz *w_face_flux_arr[1](ii,j+1,kk);
                        }

                        Real fzm = w_face_flux_arr[2](i,j,k);
                        if (w_aperture_z(i,j,k) != zero && w_aperture_z(i,j,k) != one) {
                            int ii = i + static_cast<int>(std::copysign(one,w_face_centroid_z(i,j,k,0)));
                            int jj = j + static_cast<int>(std::copysign(one,w_face_centroid_z(i,j,k,1)));
                            Real fracx = (w_boundary_mask(ii,j,k-1) || w_boundary_mask(ii,j,k)) ? std::abs(w_face_centroid_z(i,j,k,0)) : zero;
                            Real fracy = (w_boundary_mask(i,jj,k-1) || w_boundary_mask(i,jj,k)) ? std::abs(w_face_centroid_z(i,j,k,1)) : zero;
                            fzm = (one-fracx)*(one-fracy)*fzm
                                +      fracx *(one-fracy)*w_face_flux_arr[2](ii,j ,k)
                                +      fracy *(one-fracx)*w_face_flux_arr[2](i ,jj,k)
                                +      fracx *     fracy *w_face_flux_arr[2](ii,jj,k);
                        }

                        Real fzp = w_face_flux_arr[2](i,j,k+1);
                        if (w_aperture_z(i,j,k+1) != zero && w_aperture_z(i,j,k+1) != one) {
                            int ii = i + static_cast<int>(std::copysign(one,w_face_centroid_z(i,j,k+1,0)));
                            int jj = j + static_cast<int>(std::copysign(one,w_face_centroid_z(i,j,k+1,1)));
                            Real fracx = (w_boundary_mask(ii,j,k) || w_boundary_mask(ii,j,k+1)) ? std::abs(w_face_centroid_z(i,j,k+1,0)) : zero;
                            Real fracy = (w_boundary_mask(i,jj,k) || w_boundary_mask(i,jj,k+1)) ? std::abs(w_face_centroid_z(i,j,k+1,1)) : zero;
                            fzp = (one-fracx)*(one-fracy)*fzp
                                +      fracx *(one-fracy)*w_face_flux_arr[2](ii,j ,k+1)
                                +      fracy *(one-fracx)*w_face_flux_arr[2](i ,jj,k+1)
                                +      fracx *     fracy *w_face_flux_arr[2](ii,jj,k+1);
                        }

                        z_momentum_tendency(i, j, k) = - ( (w_aperture_x(i+1, j  , k  ) * fxp - w_aperture_x(i, j, k) * fxm) * dxInv * map_area_factor
                                            + (w_aperture_y(i  , j+1, k  ) * fyp - w_aperture_y(i, j, k) * fym) * invSpacingY * map_area_factor
                                            + (w_aperture_z(i  , j  , k+1) * fzp - w_aperture_z(i, j, k) * fzm) * invSpacingZ ) / w_volume_fraction(i,j,k);
                    }

                } else {
                    z_momentum_tendency(i, j, k) = 0;
                }
            });
        }


    }

}
