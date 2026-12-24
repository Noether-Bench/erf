#include <AtmSim_IndexMap.H>
#include <AtmSim_Interpolation.H>

template<typename Scheme_H, typename Scheme_V, typename WallScheme>
void
CutCellMomSourceWrapper (const amrex::Vector<amrex::Box>& x_face_grown_boxes,
                            const amrex::Vector<amrex::Box>& y_face_grown_boxes,
                            const amrex::Vector<amrex::Box>& z_face_grown_boxes,
                            const amrex::Array4<const amrex::Real>& x_momentum_arr,
                            const amrex::Array4<const amrex::Real>& y_momentum_arr,
                            const amrex::Array4<const amrex::Real>& rho_zface_store,
                            const amrex::Array4<const amrex::Real>& u,
                            const amrex::Array4<const amrex::Real>& v,
                            const amrex::Array4<const amrex::Real>& w,
                            const amrex::FabType u_fab_kind,
                            const amrex::FabType v_fab_kind,
                            const amrex::FabType w_type,
                            const amrex::Array4<const amrex::EBCellFlag>& u_cell_flags,
                            const amrex::Array4<const amrex::Real>& u_aperture_x,
                            const amrex::Array4<const amrex::Real>& u_aperture_y,
                            const amrex::Array4<const amrex::Real>& u_aperture_z,
                            const amrex::Array4<const amrex::EBCellFlag>& v_cell_flags,
                            const amrex::Array4<const amrex::Real>& v_aperture_x,
                            const amrex::Array4<const amrex::Real>& v_aperture_y,
                            const amrex::Array4<const amrex::Real>& v_aperture_z,
                            const amrex::Array4<const amrex::EBCellFlag>& w_cell_flags,
                            const amrex::Array4<const amrex::Real>& w_aperture_x,
                            const amrex::Array4<const amrex::Real>& w_aperture_y,
                            const amrex::Array4<const amrex::Real>& w_aperture_z,
                            const amrex::Array4<const amrex::Real>& inv_map_scale_uy,
                            const amrex::Array4<const amrex::Real>& inv_map_scale_vx,
                            const amrex::Real upwind_weight_h,
                            const amrex::Real upwind_weight_v,
                            const AdvectionMethod  ,
                                  amrex::GpuArray<amrex::Array4<amrex::Real>, AMREX_SPACEDIM>& u_face_flux_arr,
                                  amrex::GpuArray<amrex::Array4<amrex::Real>, AMREX_SPACEDIM>& v_face_flux_arr,
                                  amrex::GpuArray<amrex::Array4<amrex::Real>, AMREX_SPACEDIM>& w_face_flux_arr,
                            const int z_face_lo, const int z_face_hi)
{
    Scheme_H interp_u_horizontal(u, upwind_weight_h); Scheme_V interp_u_vertical(u, upwind_weight_v);
    Scheme_H interp_v_horizontal(v, upwind_weight_h); Scheme_V interp_v_vertical(v, upwind_weight_v);
    Scheme_H interp_w_horizontal(w, upwind_weight_h); Scheme_V interp_w_vertical(w, upwind_weight_v);

    const int u_horizontal_upwind_count = interp_u_horizontal.GetStencilReach();
    const int u_vertical_upwind_count = interp_u_vertical.GetStencilReach();
    const int v_horizontal_upwind_count = interp_v_horizontal.GetStencilReach();
    const int v_vertical_upwind_count = interp_v_vertical.GetStencilReach();
    const int w_horizontal_upwind_count = interp_w_horizontal.GetStencilReach();
    const int w_vertical_upwind_count = interp_w_vertical.GetStencilReach();

    CENTRAL2 interp_u_central2(u, 0);
    CENTRAL2 interp_v_central2(v, 0);
    CENTRAL2 interp_w_central2(w, 0);
    CENTRAL4 interp_w_central4(w, 0);

    BIASED3   interp_u_upwind3_horizontal(u, upwind_weight_h); BIASED3 interp_u_upwind3_vertical(u, upwind_weight_v);
    BIASED3   interp_v_upwind3_horizontal(v, upwind_weight_h); BIASED3 interp_v_upwind3_vertical(v, upwind_weight_v);
    BIASED3   interp_w_upwind3_horizontal(w, upwind_weight_h); BIASED3 interp_w_upwind3_vertical(w, upwind_weight_v);

    BIASED3   interp_u_upwind3_vfrac(u, upwind_weight_v);
    BIASED3   interp_v_upwind3_vfrac(v, upwind_weight_v);
    BIASED3   interp_w_upwind3_vfrac(w, upwind_weight_v);

    bool u_is_uncut = (u_fab_kind == amrex::FabType::regular);
    bool v_is_uncut = (v_fab_kind == amrex::FabType::regular);
    bool w_is_uncut = (w_type == amrex::FabType::regular);

    bool u_is_cut_unique = (u_fab_kind == amrex::FabType::singlevalued);
    bool v_is_cut_unique = (v_fab_kind == amrex::FabType::singlevalued);
    bool w_is_cut_unique = (w_type == amrex::FabType::singlevalued);


    amrex::ParallelFor(x_face_grown_boxes[0], x_face_grown_boxes[1], x_face_grown_boxes[2],
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        bool not_covered = u_is_uncut || (u_is_cut_unique && u_aperture_x(i,j,k) > zero);

        if ( not_covered ) {

            amrex::Real u_mass_flux_mid = half_value * (x_momentum_arr(i-1,j,k) * inv_map_scale_uy(i-1,j,0) + x_momentum_arr(i,j,k) * inv_map_scale_uy(i,j,0));

            int icell = 0;

            if (u_mass_flux_mid>zero)
            {
                for (int ii=0; ii<u_horizontal_upwind_count; ++ii) {
                    if (u_cell_flags(i-ii-1,j,k).isCovered()) {
                        break;
                    }
                    icell++;
                }
            }
            else if (u_mass_flux_mid<zero)
            {
                for (int ii=0; ii<u_horizontal_upwind_count; ++ii) {
                    if (u_cell_flags(i+ii,j,k).isCovered()) {
                        break;
                    }
                    icell++;
                }
            }


            amrex::Real face_value_x = zero;
            if (icell==u_horizontal_upwind_count) {
                interp_u_horizontal.ReconstructInX(i,j,k,0,face_value_x,u_mass_flux_mid);
            } else {
                if (icell<=1) {
                    interp_u_central2.ReconstructInX(i,j,k,0,face_value_x,u_mass_flux_mid);
                } else if (icell==2) {
                    interp_u_upwind3_horizontal.ReconstructInX(i,j,k,0,face_value_x,u_mass_flux_mid);
                }
            }
            u_face_flux_arr[0](i,j,k) = u_mass_flux_mid * face_value_x;

        } else {

            u_face_flux_arr[0](i,j,k) = zero;
        }
    },
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        bool not_covered = u_is_uncut || (u_is_cut_unique && u_aperture_y(i,j,k) > zero);

        if ( not_covered ) {

            amrex::Real v_mass_flux_mid = half_value * (y_momentum_arr(i,j,k) * inv_map_scale_vx(i,j,0) + y_momentum_arr(i-1,j,k) * inv_map_scale_vx(i-1,j,0));

            int y_stencil_index = 0;

            if (v_mass_flux_mid>zero)
            {
                for (int jj=0; jj<u_horizontal_upwind_count; ++jj) {
                    if (u_cell_flags(i,j-jj-1,k).isCovered()) {
                        break;
                    }
                    y_stencil_index++;
                }
            }
            else if (v_mass_flux_mid<zero)
            {
                for (int jj=0; jj<u_horizontal_upwind_count; ++jj) {
                    if (u_cell_flags(i,j+jj,k).isCovered()) {
                        break;
                    }
                    y_stencil_index++;
                }
            }


            amrex::Real face_value_y = zero;
            if (y_stencil_index==u_horizontal_upwind_count) {
                interp_u_horizontal.ReconstructInY(i,j,k,0,face_value_y,v_mass_flux_mid);
            } else {
                if (y_stencil_index<=1) {
                    interp_u_central2.ReconstructInY(i,j,k,0,face_value_y,v_mass_flux_mid);
                } else if (y_stencil_index==2) {
                    interp_u_upwind3_horizontal.ReconstructInY(i,j,k,0,face_value_y,v_mass_flux_mid);
                }
            }
            u_face_flux_arr[1](i,j,k) = v_mass_flux_mid * face_value_y;

        } else {

            u_face_flux_arr[1](i,j,k) = zero;
        }
    },
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        bool not_covered = u_is_uncut || (u_is_cut_unique && u_aperture_z(i,j,k) > zero);

        if ( not_covered ) {

            amrex::Real w_mass_flux_mid = half_value * (rho_zface_store(i,j,k) + rho_zface_store(i-1,j,k));

            int z_stencil_index = 0;

            if (w_mass_flux_mid>zero)
            {
                for (int kk=0; kk<u_vertical_upwind_count; ++kk) {
                    if (u_cell_flags(i,j,k-kk-1).isCovered()) {
                        break;
                    }
                    z_stencil_index++;
                }
            }
            else if (w_mass_flux_mid<zero)
            {
                for (int kk=0; kk<u_vertical_upwind_count; ++kk) {
                    if (u_cell_flags(i,j,k+kk).isCovered()) {
                        break;
                    }
                    z_stencil_index++;
                }
            }


            amrex::Real face_value_z = zero;
            if (z_stencil_index==u_vertical_upwind_count) {
                interp_u_vertical.ReconstructInZ(i,j,k,0,face_value_z,w_mass_flux_mid);
            } else {
                if (z_stencil_index<=1) {
                    interp_u_central2.ReconstructInZ(i,j,k,0,face_value_z,w_mass_flux_mid);
                } else if (z_stencil_index==2) {
                    interp_u_upwind3_vertical.ReconstructInZ(i,j,k,0,face_value_z,w_mass_flux_mid);
                }
            }
            u_face_flux_arr[2](i,j,k) = w_mass_flux_mid * face_value_z;

        } else {

            u_face_flux_arr[2](i,j,k) = zero;
        }
    });


    amrex::ParallelFor(y_face_grown_boxes[0], y_face_grown_boxes[1], y_face_grown_boxes[2],
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        bool not_covered = v_is_uncut || (v_is_cut_unique && v_aperture_x(i,j,k) > zero);

        if ( not_covered ) {

            amrex::Real u_mass_flux_mid = half_value * (x_momentum_arr(i,j,k) * inv_map_scale_uy(i,j,0) + x_momentum_arr(i,j-1,k) * inv_map_scale_uy(i,j-1,0));

            int icell = 0;

            if (u_mass_flux_mid>zero)
            {
                for (int ii=0; ii<v_horizontal_upwind_count; ++ii) {
                    if (v_cell_flags(i-ii-1,j,k).isCovered()) {
                        break;
                    }
                    icell++;
                }
            }
            else if (u_mass_flux_mid<zero)
            {
                for (int ii=0; ii<v_horizontal_upwind_count; ++ii) {
                    if (v_cell_flags(i+ii,j,k).isCovered()) {
                        break;
                    }
                    icell++;
                }
            }


            amrex::Real face_value_x = zero;
            if (icell==v_horizontal_upwind_count) {
                interp_v_horizontal.ReconstructInX(i,j,k,0,face_value_x,u_mass_flux_mid);
            } else {
                if (icell<=1) {
                    interp_v_central2.ReconstructInX(i,j,k,0,face_value_x,u_mass_flux_mid);
                } else if (icell==2) {
                    interp_v_upwind3_horizontal.ReconstructInX(i,j,k,0,face_value_x,u_mass_flux_mid);
                }
            }
            v_face_flux_arr[0](i,j,k) = u_mass_flux_mid * face_value_x;

        } else {

            v_face_flux_arr[0](i,j,k) = zero;
        }
    },
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        bool not_covered = v_is_uncut || (v_is_cut_unique && v_aperture_y(i,j,k) > zero);

        if ( not_covered ) {

            amrex::Real v_mass_flux_mid = half_value * (y_momentum_arr(i,j,k) * inv_map_scale_vx(i,j,0) + y_momentum_arr(i,j-1,k) * inv_map_scale_vx(i,j-1,0));

            int y_stencil_index = 0;

            if (v_mass_flux_mid>zero)
            {
                for (int jj=0; jj<v_horizontal_upwind_count; ++jj) {
                    if (v_cell_flags(i,j-jj-1,k).isCovered()) {
                        break;
                    }
                    y_stencil_index++;
                }
            }
            else if (v_mass_flux_mid<zero)
            {
                for (int jj=0; jj<v_horizontal_upwind_count; ++jj) {
                    if (v_cell_flags(i,j+jj,k).isCovered()) {
                        break;
                    }
                    y_stencil_index++;
                }
            }


            amrex::Real face_value_y = zero;
            if (y_stencil_index==v_horizontal_upwind_count) {
                interp_v_horizontal.ReconstructInY(i,j,k,0,face_value_y,v_mass_flux_mid);
            } else {
                if (y_stencil_index<=1) {
                    interp_v_central2.ReconstructInY(i,j,k,0,face_value_y,v_mass_flux_mid);
                } else if (y_stencil_index==2) {
                    interp_v_upwind3_horizontal.ReconstructInY(i,j,k,0,face_value_y,v_mass_flux_mid);
                }
            }
            v_face_flux_arr[1](i,j,k) = v_mass_flux_mid * face_value_y;

        } else {

            v_face_flux_arr[1](i,j,k) = zero;
        }
    },
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        bool not_covered = v_is_uncut || (v_is_cut_unique && v_aperture_z(i,j,k) > zero);

        if ( not_covered ) {

            amrex::Real w_mass_flux_mid = half_value * (rho_zface_store(i,j,k) + rho_zface_store(i,j-1,k));

            int z_stencil_index = 0;

            if (w_mass_flux_mid>zero)
            {
                for (int kk=0; kk<v_vertical_upwind_count; ++kk) {
                    if (v_cell_flags(i,j,k-kk-1).isCovered()) {
                        break;
                    }
                    z_stencil_index++;
                }
            }
            else if (w_mass_flux_mid<zero)
            {
                for (int kk=0; kk<v_vertical_upwind_count; ++kk) {
                    if (v_cell_flags(i,j,k+kk).isCovered()) {
                        break;
                    }
                    z_stencil_index++;
                }
            }


            amrex::Real face_value_z = zero;
            if (z_stencil_index==v_vertical_upwind_count) {
                interp_v_vertical.ReconstructInZ(i,j,k,0,face_value_z,w_mass_flux_mid);
            } else {
                if (z_stencil_index<=1) {
                    interp_v_central2.ReconstructInZ(i,j,k,0,face_value_z,w_mass_flux_mid);
                } else if (z_stencil_index==2) {
                    interp_v_upwind3_vertical.ReconstructInZ(i,j,k,0,face_value_z,w_mass_flux_mid);
                }
            }
            v_face_flux_arr[2](i,j,k) = w_mass_flux_mid * face_value_z;

        } else {

            v_face_flux_arr[2](i,j,k) = zero;
        }
    });


    amrex::ParallelFor(z_face_grown_boxes[0], z_face_grown_boxes[1], z_face_grown_boxes[2],
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        bool not_covered = w_is_uncut || (w_is_cut_unique && w_aperture_x(i,j,k) > zero);

        if ( not_covered ) {

            amrex::Real u_mass_flux_mid = half_value * (x_momentum_arr(i,j,k) + x_momentum_arr(i,j,k-1)) * inv_map_scale_uy(i,j,0);

            int icell = 0;

            if (u_mass_flux_mid>zero)
            {
                for (int ii=0; ii<w_horizontal_upwind_count; ++ii) {
                    if (w_cell_flags(i-ii-1,j,k).isCovered()) {
                        break;
                    }
                    icell++;
                }
            }
            else if (u_mass_flux_mid<zero)
            {
                for (int ii=0; ii<w_horizontal_upwind_count; ++ii) {
                    if (w_cell_flags(i+ii,j,k).isCovered()) {
                        break;
                    }
                    icell++;
                }
            }


            amrex::Real face_value_x = zero;
            if (icell==w_horizontal_upwind_count) {
                interp_w_horizontal.ReconstructInX(i,j,k,0,face_value_x,u_mass_flux_mid);
            } else {
                if (icell<=1) {
                    interp_w_central2.ReconstructInX(i,j,k,0,face_value_x,u_mass_flux_mid);
                } else if (icell==2) {
                    interp_w_upwind3_horizontal.ReconstructInX(i,j,k,0,face_value_x,u_mass_flux_mid);
                }
            }
            w_face_flux_arr[0](i,j,k) = u_mass_flux_mid * face_value_x;

        } else {

            w_face_flux_arr[0](i,j,k) = zero;
        }
    },
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        bool not_covered = w_is_uncut || (w_is_cut_unique && w_aperture_y(i,j,k) > zero);

        if ( not_covered ) {

            amrex::Real v_mass_flux_mid = half_value * (y_momentum_arr(i,j,k) + y_momentum_arr(i,j,k-1)) * inv_map_scale_vx(i,j,0);

            int y_stencil_index = 0;

            if (v_mass_flux_mid>zero)
            {
                for (int jj=0; jj<w_horizontal_upwind_count; ++jj) {
                    if (w_cell_flags(i,j-jj-1,k).isCovered()) {
                        break;
                    }
                    y_stencil_index++;
                }
            }
            else if (v_mass_flux_mid<zero)
            {
                for (int jj=0; jj<w_horizontal_upwind_count; ++jj) {
                    if (w_cell_flags(i,j+jj,k).isCovered()) {
                        break;
                    }
                    y_stencil_index++;
                }
            }


            amrex::Real face_value_y = zero;
            if (y_stencil_index==w_horizontal_upwind_count) {
                interp_w_horizontal.ReconstructInY(i,j,k,0,face_value_y,v_mass_flux_mid);
            } else {
                if (y_stencil_index<=1) {
                    interp_w_central2.ReconstructInY(i,j,k,0,face_value_y,v_mass_flux_mid);
                } else if (y_stencil_index==2) {
                    interp_w_upwind3_horizontal.ReconstructInY(i,j,k,0,face_value_y,v_mass_flux_mid);
                }
            }
            w_face_flux_arr[1](i,j,k) = v_mass_flux_mid * face_value_y;

        } else {

            w_face_flux_arr[1](i,j,k) = zero;
        }
    },
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        bool not_covered = w_is_uncut || (w_is_cut_unique && w_aperture_z(i,j,k) > zero);

        if ( not_covered ) {

            if (k==z_face_lo || k==z_face_hi+1) {

                w_face_flux_arr[2](i,j,k) = rho_zface_store(i,j,k) * w(i,j,k);

            } else {
                amrex::Real w_mass_flux_mid = half_value * (rho_zface_store(i,j,k) + rho_zface_store(i,j,k-1));

                int z_stencil_index = 0;

                if (w_mass_flux_mid>zero)
                {
                    for (int kk=0; kk<w_vertical_upwind_count; ++kk) {
                        if (w_cell_flags(i,j,k-kk-1).isCovered()) {
                            break;
                        }
                        z_stencil_index++;
                    }
                }
                else if (w_mass_flux_mid<zero)
                {
                    for (int kk=0; kk<w_vertical_upwind_count; ++kk) {
                        if (w_cell_flags(i,j,k+kk).isCovered()) {
                            break;
                        }
                        z_stencil_index++;
                    }
                }


                bool central4_at_wall = false;
                if (k == z_face_hi || k == z_face_lo+1) {
                    z_stencil_index=std::min(z_stencil_index,1);
                } else if (k == z_face_hi-1 || k == z_face_lo+2 ) {
                    central4_at_wall = (z_stencil_index > 2);
                    z_stencil_index=std::min(z_stencil_index,2);
                }


                amrex::Real face_value_z = zero;
                if (z_stencil_index==w_vertical_upwind_count) {
                    interp_w_vertical.ReconstructInZ(i,j,k,0,face_value_z,w_mass_flux_mid);
                } else if (central4_at_wall) {
                    interp_w_central4.ReconstructInZ(i,j,k,0,face_value_z,w_mass_flux_mid);
                } else {
                    if (z_stencil_index<=1) {
                        interp_w_central2.ReconstructInZ(i,j,k,0,face_value_z,w_mass_flux_mid);
                    } else if (z_stencil_index==2) {
                        interp_w_upwind3_vertical.ReconstructInZ(i,j,k,0,face_value_z,w_mass_flux_mid);
                    }
                }
                w_face_flux_arr[2](i,j,k) = w_mass_flux_mid * face_value_z;
            }

        } else {

            w_face_flux_arr[2](i,j,k) = zero;
        }
    });

}

template<typename Scheme_H>
void
EBMomentumFluxDivergenceVert (const amrex::Vector<amrex::Box>& x_face_grown_boxes,
                        const amrex::Vector<amrex::Box>& y_face_grown_boxes,
                        const amrex::Vector<amrex::Box>& z_face_grown_boxes,
                        const amrex::Array4<const amrex::Real>& x_momentum_arr,
                        const amrex::Array4<const amrex::Real>& y_momentum_arr,
                        const amrex::Array4<const amrex::Real>& rho_zface_store,
                        const amrex::Array4<const amrex::Real>& u,
                        const amrex::Array4<const amrex::Real>& v,
                        const amrex::Array4<const amrex::Real>& w,
                        const amrex::FabType u_fab_kind,
                        const amrex::FabType v_fab_kind,
                        const amrex::FabType w_type,
                        const amrex::Array4<const amrex::EBCellFlag>& u_cell_flags,
                        const amrex::Array4<const amrex::Real>& u_aperture_x,
                        const amrex::Array4<const amrex::Real>& u_aperture_y,
                        const amrex::Array4<const amrex::Real>& u_aperture_z,
                        const amrex::Array4<const amrex::EBCellFlag>& v_cell_flags,
                        const amrex::Array4<const amrex::Real>& v_aperture_x,
                        const amrex::Array4<const amrex::Real>& v_aperture_y,
                        const amrex::Array4<const amrex::Real>& v_aperture_z,
                        const amrex::Array4<const amrex::EBCellFlag>& w_cell_flags,
                        const amrex::Array4<const amrex::Real>& w_aperture_x,
                        const amrex::Array4<const amrex::Real>& w_aperture_y,
                        const amrex::Array4<const amrex::Real>& w_aperture_z,
                        const amrex::Array4<const amrex::Real>& inv_map_scale_uy,
                        const amrex::Array4<const amrex::Real>& inv_map_scale_vx,
                        const amrex::Real upwind_weight_h,
                        const amrex::Real upwind_weight_v,
                        const AdvectionMethod vert_transport_kind,
                              amrex::GpuArray<amrex::Array4<amrex::Real>, AMREX_SPACEDIM>& u_face_flux_arr,
                              amrex::GpuArray<amrex::Array4<amrex::Real>, AMREX_SPACEDIM>& v_face_flux_arr,
                              amrex::GpuArray<amrex::Array4<amrex::Real>, AMREX_SPACEDIM>& w_face_flux_arr,
                        const int z_face_lo, const int z_face_hi)
{
    if (vert_transport_kind == AdvectionMethod::Symmetric_2nd) {
        CutCellMomSourceWrapper<Scheme_H,CENTRAL2,BIASEDALL>(
                                x_face_grown_boxes, y_face_grown_boxes, z_face_grown_boxes,
                                x_momentum_arr, y_momentum_arr, rho_zface_store, u, v, w,
                                u_fab_kind, v_fab_kind, w_type,
                                u_cell_flags, u_aperture_x, u_aperture_y, u_aperture_z,
                                v_cell_flags, v_aperture_x, v_aperture_y, v_aperture_z,
                                w_cell_flags, w_aperture_x, w_aperture_y, w_aperture_z,
                                inv_map_scale_uy, inv_map_scale_vx,
                                upwind_weight_h, upwind_weight_v, vert_transport_kind,
                                u_face_flux_arr, v_face_flux_arr, w_face_flux_arr,
                                z_face_lo, z_face_hi);
    } else if (vert_transport_kind == AdvectionMethod::Upwind_Order3) {
        CutCellMomSourceWrapper<Scheme_H,BIASED3,BIASEDALL>(
                                x_face_grown_boxes, y_face_grown_boxes, z_face_grown_boxes,
                                x_momentum_arr, y_momentum_arr, rho_zface_store, u, v, w,
                                u_fab_kind, v_fab_kind, w_type,
                                u_cell_flags, u_aperture_x, u_aperture_y, u_aperture_z,
                                v_cell_flags, v_aperture_x, v_aperture_y, v_aperture_z,
                                w_cell_flags, w_aperture_x, w_aperture_y, w_aperture_z,
                                inv_map_scale_uy, inv_map_scale_vx,
                                upwind_weight_h, upwind_weight_v, vert_transport_kind,
                                u_face_flux_arr, v_face_flux_arr, w_face_flux_arr,
                                z_face_lo, z_face_hi);
    } else if (vert_transport_kind == AdvectionMethod::Central_Order4) {
        CutCellMomSourceWrapper<Scheme_H,CENTRAL4,BIASEDALL>(
                                x_face_grown_boxes, y_face_grown_boxes, z_face_grown_boxes,
                                x_momentum_arr, y_momentum_arr, rho_zface_store, u, v, w,
                                u_fab_kind, v_fab_kind, w_type,
                                u_cell_flags, u_aperture_x, u_aperture_y, u_aperture_z,
                                v_cell_flags, v_aperture_x, v_aperture_y, v_aperture_z,
                                w_cell_flags, w_aperture_x, w_aperture_y, w_aperture_z,
                                inv_map_scale_uy, inv_map_scale_vx,
                                upwind_weight_h, upwind_weight_v, vert_transport_kind,
                                u_face_flux_arr, v_face_flux_arr, w_face_flux_arr,
                                z_face_lo, z_face_hi);
    } else if (vert_transport_kind == AdvectionMethod::Upwind_Quintic) {
        CutCellMomSourceWrapper<Scheme_H,BIASED5,BIASEDALL>(
                                x_face_grown_boxes, y_face_grown_boxes, z_face_grown_boxes,
                                x_momentum_arr, y_momentum_arr, rho_zface_store, u, v, w,
                                u_fab_kind, v_fab_kind, w_type,
                                u_cell_flags, u_aperture_x, u_aperture_y, u_aperture_z,
                                v_cell_flags, v_aperture_x, v_aperture_y, v_aperture_z,
                                w_cell_flags, w_aperture_x, w_aperture_y, w_aperture_z,
                                inv_map_scale_uy, inv_map_scale_vx,
                                upwind_weight_h, upwind_weight_v, vert_transport_kind,
                                u_face_flux_arr, v_face_flux_arr, w_face_flux_arr,
                                z_face_lo, z_face_hi);
    } else if (vert_transport_kind == AdvectionMethod::Symmetric_6th) {
        CutCellMomSourceWrapper<Scheme_H,CENTRAL6,BIASEDALL>(
                                x_face_grown_boxes, y_face_grown_boxes, z_face_grown_boxes,
                                x_momentum_arr, y_momentum_arr, rho_zface_store, u, v, w,
                                u_fab_kind, v_fab_kind, w_type,
                                u_cell_flags, u_aperture_x, u_aperture_y, u_aperture_z,
                                v_cell_flags, v_aperture_x, v_aperture_y, v_aperture_z,
                                w_cell_flags, w_aperture_x, w_aperture_y, w_aperture_z,
                                inv_map_scale_uy, inv_map_scale_vx,
                                upwind_weight_h, upwind_weight_v, vert_transport_kind,
                                u_face_flux_arr, v_face_flux_arr, w_face_flux_arr,
                                z_face_lo, z_face_hi);
    } else {
        AMREX_ASSERT_WITH_MESSAGE(false, "Unknown advection scheme!");
    }
}
