#include <AtmSim_IndexMap.H>
#include <AtmSim_Interpolation.H>

#include <iostream>
#include <fstream>
#include <AMReX_Vector.H>

template<typename Scheme_H, typename Scheme_V>
void
CutCellScalarSourceWrapper (const amrex::Box& bx,
                                const int& ncomp, const int& icomp,
                                const amrex::GpuArray<const amrex::Array4<amrex::Real>, AMREX_SPACEDIM> face_flux_arr,
                                const amrex::Array4<const amrex::Real>& cell_primitives,
                                const amrex::Array4<const amrex::Real>& mean_xmom,
                                const amrex::Array4<const amrex::Real>& mean_ymom,
                                const amrex::Array4<const amrex::Real>& mean_zmom,
                                const amrex::Array4<const amrex::EBCellFlag>& cellflag,
                                const amrex::Array4<const amrex::Real>& x_metric_arr,
                                const amrex::Array4<const amrex::Real>& y_metric_arr,
                                const amrex::Array4<const amrex::Real>& z_metric_arr,
                                const amrex::Real horiz_upwind_frac,
                                const amrex::Real vert_upwind_frac)
{
    Scheme_H interp_prim_horizontal(cell_primitives, horiz_upwind_frac);
    Scheme_V interp_prim_vertical(cell_primitives, vert_upwind_frac);

    const int horizontal_upwind_count = interp_prim_horizontal.GetStencilReach();
    const int vertical_upwind_count = interp_prim_vertical.GetStencilReach();

    CENTRAL2 interp_prim_central2(cell_primitives, 0);
    BIASED3   interp_prim_upwind3(cell_primitives, horiz_upwind_frac);

    const amrex::Box xbx = amrex::surroundingNodes(bx,0).grow(amrex::IntVect(0, 1, 1));
    const amrex::Box ybx = amrex::surroundingNodes(bx,1).grow(amrex::IntVect(1, 0, 1));
    const amrex::Box zbx = amrex::surroundingNodes(bx,2).grow(amrex::IntVect(1, 1, 0));

    amrex::ParallelFor(xbx, ncomp,[=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
    {
        const int cons_comp_id = icomp + n;

        if ( x_metric_arr(i,j,k) > zero )
        {

            int icell = 0;

            if (mean_xmom(i,j,k)>zero)
            {
                for (int ii=0; ii<horizontal_upwind_count; ++ii) {
                    if (cellflag(i-ii-1,j,k).isCovered()) {
                        break;
                    }
                    icell++;
                }
            }
            else if (mean_xmom(i,j,k)<zero)
            {
                for (int ii=0; ii<horizontal_upwind_count; ++ii) {
                    if (cellflag(i+ii,j,k).isCovered()) {
                        break;
                    }
                    icell++;
                }
            }


            const int prim_var_index = cons_comp_id - 1;
            amrex::Real face_value_x(zero);

            if (icell==horizontal_upwind_count) {
                interp_prim_horizontal.ReconstructInX(i,j,k,prim_var_index,face_value_x,mean_xmom(i,j,k));
            } else {
                if (icell==1) {
                    interp_prim_central2.ReconstructInX(i,j,k,prim_var_index,face_value_x,mean_xmom(i,j,k));
                } else if (icell==2) {
                    interp_prim_upwind3.ReconstructInX(i,j,k,prim_var_index,face_value_x,mean_xmom(i,j,k));
                }
            }
            (face_flux_arr[0])(i,j,k,cons_comp_id) = mean_xmom(i,j,k) * face_value_x;
        }
        else
        {
            (face_flux_arr[0])(i,j,k,cons_comp_id) = zero;
        }
    });

    amrex::ParallelFor(ybx, ncomp,[=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
    {
        const int cons_comp_id = icomp + n;

        if ( y_metric_arr(i,j,k) > zero )
        {

            int y_stencil_index = 0;

            if (mean_ymom(i,j,k)>zero)
            {
                for (int jj=0; jj<horizontal_upwind_count; ++jj) {
                    if (cellflag(i,j-jj-1,k).isCovered()) {
                        break;
                    }
                    y_stencil_index++;
                }
            }
            else if (mean_ymom(i,j,k)<zero)
            {
                for (int jj=0; jj<horizontal_upwind_count; ++jj) {
                    if (cellflag(i,j+jj,k).isCovered()) {
                        break;
                    }
                    y_stencil_index++;
                }
            }


            const int prim_var_index = cons_comp_id - 1;
            amrex::Real face_value_y(zero);

            if (y_stencil_index==horizontal_upwind_count) {
                interp_prim_horizontal.ReconstructInY(i,j,k,prim_var_index,face_value_y,mean_ymom(i,j,k));
            } else {
                if (y_stencil_index==1) {
                    interp_prim_central2.ReconstructInY(i,j,k,prim_var_index,face_value_y,mean_ymom(i,j,k));
                } else if (y_stencil_index==2) {
                    interp_prim_upwind3.ReconstructInY(i,j,k,prim_var_index,face_value_y,mean_ymom(i,j,k));
                }
            }
            (face_flux_arr[1])(i,j,k,cons_comp_id) = mean_ymom(i,j,k) * face_value_y;
        }
        else
        {
            (face_flux_arr[1])(i,j,k,cons_comp_id) = zero;
        }
    });

    interp_prim_upwind3.SetUpwindFraction(vert_upwind_frac);

    amrex::ParallelFor(zbx, ncomp,[=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
    {
        const int cons_comp_id = icomp + n;

        if ( z_metric_arr(i,j,k) > zero )
        {

            int z_stencil_index = 0;

            if (mean_zmom(i,j,k)>zero)
            {
                for (int kk=0; kk<vertical_upwind_count; ++kk) {
                    if (cellflag(i,j,k-kk-1).isCovered()) {
                        break;
                    }
                    z_stencil_index++;
                }
            }
            else if (mean_zmom(i,j,k)<zero)
            {
                for (int kk=0; kk<vertical_upwind_count; ++kk) {
                    if (cellflag(i,j,k+kk).isCovered()) {
                        break;
                    }
                    z_stencil_index++;
                }
            }


            const int prim_var_index = cons_comp_id - 1;
            amrex::Real face_value_z(zero);

            if (z_stencil_index==vertical_upwind_count) {
                interp_prim_vertical.ReconstructInZ(i,j,k,prim_var_index,face_value_z,mean_zmom(i,j,k));
            } else {
                if (z_stencil_index==1) {
                    interp_prim_central2.ReconstructInZ(i,j,k,prim_var_index,face_value_z,mean_zmom(i,j,k));
                } else if (z_stencil_index==2) {
                    interp_prim_upwind3.ReconstructInZ(i,j,k,prim_var_index,face_value_z,mean_zmom(i,j,k));
                }
            }
            (face_flux_arr[2])(i,j,k,cons_comp_id) = mean_zmom(i,j,k) * face_value_z;
        }
        else
        {
            (face_flux_arr[2])(i,j,k,cons_comp_id) = zero;
        }
    });
}


template<typename Scheme_H>
void
CutCellScalarVertSource (const amrex::Box& bx,
                            const int& ncomp, const int& icomp,
                            const amrex::GpuArray<const amrex::Array4<amrex::Real>, AMREX_SPACEDIM> face_flux_arr,
                            const amrex::Array4<const amrex::Real>& cell_primitives,
                            const amrex::Array4<const amrex::Real>& mean_xmom,
                            const amrex::Array4<const amrex::Real>& mean_ymom,
                            const amrex::Array4<const amrex::Real>& mean_zmom,
                            const amrex::Array4<const amrex::EBCellFlag>& cellflag,
                            const amrex::Array4<const amrex::Real>& x_metric_arr,
                            const amrex::Array4<const amrex::Real>& y_metric_arr,
                            const amrex::Array4<const amrex::Real>& z_metric_arr,
                            const amrex::Real horiz_upwind_frac,
                            const amrex::Real vert_upwind_frac,
                            const AdvectionMethod vert_transport_kind)
{
    switch(vert_transport_kind) {
    case AdvectionMethod::Symmetric_2nd:
        CutCellScalarSourceWrapper<Scheme_H,CENTRAL2>(bx, ncomp, icomp,
                                                            face_flux_arr, cell_primitives,
                                                            mean_xmom, mean_ymom, mean_zmom,
                                                            cellflag, x_metric_arr, y_metric_arr, z_metric_arr,
                                                            horiz_upwind_frac, vert_upwind_frac);
        break;
    case AdvectionMethod::Upwind_Order3:
        CutCellScalarSourceWrapper<Scheme_H,BIASED3>(bx, ncomp, icomp,
                                                            face_flux_arr, cell_primitives,
                                                            mean_xmom, mean_ymom, mean_zmom,
                                                            cellflag, x_metric_arr, y_metric_arr, z_metric_arr,
                                                            horiz_upwind_frac, vert_upwind_frac);
        break;
    case AdvectionMethod::Central_Order4:
        CutCellScalarSourceWrapper<Scheme_H,CENTRAL4>(bx, ncomp, icomp,
                                                            face_flux_arr, cell_primitives,
                                                            mean_xmom, mean_ymom, mean_zmom,
                                                            cellflag, x_metric_arr, y_metric_arr, z_metric_arr,
                                                            horiz_upwind_frac, vert_upwind_frac);
        break;
    case AdvectionMethod::Upwind_Quintic:
        CutCellScalarSourceWrapper<Scheme_H,BIASED5>(bx, ncomp, icomp,
                                                            face_flux_arr, cell_primitives,
                                                            mean_xmom, mean_ymom, mean_zmom,
                                                            cellflag, x_metric_arr, y_metric_arr, z_metric_arr,
                                                            horiz_upwind_frac, vert_upwind_frac);
        break;
    case AdvectionMethod::Symmetric_6th:
        CutCellScalarSourceWrapper<Scheme_H,CENTRAL6>(bx, ncomp, icomp,
                                                            face_flux_arr, cell_primitives,
                                                            mean_xmom, mean_ymom, mean_zmom,
                                                            cellflag, x_metric_arr, y_metric_arr, z_metric_arr,
                                                            horiz_upwind_frac, vert_upwind_frac);
        break;
    default:
        AMREX_ASSERT_WITH_MESSAGE(false, "Unknown vertical advection scheme!");
    }
}
