#include <AtmSim_Diffusion.H>
#include "AtmSim_EddyViscosity.H"

using namespace amrex;

void
ComputeDeformationRate_EB (const MFIter& mfi,
                 Box bx_zone, Box xy_stress_box, Box xz_stress_box, Box yz_stress_box, Box domain,
                 const Array4<const Real>& u,
                 const Array4<const Real>& v,
                 const Array4<const Real>& w,
                 Array4<Real>& stress_xx,
                 Array4<Real>& stress_yy,
                 Array4<Real>& stress_zz,
                 Array4<Real>& shear_stress_12,
                 Array4<Real>& stress13_mf,
                 Array4<Real>& stress23_mf,
                 const GpuArray<Real, AMREX_SPACEDIM>& dxInv,
                 const BCRec* edge_rec_ptr,
                 const eb_& ebfact,
                 Array4<Real>& stress_xz_implicit, Array4<Real>& stress_yz_implicit)
{
    Box xy_face_domain = convert(domain, xy_stress_box.ixType());
    Box xz_face_domain = convert(domain, xz_stress_box.ixType());
    Box yz_face_domain = convert(domain, yz_stress_box.ixType());

    const auto& dom_lo = lbound(domain);
    const auto& dom_hi = ubound(domain);

    Array4<const EBCellFlag> u_cell_flags = (ebfact.get_xface_factory())->getMultiEBCellFlagFab()[mfi].const_array();
    Array4<const EBCellFlag> v_cell_flags = (ebfact.get_yface_factory())->getMultiEBCellFlagFab()[mfi].const_array();
    Array4<const EBCellFlag> w_cell_flags = (ebfact.fetch_w_face_factory())->getMultiEBCellFlagFab()[mfi].const_array();

    bool x_lo_v_dirichlet = ( (edge_rec_ptr[BoundaryFieldIds::y_vel_bc].lo(0) == AtmSimBCType::ext_dir)          ||
                      (edge_rec_ptr[BoundaryFieldIds::y_vel_bc].lo(0) == AtmSimBCType::ext_dir_flow_aware)   ||
                      (edge_rec_ptr[BoundaryFieldIds::y_vel_bc].lo(0) == AtmSimBCType::ext_dir_from_input) );
         x_lo_v_dirichlet = ( x_lo_v_dirichlet && (xy_stress_box.smallEnd(0) <= xy_face_domain.smallEnd(0)) && (xy_stress_box.bigEnd(0) >= xy_face_domain.smallEnd(0)) );

    bool x_hi_v_dirichlet = ( (edge_rec_ptr[BoundaryFieldIds::y_vel_bc].hi(0) == AtmSimBCType::ext_dir)          ||
                      (edge_rec_ptr[BoundaryFieldIds::y_vel_bc].hi(0) == AtmSimBCType::ext_dir_flow_aware)   ||
                      (edge_rec_ptr[BoundaryFieldIds::y_vel_bc].hi(0) == AtmSimBCType::ext_dir_from_input) );
         x_hi_v_dirichlet = ( x_hi_v_dirichlet && (xy_stress_box.smallEnd(0) <= xy_face_domain.bigEnd(0)) && (xy_stress_box.bigEnd(0) >= xy_face_domain.bigEnd(0)) );

    bool x_lo_w_dirichlet = ( (edge_rec_ptr[BoundaryFieldIds::z_vel_bc].lo(0) == AtmSimBCType::ext_dir)          ||
                      (edge_rec_ptr[BoundaryFieldIds::z_vel_bc].lo(0) == AtmSimBCType::ext_dir_flow_aware)   ||
                      (edge_rec_ptr[BoundaryFieldIds::z_vel_bc].lo(0) == AtmSimBCType::ext_dir_from_input) );
         x_lo_w_dirichlet = ( x_lo_w_dirichlet && (xz_stress_box.smallEnd(0) <= xz_face_domain.smallEnd(0)) && (xz_stress_box.bigEnd(0) >= xz_face_domain.smallEnd(0)) );

    bool x_hi_w_dirichlet = ( (edge_rec_ptr[BoundaryFieldIds::z_vel_bc].hi(0) == AtmSimBCType::ext_dir)          ||
                      (edge_rec_ptr[BoundaryFieldIds::z_vel_bc].hi(0) == AtmSimBCType::ext_dir_flow_aware)   ||
                      (edge_rec_ptr[BoundaryFieldIds::z_vel_bc].hi(0) == AtmSimBCType::ext_dir_from_input) );
         x_hi_w_dirichlet = ( x_hi_w_dirichlet && (xz_stress_box.smallEnd(0) <= xz_face_domain.bigEnd(0)) && (xz_stress_box.bigEnd(0) >= xz_face_domain.bigEnd(0)) );

    bool y_lo_u_dirichlet = ( (edge_rec_ptr[BoundaryFieldIds::x_vel_bc].lo(1) == AtmSimBCType::ext_dir)          ||
                      (edge_rec_ptr[BoundaryFieldIds::x_vel_bc].lo(1) == AtmSimBCType::ext_dir_flow_aware)   ||
                      (edge_rec_ptr[BoundaryFieldIds::x_vel_bc].lo(1) == AtmSimBCType::ext_dir_from_input) );
         y_lo_u_dirichlet = ( y_lo_u_dirichlet && (xy_stress_box.smallEnd(1) <= xy_face_domain.smallEnd(1)) && (xy_stress_box.bigEnd(1) >= xy_face_domain.smallEnd(1)) );

    bool y_hi_u_dirichlet = ( (edge_rec_ptr[BoundaryFieldIds::x_vel_bc].hi(1) == AtmSimBCType::ext_dir)          ||
                      (edge_rec_ptr[BoundaryFieldIds::x_vel_bc].hi(1) == AtmSimBCType::ext_dir_flow_aware)   ||
                      (edge_rec_ptr[BoundaryFieldIds::x_vel_bc].hi(1) == AtmSimBCType::ext_dir_from_input) );
         y_hi_u_dirichlet = ( y_hi_u_dirichlet && (xy_stress_box.smallEnd(1) <= xy_face_domain.bigEnd(1)) && (xy_stress_box.bigEnd(1) >= xy_face_domain.bigEnd(1)) );

    bool y_lo_w_dirichlet = ( (edge_rec_ptr[BoundaryFieldIds::z_vel_bc].lo(1) == AtmSimBCType::ext_dir)          ||
                      (edge_rec_ptr[BoundaryFieldIds::z_vel_bc].lo(1) == AtmSimBCType::ext_dir_flow_aware)   ||
                      (edge_rec_ptr[BoundaryFieldIds::z_vel_bc].lo(1) == AtmSimBCType::ext_dir_from_input) );
         y_lo_w_dirichlet = ( y_lo_w_dirichlet && (yz_stress_box.smallEnd(1) <= yz_face_domain.smallEnd(1)) && (yz_stress_box.bigEnd(1) >= yz_face_domain.smallEnd(1)) );

    bool y_hi_w_dirichlet = ( (edge_rec_ptr[BoundaryFieldIds::z_vel_bc].hi(1) == AtmSimBCType::ext_dir)          ||
                      (edge_rec_ptr[BoundaryFieldIds::z_vel_bc].hi(1) == AtmSimBCType::ext_dir_flow_aware)   ||
                      (edge_rec_ptr[BoundaryFieldIds::z_vel_bc].hi(1) == AtmSimBCType::ext_dir_from_input) );
         y_hi_w_dirichlet = ( y_hi_w_dirichlet && (yz_stress_box.smallEnd(1) <= yz_face_domain.bigEnd(1)) && (yz_stress_box.bigEnd(1) >= yz_face_domain.bigEnd(1)) );

    bool z_lo_u_dirichlet = ( (edge_rec_ptr[BoundaryFieldIds::x_vel_bc].lo(2) == AtmSimBCType::ext_dir)          ||
                      (edge_rec_ptr[BoundaryFieldIds::x_vel_bc].lo(2) == AtmSimBCType::ext_dir_from_input) );
         z_lo_u_dirichlet = ( z_lo_u_dirichlet && (xz_stress_box.smallEnd(2) == xz_face_domain.smallEnd(2)) );

    bool z_hi_u_dirichlet = ( (edge_rec_ptr[BoundaryFieldIds::x_vel_bc].hi(2) == AtmSimBCType::ext_dir)          ||
                      (edge_rec_ptr[BoundaryFieldIds::x_vel_bc].hi(2) == AtmSimBCType::ext_dir_from_input) );
         z_hi_u_dirichlet = ( z_hi_u_dirichlet && (xz_stress_box.bigEnd(2) == xz_face_domain.bigEnd(2)) );

    bool z_lo_v_dirichlet = ( (edge_rec_ptr[BoundaryFieldIds::y_vel_bc].lo(2) == AtmSimBCType::ext_dir)          ||
                      (edge_rec_ptr[BoundaryFieldIds::y_vel_bc].lo(2) == AtmSimBCType::ext_dir_from_input) );
         z_lo_v_dirichlet = ( z_lo_v_dirichlet && (yz_stress_box.smallEnd(2) == yz_face_domain.smallEnd(2)) );

    bool z_hi_v_dirichlet = ( (edge_rec_ptr[BoundaryFieldIds::y_vel_bc].hi(2) == AtmSimBCType::ext_dir)          ||
                      (edge_rec_ptr[BoundaryFieldIds::y_vel_bc].hi(2) == AtmSimBCType::ext_dir_from_input) );
         z_hi_v_dirichlet = ( z_hi_v_dirichlet && (yz_stress_box.bigEnd(2) == yz_face_domain.bigEnd(2)) );

    const Box xy_stress_box_init = xy_stress_box;
    const Box xz_stress_box_init = xz_stress_box;
    const Box yz_stress_box_init = yz_stress_box;

    if (z_lo_u_dirichlet) {
        Box xz_plane = xz_stress_box; xz_plane.setBig(2, xz_plane.smallEnd(2) );
        xz_stress_box.growLo(2,-1);

        ParallelFor(xz_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real u_grad_z = (-(Real(8.)/three) * u(i,j,k-1) + three * u(i,j,k) - third * u(i,j,k+1))*dxInv[2];
            stress13_mf(i,j,k) = half_value * ( u_grad_z
                                 + (w(i, j, k) - w(i-1, j, k))*dxInv[0] );

            if (stress_xz_implicit) stress_xz_implicit(i,j,k) = half_value * u_grad_z;
        });
    }
    if (z_hi_u_dirichlet) {
        Box xz_plane = xz_stress_box; xz_plane.setSmall(2, xz_plane.bigEnd(2) );
        xz_stress_box.growHi(2,-1);

        ParallelFor(xz_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real u_grad_z = -(-(Real(8.)/three) * u(i,j,k) + three * u(i,j,k-1) - third * u(i,j,k-2))*dxInv[2];
            stress13_mf(i,j,k) = half_value * ( u_grad_z
                                 +  (w(i, j, k) - w(i-1, j, k))*dxInv[0] );

            if (stress_xz_implicit) stress_xz_implicit(i,j,k) = half_value * u_grad_z;
        });
    }

    if (z_lo_v_dirichlet) {
        Box yz_plane = yz_stress_box; yz_plane.setBig(2, yz_plane.smallEnd(2) );
        yz_stress_box.growLo(2,-1);

        ParallelFor(yz_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real v_grad_z = (-(Real(8.)/three) * v(i,j,k-1) + three * v(i,j,k  ) - third * v(i,j,k+1))*dxInv[2];
            stress23_mf(i,j,k) = half_value * ( v_grad_z
                                 + (w(i, j, k) - w(i, j-1, k))*dxInv[1] );

            if (stress_yz_implicit) stress_yz_implicit(i,j,k) = half_value * v_grad_z;
        });
    }
    if (z_hi_v_dirichlet) {
        Box yz_plane = yz_stress_box; yz_plane.setSmall(2, yz_plane.bigEnd(2) );
        yz_stress_box.growHi(2,-1);

        ParallelFor(yz_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real v_grad_z = -(-(Real(8.)/three) * v(i,j,k  ) + three * v(i,j,k-1) - third * v(i,j,k-2))*dxInv[2];
            stress23_mf(i,j,k) = half_value * ( v_grad_z
                                 +  (w(i, j, k) - w(i, j-1, k))*dxInv[1] );

            if (stress_yz_implicit) stress_yz_implicit(i,j,k) = half_value * v_grad_z;
        });
    }

    ParallelFor(bx_zone, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {

        Real u_grad_x{zero};
        bool stencil_lo_x = (i-2 >= dom_lo.x);
        bool stencil_hi_x = (i+3 <= dom_hi.x+1);
        if (stencil_lo_x && u_cell_flags(i+1,j,k).isCovered() && u_cell_flags(i,j,k).isSingleValued()) {
            u_grad_x = ( two*u(i, j, k) - three*u(i-1, j, k) + u(i-2, j, k))*dxInv[0];
        } else if (stencil_hi_x && u_cell_flags(i,j,k).isCovered() && u_cell_flags(i+1,j,k).isSingleValued()) {
            u_grad_x = (- two*u(i+1, j, k) + three*u(i+2, j, k) - u(i+3, j, k))*dxInv[0];
        } else {
            u_grad_x = (u(i+1, j, k) - u(i, j, k))*dxInv[0];
        }

        Real v_grad_y{zero};
        bool stencil_lo_y = (j-2 >= dom_lo.y);
        bool stencil_hi_y = (j+3 <= dom_hi.y+1);
        if (stencil_lo_y && v_cell_flags(i,j+1,k).isCovered() && v_cell_flags(i,j,k).isSingleValued()) {
            v_grad_y = ( two*v(i, j, k) - three*v(i, j-1, k) + v(i, j-2, k))*dxInv[1];
        } else if (stencil_hi_y && v_cell_flags(i,j,k).isCovered() && v_cell_flags(i,j+1,k).isSingleValued()) {
            v_grad_y = (- two*v(i, j+1, k) + three*v(i, j+2, k) - v(i, j+3, k))*dxInv[1];
        } else {
            v_grad_y = (v(i, j+1, k) - v(i, j, k))*dxInv[1];
        }

        Real w_grad_z{zero};
        bool stencil_lo_z = (k-2 >= dom_lo.z);
        bool stencil_hi_z = (k+3 <= dom_hi.z+1);
        if (stencil_lo_z && w_cell_flags(i,j,k+1).isCovered() && w_cell_flags(i,j,k).isSingleValued()) {
            w_grad_z = ( two*w(i, j, k) - three*w(i, j, k-1) + w(i, j, k-2))*dxInv[2];
        } else if (stencil_hi_z && w_cell_flags(i,j,k).isCovered() && w_cell_flags(i,j,k+1).isSingleValued()) {
            w_grad_z = (- two*w(i, j, k+1) + three*w(i, j, k+2) - w(i, j, k+3))*dxInv[2];
        } else {
            w_grad_z = (w(i, j, k+1) - w(i, j, k))*dxInv[2];
        }

        stress_xx(i,j,k) = u_grad_x;
        stress_yy(i,j,k) = v_grad_y;
        stress_zz(i,j,k) = w_grad_z;
    });

    ParallelFor(xy_stress_box,xz_stress_box,yz_stress_box,
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {

        Real u_grad_y{zero};
        bool stencil_lo_y_du = (j-3 >= dom_lo.y);
        bool stencil_hi_y_du = (j+2 <= dom_hi.y);
        if (stencil_lo_y_du && u_cell_flags(i,j,k).isCovered() && u_cell_flags(i,j-1,k).isSingleValued()) {
            u_grad_y = ( two*u(i, j-1, k) - three*u(i, j-2, k) + u(i, j-3, k))*dxInv[1];
        } else if (stencil_hi_y_du && u_cell_flags(i,j-1,k).isCovered() && u_cell_flags(i,j,k).isSingleValued()) {
            u_grad_y = (- two*u(i, j, k) + three*u(i, j+1, k) - u(i, j+2, k))*dxInv[1];
        } else {
            u_grad_y = (u(i, j, k) - u(i, j-1, k))*dxInv[1];
        }

        Real v_grad_x{zero};
        bool stencil_lo_x_dv = (i-3 >= dom_lo.x);
        bool stencil_hi_x_dv = (i+2 <= dom_hi.x);
        if (stencil_lo_x_dv && v_cell_flags(i,j,k).isCovered() && v_cell_flags(i-1,j,k).isSingleValued()) {
            v_grad_x = ( two*v(i-1, j, k) - three*v(i-2, j, k) + v(i-3, j, k))*dxInv[0];
        } else if (stencil_hi_x_dv && v_cell_flags(i-1,j,k).isCovered() && v_cell_flags(i,j,k).isSingleValued()) {
            v_grad_x = (- two*v(i, j, k) + three*v(i+1, j, k) - v(i+2, j, k))*dxInv[0];
        } else {
            v_grad_x = (v(i, j, k) - v(i-1, j, k))*dxInv[0];
        }

        shear_stress_12(i,j,k) = half_value * ( u_grad_y + v_grad_x );
    },
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {

        Real u_grad_z{zero};
        bool stencil_lo_z_du = (k-3 >= dom_lo.z);
        bool stencil_hi_z_du = (k+2 <= dom_hi.z);
        if (stencil_lo_z_du && u_cell_flags(i,j,k).isCovered() && u_cell_flags(i,j,k-1).isSingleValued()) {
            u_grad_z = ( two*u(i, j, k-1) - three*u(i, j, k-2) + u(i, j, k-3))*dxInv[2];
        } else if (stencil_hi_z_du && u_cell_flags(i,j,k-1).isCovered() && u_cell_flags(i,j,k).isSingleValued()) {
            u_grad_z = (- two*u(i, j, k) + three*u(i, j, k+1) - u(i, j, k+2))*dxInv[2];
        } else {
            u_grad_z = (u(i, j, k) - u(i, j, k-1))*dxInv[2];
        }

        Real w_grad_x{zero};
        bool stencil_lo_x_dw = (i-3 >= dom_lo.x);
        bool stencil_hi_x_dw = (i+2 <= dom_hi.x);
        if (stencil_lo_x_dw && w_cell_flags(i,j,k).isCovered() && w_cell_flags(i-1,j,k).isSingleValued()) {
            w_grad_x = ( two*w(i-1, j, k) - three*w(i-2, j, k) + w(i-3, j, k))*dxInv[0];
        } else if (stencil_hi_x_dw && w_cell_flags(i-1,j,k).isCovered() && w_cell_flags(i,j,k).isSingleValued()) {
            w_grad_x = (- two*w(i, j, k) + three*w(i+1, j, k) - w(i+2, j, k))*dxInv[0];
        } else {
            w_grad_x = (w(i, j, k) - w(i-1, j, k))*dxInv[0];
        }

        stress13_mf(i,j,k) = half_value * ( u_grad_z + w_grad_x );

        if (stress_xz_implicit) stress_xz_implicit(i,j,k) = half_value * u_grad_z;
    },
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {

        Real v_grad_z{zero};
        bool stencil_lo_z_dv = (k-3 >= dom_lo.z);
        bool stencil_hi_z_dv = (k+2 <= dom_hi.z);
        if (stencil_lo_z_dv && v_cell_flags(i,j,k).isCovered() && v_cell_flags(i,j,k-1).isSingleValued()) {
            v_grad_z = ( two*v(i, j, k-1) - three*v(i, j, k-2) + v(i, j, k-3))*dxInv[2];
        } else if (stencil_hi_z_dv && v_cell_flags(i,j,k-1).isCovered() && v_cell_flags(i,j,k).isSingleValued()) {
            v_grad_z = (- two*v(i, j, k) + three*v(i, j, k+1) - v(i, j, k+2))*dxInv[2];
        } else {
            v_grad_z = (v(i, j, k) - v(i, j, k-1))*dxInv[2];
        }

        Real w_grad_y{zero};
        bool stencil_lo_y_dw = (j-3 >= dom_lo.y);
        bool stencil_hi_y_dw = (j+2 <= dom_hi.y);
        if (stencil_lo_y_dw && w_cell_flags(i,j,k).isCovered() && w_cell_flags(i,j-1,k).isSingleValued()) {
            w_grad_y = ( two*w(i, j-1, k) - three*w(i, j-2, k) + w(i, j-3, k))*dxInv[1];
        } else if (stencil_hi_y_dw && w_cell_flags(i,j-1,k).isCovered() && w_cell_flags(i,j,k).isSingleValued()) {
            w_grad_y = (- two*w(i, j, k) + three*w(i, j+1, k) - w(i, j+2, k))*dxInv[1];
        } else {
            w_grad_y = (w(i, j, k) - w(i, j-1, k))*dxInv[1];
        }


        stress23_mf(i,j,k) = half_value * ( v_grad_z + w_grad_y );

        if (stress_yz_implicit) stress_yz_implicit(i,j,k) = half_value * v_grad_z;
    });

    if (y_lo_u_dirichlet) {
        Box xy_plane = xy_stress_box_init; xy_plane.setSmall(1, xy_face_domain.smallEnd(1)); xy_plane.setBig(1, xy_face_domain.smallEnd(1));
        bool check_upwind_sign = (edge_rec_ptr[BoundaryFieldIds::x_vel_bc].lo(1) == AtmSimBCType::ext_dir_flow_aware) ? true : false;

        ParallelFor(xy_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            if (!check_upwind_sign || v(i,dom_lo.y,k) >= zero) {
                shear_stress_12(i,j,k) = half_value * ( (-(Real(8.)/three) * u(i,j-1,k) + three * u(i,j,k) - third * u(i,j+1,k))*dxInv[1]
                                     + (v(i, j, k) - v(i-1, j, k))*dxInv[0] );
            } else {
                shear_stress_12(i,j,k) = half_value * ( (u(i, j, k) - u(i, j-1, k))*dxInv[1]
                                     + (v(i, j, k) - v(i-1, j, k))*dxInv[0] );
            }
        });
    }
    if (y_hi_u_dirichlet) {
        Box xy_plane = xy_stress_box_init; xy_plane.setSmall(1, xy_face_domain.bigEnd(1)); xy_plane.setBig(1, xy_face_domain.bigEnd(1));
        bool check_upwind_sign = (edge_rec_ptr[BoundaryFieldIds::x_vel_bc].hi(1) == AtmSimBCType::ext_dir_flow_aware) ? true : false;

        ParallelFor(xy_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            if (!check_upwind_sign || v(i,dom_hi.y+1,k) <= zero) {
                shear_stress_12(i,j,k) = half_value * ( -(-(Real(8.)/three) * u(i,j,k) + three * u(i,j-1,k) - third * u(i,j-2,k))*dxInv[1]
                                      + (v(i, j, k) - v(i-1, j, k))*dxInv[0] );
            } else {
                shear_stress_12(i,j,k) = half_value * ( (u(i, j, k) - u(i, j-1, k))*dxInv[1]
                                     + (v(i, j, k) - v(i-1, j, k))*dxInv[0] );
            }
        });
    }

    if (y_lo_w_dirichlet) {
        Box yz_plane = yz_stress_box_init; yz_plane.setSmall(1, yz_face_domain.smallEnd(1)); yz_plane.setBig(1, yz_face_domain.smallEnd(1));
        bool check_upwind_sign = (edge_rec_ptr[BoundaryFieldIds::z_vel_bc].lo(1) == AtmSimBCType::ext_dir_flow_aware) ? true : false;

        ParallelFor(yz_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real v_grad_z = (v(i, j, k) - v(i, j, k-1))*dxInv[2];
            if (!check_upwind_sign || v(i,dom_lo.y,k) >= zero) {
                stress23_mf(i,j,k) = half_value * ( v_grad_z
                                     + (-(Real(8.)/three) * w(i,j-1,k) + three * w(i,j  ,k) - third * w(i,j+1,k))*dxInv[1] );
            } else {
                stress23_mf(i,j,k) = half_value * ( v_grad_z
                                     + (w(i, j, k) - w(i, j-1, k))*dxInv[1] );
            }

            if (stress_yz_implicit) stress_yz_implicit(i,j,k) = half_value * v_grad_z;
        });
    }
    if (y_hi_w_dirichlet) {
        Box yz_plane = yz_stress_box_init; yz_plane.setSmall(1, yz_face_domain.bigEnd(1)); yz_plane.setBig(1, yz_face_domain.bigEnd(1));
        bool check_upwind_sign = (edge_rec_ptr[BoundaryFieldIds::z_vel_bc].hi(1) == AtmSimBCType::ext_dir_flow_aware) ? true : false;

        ParallelFor(yz_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real v_grad_z = (v(i, j, k) - v(i, j, k-1))*dxInv[2];
            if (!check_upwind_sign || v(i,dom_hi.y+1,k) <= zero) {
                stress23_mf(i,j,k) = half_value * ( v_grad_z
                                     - (-(Real(8.)/three) * w(i,j  ,k) + three * w(i,j-1,k) - third * w(i,j-2,k))*dxInv[1] );
            } else {
                stress23_mf(i,j,k) = half_value * ( v_grad_z
                                     + (w(i, j, k) - w(i, j-1, k))*dxInv[1] );
            }

            if (stress_yz_implicit) stress_yz_implicit(i,j,k) = half_value * v_grad_z;
        });
    }

    if (x_lo_v_dirichlet) {
        Box xy_plane = xy_stress_box_init; xy_plane.setSmall(0, xy_face_domain.smallEnd(0)); xy_plane.setBig(0, xy_face_domain.smallEnd(0));
        bool check_upwind_sign = (edge_rec_ptr[BoundaryFieldIds::y_vel_bc].lo(0) == AtmSimBCType::ext_dir_flow_aware) ? true : false;

        ParallelFor(xy_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            if (!check_upwind_sign || u(dom_lo.x,j,k) >= zero) {
                shear_stress_12(i,j,k) = half_value * ( (u(i, j, k) - u(i, j-1, k))*dxInv[1]
                                     + (-(Real(8.)/three) * v(i-1,j,k) + three * v(i,j,k) - third * v(i+1,j,k))*dxInv[0] );
            } else {
                shear_stress_12(i,j,k) = half_value * ( (u(i, j, k) - u(i, j-1, k))*dxInv[1] +
                                       (v(i, j, k) - v(i-1, j, k))*dxInv[0] );
            }
        });
    }
    if (x_hi_v_dirichlet) {
        Box xy_plane = xy_stress_box_init; xy_plane.setSmall(0, xy_face_domain.bigEnd(0)); xy_plane.setBig(0, xy_face_domain.bigEnd(0));
        bool check_upwind_sign = (edge_rec_ptr[BoundaryFieldIds::y_vel_bc].hi(0) == AtmSimBCType::ext_dir_flow_aware) ? true : false;

        ParallelFor(xy_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            if (!check_upwind_sign || u(dom_hi.x+1,j,k) <= zero) {
                shear_stress_12(i,j,k) = half_value * ( (u(i, j, k) - u(i, j-1, k))*dxInv[1]
                                     - (-(Real(8.)/three) * v(i,j,k) + three * v(i-1,j,k) - third * v(i-2,j,k))*dxInv[0] );
            } else {
                shear_stress_12(i,j,k) = half_value * ( (u(i, j, k) - u(i, j-1, k))*dxInv[1] +
                                       (v(i, j, k) - v(i-1, j, k))*dxInv[0] );
            }
        });
    }

    if (x_lo_w_dirichlet) {
        Box xz_plane = xz_stress_box_init; xz_plane.setSmall(0, xz_face_domain.smallEnd(0)); xz_plane.setBig(0, xz_face_domain.smallEnd(0));
        bool check_upwind_sign = (edge_rec_ptr[BoundaryFieldIds::z_vel_bc].lo(0) == AtmSimBCType::ext_dir_flow_aware) ? true : false;

        ParallelFor(xz_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real u_grad_z = (u(i, j, k) - u(i, j, k-1))*dxInv[2];
            if (!check_upwind_sign || u(dom_lo.x,j,k) >= zero) {
                stress13_mf(i,j,k) = half_value * ( u_grad_z
                                     + (-(Real(8.)/three) * w(i-1,j,k) + three * w(i,j,k) - third * w(i+1,j,k))*dxInv[0] );
            } else {
                stress13_mf(i,j,k) = half_value * ( u_grad_z
                                     + (w(i, j, k) - w(i-1, j, k))*dxInv[0] );
            }

            if (stress_xz_implicit) stress_xz_implicit(i,j,k) = half_value * u_grad_z;
        });
    }
    if (x_hi_w_dirichlet) {
        Box xz_plane = xz_stress_box_init; xz_plane.setSmall(0, xz_face_domain.bigEnd(0)); xz_plane.setBig(0, xz_face_domain.bigEnd(0));
        bool check_upwind_sign = (edge_rec_ptr[BoundaryFieldIds::z_vel_bc].hi(0) == AtmSimBCType::ext_dir_flow_aware) ? true : false;

        ParallelFor(xz_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real u_grad_z = (u(i, j, k) - u(i, j, k-1))*dxInv[2];
            if (!check_upwind_sign || u(dom_hi.x+1,j,k) <= zero) {
                stress13_mf(i,j,k) = half_value * ( u_grad_z
                                     - (-(Real(8.)/three) * w(i,j,k) + three * w(i-1,j,k) - third * w(i-2,j,k))*dxInv[0] );
            } else {
                stress13_mf(i,j,k) = half_value * ( u_grad_z
                                     + (w(i, j, k) - w(i-1, j, k))*dxInv[0] );
            }

            if (stress_xz_implicit) stress_xz_implicit(i,j,k) = half_value * u_grad_z;
        });
    }
}

void
ComputeStressConstViscosity_EB (Box bx_zone, Box xy_stress_box, Box xz_stress_box, Box yz_stress_box, Real visc_eff,
                         const Array4<const Real>& cell_values,
                         const Array4<const Real>& dilatation_arr,
                         Array4<const Real>& vfrac,
                         Array4<Real>& stress_xx, Array4<Real>& stress_yy, Array4<Real>& stress_zz,
                         Array4<Real>& shear_stress_12, Array4<Real>& stress13_mf, Array4<Real>& stress23_mf,
                         Array4<Real>& stress_xz_implicit,
                         Array4<Real>& stress_yz_implicit)
{
    Real DivTraceCoef   = (one/three);


    if (cell_values)
    {
        ParallelFor(bx_zone, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (vfrac(i,j,k) > zero) {
                Real rho_visc  = cell_values(i, j, k, ConsDensity_comp) * visc_eff;
                stress_xx(i,j,k) = -rho_visc * ( stress_xx(i,j,k) - DivTraceCoef*dilatation_arr(i,j,k) );
                stress_yy(i,j,k) = -rho_visc * ( stress_yy(i,j,k) - DivTraceCoef*dilatation_arr(i,j,k) );
                stress_zz(i,j,k) = -rho_visc * ( stress_zz(i,j,k) - DivTraceCoef*dilatation_arr(i,j,k) );
            } else {
                stress_xx(i,j,k) = zero;
                stress_yy(i,j,k) = zero;
                stress_zz(i,j,k) = zero;
            }
        });

        ParallelFor(xy_stress_box,xz_stress_box,yz_stress_box,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real vol_frac_im1j = vfrac(i-1,j,k);
            Real vol_frac_ij = vfrac(i,j,k);
            Real vol_frac_im1jm1 = vfrac(i-1,j-1,k);
            Real vol_frac_ijm1 = vfrac(i,j-1,k);
            Real vol_sum = vol_frac_im1j + vol_frac_ij + vol_frac_im1jm1 + vol_frac_ijm1;
            Real rho_xy_mean = zero;
            if (vol_sum >= four) {
                rho_xy_mean = fourth*( cell_values(i-1, j  , k, ConsDensity_comp) + cell_values(i  , j  , k, ConsDensity_comp)
                                 + cell_values(i-1, j-1, k, ConsDensity_comp) + cell_values(i  , j-1, k, ConsDensity_comp) );
            } else if (vol_sum > zero) {
                rho_xy_mean = ( (vol_frac_im1j   > zero ? vol_frac_im1j   * cell_values(i-1, j  , k, ConsDensity_comp) : zero)
                          + (vol_frac_ij     > zero ? vol_frac_ij     * cell_values(i  , j  , k, ConsDensity_comp) : zero)
                          + (vol_frac_im1jm1 > zero ? vol_frac_im1jm1 * cell_values(i-1, j-1, k, ConsDensity_comp) : zero)
                          + (vol_frac_ijm1   > zero ? vol_frac_ijm1   * cell_values(i  , j-1, k, ConsDensity_comp) : zero) ) / vol_sum;
            }
            shear_stress_12(i,j,k) *= -rho_xy_mean * visc_eff;
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real vol_frac_im1jk = vfrac(i-1,j,k);
            Real vol_frac_ijk = vfrac(i,j,k);
            Real vol_frac_im1jkm1 = vfrac(i-1,j,k-1);
            Real vol_frac_ijkm1 = vfrac(i,j,k-1);
            Real vol_sum = vol_frac_im1jk + vol_frac_ijk + vol_frac_im1jkm1 + vol_frac_ijkm1;
            Real rho_xy_mean = zero;
            if (vol_sum >= four) {
                rho_xy_mean = fourth*( cell_values(i-1, j, k  , ConsDensity_comp) + cell_values(i  , j, k  , ConsDensity_comp)
                                 + cell_values(i-1, j, k-1, ConsDensity_comp) + cell_values(i  , j, k-1, ConsDensity_comp) );
            } else if (vol_sum > zero) {
                rho_xy_mean = ( (vol_frac_im1jk   > zero ? vol_frac_im1jk   * cell_values(i-1, j, k  , ConsDensity_comp) : zero)
                          + (vol_frac_ijk     > zero ? vol_frac_ijk     * cell_values(i  , j, k  , ConsDensity_comp) : zero)
                          + (vol_frac_im1jkm1 > zero ? vol_frac_im1jkm1 * cell_values(i-1, j, k-1, ConsDensity_comp) : zero)
                          + (vol_frac_ijkm1   > zero ? vol_frac_ijkm1   * cell_values(i  , j, k-1, ConsDensity_comp) : zero) ) / vol_sum;
            }
            stress13_mf(i,j,k) *= -rho_xy_mean * visc_eff;

            if (stress_xz_implicit) stress_xz_implicit(i,j,k) *= -rho_xy_mean * visc_eff;
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real vol_frac_ijm1k = vfrac(i,j-1,k);
            Real vol_frac_ijk = vfrac(i,j,k);
            Real vol_frac_ijm1km1 = vfrac(i,j-1,k-1);
            Real vol_frac_ijkm1 = vfrac(i,j,k-1);
            Real vol_sum = vol_frac_ijm1k + vol_frac_ijk + vol_frac_ijm1km1 + vol_frac_ijkm1;
            Real rho_xy_mean = zero;
            if (vol_sum >= four) {
                rho_xy_mean = fourth*( cell_values(i, j-1, k  , ConsDensity_comp) + cell_values(i, j  , k  , ConsDensity_comp)
                                 + cell_values(i, j-1, k-1, ConsDensity_comp) + cell_values(i, j  , k-1, ConsDensity_comp) );
            } else if (vol_sum > zero) {
                rho_xy_mean = ( (vol_frac_ijm1k   > zero ? vol_frac_ijm1k   * cell_values(i, j-1, k  , ConsDensity_comp) : zero)
                          + (vol_frac_ijk     > zero ? vol_frac_ijk     * cell_values(i, j  , k  , ConsDensity_comp) : zero)
                          + (vol_frac_ijm1km1 > zero ? vol_frac_ijm1km1 * cell_values(i, j-1, k-1, ConsDensity_comp) : zero)
                          + (vol_frac_ijkm1   > zero ? vol_frac_ijkm1   * cell_values(i, j  , k-1, ConsDensity_comp) : zero) ) / vol_sum;
            }
            stress23_mf(i,j,k) *= -rho_xy_mean * visc_eff;

            if (stress_yz_implicit) stress_yz_implicit(i,j,k) *= -rho_xy_mean * visc_eff;
        });
    }
    else
    {
        ParallelFor(bx_zone, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (vfrac(i,j,k) > zero) {
                stress_xx(i,j,k) = -visc_eff * ( stress_xx(i,j,k) - DivTraceCoef*dilatation_arr(i,j,k) );
                stress_yy(i,j,k) = -visc_eff * ( stress_yy(i,j,k) - DivTraceCoef*dilatation_arr(i,j,k) );
                stress_zz(i,j,k) = -visc_eff * ( stress_zz(i,j,k) - DivTraceCoef*dilatation_arr(i,j,k) );
            } else {
                stress_xx(i,j,k) = zero;
                stress_yy(i,j,k) = zero;
                stress_zz(i,j,k) = zero;
            }
        });

        ParallelFor(xy_stress_box,xz_stress_box,yz_stress_box,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            shear_stress_12(i,j,k) *= -visc_eff;
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            stress13_mf(i,j,k) *= -visc_eff;

            if (stress_xz_implicit) stress_xz_implicit(i,j,k) *= -visc_eff;
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            stress23_mf(i,j,k) *= -visc_eff;

            if (stress_yz_implicit) stress_yz_implicit(i,j,k) *= -visc_eff;
        });
    }
}

void
ComputeStressVariableViscosity_EB (Box bx_zone, Box xy_stress_box, Box xz_stress_box, Box yz_stress_box, Real visc_eff,
                         const Array4<const Real>& visc_turb,
                         const Array4<const Real>& cell_values,
                         const Array4<const Real>& dilatation_arr,
                         Array4<const Real>& vfrac,
                         Array4<Real>& stress_xx, Array4<Real>& stress_yy, Array4<Real>& stress_zz,
                         Array4<Real>& shear_stress_12, Array4<Real>& stress13_mf, Array4<Real>& stress23_mf,
                         Array4<Real>& stress_xz_implicit,
                         Array4<Real>& stress_yz_implicit)
{
    Real DivTraceCoef = (one/three);


    if (cell_values)
    {
        ParallelFor(bx_zone, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            if (vfrac(i,j,k) > zero) {
                Real rho_visc = cell_values(i, j, k, ConsDensity_comp) * visc_eff;
                Real visc_xx = rho_visc + two * visc_turb(i, j, k, EddyCoeffIds::Viscosity_h);
                Real visc_yy = visc_xx;
                Real visc_zz = rho_visc + two * visc_turb(i, j, k, EddyCoeffIds::Viscosity_v);
                stress_xx(i,j,k) = -visc_xx * ( stress_xx(i,j,k) - DivTraceCoef*dilatation_arr(i,j,k) );
                stress_yy(i,j,k) = -visc_yy * ( stress_yy(i,j,k) - DivTraceCoef*dilatation_arr(i,j,k) );
                stress_zz(i,j,k) = -visc_zz * ( stress_zz(i,j,k) - DivTraceCoef*dilatation_arr(i,j,k) );
            } else {
                stress_xx(i,j,k) = zero;
                stress_yy(i,j,k) = zero;
                stress_zz(i,j,k) = zero;
            }
        });

        ParallelFor(xy_stress_box,xz_stress_box,yz_stress_box,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real vol_frac_im1j = vfrac(i-1,j,k);
            Real vol_frac_ij = vfrac(i,j,k);
            Real vol_frac_im1jm1 = vfrac(i-1,j-1,k);
            Real vol_frac_ijm1 = vfrac(i,j-1,k);
            Real vol_sum = vol_frac_im1j + vol_frac_ij + vol_frac_im1jm1 + vol_frac_ijm1;
            Real rho_xy_mean = zero, visc_bar = zero;
            if (vol_sum >= four) {
                rho_xy_mean = fourth*( cell_values(i-1, j  , k, ConsDensity_comp) + cell_values(i  , j  , k, ConsDensity_comp)
                                 + cell_values(i-1, j-1, k, ConsDensity_comp) + cell_values(i  , j-1, k, ConsDensity_comp) );
                visc_bar  = fourth*( visc_turb(i-1, j  , k, EddyCoeffIds::Viscosity_h) + visc_turb(i  , j  , k, EddyCoeffIds::Viscosity_h)
                                 + visc_turb(i-1, j-1, k, EddyCoeffIds::Viscosity_h) + visc_turb(i  , j-1, k, EddyCoeffIds::Viscosity_h) );
            } else if (vol_sum > zero) {
                rho_xy_mean = ( (vol_frac_im1j   > zero ? vol_frac_im1j   * cell_values(i-1, j  , k, ConsDensity_comp) : zero)
                          + (vol_frac_ij     > zero ? vol_frac_ij     * cell_values(i  , j  , k, ConsDensity_comp) : zero)
                          + (vol_frac_im1jm1 > zero ? vol_frac_im1jm1 * cell_values(i-1, j-1, k, ConsDensity_comp) : zero)
                          + (vol_frac_ijm1   > zero ? vol_frac_ijm1   * cell_values(i  , j-1, k, ConsDensity_comp) : zero) ) / vol_sum;
                visc_bar  = ( (vol_frac_im1j   > zero ? vol_frac_im1j   * visc_turb(i-1, j  , k, EddyCoeffIds::Viscosity_h) : zero)
                          + (vol_frac_ij     > zero ? vol_frac_ij     * visc_turb(i  , j  , k, EddyCoeffIds::Viscosity_h) : zero)
                          + (vol_frac_im1jm1 > zero ? vol_frac_im1jm1 * visc_turb(i-1, j-1, k, EddyCoeffIds::Viscosity_h) : zero)
                          + (vol_frac_ijm1   > zero ? vol_frac_ijm1   * visc_turb(i  , j-1, k, EddyCoeffIds::Viscosity_h) : zero) ) / vol_sum;
            }
            Real visc_xy = rho_xy_mean*visc_eff + two*visc_bar;
            shear_stress_12(i,j,k) *= -visc_xy;
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real vol_frac_im1jk = vfrac(i-1,j,k);
            Real vol_frac_ijk = vfrac(i,j,k);
            Real vol_frac_im1jkm1 = vfrac(i-1,j,k-1);
            Real vol_frac_ijkm1 = vfrac(i,j,k-1);
            Real vol_sum = vol_frac_im1jk + vol_frac_ijk + vol_frac_im1jkm1 + vol_frac_ijkm1;
            Real rho_xy_mean = zero, visc_bar = zero;
            if (vol_sum >= four) {
                rho_xy_mean = fourth*( cell_values(i-1, j, k  , ConsDensity_comp) + cell_values(i  , j, k  , ConsDensity_comp)
                                 + cell_values(i-1, j, k-1, ConsDensity_comp) + cell_values(i  , j, k-1, ConsDensity_comp) );
                visc_bar  = fourth*( visc_turb(i-1, j, k  , EddyCoeffIds::Viscosity_v) + visc_turb(i  , j, k  , EddyCoeffIds::Viscosity_v)
                                 + visc_turb(i-1, j, k-1, EddyCoeffIds::Viscosity_v) + visc_turb(i  , j, k-1, EddyCoeffIds::Viscosity_v) );
            } else if (vol_sum > zero) {
                rho_xy_mean = ( (vol_frac_im1jk   > zero ? vol_frac_im1jk   * cell_values(i-1, j, k  , ConsDensity_comp) : zero)
                          + (vol_frac_ijk     > zero ? vol_frac_ijk     * cell_values(i  , j, k  , ConsDensity_comp) : zero)
                          + (vol_frac_im1jkm1 > zero ? vol_frac_im1jkm1 * cell_values(i-1, j, k-1, ConsDensity_comp) : zero)
                          + (vol_frac_ijkm1   > zero ? vol_frac_ijkm1   * cell_values(i  , j, k-1, ConsDensity_comp) : zero) ) / vol_sum;
                visc_bar  = ( (vol_frac_im1jk   > zero ? vol_frac_im1jk   * visc_turb(i-1, j, k  , EddyCoeffIds::Viscosity_v) : zero)
                          + (vol_frac_ijk     > zero ? vol_frac_ijk     * visc_turb(i  , j, k  , EddyCoeffIds::Viscosity_v) : zero)
                          + (vol_frac_im1jkm1 > zero ? vol_frac_im1jkm1 * visc_turb(i-1, j, k-1, EddyCoeffIds::Viscosity_v) : zero)
                          + (vol_frac_ijkm1   > zero ? vol_frac_ijkm1   * visc_turb(i  , j, k-1, EddyCoeffIds::Viscosity_v) : zero) ) / vol_sum;
            }
            Real visc_xz = rho_xy_mean*visc_eff + two*visc_bar;
            stress13_mf(i,j,k) *= -visc_xz;
            if (stress_xz_implicit) stress_xz_implicit(i,j,k) *= -visc_xz;
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real vol_frac_ijm1k = vfrac(i,j-1,k);
            Real vol_frac_ijk = vfrac(i,j,k);
            Real vol_frac_ijm1km1 = vfrac(i,j-1,k-1);
            Real vol_frac_ijkm1 = vfrac(i,j,k-1);
            Real vol_sum = vol_frac_ijm1k + vol_frac_ijk + vol_frac_ijm1km1 + vol_frac_ijkm1;
            Real rho_xy_mean = zero, visc_bar = zero;
            if (vol_sum >= four) {
                rho_xy_mean = fourth*( cell_values(i, j-1, k  , ConsDensity_comp) + cell_values(i, j  , k  , ConsDensity_comp)
                                 + cell_values(i, j-1, k-1, ConsDensity_comp) + cell_values(i, j  , k-1, ConsDensity_comp) );
                visc_bar  = fourth*( visc_turb(i, j-1, k  , EddyCoeffIds::Viscosity_v) + visc_turb(i, j  , k  , EddyCoeffIds::Viscosity_v)
                                 + visc_turb(i, j-1, k-1, EddyCoeffIds::Viscosity_v) + visc_turb(i, j  , k-1, EddyCoeffIds::Viscosity_v) );
            } else if (vol_sum > zero) {
                rho_xy_mean = ( (vol_frac_ijm1k   > zero ? vol_frac_ijm1k   * cell_values(i, j-1, k  , ConsDensity_comp) : zero)
                          + (vol_frac_ijk     > zero ? vol_frac_ijk     * cell_values(i, j  , k  , ConsDensity_comp) : zero)
                          + (vol_frac_ijm1km1 > zero ? vol_frac_ijm1km1 * cell_values(i, j-1, k-1, ConsDensity_comp) : zero)
                          + (vol_frac_ijkm1   > zero ? vol_frac_ijkm1   * cell_values(i, j  , k-1, ConsDensity_comp) : zero) ) / vol_sum;
                visc_bar  = ( (vol_frac_ijm1k   > zero ? vol_frac_ijm1k   * visc_turb(i, j-1, k  , EddyCoeffIds::Viscosity_v) : zero)
                          + (vol_frac_ijk     > zero ? vol_frac_ijk     * visc_turb(i, j  , k  , EddyCoeffIds::Viscosity_v) : zero)
                          + (vol_frac_ijm1km1 > zero ? vol_frac_ijm1km1 * visc_turb(i, j-1, k-1, EddyCoeffIds::Viscosity_v) : zero)
                          + (vol_frac_ijkm1   > zero ? vol_frac_ijkm1   * visc_turb(i, j  , k-1, EddyCoeffIds::Viscosity_v) : zero) ) / vol_sum;
            }
            Real visc_yz = rho_xy_mean*visc_eff + two*visc_bar;
            stress23_mf(i,j,k) *= -visc_yz;
            if (stress_yz_implicit) stress_yz_implicit(i,j,k) *= -visc_yz;
        });
    }
    else
    {
        ParallelFor(bx_zone, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            if (vfrac(i,j,k) > zero) {
                Real visc_xx = visc_eff + two * visc_turb(i, j, k, EddyCoeffIds::Viscosity_h);
                Real visc_yy = visc_xx;
                Real visc_zz = visc_eff + two * visc_turb(i, j, k, EddyCoeffIds::Viscosity_v);
                stress_xx(i,j,k) = -visc_xx * ( stress_xx(i,j,k) - DivTraceCoef*dilatation_arr(i,j,k) );
                stress_yy(i,j,k) = -visc_yy * ( stress_yy(i,j,k) - DivTraceCoef*dilatation_arr(i,j,k) );
                stress_zz(i,j,k) = -visc_zz * ( stress_zz(i,j,k) - DivTraceCoef*dilatation_arr(i,j,k) );
            } else {
                stress_xx(i,j,k) = zero;
                stress_yy(i,j,k) = zero;
                stress_zz(i,j,k) = zero;
            }
        });

        ParallelFor(xy_stress_box,xz_stress_box,yz_stress_box,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real vol_frac_im1j = vfrac(i-1,j,k);
            Real vol_frac_ij = vfrac(i,j,k);
            Real vol_frac_im1jm1 = vfrac(i-1,j-1,k);
            Real vol_frac_ijm1 = vfrac(i,j-1,k);
            Real vol_sum = vol_frac_im1j + vol_frac_ij + vol_frac_im1jm1 + vol_frac_ijm1;
            Real visc_bar = zero;
            if (vol_sum >= four) {
                visc_bar = fourth*( visc_turb(i-1, j  , k, EddyCoeffIds::Viscosity_h) + visc_turb(i  , j  , k, EddyCoeffIds::Viscosity_h)
                                + visc_turb(i-1, j-1, k, EddyCoeffIds::Viscosity_h) + visc_turb(i  , j-1, k, EddyCoeffIds::Viscosity_h) );
            } else if (vol_sum > zero) {
                visc_bar = ( (vol_frac_im1j   > zero ? vol_frac_im1j   * visc_turb(i-1, j  , k, EddyCoeffIds::Viscosity_h) : zero)
                         + (vol_frac_ij     > zero ? vol_frac_ij     * visc_turb(i  , j  , k, EddyCoeffIds::Viscosity_h) : zero)
                         + (vol_frac_im1jm1 > zero ? vol_frac_im1jm1 * visc_turb(i-1, j-1, k, EddyCoeffIds::Viscosity_h) : zero)
                         + (vol_frac_ijm1   > zero ? vol_frac_ijm1   * visc_turb(i  , j-1, k, EddyCoeffIds::Viscosity_h) : zero) ) / vol_sum;
            }
            Real visc_xy = visc_eff + two*visc_bar;
            shear_stress_12(i,j,k) *= -visc_xy;
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real vol_frac_im1jk = vfrac(i-1,j,k);
            Real vol_frac_ijk = vfrac(i,j,k);
            Real vol_frac_im1jkm1 = vfrac(i-1,j,k-1);
            Real vol_frac_ijkm1 = vfrac(i,j,k-1);
            Real vol_sum = vol_frac_im1jk + vol_frac_ijk + vol_frac_im1jkm1 + vol_frac_ijkm1;
            Real visc_bar = zero;
            if (vol_sum >= four) {
                visc_bar = fourth*( visc_turb(i-1, j, k  , EddyCoeffIds::Viscosity_v) + visc_turb(i  , j, k  , EddyCoeffIds::Viscosity_v)
                                + visc_turb(i-1, j, k-1, EddyCoeffIds::Viscosity_v) + visc_turb(i  , j, k-1, EddyCoeffIds::Viscosity_v) );
            } else if (vol_sum > zero) {
                visc_bar = ( (vol_frac_im1jk   > zero ? vol_frac_im1jk   * visc_turb(i-1, j, k  , EddyCoeffIds::Viscosity_v) : zero)
                         + (vol_frac_ijk     > zero ? vol_frac_ijk     * visc_turb(i  , j, k  , EddyCoeffIds::Viscosity_v) : zero)
                         + (vol_frac_im1jkm1 > zero ? vol_frac_im1jkm1 * visc_turb(i-1, j, k-1, EddyCoeffIds::Viscosity_v) : zero)
                         + (vol_frac_ijkm1   > zero ? vol_frac_ijkm1   * visc_turb(i  , j, k-1, EddyCoeffIds::Viscosity_v) : zero) ) / vol_sum;
            }
            Real visc_xz = visc_eff + two*visc_bar;
            stress13_mf(i,j,k) *= -visc_xz;
            if (stress_xz_implicit) stress_xz_implicit(i,j,k) *= -visc_xz;
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real vol_frac_ijm1k = vfrac(i,j-1,k);
            Real vol_frac_ijk = vfrac(i,j,k);
            Real vol_frac_ijm1km1 = vfrac(i,j-1,k-1);
            Real vol_frac_ijkm1 = vfrac(i,j,k-1);
            Real vol_sum = vol_frac_ijm1k + vol_frac_ijk + vol_frac_ijm1km1 + vol_frac_ijkm1;
            Real visc_bar = zero;
            if (vol_sum >= four) {
                visc_bar = fourth*( visc_turb(i, j-1, k  , EddyCoeffIds::Viscosity_v) + visc_turb(i, j  , k  , EddyCoeffIds::Viscosity_v)
                                + visc_turb(i, j-1, k-1, EddyCoeffIds::Viscosity_v) + visc_turb(i, j  , k-1, EddyCoeffIds::Viscosity_v) );
            } else if (vol_sum > zero) {
                visc_bar = ( (vol_frac_ijm1k   > zero ? vol_frac_ijm1k   * visc_turb(i, j-1, k  , EddyCoeffIds::Viscosity_v) : zero)
                         + (vol_frac_ijk     > zero ? vol_frac_ijk     * visc_turb(i, j  , k  , EddyCoeffIds::Viscosity_v) : zero)
                         + (vol_frac_ijm1km1 > zero ? vol_frac_ijm1km1 * visc_turb(i, j-1, k-1, EddyCoeffIds::Viscosity_v) : zero)
                         + (vol_frac_ijkm1   > zero ? vol_frac_ijkm1   * visc_turb(i, j  , k-1, EddyCoeffIds::Viscosity_v) : zero) ) / vol_sum;
            }
            Real visc_yz = visc_eff + two*visc_bar;
            stress23_mf(i,j,k) *= -visc_yz;
            if (stress_yz_implicit) stress_yz_implicit(i,j,k) *= -visc_yz;
        });
    }
}
