#include <AtmSim_Diffusion.H>
#include "AtmSim_EddyViscosity.H"
#include <ATMSIM_TerrainGeometry.H>
#include <AMReX_TableData.H>

using namespace amrex;

void
ComputeDeformationRate_N (Box bx_zone, Box xy_stress_box, Box xz_stress_box, Box yz_stress_box, Box domain,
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
                 const Array4<const Real>& mf_scale_x,
                 const Array4<const Real>& mapfac_ux,
                 const Array4<const Real>& mf_v_xface,
                 const Array4<const Real>& mf_scale_y,
                 const Array4<const Real>& mf_u_yface,
                 const Array4<const Real>& mapfac_vy,
                 const BCRec* edge_rec_ptr,
                 Array4<Real>& stress_xz_implicit, Array4<Real>& stress_yz_implicit)
{
    Box xy_face_domain = convert(domain, xy_stress_box.ixType());
    Box xz_face_domain = convert(domain, xz_stress_box.ixType());
    Box yz_face_domain = convert(domain, yz_stress_box.ixType());

    const auto& dom_lo = lbound(domain);
    const auto& dom_hi = ubound(domain);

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
            Real mfx = mapfac_ux(i,j,0);

            Real u_grad_z = (-eight_over_three * u(i,j,k-1) + three * u(i,j,k) - third * u(i,j,k+1))*dxInv[2];
            stress13_mf(i,j,k) = half_value * ( u_grad_z
                                 + (w(i, j, k) - w(i-1, j, k))*dxInv[0]*mfx );

            if (stress_xz_implicit) stress_xz_implicit(i,j,k) = half_value * u_grad_z;
        });
    }
    if (z_hi_u_dirichlet) {
        Box xz_plane = xz_stress_box; xz_plane.setSmall(2, xz_plane.bigEnd(2) );
        xz_stress_box.growHi(2,-1);

        ParallelFor(xz_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real mfx = mapfac_ux(i,j,0);

            Real u_grad_z = -(-eight_over_three * u(i,j,k) + three * u(i,j,k-1) - third * u(i,j,k-2))*dxInv[2];
            stress13_mf(i,j,k) = half_value * ( u_grad_z
                                 +  (w(i, j, k) - w(i-1, j, k))*dxInv[0]*mfx );

            if (stress_xz_implicit) stress_xz_implicit(i,j,k) = half_value * u_grad_z;
        });
    }

    if (z_lo_v_dirichlet) {
        Box yz_plane = yz_stress_box; yz_plane.setBig(2, yz_plane.smallEnd(2) );
        yz_stress_box.growLo(2,-1);

        ParallelFor(yz_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real mfy = mapfac_vy(i,j,0);

            Real v_grad_z = (-eight_over_three * v(i,j,k-1) + three * v(i,j,k  ) - third * v(i,j,k+1))*dxInv[2];
            stress23_mf(i,j,k) = half_value * ( v_grad_z
                                 + (w(i, j, k) - w(i, j-1, k))*dxInv[1]*mfy );

            if (stress_yz_implicit) stress_yz_implicit(i,j,k) = half_value * v_grad_z;
        });
    }
    if (z_hi_v_dirichlet) {
        Box yz_plane = yz_stress_box; yz_plane.setSmall(2, yz_plane.bigEnd(2) );
        yz_stress_box.growHi(2,-1);

        ParallelFor(yz_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real mfy = mapfac_vy(i,j,0);

            Real v_grad_z = -(-eight_over_three * v(i,j,k  ) + three * v(i,j,k-1) - third * v(i,j,k-2))*dxInv[2];
            stress23_mf(i,j,k) = half_value * ( v_grad_z
                                 +  (w(i, j, k) - w(i, j-1, k))*dxInv[1]*mfy );

            if (stress_yz_implicit) stress_yz_implicit(i,j,k) = half_value * v_grad_z;
        });
    }

    ParallelFor(bx_zone, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
        Real mfx = mf_scale_x(i,j,0);
        Real mfy = mf_scale_y(i,j,0);
        stress_xx(i,j,k) = (u(i+1, j  , k  ) - u(i, j, k))*dxInv[0]*mfx;
        stress_yy(i,j,k) = (v(i  , j+1, k  ) - v(i, j, k))*dxInv[1]*mfy;
        stress_zz(i,j,k) = (w(i  , j  , k+1) - w(i, j, k))*dxInv[2];
    });

    ParallelFor(xy_stress_box,xz_stress_box,yz_stress_box,
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
        Real mfy = half_value * (mf_u_yface(i,j,0) + mf_u_yface(i  ,j-1,0));
        Real mfx = half_value * (mf_v_xface(i,j,0) + mf_v_xface(i-1,j  ,0));
        shear_stress_12(i,j,k) = half_value * ( (u(i, j, k) - u(i, j-1, k))*dxInv[1]*mfy
                             + (v(i, j, k) - v(i-1, j, k))*dxInv[0]*mfx );
    },
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
        Real mfx = mapfac_ux(i,j,0);

        Real u_grad_z = (u(i, j, k) - u(i, j, k-1))*dxInv[2];
        stress13_mf(i,j,k) = half_value * ( u_grad_z
                             + (w(i, j, k) - w(i-1, j, k))*dxInv[0]*mfx );

        if (stress_xz_implicit) stress_xz_implicit(i,j,k) = half_value * u_grad_z;
    },
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
        Real mfy = mapfac_vy(i,j,0);

        Real v_grad_z = (v(i, j, k) - v(i, j, k-1))*dxInv[2];
        stress23_mf(i,j,k) = half_value * ( v_grad_z
                             + (w(i, j, k) - w(i, j-1, k))*dxInv[1]*mfy );

        if (stress_yz_implicit) stress_yz_implicit(i,j,k) = half_value * v_grad_z;
    });

    if (y_lo_u_dirichlet) {
        Box xy_plane = xy_stress_box_init; xy_plane.setSmall(1, xy_face_domain.smallEnd(1)); xy_plane.setBig(1, xy_face_domain.smallEnd(1));
        bool check_upwind_sign = (edge_rec_ptr[BoundaryFieldIds::x_vel_bc].lo(1) == AtmSimBCType::ext_dir_flow_aware) ? true : false;

        ParallelFor(xy_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real mfy = half_value * (mf_u_yface(i,j,0) + mf_u_yface(i  ,j-1,0));
            Real mfx = half_value * (mf_v_xface(i,j,0) + mf_v_xface(i-1,j  ,0));
            if (!check_upwind_sign || v(i,dom_lo.y,k) >= zero) {
                shear_stress_12(i,j,k) = half_value * ( (-eight_over_three * u(i,j-1,k) + three * u(i,j,k) - third * u(i,j+1,k))*dxInv[1]*mfy
                                     + (v(i, j, k) - v(i-1, j, k))*dxInv[0]*mfx );
            } else {
                shear_stress_12(i,j,k) = half_value * ( (u(i, j, k) - u(i, j-1, k))*dxInv[1]*mfy
                                     + (v(i, j, k) - v(i-1, j, k))*dxInv[0]*mfx );
            }
        });
    }
    if (y_hi_u_dirichlet) {
        Box xy_plane = xy_stress_box_init; xy_plane.setSmall(1, xy_face_domain.bigEnd(1)); xy_plane.setBig(1, xy_face_domain.bigEnd(1));
        bool check_upwind_sign = (edge_rec_ptr[BoundaryFieldIds::x_vel_bc].hi(1) == AtmSimBCType::ext_dir_flow_aware) ? true : false;

        ParallelFor(xy_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real mfy = half_value * (mf_u_yface(i,j,0) + mf_u_yface(i  ,j-1,0));
            Real mfx = half_value * (mf_v_xface(i,j,0) + mf_v_xface(i-1,j  ,0));
            if (!check_upwind_sign || v(i,dom_hi.y+1,k) <= zero) {
                shear_stress_12(i,j,k) = half_value * ( -(-eight_over_three * u(i,j,k) + three * u(i,j-1,k) - third * u(i,j-2,k))*dxInv[1]*mfy
                                      + (v(i, j, k) - v(i-1, j, k))*dxInv[0]*mfx );
            } else {
                shear_stress_12(i,j,k) = half_value * ( (u(i, j, k) - u(i, j-1, k))*dxInv[1]*mfy
                                     + (v(i, j, k) - v(i-1, j, k))*dxInv[0]*mfx );
            }
        });
    }

    if (y_lo_w_dirichlet) {
        Box yz_plane = yz_stress_box_init; yz_plane.setSmall(1, yz_face_domain.smallEnd(1)); yz_plane.setBig(1, yz_face_domain.smallEnd(1));
        bool check_upwind_sign = (edge_rec_ptr[BoundaryFieldIds::z_vel_bc].lo(1) == AtmSimBCType::ext_dir_flow_aware) ? true : false;

        ParallelFor(yz_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real mfy = mapfac_vy(i,j,0);

            Real v_grad_z = (v(i, j, k) - v(i, j, k-1))*dxInv[2];
            if (!check_upwind_sign || v(i,dom_lo.y,k) >= zero) {
                stress23_mf(i,j,k) = half_value * ( v_grad_z
                                     + (-eight_over_three * w(i,j-1,k) + three * w(i,j  ,k) - third * w(i,j+1,k))*dxInv[1]*mfy );
            } else {
                stress23_mf(i,j,k) = half_value * ( v_grad_z
                                     + (w(i, j, k) - w(i, j-1, k))*dxInv[1]*mfy );
            }

            if (stress_yz_implicit) stress_yz_implicit(i,j,k) = half_value * v_grad_z;
        });
    }
    if (y_hi_w_dirichlet) {
        Box yz_plane = yz_stress_box_init; yz_plane.setSmall(1, yz_face_domain.bigEnd(1)); yz_plane.setBig(1, yz_face_domain.bigEnd(1));
        bool check_upwind_sign = (edge_rec_ptr[BoundaryFieldIds::z_vel_bc].hi(1) == AtmSimBCType::ext_dir_flow_aware) ? true : false;

        ParallelFor(yz_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real mfy = mapfac_vy(i,j,0);

            Real v_grad_z = (v(i, j, k) - v(i, j, k-1))*dxInv[2];
            if (!check_upwind_sign || v(i,dom_hi.y+1,k) <= zero) {
                stress23_mf(i,j,k) = half_value * ( v_grad_z
                                     - (-eight_over_three * w(i,j  ,k) + three * w(i,j-1,k) - third * w(i,j-2,k))*dxInv[1]*mfy );
            } else {
                stress23_mf(i,j,k) = half_value * ( v_grad_z
                                     + (w(i, j, k) - w(i, j-1, k))*dxInv[1]*mfy );
            }

            if (stress_yz_implicit) stress_yz_implicit(i,j,k) = half_value * v_grad_z;
        });
    }

    if (x_lo_v_dirichlet) {
        Box xy_plane = xy_stress_box_init; xy_plane.setSmall(0, xy_face_domain.smallEnd(0)); xy_plane.setBig(0, xy_face_domain.smallEnd(0));
        bool check_upwind_sign = (edge_rec_ptr[BoundaryFieldIds::y_vel_bc].lo(0) == AtmSimBCType::ext_dir_flow_aware) ? true : false;

        ParallelFor(xy_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real mfy = half_value * (mf_u_yface(i,j,0) + mf_u_yface(i  ,j-1,0));
            Real mfx = half_value * (mf_v_xface(i,j,0) + mf_v_xface(i-1,j  ,0));
            if (!check_upwind_sign || u(dom_lo.x,j,k) >= zero) {
                shear_stress_12(i,j,k) = half_value * ( (u(i, j, k) - u(i, j-1, k))*dxInv[1]*mfy
                                     + (-eight_over_three * v(i-1,j,k) + three * v(i,j,k) - third * v(i+1,j,k))*dxInv[0]*mfx );
            } else {
                shear_stress_12(i,j,k) = half_value * ( (u(i, j, k) - u(i, j-1, k))*dxInv[1]*mfy +
                                       (v(i, j, k) - v(i-1, j, k))*dxInv[0]*mfx );
            }
        });
    }
    if (x_hi_v_dirichlet) {
        Box xy_plane = xy_stress_box_init; xy_plane.setSmall(0, xy_face_domain.bigEnd(0)); xy_plane.setBig(0, xy_face_domain.bigEnd(0));
        bool check_upwind_sign = (edge_rec_ptr[BoundaryFieldIds::y_vel_bc].hi(0) == AtmSimBCType::ext_dir_flow_aware) ? true : false;

        ParallelFor(xy_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real mfy = half_value * (mf_u_yface(i,j,0) + mf_u_yface(i  ,j-1,0));
            Real mfx = half_value * (mf_v_xface(i,j,0) + mf_v_xface(i-1,j  ,0));
            if (!check_upwind_sign || u(dom_hi.x+1,j,k) <= zero) {
                shear_stress_12(i,j,k) = half_value * ( (u(i, j, k) - u(i, j-1, k))*dxInv[1]*mfy
                                     - (-eight_over_three * v(i,j,k) + three * v(i-1,j,k) - third * v(i-2,j,k))*dxInv[0]*mfx );
            } else {
                shear_stress_12(i,j,k) = half_value * ( (u(i, j, k) - u(i, j-1, k))*dxInv[1]*mfy +
                                       (v(i, j, k) - v(i-1, j, k))*dxInv[0]*mfx );
            }
        });
    }

    if (x_lo_w_dirichlet) {
        Box xz_plane = xz_stress_box_init; xz_plane.setSmall(0, xz_face_domain.smallEnd(0)); xz_plane.setBig(0, xz_face_domain.smallEnd(0));
        bool check_upwind_sign = (edge_rec_ptr[BoundaryFieldIds::z_vel_bc].lo(0) == AtmSimBCType::ext_dir_flow_aware) ? true : false;

        ParallelFor(xz_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real mfx = mapfac_ux(i,j,0);

            Real u_grad_z = (u(i, j, k) - u(i, j, k-1))*dxInv[2];
            if (!check_upwind_sign || u(dom_lo.x,j,k) >= zero) {
                stress13_mf(i,j,k) = half_value * ( u_grad_z
                                     + (-eight_over_three * w(i-1,j,k) + three * w(i,j,k) - third * w(i+1,j,k))*dxInv[0]*mfx );
            } else {
                stress13_mf(i,j,k) = half_value * ( u_grad_z
                                     + (w(i, j, k) - w(i-1, j, k))*dxInv[0]*mfx );
            }

            if (stress_xz_implicit) stress_xz_implicit(i,j,k) = half_value * u_grad_z;
        });
    }
    if (x_hi_w_dirichlet) {
        Box xz_plane = xz_stress_box_init; xz_plane.setSmall(0, xz_face_domain.bigEnd(0)); xz_plane.setBig(0, xz_face_domain.bigEnd(0));
        bool check_upwind_sign = (edge_rec_ptr[BoundaryFieldIds::z_vel_bc].hi(0) == AtmSimBCType::ext_dir_flow_aware) ? true : false;

        ParallelFor(xz_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real mfx = mapfac_ux(i,j,0);
            Real u_grad_z = (u(i, j, k) - u(i, j, k-1))*dxInv[2];
            if (!check_upwind_sign || u(dom_hi.x+1,j,k) <= zero) {
                stress13_mf(i,j,k) = half_value * ( u_grad_z
                                     - (-eight_over_three * w(i,j,k) + three * w(i-1,j,k) - third * w(i-2,j,k))*dxInv[0]*mfx );
            } else {
                stress13_mf(i,j,k) = half_value * ( u_grad_z
                                     + (w(i, j, k) - w(i-1, j, k))*dxInv[0]*mfx );
            }

            if (stress_xz_implicit) stress_xz_implicit(i,j,k) = half_value * u_grad_z;
        });
    }
}

void
ComputeStressConstViscosity_N (Box bx_zone, Box xy_stress_box, Box xz_stress_box, Box yz_stress_box, Real visc_eff,
                         const Array4<const Real>& cell_values,
                         const Array4<const Real>& dilatation_arr,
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
            Real rho_visc  = cell_values(i, j, k, ConsDensity_comp) * visc_eff;
            stress_xx(i,j,k) = -rho_visc * ( stress_xx(i,j,k) - DivTraceCoef*dilatation_arr(i,j,k) );
            stress_yy(i,j,k) = -rho_visc * ( stress_yy(i,j,k) - DivTraceCoef*dilatation_arr(i,j,k) );
            stress_zz(i,j,k) = -rho_visc * ( stress_zz(i,j,k) - DivTraceCoef*dilatation_arr(i,j,k) );
        });

        ParallelFor(xy_stress_box,xz_stress_box,yz_stress_box,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real rho_xy_mean = fourth*( cell_values(i-1, j  , k, ConsDensity_comp) + cell_values(i, j  , k, ConsDensity_comp)
                                + cell_values(i-1, j-1, k, ConsDensity_comp) + cell_values(i, j-1, k, ConsDensity_comp) );
            shear_stress_12(i,j,k) *= -rho_xy_mean * visc_eff;
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real rho_xy_mean = fourth*( cell_values(i-1, j, k  , ConsDensity_comp) + cell_values(i, j, k  , ConsDensity_comp)
                                + cell_values(i-1, j, k-1, ConsDensity_comp) + cell_values(i, j, k-1, ConsDensity_comp) );
            stress13_mf(i,j,k) *= -rho_xy_mean * visc_eff;

            if (stress_xz_implicit) stress_xz_implicit(i,j,k) *= -rho_xy_mean * visc_eff;
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real rho_xy_mean = fourth*( cell_values(i, j-1, k  , ConsDensity_comp) + cell_values(i, j, k  , ConsDensity_comp)
                                + cell_values(i, j-1, k-1, ConsDensity_comp) + cell_values(i, j, k-1, ConsDensity_comp) );
            stress23_mf(i,j,k) *= -rho_xy_mean * visc_eff;

            if (stress_yz_implicit) stress_yz_implicit(i,j,k) *= -rho_xy_mean * visc_eff;
        });
    }
    else
    {
        ParallelFor(bx_zone, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            stress_xx(i,j,k) = -visc_eff * ( stress_xx(i,j,k) - DivTraceCoef*dilatation_arr(i,j,k) );
            stress_yy(i,j,k) = -visc_eff * ( stress_yy(i,j,k) - DivTraceCoef*dilatation_arr(i,j,k) );
            stress_zz(i,j,k) = -visc_eff * ( stress_zz(i,j,k) - DivTraceCoef*dilatation_arr(i,j,k) );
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
ComputeStressVariableViscosity_N (Box bx_zone, Box xy_stress_box, Box xz_stress_box, Box yz_stress_box, Real visc_eff,
                        const Array4<const Real>& visc_turb,
                        const Array4<const Real>& cell_values,
                        const Array4<const Real>& dilatation_arr,
                        Array4<Real>& stress_xx, Array4<Real>& stress_yy, Array4<Real>& stress_zz,
                        Array4<Real>& shear_stress_12, Array4<Real>& stress13_mf, Array4<Real>& stress23_mf,
                        Array4<Real>& stress_xz_implicit,
                        Array4<Real>& stress_yz_implicit)
{
    Real DivTraceCoef   = (one/three);


    if (cell_values)
    {
        ParallelFor(bx_zone, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real rho_visc = cell_values(i, j, k, ConsDensity_comp) * visc_eff;
            Real visc_xx = rho_visc + two * visc_turb(i, j, k, EddyCoeffIds::Viscosity_h);
            Real visc_yy = visc_xx;
            Real visc_zz = rho_visc + two * visc_turb(i, j, k, EddyCoeffIds::Viscosity_v);
            stress_xx(i,j,k) = -visc_xx * ( stress_xx(i,j,k) - DivTraceCoef*dilatation_arr(i,j,k) );
            stress_yy(i,j,k) = -visc_yy * ( stress_yy(i,j,k) - DivTraceCoef*dilatation_arr(i,j,k) );
            stress_zz(i,j,k) = -visc_zz * ( stress_zz(i,j,k) - DivTraceCoef*dilatation_arr(i,j,k) );
        });

        ParallelFor(xy_stress_box,xz_stress_box,yz_stress_box,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real rho_xy_mean = fourth*( cell_values(i-1, j  , k, ConsDensity_comp) + cell_values(i, j  , k, ConsDensity_comp)
                                + cell_values(i-1, j-1, k, ConsDensity_comp) + cell_values(i, j-1, k, ConsDensity_comp) );
            Real visc_bar = fourth*( visc_turb(i-1, j  , k, EddyCoeffIds::Viscosity_h) + visc_turb(i, j  , k, EddyCoeffIds::Viscosity_h)
                               + visc_turb(i-1, j-1, k, EddyCoeffIds::Viscosity_h) + visc_turb(i, j-1, k, EddyCoeffIds::Viscosity_h) );
            Real visc_xy  = rho_xy_mean*visc_eff + two*visc_bar;
            shear_stress_12(i,j,k) *= -visc_xy;
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real rho_xy_mean = fourth*( cell_values(i-1, j, k  , ConsDensity_comp) + cell_values(i, j, k  , ConsDensity_comp)
                                + cell_values(i-1, j, k-1, ConsDensity_comp) + cell_values(i, j, k-1, ConsDensity_comp) );
            Real visc_bar = fourth*( visc_turb(i-1, j, k  , EddyCoeffIds::Viscosity_v) + visc_turb(i, j, k  , EddyCoeffIds::Viscosity_v)
                               + visc_turb(i-1, j, k-1, EddyCoeffIds::Viscosity_v) + visc_turb(i, j, k-1, EddyCoeffIds::Viscosity_v) );
            Real visc_xz  = rho_xy_mean*visc_eff + two*visc_bar;
            stress13_mf(i,j,k) *= -visc_xz;

            if (stress_xz_implicit) stress_xz_implicit(i,j,k) *= -visc_xz;
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real rho_xy_mean = fourth*( cell_values(i, j-1, k  , ConsDensity_comp) + cell_values(i, j, k  , ConsDensity_comp)
                                + cell_values(i, j-1, k-1, ConsDensity_comp) + cell_values(i, j, k-1, ConsDensity_comp) );
            Real visc_bar = fourth*( visc_turb(i, j-1, k  , EddyCoeffIds::Viscosity_v) + visc_turb(i, j, k  , EddyCoeffIds::Viscosity_v)
                               + visc_turb(i, j-1, k-1, EddyCoeffIds::Viscosity_v) + visc_turb(i, j, k-1, EddyCoeffIds::Viscosity_v) );
            Real visc_yz  = rho_xy_mean*visc_eff + two*visc_bar;
            stress23_mf(i,j,k) *= -visc_yz;

            if (stress_yz_implicit) stress_yz_implicit(i,j,k) *= -visc_yz;
        });
    }
    else
    {
        ParallelFor(bx_zone, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real visc_xx = visc_eff + two * visc_turb(i, j, k, EddyCoeffIds::Viscosity_h);
            Real visc_yy = visc_xx;
            Real visc_zz = visc_eff + two * visc_turb(i, j, k, EddyCoeffIds::Viscosity_v);
            stress_xx(i,j,k) = -visc_xx * ( stress_xx(i,j,k) - DivTraceCoef*dilatation_arr(i,j,k) );
            stress_yy(i,j,k) = -visc_yy * ( stress_yy(i,j,k) - DivTraceCoef*dilatation_arr(i,j,k) );
            stress_zz(i,j,k) = -visc_zz * ( stress_zz(i,j,k) - DivTraceCoef*dilatation_arr(i,j,k) );
        });

        ParallelFor(xy_stress_box,xz_stress_box,yz_stress_box,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real visc_bar = fourth*( visc_turb(i-1, j  , k, EddyCoeffIds::Viscosity_h) + visc_turb(i, j  , k, EddyCoeffIds::Viscosity_h)
                               + visc_turb(i-1, j-1, k, EddyCoeffIds::Viscosity_h) + visc_turb(i, j-1, k, EddyCoeffIds::Viscosity_h) );
            Real visc_xy  = visc_eff + two*visc_bar;
            shear_stress_12(i,j,k) *= -visc_xy;
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real visc_bar = fourth*( visc_turb(i-1, j, k  , EddyCoeffIds::Viscosity_v) + visc_turb(i, j, k  , EddyCoeffIds::Viscosity_v)
                               + visc_turb(i-1, j, k-1, EddyCoeffIds::Viscosity_v) + visc_turb(i, j, k-1, EddyCoeffIds::Viscosity_v) );
            Real visc_xz  = visc_eff + two*visc_bar;
            stress13_mf(i,j,k) *= -visc_xz;

            if (stress_xz_implicit) stress_xz_implicit(i,j,k) *= -visc_xz;
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real visc_bar = fourth*( visc_turb(i, j-1, k  , EddyCoeffIds::Viscosity_v) + visc_turb(i, j, k  , EddyCoeffIds::Viscosity_v)
                               + visc_turb(i, j-1, k-1, EddyCoeffIds::Viscosity_v) + visc_turb(i, j, k-1, EddyCoeffIds::Viscosity_v) );
            Real visc_yz  = visc_eff + two*visc_bar;
            stress23_mf(i,j,k) *= -visc_yz;

            if (stress_yz_implicit) stress_yz_implicit(i,j,k) *= -visc_yz;
        });
    }
}

namespace {
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real inv_stretched_spacing_at_face (const Table1D<const Real>& dz_column, int k, bool vertical_cyclic) noexcept
{
    const int stretched_dz_count = dz_column.end;
    if (vertical_cyclic) {
        const int zbox_hi = (k % stretched_dz_count + stretched_dz_count) % stretched_dz_count;
        const int zbox_lo = ((k - 1) % stretched_dz_count + stretched_dz_count) % stretched_dz_count;
        return two / (dz_column(zbox_hi) + dz_column(zbox_lo));
    }
    return (k <= 0)     ? one / dz_column(0)
         : (k >= stretched_dz_count) ? one / dz_column(stretched_dz_count - 1)
                        : two / (dz_column(k) + dz_column(k - 1));
}

struct WallStencil {
    Real inv_dz_below;
    Real c1, c2, c3;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
WallStencil wall_stencil (Real dz0, Real dz1) noexcept
{
    WallStencil st;
    st.inv_dz_below = one / dz0;
    Real f    = (dz1 / dz0) + two;
    Real f2   = f*f;
    st.c3 = two / (f - f2);
    st.c2 = -f2*st.c3;
    st.c1 = -(one-f2)*st.c3;
    return st;
}
}

void
ComputeDeformationRate_S (Box bx_zone, Box xy_stress_box, Box xz_stress_box, Box yz_stress_box, Box domain,
                 const Array4<const Real>& u,
                 const Array4<const Real>& v,
                 const Array4<const Real>& w,
                 Array4<Real>& stress_xx,
                 Array4<Real>& stress_yy,
                 Array4<Real>& stress_zz,
                 Array4<Real>& shear_stress_12, Array4<Real>& stress_yx,
                 Array4<Real>& stress13_mf, Array4<Real>& stress_zx,
                 Array4<Real>& stress23_mf, Array4<Real>& stress_zy,
                 const Gpu::DeviceVector<Real>& stretch_dz_dev,
                 const GpuArray<Real, AMREX_SPACEDIM>& dxInv,
                 const Array4<const Real>& mf_scale_x,
                 const Array4<const Real>& mapfac_ux,
                 const Array4<const Real>& mf_v_xface,
                 const Array4<const Real>& mf_scale_y,
                 const Array4<const Real>& mf_u_yface,
                 const Array4<const Real>& mapfac_vy,
                 const BCRec* edge_rec_ptr,
                 Array4<Real>& stress_xz_implicit, Array4<Real>& stress_yz_implicit)
{
    Box xy_face_domain = convert(domain, xy_stress_box.ixType());
    Box xz_face_domain = convert(domain, xz_stress_box.ixType());
    Box yz_face_domain = convert(domain, yz_stress_box.ixType());

    const auto& dom_lo = lbound(domain);
    const auto& dom_hi = ubound(domain);

    auto z_spacing_ptr = stretch_dz_dev.data();

    const int stretched_dz_count = static_cast<int>(stretch_dz_dev.size());
    const Table1D<const Real> dz_column(z_spacing_ptr, 0, stretched_dz_count);
    const bool vertical_cyclic = (edge_rec_ptr[BoundaryFieldIds::x_vel_bc].lo(2) == AtmSimBCType::int_dir);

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
            Real dz0  = z_spacing_ptr[k];
            Real dz1  = z_spacing_ptr[k+1];
            const WallStencil st = wall_stencil(dz0, dz1);
            Real inv_dz_below = st.inv_dz_below;
            Real c1 = st.c1, c2 = st.c2, c3 = st.c3;

            Real mfx = mapfac_ux(i,j,0);

            Real u_grad_z = (c1 * u(i,j,k-1) + c2 * u(i,j,k) + c3 * u(i,j,k+1))*inv_dz_below;
            stress13_mf(i,j,k) = half_value * ( u_grad_z
                                 + (w(i, j, k) - w(i-1, j, k))*dxInv[0] * mfx );
            stress_zx(i,j,k) = stress13_mf(i,j,k);

            if (stress_xz_implicit) stress_xz_implicit(i,j,k) = half_value * u_grad_z;
        });
    }
    if (z_hi_u_dirichlet) {
        Box xz_plane = xz_stress_box; xz_plane.setSmall(2, xz_plane.bigEnd(2) );
        xz_stress_box.growHi(2,-1);

        ParallelFor(xz_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real dz0  = z_spacing_ptr[k-1];
            Real dz1  = z_spacing_ptr[k-2];
            const WallStencil st = wall_stencil(dz0, dz1);
            Real inv_dz_below = st.inv_dz_below;
            Real c1 = st.c1, c2 = st.c2, c3 = st.c3;

            Real mfx = mapfac_ux(i,j,0);

            Real u_grad_z = -(c1 * u(i,j,k) + c2 * u(i,j,k-1) + c3 * u(i,j,k-2))*inv_dz_below;
            stress13_mf(i,j,k) = half_value * ( u_grad_z
                                 + (w(i, j, k) - w(i-1, j, k))*dxInv[0]*mfx );
            stress_zx(i,j,k) = stress13_mf(i,j,k);

            if (stress_xz_implicit) stress_xz_implicit(i,j,k) = half_value * u_grad_z;
        });
    }

    if (z_lo_v_dirichlet) {
        Box yz_plane = yz_stress_box; yz_plane.setBig(2, yz_plane.smallEnd(2) );
        yz_stress_box.growLo(2,-1);

        ParallelFor(yz_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real dz0  = z_spacing_ptr[k];
            Real dz1  = z_spacing_ptr[k+1];
            const WallStencil st = wall_stencil(dz0, dz1);
            Real inv_dz_below = st.inv_dz_below;
            Real c1 = st.c1, c2 = st.c2, c3 = st.c3;

            Real mfy = mapfac_vy(i,j,0);

            Real v_grad_z = (c1 * v(i,j,k-1) + c2 * v(i,j,k  ) + c3 * v(i,j,k+1))*inv_dz_below;
            stress23_mf(i,j,k) = half_value * ( v_grad_z
                                 + (w(i, j, k) - w(i, j-1, k))*dxInv[1] * mfy );
            stress_zy(i,j,k) = stress23_mf(i,j,k);

            if (stress_yz_implicit) stress_yz_implicit(i,j,k) = half_value * v_grad_z;
        });
    }
    if (z_hi_v_dirichlet && (yz_stress_box.bigEnd(2) == yz_face_domain.bigEnd(2))) {
        Box yz_plane = yz_stress_box; yz_plane.setSmall(2, yz_plane.bigEnd(2) );
        yz_stress_box.growHi(2,-1);

        ParallelFor(yz_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real dz0  = z_spacing_ptr[k-1];
            Real dz1  = z_spacing_ptr[k-2];
            const WallStencil st = wall_stencil(dz0, dz1);
            Real inv_dz_below = st.inv_dz_below;
            Real c1 = st.c1, c2 = st.c2, c3 = st.c3;

            Real mfy = mapfac_vy(i,j,0);

            Real v_grad_z = -(c1 * v(i,j,k  ) + c2 * v(i,j,k-1) + c3 * v(i,j,k-2))*inv_dz_below;
            stress23_mf(i,j,k) = half_value * ( v_grad_z
                                 + (w(i, j, k) - w(i, j-1, k))*dxInv[1]*mfy );
            stress_zy(i,j,k) = stress23_mf(i,j,k);

            if (stress_yz_implicit) stress_yz_implicit(i,j,k) = half_value * v_grad_z;
        });
    }

    if (z_lo_u_dirichlet && z_lo_v_dirichlet) {
        Box cell_plane = bx_zone; cell_plane.setBig(2, cell_plane.smallEnd(2) );
        bx_zone.growLo(2,-1);

        ParallelFor(cell_plane, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real dz0  = z_spacing_ptr[k];
            Real inv_dz_below = one / dz0;

            Real mfx = mf_scale_x(i,j,0);
            Real mfy = mf_scale_y(i,j,0);

            stress_xx(i,j,k) = ( (u(i+1, j, k) - u(i, j, k) )*dxInv[0]) * mfx;
            stress_yy(i,j,k) = ( (v(i, j+1, k) - v(i, j, k) )*dxInv[1]) * mfy;
            stress_zz(i,j,k) = ( w(i, j, k+1) - w(i, j, k) )*inv_dz_below;
        });

        Box xy_plane = xy_stress_box; xy_plane.setBig(2, xy_plane.smallEnd(2) );
        xy_stress_box.growLo(2,-1);

        ParallelFor(xy_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real mfy = half_value * (mf_u_yface(i,j,0) + mf_u_yface(i  ,j-1,0));
            Real mfx = half_value * (mf_v_xface(i,j,0) + mf_v_xface(i-1,j  ,0));

            shear_stress_12(i,j,k) = half_value * ( (u(i, j, k) - u(i  , j-1, k))*dxInv[1]*mfy
                                 + (v(i, j, k) - v(i-1, j  , k))*dxInv[0]*mfx);
            stress_yx(i,j,k) = shear_stress_12(i,j,k);
        });
    }

    if (!z_lo_u_dirichlet && (xz_stress_box.smallEnd(2) == xz_face_domain.smallEnd(2)) ) {
        Box xz_plane = xz_stress_box; xz_plane.setBig(2, xz_plane.smallEnd(2));
        xz_stress_box.growLo(2,-1);

        ParallelFor(xz_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real mfx = mapfac_ux(i,j,0);

            Real inv_stretched_dz = inv_stretched_spacing_at_face(dz_column, k, vertical_cyclic);

            Real u_grad_z = (u(i, j, k) - u(i  , j, k-1))*inv_stretched_dz;
            stress13_mf(i,j,k) = half_value * ( u_grad_z
                                 + (w(i, j, k) - w(i-1, j, k  ))*dxInv[0] * mfx );
            stress_zx(i,j,k) = stress13_mf(i,j,k);

            if (stress_xz_implicit) stress_xz_implicit(i,j,k) = half_value * u_grad_z;
        });
    }
    if (!z_lo_v_dirichlet && (yz_stress_box.smallEnd(2) == yz_face_domain.smallEnd(2))) {
        Box yz_plane = yz_stress_box; yz_plane.setBig(2, yz_plane.smallEnd(2) );
        yz_stress_box.growLo(2,-1);

        ParallelFor(yz_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real mfy = mapfac_vy(i,j,0);

            Real inv_stretched_dz = inv_stretched_spacing_at_face(dz_column, k, vertical_cyclic);

            Real v_grad_z = (v(i, j, k) - v(i, j  , k-1))*inv_stretched_dz;
            stress23_mf(i,j,k) = half_value * ( v_grad_z
                                 + (w(i, j, k) - w(i, j-1, k  ))*dxInv[1] * mfy );
            stress_zy(i,j,k) = stress23_mf(i,j,k);

            if (stress_yz_implicit) stress_yz_implicit(i,j,k) = half_value * v_grad_z;
        });
    }

    if (!z_hi_u_dirichlet && (xz_stress_box.bigEnd(2) == xz_face_domain.bigEnd(2))) {
        Box xz_plane = xz_stress_box; xz_plane.setSmall(2, xz_plane.bigEnd(2) );
        xz_stress_box.growHi(2,-1);

        ParallelFor(xz_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real mfx = mapfac_ux(i,j,0);

            Real inv_stretched_dz = inv_stretched_spacing_at_face(dz_column, k, vertical_cyclic);

            Real u_grad_z = (u(i, j, k) - u(i  , j, k-1))*inv_stretched_dz;
            stress13_mf(i,j,k) = half_value * ( u_grad_z
                                 + (w(i, j, k) - w(i-1, j, k  ))*dxInv[0]*mfx );
            stress_zx(i,j,k) = stress13_mf(i,j,k);

            if (stress_xz_implicit) stress_xz_implicit(i,j,k) = half_value * u_grad_z;
        });
    }
    if (!z_hi_v_dirichlet && (yz_stress_box.bigEnd(2) == yz_face_domain.bigEnd(2))) {
        Box yz_plane = yz_stress_box; yz_plane.setSmall(2, yz_plane.bigEnd(2) );
        yz_stress_box.growHi(2,-1);

        ParallelFor(yz_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real mfy = mapfac_vy(i,j,0);

            Real inv_stretched_dz = inv_stretched_spacing_at_face(dz_column, k, vertical_cyclic);

            Real v_grad_z = (v(i, j, k) - v(i, j  , k-1))*inv_stretched_dz;
            stress23_mf(i,j,k) = half_value * ( v_grad_z
                                 + (w(i, j, k) - w(i, j-1, k  ))*dxInv[1]*mfy );
            stress_zy(i,j,k) = stress23_mf(i,j,k);

            if (stress_yz_implicit) stress_yz_implicit(i,j,k) = half_value * v_grad_z;
        });
    }

    ParallelFor(bx_zone, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
        Real mfx = mf_scale_x(i,j,0);
        Real mfy = mf_scale_y(i,j,0);

        const int kw = vertical_cyclic ? ((k % stretched_dz_count + stretched_dz_count) % stretched_dz_count) : k;
        Real inv_stretched_dz = one / z_spacing_ptr[kw];

        stress_xx(i,j,k) = (u(i+1, j, k) - u(i, j, k))*dxInv[0] * mfx;
        stress_yy(i,j,k) = (v(i, j+1, k) - v(i, j, k))*dxInv[1] * mfy;
        stress_zz(i,j,k) = (w(i, j, k+1) - w(i, j, k))*inv_stretched_dz;
    });

    ParallelFor(xy_stress_box,xz_stress_box,yz_stress_box,
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
        Real mfy = half_value * (mf_u_yface(i,j,0) + mf_u_yface(i  ,j-1,0));
        Real mfx = half_value * (mf_v_xface(i,j,0) + mf_v_xface(i-1,j  ,0));

        shear_stress_12(i,j,k) = half_value * ( (u(i, j, k) - u(i  , j-1, k))*dxInv[1]*mfy
                             + (v(i, j, k) - v(i-1, j  , k))*dxInv[0]*mfx);
        stress_yx(i,j,k) = shear_stress_12(i,j,k);
    },
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
        Real mfx = mapfac_ux(i,j,0);

        Real inv_stretched_dz = inv_stretched_spacing_at_face(dz_column, k, vertical_cyclic);

        Real u_grad_z = (u(i, j, k) - u(i  , j, k-1))*inv_stretched_dz;
        stress13_mf(i,j,k) = half_value * ( u_grad_z
                             + (w(i, j, k) - w(i-1, j, k  ))*dxInv[0] * mfx );
        stress_zx(i,j,k) = stress13_mf(i,j,k);

        if (stress_xz_implicit) stress_xz_implicit(i,j,k) = half_value * u_grad_z;
    },
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
        Real mfy = mapfac_vy(i,j,0);

        Real inv_stretched_dz = inv_stretched_spacing_at_face(dz_column, k, vertical_cyclic);

        Real v_grad_z = (v(i, j, k) - v(i, j  , k-1))*inv_stretched_dz;
        stress23_mf(i,j,k) = half_value * ( v_grad_z
                             + (w(i, j, k) - w(i, j-1, k  ))*dxInv[1] * mfy );
        stress_zy(i,j,k) = stress23_mf(i,j,k);

        if (stress_yz_implicit) stress_yz_implicit(i,j,k) = half_value * v_grad_z;
    });

    if (y_lo_u_dirichlet) {
        Box xy_plane = xy_stress_box_init; xy_plane.setSmall(1, xy_face_domain.smallEnd(1)); xy_plane.setBig(1, xy_face_domain.smallEnd(1));
        bool check_upwind_sign = (edge_rec_ptr[BoundaryFieldIds::x_vel_bc].lo(1) == AtmSimBCType::ext_dir_flow_aware) ? true : false;

        ParallelFor(xy_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real mfy = half_value * (mf_u_yface(i,j,0) + mf_u_yface(i  ,j-1,0));
            Real mfx = half_value * (mf_v_xface(i,j,0) + mf_v_xface(i-1,j  ,0));

            if (!check_upwind_sign || v(i,dom_lo.y,k) >= zero) {
                shear_stress_12(i,j,k) = half_value * ( (-(Real(8.)/three) * u(i,j-1,k) + three * u(i,j,k) - (one/three) * u(i,j+1,k))*dxInv[1]*mfy
                                   + (v(i, j, k) - v(i-1, j, k))*dxInv[0]*mfx);
            } else {
                shear_stress_12(i,j,k) = half_value * ( (u(i, j, k) - u(i  , j-1, k))*dxInv[1]*mfy
                                     + (v(i, j, k) - v(i-1, j  , k))*dxInv[0]*mfx);
            }
            stress_yx(i,j,k) = shear_stress_12(i,j,k);
        });
    }
    if (y_hi_u_dirichlet) {
        Box xy_plane = xy_stress_box_init; xy_plane.setSmall(1, xy_face_domain.bigEnd(1)); xy_plane.setBig(1, xy_face_domain.bigEnd(1));
        bool check_upwind_sign = (edge_rec_ptr[BoundaryFieldIds::x_vel_bc].hi(1) == AtmSimBCType::ext_dir_flow_aware) ? true : false;

        ParallelFor(xy_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real mfy = half_value * (mf_u_yface(i,j,0) + mf_u_yface(i  ,j-1,0));
            Real mfx = half_value * (mf_v_xface(i,j,0) + mf_v_xface(i-1,j  ,0));

            if (!check_upwind_sign || v(i,dom_hi.y+1,k) <= zero) {
                shear_stress_12(i,j,k) = half_value * ( -(-(Real(8.)/three) * u(i,j,k) + three * u(i,j-1,k) - (one/three) * u(i,j-2,k))*dxInv[1]*mfy +
                                     + (v(i, j, k) - v(i-1, j, k))*dxInv[0]*mfx);
            } else {
                shear_stress_12(i,j,k) = half_value * ( (u(i, j, k) - u(i  , j-1, k))*dxInv[1]*mfy
                                     + (v(i, j, k) - v(i-1, j  , k))*dxInv[0]*mfx);
            }
            stress_yx(i,j,k) = shear_stress_12(i,j,k);
        });
    }

    if (y_lo_w_dirichlet) {
        Box yz_plane = yz_stress_box_init; yz_plane.setSmall(1, yz_face_domain.smallEnd(1)); yz_plane.setBig(1, yz_face_domain.smallEnd(1));
        yz_plane.setSmall(2, yz_plane.smallEnd(2)+1 ); yz_plane.setBig(2, yz_plane.bigEnd(2)-1 );
        bool check_upwind_sign = (edge_rec_ptr[BoundaryFieldIds::z_vel_bc].lo(1) == AtmSimBCType::ext_dir_flow_aware) ? true : false;

        ParallelFor(yz_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real mfy = mapfac_vy(i,j,0);

            Real inv_stretched_dz = inv_stretched_spacing_at_face(dz_column, k, vertical_cyclic);

            Real v_grad_z = (v(i, j, k) - v(i, j, k-1))*inv_stretched_dz;
            if (!check_upwind_sign || v(i,dom_lo.y,k) >= zero) {
                stress23_mf(i,j,k) = half_value * ( v_grad_z
                                     + (-(Real(8.)/three) * w(i,j-1,k) + three * w(i,j  ,k) - (one/three) * w(i,j+1,k))*dxInv[1] * mfy );
            } else {
                stress23_mf(i,j,k) = half_value * ( v_grad_z
                                     + (w(i, j, k) - w(i, j-1, k  ))*dxInv[1] * mfy );
            }
            stress_zy(i,j,k) = stress23_mf(i,j,k);

            if (stress_yz_implicit) stress_yz_implicit(i,j,k) = half_value * v_grad_z;
        });
    }
    if (y_hi_w_dirichlet) {
        Box yz_plane = yz_stress_box_init; yz_plane.setSmall(1, yz_face_domain.bigEnd(1)); yz_plane.setBig(1, yz_face_domain.bigEnd(1));
        yz_plane.setSmall(2, yz_plane.smallEnd(2)+1 ); yz_plane.setBig(2, yz_plane.bigEnd(2)-1 );
        bool check_upwind_sign = (edge_rec_ptr[BoundaryFieldIds::z_vel_bc].hi(1) == AtmSimBCType::ext_dir_flow_aware) ? true : false;

        ParallelFor(yz_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real mfy = mapfac_vy(i,j,0);

            Real inv_stretched_dz = inv_stretched_spacing_at_face(dz_column, k, vertical_cyclic);

            Real v_grad_z = (v(i, j, k) - v(i, j, k-1))*inv_stretched_dz;
            if (!check_upwind_sign || v(i,dom_hi.y+1,k) <= zero) {
                stress23_mf(i,j,k) = half_value * ( v_grad_z
                                     - (-(Real(8.)/three) * w(i,j  ,k) + three * w(i,j-1,k) - (one/three) * w(i,j-2,k))*dxInv[1] * mfy );
            } else {
                stress23_mf(i,j,k) = half_value * ( v_grad_z
                                     + (w(i, j, k) - w(i, j-1, k  ))*dxInv[1] * mfy );
            }
            stress_zy(i,j,k) = stress23_mf(i,j,k);

            if (stress_yz_implicit) stress_yz_implicit(i,j,k) = half_value * v_grad_z;
        });
    }

    if (x_lo_v_dirichlet) {
        Box xy_plane = xy_stress_box_init; xy_plane.setSmall(0, xy_face_domain.smallEnd(0)); xy_plane.setBig(0, xy_face_domain.smallEnd(0));
        bool check_upwind_sign = (edge_rec_ptr[BoundaryFieldIds::y_vel_bc].lo(0) == AtmSimBCType::ext_dir_flow_aware) ? true : false;

        ParallelFor(xy_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real mfy = half_value * (mf_u_yface(i,j,0) + mf_u_yface(i  ,j-1,0));
            Real mfx = half_value * (mf_v_xface(i,j,0) + mf_v_xface(i-1,j  ,0));

            if (!check_upwind_sign || u(dom_lo.x,j,k) >= zero) {
                shear_stress_12(i,j,k) = half_value * ( (u(i, j, k) - u(i, j-1, k) )*dxInv[1]*mfy
                                   + (-(Real(8.)/three) * v(i-1,j,k) + three * v(i,j,k) - (one/three) * v(i+1,j,k))*dxInv[0]*mfx);
            } else {
                shear_stress_12(i,j,k) = half_value * ( (u(i, j, k) - u(i  , j-1, k))*dxInv[1]*mfy
                                     + (v(i, j, k) - v(i-1, j  , k))*dxInv[0]*mfx);
            }
            stress_yx(i,j,k) = shear_stress_12(i,j,k);
        });
    }
    if (x_hi_v_dirichlet) {
        Box xy_plane = xy_stress_box_init; xy_plane.setSmall(0, xy_face_domain.bigEnd(0)); xy_plane.setBig(0, xy_face_domain.bigEnd(0));
        bool check_upwind_sign = (edge_rec_ptr[BoundaryFieldIds::y_vel_bc].hi(0) == AtmSimBCType::ext_dir_flow_aware) ? true : false;

        ParallelFor(xy_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real mfy = half_value * (mf_u_yface(i,j,0) + mf_u_yface(i  ,j-1,0));
            Real mfx = half_value * (mf_v_xface(i,j,0) + mf_v_xface(i-1,j  ,0));

            if (!check_upwind_sign || u(dom_hi.x+1,j,k) <= zero) {
                shear_stress_12(i,j,k) = half_value * ( (u(i, j, k) - u(i, j-1, k) )*dxInv[1]*mfy
                                   - (-(Real(8.)/three) * v(i,j,k) + three * v(i-1,j,k) - (one/three) * v(i-2,j,k))*dxInv[0]*mfx);
            } else {
                shear_stress_12(i,j,k) = half_value * ( (u(i, j, k) - u(i  , j-1, k))*dxInv[1]*mfy
                                     + (v(i, j, k) - v(i-1, j  , k))*dxInv[0]*mfx);
            }
            stress_yx(i,j,k) = shear_stress_12(i,j,k);
        });
    }

    if (x_lo_w_dirichlet) {
        Box xz_plane = xz_stress_box_init; xz_plane.setSmall(0, xz_face_domain.smallEnd(0)); xz_plane.setBig(0, xz_face_domain.smallEnd(0));
        xz_plane.setSmall(2, xz_plane.smallEnd(2)+1 ); xz_plane.setBig(2, xz_plane.bigEnd(2)-1 );
        bool check_upwind_sign = (edge_rec_ptr[BoundaryFieldIds::z_vel_bc].lo(0) == AtmSimBCType::ext_dir_flow_aware) ? true : false;

        ParallelFor(xz_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real mfx = mapfac_ux(i,j,0);

            Real inv_stretched_dz = inv_stretched_spacing_at_face(dz_column, k, vertical_cyclic);

            Real u_grad_z = (u(i, j, k) - u(i, j, k-1))*inv_stretched_dz;
            if (!check_upwind_sign || u(dom_lo.x,j,k) >= zero) {
                stress13_mf(i,j,k) = half_value * ( u_grad_z
                                     + (-(Real(8.)/three) * w(i-1,j,k) + three * w(i,j,k) - (one/three) * w(i+1,j,k))*dxInv[0] * mfx );
            } else {
                stress13_mf(i,j,k) = half_value * ( u_grad_z
                                     + (w(i, j, k) - w(i-1, j, k  ))*dxInv[0] * mfx );
            }
            stress_zx(i,j,k) = stress13_mf(i,j,k);

            if (stress_xz_implicit) stress_xz_implicit(i,j,k) = half_value * u_grad_z;
        });
    }

    if (x_hi_w_dirichlet) {
        Box xz_plane = xz_stress_box_init; xz_plane.setSmall(0, xz_face_domain.bigEnd(0)); xz_plane.setBig(0, xz_face_domain.bigEnd(0));
        xz_plane.setSmall(2, xz_plane.smallEnd(2)+1 ); xz_plane.setBig(2, xz_plane.bigEnd(2)-1 );
        bool check_upwind_sign = (edge_rec_ptr[BoundaryFieldIds::z_vel_bc].hi(0) == AtmSimBCType::ext_dir_flow_aware) ? true : false;

        ParallelFor(xz_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real mfx = mapfac_ux(i,j,0);

            Real inv_stretched_dz = inv_stretched_spacing_at_face(dz_column, k, vertical_cyclic);

            Real u_grad_z = (u(i, j, k) - u(i, j, k-1))*inv_stretched_dz;
            if (!check_upwind_sign || u(dom_hi.x+1,j,k) <= zero) {
                stress13_mf(i,j,k) = half_value * ( u_grad_z
                                     - (-(Real(8.)/three) * w(i,j,k) + three * w(i-1,j,k) - (one/three) * w(i-2,j,k))*dxInv[0] * mfx );
            } else {
                stress13_mf(i,j,k) = half_value * ( u_grad_z
                                     + (w(i, j, k) - w(i-1, j, k  ))*dxInv[0] * mfx );
            }
            stress_zx(i,j,k) = stress13_mf(i,j,k);

            if (stress_xz_implicit) stress_xz_implicit(i,j,k) = half_value * u_grad_z;
        });
    }
}

void
ComputeStressConstViscosity_S (Box bx_zone, Box xy_stress_box, Box xz_stress_box, Box yz_stress_box, Real visc_eff,
                         const Array4<const Real>& cell_values,
                         const Array4<const Real>& dilatation_arr,
                         const Array4<const Real>& mf_scale_x,
                         const Array4<const Real>& mf_v_xface,
                         const Array4<const Real>& mf_scale_y,
                         const Array4<const Real>& mf_u_yface,
                         Array4<Real>& stress_xx, Array4<Real>& stress_yy, Array4<Real>& stress_zz,
                         Array4<Real>& shear_stress_12, Array4<Real>& stress_yx,
                         Array4<Real>& stress13_mf, Array4<Real>& stress_zx,
                         Array4<Real>& stress23_mf, Array4<Real>& stress_zy,
                         Array4<Real>& stress_xz_implicit,
                         Array4<Real>& stress_yz_implicit)
{

    FArrayBox temp;
    Box gbx = bx_zone;
    const int zmin = amrex::min(bx_zone.smallEnd(2), xy_stress_box.smallEnd(2), xz_stress_box.smallEnd(2) - 1, yz_stress_box.smallEnd(2) - 1);
    const int zmax = amrex::max(bx_zone.bigEnd(2),   xy_stress_box.bigEnd(2),   xz_stress_box.bigEnd(2),       yz_stress_box.bigEnd(2));
    gbx.setRange(2, zmin, zmax - zmin + 1);
    temp.resize(gbx,1, The_Async_Arena());
    Array4<Real> rho_visc = temp.array();

    if (cell_values)
    {
        ParallelFor(gbx,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            rho_visc(i,j,k) = cell_values(i, j, k, ConsDensity_comp) * visc_eff;
        });
    }
    else
    {
        ParallelFor(gbx,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            rho_visc(i,j,k) = visc_eff;
        });
    }

    Real DivTraceCoef   = (one/three);
    ParallelFor(bx_zone, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        Real mfx = mf_scale_x(i,j,0);
        Real mfy = mf_scale_y(i,j,0);

        Real visc_tot     = rho_visc(i,j,k);


        stress_xx(i,j,k) = -visc_tot / mfy * ( stress_xx(i,j,k) - DivTraceCoef*dilatation_arr(i,j,k) );
        stress_yy(i,j,k) = -visc_tot / mfx * ( stress_yy(i,j,k) - DivTraceCoef*dilatation_arr(i,j,k) );
        stress_zz(i,j,k) = -visc_tot       * ( stress_zz(i,j,k) - DivTraceCoef*dilatation_arr(i,j,k) );
    });

    ParallelFor(xy_stress_box,xz_stress_box,yz_stress_box,
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        Real mfy = half_value * (mf_u_yface(i,j,0) + mf_u_yface(i  ,j-1,0));
        Real mfx = half_value * (mf_v_xface(i,j,0) + mf_v_xface(i-1,j  ,0));

        Real visc_tot = fourth*( rho_visc(i-1, j  , k) + rho_visc(i, j  , k)
                           + rho_visc(i-1, j-1, k) + rho_visc(i, j-1, k) );

        shear_stress_12(i,j,k) *= -visc_tot / mfx;
        stress_yx(i,j,k) *= -visc_tot / mfy;
    },
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        Real mfy = mf_u_yface(i,j,0);

        Real visc_tot = fourth * ( rho_visc(i-1, j  , k  ) + rho_visc(i  , j  , k  )
                             + rho_visc(i-1, j  , k-1) + rho_visc(i  , j  , k-1) );

        stress13_mf(i,j,k) *= -visc_tot;
        stress_zx(i,j,k) *= -visc_tot / mfy;

        if (stress_xz_implicit) stress_xz_implicit(i,j,k) *= -visc_tot;
    },
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        Real mfx = mf_v_xface(i,j,0);

        Real visc_tot = fourth * ( rho_visc(i  , j-1, k  ) + rho_visc(i  , j  , k  )
                             + rho_visc(i  , j-1, k-1) + rho_visc(i  , j  , k-1) );

        stress23_mf(i,j,k) *= -visc_tot;
        stress_zy(i,j,k) *= -visc_tot / mfx;

        if (stress_yz_implicit) stress_yz_implicit(i,j,k) *= -visc_tot;
    });
}

void
ComputeStressVariableViscosity_S (Box bx_zone, Box xy_stress_box, Box xz_stress_box, Box yz_stress_box, Real visc_eff,
                        const Array4<const Real>& visc_turb,
                        const Array4<const Real>& cell_values,
                        const Array4<const Real>& dilatation_arr,
                        const Array4<const Real>& mf_scale_x,
                        const Array4<const Real>& mf_v_xface,
                        const Array4<const Real>& mf_scale_y,
                        const Array4<const Real>& mf_u_yface,
                        Array4<Real>& stress_xx, Array4<Real>& stress_yy, Array4<Real>& stress_zz,
                        Array4<Real>& shear_stress_12, Array4<Real>& stress_yx,
                        Array4<Real>& stress13_mf, Array4<Real>& stress_zx,
                        Array4<Real>& stress23_mf, Array4<Real>& stress_zy,
                        Array4<Real>& stress_xz_implicit,
                        Array4<Real>& stress_yz_implicit)
{

    FArrayBox temp;
    Box gbx = bx_zone;
    const int zmin = amrex::min(bx_zone.smallEnd(2), xy_stress_box.smallEnd(2), xz_stress_box.smallEnd(2) - 1, yz_stress_box.smallEnd(2) - 1);
    const int zmax = amrex::max(bx_zone.bigEnd(2),   xy_stress_box.bigEnd(2),   xz_stress_box.bigEnd(2),       yz_stress_box.bigEnd(2));
    gbx.setRange(2, zmin, zmax - zmin + 1);
    temp.resize(gbx,1, The_Async_Arena());
    Array4<Real> rho_visc = temp.array();

    if (cell_values)
    {
        ParallelFor(gbx,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            rho_visc(i,j,k) = cell_values(i, j, k, ConsDensity_comp) * visc_eff;
        });
    }
    else
    {
        ParallelFor(gbx,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            rho_visc(i,j,k) = visc_eff;
        });
    }

    Real DivTraceCoef   = (one/three);
    ParallelFor(bx_zone, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        Real mfx = mf_scale_x(i,j,0);
        Real mfy = mf_scale_y(i,j,0);

        Real visc_xx = rho_visc(i,j,k) + two * visc_turb(i, j, k, EddyCoeffIds::Viscosity_h);
        Real visc_yy = visc_xx;
        Real visc_zz = rho_visc(i,j,k) + two * visc_turb(i, j, k, EddyCoeffIds::Viscosity_v);


        stress_xx(i,j,k) = -visc_xx / mfy * ( stress_xx(i,j,k) - DivTraceCoef*dilatation_arr(i,j,k) );
        stress_yy(i,j,k) = -visc_yy / mfx * ( stress_yy(i,j,k) - DivTraceCoef*dilatation_arr(i,j,k) );
        stress_zz(i,j,k) = -visc_zz       * ( stress_zz(i,j,k) - DivTraceCoef*dilatation_arr(i,j,k) );
    });

    ParallelFor(xy_stress_box,xz_stress_box,yz_stress_box,
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        Real mfy = half_value * (mf_u_yface(i,j,0) + mf_u_yface(i  ,j-1,0));
        Real mfx = half_value * (mf_v_xface(i,j,0) + mf_v_xface(i-1,j  ,0));

        Real visc_bar = fourth*( visc_turb(i-1, j  , k, EddyCoeffIds::Viscosity_h) + visc_turb(i, j  , k, EddyCoeffIds::Viscosity_h)
                           + visc_turb(i-1, j-1, k, EddyCoeffIds::Viscosity_h) + visc_turb(i, j-1, k, EddyCoeffIds::Viscosity_h) );
        Real rho_visc_bar = fourth*( rho_visc(i-1, j  , k) + rho_visc(i, j  , k)
                                 + rho_visc(i-1, j-1, k) + rho_visc(i, j-1, k) );
        Real visc_tot = rho_visc_bar + two*visc_bar;

        shear_stress_12(i,j,k) *= -visc_tot / mfx;
        stress_yx(i,j,k) *= -visc_tot / mfy;
    },
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        Real mfy = mf_u_yface(i,j,0);

        Real visc_bar = fourth*( visc_turb(i-1, j, k  , EddyCoeffIds::Viscosity_v) + visc_turb(i, j, k  , EddyCoeffIds::Viscosity_v)
                           + visc_turb(i-1, j, k-1, EddyCoeffIds::Viscosity_v) + visc_turb(i, j, k-1, EddyCoeffIds::Viscosity_v) );
        Real rho_visc_bar = fourth*( rho_visc(i-1, j, k  ) + rho_visc(i, j, k  )
                                 + rho_visc(i-1, j, k-1) + rho_visc(i, j, k-1) );
        Real visc_tot = rho_visc_bar + two*visc_bar;

        stress13_mf(i,j,k) *= -visc_tot;
        stress_zx(i,j,k) *= -visc_tot / mfy;

        if (stress_xz_implicit) stress_xz_implicit(i,j,k) *= -visc_tot;
    },
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        Real mfx = mf_v_xface(i,j,0);

        Real visc_bar = fourth*( visc_turb(i, j-1, k  , EddyCoeffIds::Viscosity_v) + visc_turb(i, j, k  , EddyCoeffIds::Viscosity_v)
                           + visc_turb(i, j-1, k-1, EddyCoeffIds::Viscosity_v) + visc_turb(i, j, k-1, EddyCoeffIds::Viscosity_v) );
        Real rho_visc_bar = fourth*( rho_visc(i, j-1, k  ) + rho_visc(i, j, k  )
                                 + rho_visc(i, j-1, k-1) + rho_visc(i, j, k-1) );
        Real visc_tot = rho_visc_bar + two*visc_bar;

        stress23_mf(i,j,k) *= -visc_tot;
        stress_zy(i,j,k) *= -visc_tot / mfx;

        if (stress_yz_implicit) stress_yz_implicit(i,j,k) *= -visc_tot;
    });
}
