#include <AtmSim_Diffusion.H>
#include "AtmSim_EddyViscosity.H"
#include <ATMSIM_TerrainGeometry.H>
#include <ATMSIM_TerrainStressCoeffs.H>

using namespace amrex;

namespace {

struct WallStencil
{
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static void one_sided_coeffs (Real dz0, Real dz1, Real& inv_dz_below,
                                  Real& c1, Real& c2, Real& c3)
    {
        inv_dz_below = one / dz0;
        Real f    = (dz1 / dz0) + two;
        Real f2   = f*f;
        c3   = two / (f - f2);
        c2   = -f2*c3;
        c1   = -(one-f2)*c3;
    }
};

}

void
ComputeDeformationRate_T (Box bx_zone, Box xy_stress_box, Box xz_stress_box, Box yz_stress_box, Box domain,
                 const Array4<const Real>& u,
                 const Array4<const Real>& v,
                 const Array4<const Real>& w,
                 Array4<Real>& stress_xx,
                 Array4<Real>& stress_yy,
                 Array4<Real>& stress_zz,
                 Array4<Real>& shear_stress_12, Array4<Real>& stress_yx,
                 Array4<Real>& stress13_mf, Array4<Real>& stress_zx,
                 Array4<Real>& stress23_mf, Array4<Real>& stress_zy,
                 const Array4<const Real>& z_node_heights,
                 const Array4<const Real>& detJ,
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
            Real dz0  = half_value * ( z_node_heights(i,j,k+1) + z_node_heights(i,j+1,k+1)
                                 - z_node_heights(i,j,k  ) - z_node_heights(i,j+1,k  ) );
            Real dz1  = half_value * ( z_node_heights(i,j,k+2) + z_node_heights(i,j+1,k+2)
                                 - z_node_heights(i,j,k+1) - z_node_heights(i,j+1,k+1) );
            Real inv_dz_below, c1, c2, c3;
            WallStencil::one_sided_coeffs(dz0, dz1, inv_dz_below, c1, c2, c3);

            Real VertGradW = half_value  * inv_dz_below * ( w(i,j,k+1) + w(i-1,j,k+1)
                                           - w(i,j,k  ) - w(i-1,j,k  ) );

            Real mfx = mapfac_ux(i,j,0);

            Real metric_xi = Eval_metric_xi_J_edge  (i,j,k,dxInv,z_node_heights);

            Real u_grad_z = (c1 * u(i,j,k-1) + c2 * u(i,j,k) + c3 * u(i,j,k+1))*inv_dz_below;
            stress13_mf(i,j,k) = half_value * ( u_grad_z
                                    + ( (w(i, j, k) - w(i-1, j, k))*dxInv[0]
                                    - (metric_xi)*VertGradW ) * mfx );
            stress_zx(i,j,k) = stress13_mf(i,j,k);

            if (stress_xz_implicit) stress_xz_implicit(i,j,k) = half_value * u_grad_z;
        });
    }
    if (z_hi_u_dirichlet) {
        Box xz_plane = xz_stress_box; xz_plane.setSmall(2, xz_plane.bigEnd(2) );
        xz_stress_box.growHi(2,-1);

        ParallelFor(xz_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real dz0  = half_value * ( z_node_heights(i,j,k  ) + z_node_heights(i,j+1,k  )
                                 - z_node_heights(i,j,k-1) - z_node_heights(i,j+1,k-1) );
            Real dz1  = half_value * ( z_node_heights(i,j,k-1) + z_node_heights(i,j+1,k-1)
                                 - z_node_heights(i,j,k-2) - z_node_heights(i,j+1,k-2) );
            Real inv_dz_below, c1, c2, c3;
            WallStencil::one_sided_coeffs(dz0, dz1, inv_dz_below, c1, c2, c3);

            Real mfx = mapfac_ux(i,j,0);

            Real u_grad_z = -(c1 * u(i,j,k) + c2 * u(i,j,k-1) + c3 * u(i,j,k-2))*inv_dz_below;
            stress13_mf(i,j,k) = half_value * ( u_grad_z
                                    +  (w(i, j, k) - w(i-1, j, k))*dxInv[0]*mfx );
            stress_zx(i,j,k) = stress13_mf(i,j,k);

            if (stress_xz_implicit) stress_xz_implicit(i,j,k) = half_value * u_grad_z;
        });
    }

    if (z_lo_v_dirichlet) {
        Box yz_plane = yz_stress_box; yz_plane.setBig(2, yz_plane.smallEnd(2) );
        yz_stress_box.growLo(2,-1);

        ParallelFor(yz_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real dz0  = half_value * ( z_node_heights(i,j,k+1) + z_node_heights(i+1,j,k+1)
                                 - z_node_heights(i,j,k  ) - z_node_heights(i+1,j,k  ) );
            Real dz1  = half_value * ( z_node_heights(i,j,k+2) + z_node_heights(i+1,j,k+2)
                                 - z_node_heights(i,j,k+1) - z_node_heights(i+1,j,k+1) );
            Real inv_dz_below, c1, c2, c3;
            WallStencil::one_sided_coeffs(dz0, dz1, inv_dz_below, c1, c2, c3);

            Real VertGradW = half_value  * inv_dz_below * ( w(i  ,j  ,k+1) + w(i  ,j-1,k+1)
                                           - w(i  ,j  ,k  ) - w(i  ,j-1,k  ) );

            Real mfy = mapfac_vy(i,j,0);

            Real metric_eta;
            metric_eta  = Eval_metric_eta_I_edge (i,j,k,dxInv,z_node_heights);

            Real v_grad_z = (c1 * v(i,j,k-1) + c2 * v(i,j,k  ) + c3 * v(i,j,k+1))*inv_dz_below;
            stress23_mf(i,j,k) = half_value * ( v_grad_z
                                    + ( (w(i, j, k) - w(i, j-1, k))*dxInv[1]
                                    - (metric_eta)*VertGradW ) * mfy );
            stress_zy(i,j,k) = stress23_mf(i,j,k);

            if (stress_yz_implicit) stress_yz_implicit(i,j,k) = half_value * v_grad_z;
        });
    }
    if (z_hi_v_dirichlet && (yz_stress_box.bigEnd(2) == yz_face_domain.bigEnd(2))) {
        Box yz_plane = yz_stress_box; yz_plane.setSmall(2, yz_plane.bigEnd(2) );
        yz_stress_box.growHi(2,-1);

        ParallelFor(yz_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real dz0  = half_value * ( z_node_heights(i,j,k  ) + z_node_heights(i+1,j,k  )
                                 - z_node_heights(i,j,k-1) - z_node_heights(i+1,j,k-1) );
            Real dz1  = half_value * ( z_node_heights(i,j,k-1) + z_node_heights(i+1,j,k-1)
                                 - z_node_heights(i,j,k-2) - z_node_heights(i+1,j,k-2) );
            Real inv_dz_below, c1, c2, c3;
            WallStencil::one_sided_coeffs(dz0, dz1, inv_dz_below, c1, c2, c3);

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
            Real dz0  = fourth * ( z_node_heights(i,j,k+1) + z_node_heights(i,j+1,k+1) + z_node_heights(i+1,j,k+1) + z_node_heights(i+1,j+1,k+1)
                                 - z_node_heights(i,j,k  ) - z_node_heights(i,j+1,k  ) - z_node_heights(i+1,j,k  ) - z_node_heights(i+1,j+1,k  ) );
            Real dz1  = fourth * ( z_node_heights(i,j,k+2) + z_node_heights(i,j+1,k+2) + z_node_heights(i+1,j,k+2) + z_node_heights(i+1,j+1,k+2)
                                 - z_node_heights(i,j,k+1) - z_node_heights(i,j+1,k+1) - z_node_heights(i+1,j,k+1) - z_node_heights(i+1,j+1,k+1) );
            Real inv_dz_below, c1, c2, c3;
            WallStencil::one_sided_coeffs(dz0, dz1, inv_dz_below, c1, c2, c3);

            Real VertGradU = half_value * inv_dz_below * ( (c1 * u(i  ,j,k-1) + c2 * u(i  ,j,k) + c3 * u(i  ,j,k+1))
                                          + (c1 * u(i+1,j,k-1) + c2 * u(i+1,j,k) + c3 * u(i+1,j,k+1)) );
            Real VertGradV = half_value * inv_dz_below * ( (c1 * v(i,j  ,k-1) + c2 * v(i,j  ,k) + c3 * v(i,j  ,k+1))
                                          + (c1 * v(i,j+1,k-1) + c2 * v(i,j+1,k) + c3 * v(i,j+1,k+1)) );

            Real mfx = mf_scale_x(i,j,0);
            Real mfy = mf_scale_y(i,j,0);

            Real metric_xi,metric_eta;
            metric_xi   = Evaluate_Metric_xi_AtCellCenter  (i,j,k,dxInv,z_node_heights);
            metric_eta  = Evaluate_Metric_eta_AtCellCenter (i,j,k,dxInv,z_node_heights);

            stress_xx(i,j,k) = ( (u(i+1, j, k) - u(i, j, k) )*dxInv[0]
                           - (metric_xi)*VertGradU ) * mfx;
            stress_yy(i,j,k) = ( (v(i, j+1, k) - v(i, j, k) )*dxInv[1]
                           - (metric_eta)*VertGradV ) * mfy;
            stress_zz(i,j,k) = ( w(i, j, k+1) - w(i, j, k) )*inv_dz_below;

        });

        Box xy_plane = xy_stress_box; xy_plane.setBig(2, xy_plane.smallEnd(2) );
        xy_stress_box.growLo(2,-1);

        ParallelFor(xy_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real dz0  = ( z_node_heights(i,j,k+1) - z_node_heights(i,j,k  ) );
            Real dz1  = ( z_node_heights(i,j,k+2) - z_node_heights(i,j,k+1) );
            Real inv_dz_below, c1, c2, c3;
            WallStencil::one_sided_coeffs(dz0, dz1, inv_dz_below, c1, c2, c3);

            Real VertGradU = half_value * inv_dz_below * ( (c1 * u(i,j  ,k-1) + c2 * u(i,j  ,k) + c3 * u(i,j  ,k+1))
                                          + (c1 * u(i,j-1,k-1) + c2 * u(i,j-1,k) + c3 * u(i,j-1,k+1)) );
            Real VertGradV = half_value * inv_dz_below * ( (c1 * v(i  ,j,k-1) + c2 * v(i  ,j,k) + c3 * v(i  ,j,k+1))
                                          + (c1 * v(i-1,j,k-1) + c2 * v(i-1,j,k) + c3 * v(i-1,j,k+1)) );

            Real mfy = half_value * (mf_u_yface(i,j,0) + mf_u_yface(i  ,j-1,0));
            Real mfx = half_value * (mf_v_xface(i,j,0) + mf_v_xface(i-1,j  ,0));

            Real metric_xi,metric_eta;
            metric_xi   = Eval_metric_xi_K_edge  (i,j,k,dxInv,z_node_heights);
            metric_eta  = Eval_metric_eta_K_edge (i,j,k,dxInv,z_node_heights);

            shear_stress_12(i,j,k) = half_value * ( (u(i, j, k) - u(i  , j-1, k))*dxInv[1]*mfy
                                    + (v(i, j, k) - v(i-1, j  , k))*dxInv[0]*mfx
                                    - (metric_eta)*VertGradU*mfy
                                    - (metric_xi )*VertGradV*mfx );
            stress_yx(i,j,k) = shear_stress_12(i,j,k);
        });
    }

    if (!z_lo_u_dirichlet && (xz_stress_box.smallEnd(2) == xz_face_domain.smallEnd(2)) ) {
        Box xz_plane = xz_stress_box; xz_plane.setBig(2, xz_plane.smallEnd(2));
        xz_stress_box.growLo(2,-1);

        ParallelFor(xz_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real mfx = mapfac_ux(i,j,0);

            Real metric_xi,metric_zeta;
            metric_xi   = Eval_metric_xi_J_edge  (i,j,k,dxInv,z_node_heights);
            metric_zeta = Compute_metric_zeta_EdgeJ(i,j,k,dxInv,z_node_heights);

            Real VertGradW = half_value  * dxInv[2] * ( w(i  ,j  ,k+1) + w(i-1,j  ,k+1)
                                               - w(i  ,j  ,k  ) - w(i-1,j  ,k  ) );
            VertGradW /= metric_zeta;

            Real u_grad_z = (u(i, j, k) - u(i  , j, k-1))*dxInv[2]/metric_zeta;
            stress13_mf(i,j,k) = half_value * ( u_grad_z
                                 + ( (w(i, j, k) - w(i-1, j, k  ))*dxInv[0]
                                   - (metric_xi)*VertGradW ) * mfx);
            stress_zx(i,j,k) = stress13_mf(i,j,k);

            if (stress_xz_implicit) stress_xz_implicit(i,j,k) = half_value * u_grad_z;
        });
    }
    if (!z_lo_v_dirichlet && (yz_stress_box.smallEnd(2) == yz_face_domain.smallEnd(2))) {
        Box yz_plane = yz_stress_box; yz_plane.setBig(2, yz_plane.smallEnd(2) );
        yz_stress_box.growLo(2,-1);

        ParallelFor(yz_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real mfy = mapfac_vy(i,j,0);

            Real metric_eta,metric_zeta;
            metric_eta  = Eval_metric_eta_I_edge (i,j,k,dxInv,z_node_heights);
            metric_zeta = Compute_metric_zeta_EdgeI(i,j,k,dxInv,z_node_heights);

            Real VertGradW = half_value  * dxInv[2] * ( w(i  ,j  ,k+1) + w(i  ,j-1,k+1)
                                               - w(i  ,j  ,k  ) - w(i  ,j-1,k  ) );
            VertGradW /= metric_zeta;

            Real v_grad_z = (v(i, j, k) - v(i, j  , k-1))*dxInv[2]/metric_zeta;
            stress23_mf(i,j,k) = half_value * ( v_grad_z
                                    + ( (w(i, j, k) - w(i, j-1, k  ))*dxInv[1]
                                    - (metric_eta)*VertGradW ) * mfy );
            stress_zy(i,j,k) = stress23_mf(i,j,k);

            if (stress_yz_implicit) stress_yz_implicit(i,j,k) = half_value * v_grad_z;
        });
    }

    if (!z_hi_u_dirichlet && (xz_stress_box.bigEnd(2) == xz_face_domain.bigEnd(2))) {
        Box xz_plane = xz_stress_box; xz_plane.setSmall(2, xz_plane.bigEnd(2) );
        xz_stress_box.growHi(2,-1);

        ParallelFor(xz_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real mfx = mapfac_ux(i,j,0);

            Real metric_zeta;
            metric_zeta = Compute_metric_zeta_EdgeJ(i,j,k,dxInv,z_node_heights);

            Real u_grad_z = (u(i, j, k) - u(i  , j, k-1))*dxInv[2]/metric_zeta;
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

            Real metric_zeta;
            metric_zeta = Compute_metric_zeta_EdgeI(i,j,k,dxInv,z_node_heights);

            Real v_grad_z = (v(i, j, k) - v(i, j  , k-1))*dxInv[2]/metric_zeta;
            stress23_mf(i,j,k) = half_value * ( v_grad_z
                                    + (w(i, j, k) - w(i, j-1, k  ))*dxInv[1]*mfy );
            stress_zy(i,j,k) = stress23_mf(i,j,k);

            if (stress_yz_implicit) stress_yz_implicit(i,j,k) = half_value * v_grad_z;
        });
    }

    ParallelFor(bx_zone, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
        Real dz0  = fourth * ( z_node_heights(i,j,k+1) + z_node_heights(i,j+1,k+1) + z_node_heights(i+1,j,k+1) + z_node_heights(i+1,j+1,k+1)
                             - z_node_heights(i,j,k-1) - z_node_heights(i,j+1,k-1) - z_node_heights(i+1,j,k-1) - z_node_heights(i+1,j+1,k-1) );
        Real inv_dz_below = one / dz0;

        Real VertGradU = (k == 0) ?
                            inv_dz_below * ( u(i  ,j  ,k+1) + u(i+1,j  ,k+1)
                                   - u(i  ,j  ,k  ) - u(i+1,j  ,k  ) ) :
                   half_value * inv_dz_below * ( u(i  ,j  ,k+1) + u(i+1,j  ,k+1)
                                   - u(i  ,j  ,k-1) - u(i+1,j  ,k-1) );
        Real VertGradV = (k == 0) ?
                            inv_dz_below * ( v(i  ,j  ,k+1) + v(i  ,j+1,k+1)
                                   - v(i  ,j  ,k  ) - v(i  ,j+1,k  ) ) :
                   half_value * inv_dz_below * ( v(i  ,j  ,k+1) + v(i  ,j+1,k+1)
                                   - v(i  ,j  ,k-1) - v(i  ,j+1,k-1) );

        Real mfx = mf_scale_x(i,j,0);
        Real mfy = mf_scale_y(i,j,0);

        Real metric_xi,metric_eta,metric_zeta;
        metric_xi   = Evaluate_Metric_xi_AtCellCenter  (i,j,k,dxInv,z_node_heights);
        metric_eta  = Evaluate_Metric_eta_AtCellCenter (i,j,k,dxInv,z_node_heights);
        metric_zeta = detJ(i,j,k);

        stress_xx(i,j,k) = ( (u(i+1, j, k) - u(i, j, k))*dxInv[0] - metric_xi*VertGradU  ) * mfx;
        stress_yy(i,j,k) = ( (v(i, j+1, k) - v(i, j, k))*dxInv[1] - metric_eta*VertGradV ) * mfy;
        stress_zz(i,j,k) = ( w(i, j, k+1) - w(i, j, k) )*dxInv[2]/metric_zeta;
    });

    ParallelFor(xy_stress_box,xz_stress_box,yz_stress_box,
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
        Real dz0  = ( z_node_heights(i,j,k+1) - z_node_heights(i,j,k-1) );
        Real inv_dz_below = one / dz0;

        Real VertGradU = (k == 0) ?
                            inv_dz_below * ( u(i  ,j  ,k+1) + u(i  ,j-1,k+1)
                                   - u(i  ,j  ,k  ) - u(i  ,j-1,k  ) ) :
                   half_value * inv_dz_below * ( u(i  ,j  ,k+1) + u(i  ,j-1,k+1)
                                   - u(i  ,j  ,k-1) - u(i  ,j-1,k-1) );
        Real VertGradV = (k == 0) ?
                            inv_dz_below * ( v(i  ,j  ,k+1) + v(i-1,j  ,k+1)
                                   - v(i  ,j  ,k  ) - v(i-1,j  ,k  ) ) :
                   half_value * inv_dz_below * ( v(i  ,j  ,k+1) + v(i-1,j  ,k+1)
                                   - v(i  ,j  ,k-1) - v(i-1,j  ,k-1) );

        Real mfy = half_value * (mf_u_yface(i,j,0) + mf_u_yface(i  ,j-1,0));
        Real mfx = half_value * (mf_v_xface(i,j,0) + mf_v_xface(i-1,j  ,0));

        Real metric_xi,metric_eta;
        metric_xi   = Eval_metric_xi_K_edge  (i,j,k,dxInv,z_node_heights);
        metric_eta  = Eval_metric_eta_K_edge (i,j,k,dxInv,z_node_heights);

        shear_stress_12(i,j,k) = half_value * ( (u(i, j, k) - u(i  , j-1, k))*dxInv[1]*mfy
                                + (v(i, j, k) - v(i-1, j  , k))*dxInv[0]*mfx
                                - (metric_eta)*VertGradU*mfy
                                - (metric_xi )*VertGradV*mfx );
        stress_yx(i,j,k) = shear_stress_12(i,j,k);
    },
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
        Real dz0  = half_value * ( z_node_heights(i,j,k+1) + z_node_heights(i,j+1,k+1)
                             - z_node_heights(i,j,k-1) - z_node_heights(i,j+1,k-1) );
        Real inv_dz_below = one / dz0;

        Real VertGradW = half_value * inv_dz_below * ( w(i  ,j  ,k+1) + w(i-1,j  ,k+1)
                                      - w(i  ,j  ,k-1) - w(i-1,j  ,k-1) );

        Real mfx = mapfac_ux(i,j,0);

        Real metric_xi,metric_zeta;
        metric_xi   = Eval_metric_xi_J_edge  (i,j,k,dxInv,z_node_heights);
        metric_zeta = Compute_metric_zeta_EdgeJ(i,j,k,dxInv,z_node_heights);

        Real u_grad_z = (u(i, j, k) - u(i  , j, k-1))*dxInv[2]/metric_zeta;
        stress13_mf(i,j,k) = half_value * ( u_grad_z
                                + ( (w(i, j, k) - w(i-1, j, k  ))*dxInv[0]
                                - (metric_xi)*VertGradW ) * mfx );
        stress_zx(i,j,k) = stress13_mf(i,j,k);

        if (stress_xz_implicit) stress_xz_implicit(i,j,k) = half_value * u_grad_z;
    },
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
        Real dz0  = half_value * ( z_node_heights(i,j,k+1) + z_node_heights(i+1,j,k+1)
                             - z_node_heights(i,j,k-1) - z_node_heights(i+1,j,k-1) );
        Real inv_dz_below = one / dz0;

        Real VertGradW = half_value * inv_dz_below * ( w(i  ,j  ,k+1) + w(i  ,j-1,k+1)
                                      - w(i  ,j  ,k-1) - w(i  ,j-1,k-1) );

        Real mfy = mapfac_vy(i,j,0);

        Real metric_eta,metric_zeta;
        metric_eta  = Eval_metric_eta_I_edge (i,j,k,dxInv,z_node_heights);
        metric_zeta = Compute_metric_zeta_EdgeI(i,j,k,dxInv,z_node_heights);

        Real v_grad_z = (v(i, j, k) - v(i, j  , k-1))*dxInv[2]/metric_zeta;
        stress23_mf(i,j,k) = half_value * ( v_grad_z
                                + ( (w(i, j, k) - w(i, j-1, k  ))*dxInv[1]
                                - (metric_eta)*VertGradW ) * mfy );
        stress_zy(i,j,k) = stress23_mf(i,j,k);

        if (stress_yz_implicit) stress_yz_implicit(i,j,k) = half_value * v_grad_z;
    });

    if (y_lo_u_dirichlet) {
        Box xy_plane = xy_stress_box_init; xy_plane.setSmall(1, xy_face_domain.smallEnd(1)); xy_plane.setBig(1, xy_face_domain.smallEnd(1));
        bool check_upwind_sign = (edge_rec_ptr[BoundaryFieldIds::x_vel_bc].lo(1) == AtmSimBCType::ext_dir_flow_aware) ? true : false;

        ParallelFor(xy_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real dz0  = ( z_node_heights(i,j,k+1) - z_node_heights(i,j,k-1) );
            Real inv_dz_below = one / dz0;

            Real VertGradU = (k == 0) ?
                                inv_dz_below * ( u(i  ,j  ,k+1) + u(i  ,j-1,k+1)
                                       - u(i  ,j  ,k  ) - u(i  ,j-1,k  ) ) :
                       half_value * inv_dz_below * ( u(i  ,j  ,k+1) + u(i  ,j-1,k+1)
                                       - u(i  ,j  ,k-1) - u(i  ,j-1,k-1) );
            Real VertGradV = (k == 0) ?
                                inv_dz_below * ( v(i  ,j  ,k+1) + v(i-1,j  ,k+1)
                                       - v(i  ,j  ,k  ) - v(i-1,j  ,k  ) ) :
                       half_value * inv_dz_below * ( v(i  ,j  ,k+1) + v(i-1,j  ,k+1)
                                       - v(i  ,j  ,k-1) - v(i-1,j  ,k-1) );

            Real mfy = half_value * (mf_u_yface(i,j,0) + mf_u_yface(i  ,j-1,0));
            Real mfx = half_value * (mf_v_xface(i,j,0) + mf_v_xface(i-1,j  ,0));

            Real metric_xi   = Eval_metric_xi_K_edge  (i,j,k,dxInv,z_node_heights);
            Real metric_eta  = Eval_metric_eta_K_edge (i,j,k,dxInv,z_node_heights);

            if (!check_upwind_sign || v(i,dom_lo.y,k) >= zero) {
                shear_stress_12(i,j,k) = half_value * ( (-(Real(8.)/three) * u(i,j-1,k) + three * u(i,j,k) - (one/three) * u(i,j+1,k))*dxInv[1]*mfy
                                        + (v(i, j, k) - v(i-1, j, k))*dxInv[0]*mfx
                                        - (metric_eta)*VertGradU*mfy
                                        - (metric_xi )*VertGradV*mfx );
            } else {
                shear_stress_12(i,j,k) = half_value * ( (u(i, j, k) - u(i  , j-1, k))*dxInv[1]*mfy
                                        + (v(i, j, k) - v(i-1, j  , k))*dxInv[0]*mfx
                                        - (metric_eta)*VertGradU*mfy
                                        - (metric_xi )*VertGradV*mfx );
            }
            stress_yx(i,j,k) = shear_stress_12(i,j,k);
        });
    }
    if (y_hi_u_dirichlet) {
        Box xy_plane = xy_stress_box_init; xy_plane.setSmall(1, xy_face_domain.bigEnd(1)); xy_plane.setBig(1, xy_face_domain.bigEnd(1));
        bool check_upwind_sign = (edge_rec_ptr[BoundaryFieldIds::x_vel_bc].hi(1) == AtmSimBCType::ext_dir_flow_aware) ? true : false;

        ParallelFor(xy_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real dz0  = ( z_node_heights(i,j,k+1) - z_node_heights(i,j,k-1) );
            Real inv_dz_below = one / dz0;

            Real VertGradU = (k == 0) ?
                                inv_dz_below * ( u(i  ,j  ,k+1) + u(i  ,j-1,k+1)
                                       - u(i  ,j  ,k  ) - u(i  ,j-1,k  ) ) :
                       half_value * inv_dz_below * ( u(i  ,j  ,k+1) + u(i  ,j-1,k+1)
                                       - u(i  ,j  ,k-1) - u(i  ,j-1,k-1) );
            Real VertGradV = (k == 0) ?
                                inv_dz_below * ( v(i  ,j  ,k+1) + v(i-1,j  ,k+1)
                                       - v(i  ,j  ,k  ) - v(i-1,j  ,k  ) ) :
                       half_value * inv_dz_below * ( v(i  ,j  ,k+1) + v(i-1,j  ,k+1)
                                       - v(i  ,j  ,k-1) - v(i-1,j  ,k-1) );

            Real mfy = half_value * (mf_u_yface(i,j,0) + mf_u_yface(i  ,j-1,0));
            Real mfx = half_value * (mf_v_xface(i,j,0) + mf_v_xface(i-1,j  ,0));

            Real metric_xi   = Eval_metric_xi_K_edge  (i,j,k,dxInv,z_node_heights);
            Real metric_eta  = Eval_metric_eta_K_edge (i,j,k,dxInv,z_node_heights);

            if (!check_upwind_sign || v(i,dom_hi.y+1,k) <= zero) {
                shear_stress_12(i,j,k) = half_value * ( -(-(Real(8.)/three) * u(i,j,k) + three * u(i,j-1,k) - (one/three) * u(i,j-2,k))*dxInv[1]*mfy +
                                        + (v(i, j, k) - v(i-1, j, k))*dxInv[0]*mfx
                                        - (metric_eta)*VertGradU*mfy
                                        - (metric_xi )*VertGradV*mfx );
            } else {
                shear_stress_12(i,j,k) = half_value * ( (u(i, j, k) - u(i  , j-1, k))*dxInv[1]*mfy
                                        + (v(i, j, k) - v(i-1, j  , k))*dxInv[0]*mfx
                                        - (metric_eta)*VertGradU*mfy
                                        - (metric_xi )*VertGradV*mfx );
            }
            stress_yx(i,j,k) = shear_stress_12(i,j,k);
        });
    }

    if (y_lo_w_dirichlet) {
        Box yz_plane = yz_stress_box_init; yz_plane.setSmall(1, yz_face_domain.smallEnd(1)); yz_plane.setBig(1, yz_face_domain.smallEnd(1));
        yz_plane.setSmall(2, yz_plane.smallEnd(2)+1 ); yz_plane.setBig(2, yz_plane.bigEnd(2)-1 );
        bool check_upwind_sign = (edge_rec_ptr[BoundaryFieldIds::z_vel_bc].lo(1) == AtmSimBCType::ext_dir_flow_aware) ? true : false;

        ParallelFor(yz_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real dz0  = half_value * ( z_node_heights(i,j,k+1) + z_node_heights(i+1,j,k+1)
                                 - z_node_heights(i,j,k-1) - z_node_heights(i+1,j,k-1) );
            Real inv_dz_below = one / dz0;

            Real VertGradW = half_value * inv_dz_below * ( w(i  ,j  ,k+1) + w(i  ,j-1,k+1)
                                          - w(i  ,j  ,k-1) - w(i  ,j-1,k-1) );

            Real mfy = mapfac_vy(i,j,0);

            Real metric_eta  = Eval_metric_eta_I_edge (i,j,k,dxInv,z_node_heights);
            Real metric_zeta = Compute_metric_zeta_EdgeI(i,j,k,dxInv,z_node_heights);

            Real v_grad_z = (v(i, j, k) - v(i, j, k-1))*dxInv[2]/metric_zeta;
            if (!check_upwind_sign || v(i,dom_lo.y,k) >= zero) {
                stress23_mf(i,j,k) = half_value * ( v_grad_z
                                        + ( (-(Real(8.)/three) * w(i,j-1,k) + three * w(i,j  ,k) - (one/three) * w(i,j+1,k))*dxInv[1]
                                        - (metric_eta)*VertGradW ) * mfy );
            } else {
                stress23_mf(i,j,k) = half_value * ( v_grad_z
                                        + ( (w(i, j, k) - w(i, j-1, k  ))*dxInv[1]
                                        - (metric_eta)*VertGradW ) * mfy );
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
            Real dz0  = half_value * ( z_node_heights(i,j,k+1) + z_node_heights(i+1,j,k+1)
                                 - z_node_heights(i,j,k-1) - z_node_heights(i+1,j,k-1) );
            Real inv_dz_below = one / dz0;

            Real VertGradW = half_value * inv_dz_below * ( w(i  ,j  ,k+1) + w(i  ,j-1,k+1)
                                          - w(i  ,j  ,k-1) - w(i  ,j-1,k-1) );

            Real mfy = mapfac_vy(i,j,0);

            Real metric_eta  = Eval_metric_eta_I_edge (i,j,k,dxInv,z_node_heights);
            Real metric_zeta = Compute_metric_zeta_EdgeI(i,j,k,dxInv,z_node_heights);

            Real v_grad_z = (v(i, j, k) - v(i, j, k-1))*dxInv[2]/metric_zeta;
            if (!check_upwind_sign || v(i,dom_hi.y+1,k) <= zero) {
                stress23_mf(i,j,k) = half_value * ( v_grad_z
                                        - ( (-(Real(8.)/three) * w(i,j  ,k) + three * w(i,j-1,k) - (one/three) * w(i,j-2,k))*dxInv[1]
                                        - (metric_eta)*VertGradW ) * mfy );
            } else {
                stress23_mf(i,j,k) = half_value * ( v_grad_z
                                        + ( (w(i, j, k) - w(i, j-1, k  ))*dxInv[1]
                                        - (metric_eta)*VertGradW ) * mfy );
            }
            stress_zy(i,j,k) = stress23_mf(i,j,k);

            if (stress_yz_implicit) stress_yz_implicit(i,j,k) = half_value * v_grad_z;
        });
    }

    if (x_lo_v_dirichlet) {
        Box xy_plane = xy_stress_box_init; xy_plane.setSmall(0, xy_face_domain.smallEnd(0)); xy_plane.setBig(0, xy_face_domain.smallEnd(0));
        bool check_upwind_sign = (edge_rec_ptr[BoundaryFieldIds::y_vel_bc].lo(0) == AtmSimBCType::ext_dir_flow_aware) ? true : false;

        ParallelFor(xy_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real inv_vert_dist = (k == 0) ? one / (z_node_heights(i,j,k+2) - z_node_heights(i,j,k  )) :
                                       one / (z_node_heights(i,j,k+2) + z_node_heights(i,j,k+1) - z_node_heights(i,j,k) - z_node_heights(i,j,k-1));

            Real VertGradU = (k == 0) ?
                            inv_vert_dist * ( u(i  ,j  ,k+1) + u(i  ,j-1,k+1)
                                       - u(i  ,j  ,k  ) - u(i  ,j-1,k  ) ) :
                            inv_vert_dist * ( u(i  ,j  ,k+1) + u(i  ,j-1,k+1)
                                       - u(i  ,j  ,k-1) - u(i  ,j-1,k-1) );
            Real VertGradV = (k == 0) ?
                            inv_vert_dist * ( v(i  ,j  ,k+1) + v(i-1,j  ,k+1)
                                       - v(i  ,j  ,k  ) - v(i-1,j  ,k  ) ) :
                            inv_vert_dist * ( v(i  ,j  ,k+1) + v(i-1,j  ,k+1)
                                       - v(i  ,j  ,k-1) - v(i-1,j  ,k-1) );

            Real mfy = half_value * (mf_u_yface(i,j,0) + mf_u_yface(i  ,j-1,0));
            Real mfx = half_value * (mf_v_xface(i,j,0) + mf_v_xface(i-1,j  ,0));

            Real metric_xi   = Eval_metric_xi_K_edge  (i,j,k,dxInv,z_node_heights);
            Real metric_eta  = Eval_metric_eta_K_edge (i,j,k,dxInv,z_node_heights);

            if (!check_upwind_sign || u(dom_lo.x,j,k) >= zero) {
                shear_stress_12(i,j,k) = half_value * ( (u(i, j, k) - u(i, j-1, k) )*dxInv[1]*mfy
                                        + (-(Real(8.)/three) * v(i-1,j,k) + three * v(i,j,k) - (one/three) * v(i+1,j,k))*dxInv[0]*mfx
                                        - (metric_eta)*VertGradU*mfy
                                        - (metric_xi )*VertGradV*mfx );
            } else {
                shear_stress_12(i,j,k) = half_value * ( (u(i, j, k) - u(i  , j-1, k))*dxInv[1]*mfy
                                        + (v(i, j, k) - v(i-1, j  , k))*dxInv[0]*mfx
                                        - (metric_eta)*VertGradU*mfy
                                        - (metric_xi )*VertGradV*mfx );
            }
            stress_yx(i,j,k) = shear_stress_12(i,j,k);
        });
    }
    if (x_hi_v_dirichlet) {
        Box xy_plane = xy_stress_box_init; xy_plane.setSmall(0, xy_face_domain.bigEnd(0)); xy_plane.setBig(0, xy_face_domain.bigEnd(0));
        bool check_upwind_sign = (edge_rec_ptr[BoundaryFieldIds::y_vel_bc].hi(0) == AtmSimBCType::ext_dir_flow_aware) ? true : false;

        ParallelFor(xy_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real inv_vert_dist = (k == 0) ? one / (z_node_heights(i,j,k+2) - z_node_heights(i,j,k  )) :
                                       one / (z_node_heights(i,j,k+2) + z_node_heights(i,j,k+1) - z_node_heights(i,j,k) - z_node_heights(i,j,k-1));

            Real VertGradU = (k == 0) ?
                            inv_vert_dist * ( u(i  ,j  ,k+1) + u(i  ,j-1,k+1)
                                       - u(i  ,j  ,k  ) - u(i  ,j-1,k  ) ) :
                            inv_vert_dist * ( u(i  ,j  ,k+1) + u(i  ,j-1,k+1)
                                       - u(i  ,j  ,k-1) - u(i  ,j-1,k-1) );
            Real VertGradV = (k == 0) ?
                            inv_vert_dist * ( v(i  ,j  ,k+1) + v(i-1,j  ,k+1)
                                       - v(i  ,j  ,k  ) - v(i-1,j  ,k  ) ) :
                            inv_vert_dist * ( v(i  ,j  ,k+1) + v(i-1,j  ,k+1)
                                       - v(i  ,j  ,k-1) - v(i-1,j  ,k-1) );

            Real mfy = half_value * (mf_u_yface(i,j,0) + mf_u_yface(i  ,j-1,0));
            Real mfx = half_value * (mf_v_xface(i,j,0) + mf_v_xface(i-1,j  ,0));

            Real metric_xi   = Eval_metric_xi_K_edge  (i,j,k,dxInv,z_node_heights);
            Real metric_eta  = Eval_metric_eta_K_edge (i,j,k,dxInv,z_node_heights);

            if (!check_upwind_sign || u(dom_hi.x+1,j,k) <= zero) {
                shear_stress_12(i,j,k) = half_value * ( (u(i, j, k) - u(i, j-1, k) )*dxInv[1]*mfy
                                        - (-(Real(8.)/three) * v(i,j,k) + three * v(i-1,j,k) - (one/three) * v(i-2,j,k))*dxInv[0]*mfx
                                        - (metric_eta)*VertGradU*mfy
                                        - (metric_xi )*VertGradV*mfx );
            } else {
                shear_stress_12(i,j,k) = half_value * ( (u(i, j, k) - u(i  , j-1, k))*dxInv[1]*mfy
                                        + (v(i, j, k) - v(i-1, j  , k))*dxInv[0]*mfx
                                        - (metric_eta)*VertGradU*mfy
                                        - (metric_xi )*VertGradV*mfx );
            }
            stress_yx(i,j,k) = shear_stress_12(i,j,k);
        });
    }

    if (x_lo_w_dirichlet) {
        Box xz_plane = xz_stress_box_init; xz_plane.setSmall(0, xz_face_domain.smallEnd(0)); xz_plane.setBig(0, xz_face_domain.smallEnd(0));
        xz_plane.setSmall(2, xz_plane.smallEnd(2)+1 ); xz_plane.setBig(2, xz_plane.bigEnd(2)-1 );
        bool check_upwind_sign = (edge_rec_ptr[BoundaryFieldIds::z_vel_bc].lo(0) == AtmSimBCType::ext_dir_flow_aware) ? true : false;

        ParallelFor(xz_plane,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real dz0  = half_value * ( z_node_heights(i,j,k+1) + z_node_heights(i,j+1,k+1)
                                 - z_node_heights(i,j,k-1) - z_node_heights(i,j+1,k-1) );
            Real inv_dz_below = one / dz0;

            Real VertGradW = half_value * inv_dz_below * ( w(i  ,j  ,k+1) + w(i-1,j  ,k+1)
                                          - w(i  ,j  ,k-1) - w(i-1,j  ,k-1) );
            Real mfx = mapfac_ux(i,j,0);

            Real metric_xi   = Eval_metric_xi_J_edge  (i,j,k,dxInv,z_node_heights);
            Real metric_zeta = Compute_metric_zeta_EdgeJ(i,j,k,dxInv,z_node_heights);

            Real u_grad_z = (u(i, j, k) - u(i, j, k-1))*dxInv[2]/metric_zeta;
            if (!check_upwind_sign || u(dom_lo.x,j,k) >= zero) {
                 stress13_mf(i,j,k) = half_value * ( u_grad_z
                                         + ( (-(Real(8.)/three) * w(i-1,j,k) + three * w(i,j,k) - (one/three) * w(i+1,j,k))*dxInv[0]
                                         - (metric_xi)*VertGradW ) * mfx );
            } else {
                stress13_mf(i,j,k) = half_value * ( u_grad_z
                                        + ( (w(i, j, k) - w(i-1, j, k  ))*dxInv[0]
                                        - (metric_xi)*VertGradW ) * mfx );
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
            Real dz0  = half_value * ( z_node_heights(i,j,k+1) + z_node_heights(i,j+1,k+1)
                                 - z_node_heights(i,j,k-1) - z_node_heights(i,j+1,k-1) );
            Real inv_dz_below = one / dz0;

            Real VertGradW = half_value * inv_dz_below * ( w(i  ,j  ,k+1) + w(i-1,j  ,k+1)
                                          - w(i  ,j  ,k-1) - w(i-1,j  ,k-1) );

            Real mfx = mapfac_ux(i,j,0);

            Real metric_xi   = Eval_metric_xi_J_edge  (i,j,k,dxInv,z_node_heights);
            Real metric_zeta = Compute_metric_zeta_EdgeJ(i,j,k,dxInv,z_node_heights);

            Real u_grad_z = (u(i, j, k) - u(i, j, k-1))*dxInv[2]/metric_zeta;
            if (!check_upwind_sign || u(dom_hi.x+1,j,k) <= zero) {
                stress13_mf(i,j,k) = half_value * ( u_grad_z
                                        - ( (-(Real(8.)/three) * w(i,j,k) + three * w(i-1,j,k) - (one/three) * w(i-2,j,k))*dxInv[0]
                                        - (metric_xi)*VertGradW ) * mfx );
            } else {
                stress13_mf(i,j,k) = half_value * ( u_grad_z
                                        + ( (w(i, j, k) - w(i-1, j, k  ))*dxInv[0]
                                        - (metric_xi)*VertGradW ) * mfx );
            }
            stress_zx(i,j,k) = stress13_mf(i,j,k);

            if (stress_xz_implicit) stress_xz_implicit(i,j,k) = half_value * u_grad_z;
        });
    }
}

void
ComputeStressConstViscosity_T (Box bx_zone, Box xy_stress_box, Box xz_stress_box, Box yz_stress_box, Real visc_eff,
                         const Array4<const Real>& cell_values,
                         const Array4<const Real>& dilatation_arr,
                         const Array4<const Real>& z_node_heights,
                         const Array4<const Real>& detJ,
                         const GpuArray<Real, AMREX_SPACEDIM>& dxInv,
                         const Array4<const Real>& mf_scale_x,
                         const Array4<const Real>& mapfac_ux,
                         const Array4<const Real>& mf_v_xface,
                         const Array4<const Real>& mf_scale_y,
                         const Array4<const Real>& mf_u_yface,
                         const Array4<const Real>& mapfac_vy,
                         Array4<Real>& stress_xx, Array4<Real>& stress_yy, Array4<Real>& stress_zz,
                         Array4<Real>& shear_stress_12, Array4<Real>& stress_yx,
                         Array4<Real>& stress13_mf, Array4<Real>& stress_zx,
                         Array4<Real>& stress23_mf, Array4<Real>& stress_zy,
                         Array4<Real>& stress_xz_implicit,
                         Array4<Real>& stress_yz_implicit,
                         const bool terrain_implicit)
{

    FArrayBox temp;
    Box gbx = bx_zone;
    gbx.grow(IntVect(0,0,1));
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

    Box cell_box_trimmed  = bx_zone;
    cell_box_trimmed.grow(IntVect(-1,-1,0));

    Real DivTraceCoef   = (one/three);
    ParallelFor(bx_zone, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {

        stress_xx(i,j,k) -= DivTraceCoef*dilatation_arr(i,j,k);
        stress_yy(i,j,k) -= DivTraceCoef*dilatation_arr(i,j,k);
        stress_zz(i,j,k) -= DivTraceCoef*dilatation_arr(i,j,k);
    });

    ParallelFor(cell_box_trimmed,
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        Real mfx = mf_scale_x(i,j,0);
        Real mfy = mf_scale_y(i,j,0);

        Real metric_xi,metric_eta;
        metric_xi   = Evaluate_Metric_xi_AtCellCenter  (i,j,k,dxInv,z_node_heights);
        metric_eta  = Evaluate_Metric_eta_AtCellCenter (i,j,k,dxInv,z_node_heights);

        Real stress_zx_bar = fourth * ( stress_zx(i  , j  , k  ) + stress_zx(i+1, j  , k  )
                                 + stress_zx(i  , j  , k+1) + stress_zx(i+1, j  , k+1) );
        Real stress_zy_bar = fourth * ( stress_zy(i  , j  , k  ) + stress_zy(i  , j+1, k  )
                                 + stress_zy(i  , j  , k+1) + stress_zy(i  , j+1, k+1) );
        Real visc_tot   = rho_visc(i,j,k);

        stress_zz(i,j,k) -= metric_xi*mfx*stress_zx_bar + metric_eta*mfy*stress_zy_bar;
        stress_zz(i,j,k) *= -visc_tot;

    });

    {
        Box xz_plane = xz_stress_box; xz_plane.setBig(2, xz_plane.smallEnd(2) );
        xz_stress_box.growLo(2,-1);
        Box yz_plane = yz_stress_box; yz_plane.setBig(2, yz_plane.smallEnd(2) );
        yz_stress_box.growLo(2,-1);
        ParallelFor(xz_plane,yz_plane,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            Real mfx = mapfac_ux(i,j,0);
            Real mfy = mf_u_yface(i,j,0);

            Real metric_xi,metric_eta,metric_zeta;
            metric_xi   = Eval_metric_xi_J_edge  (i,j,k,dxInv,z_node_heights);
            metric_eta  = Eval_metric_eta_J_edge (i,j,k,dxInv,z_node_heights);
            metric_zeta = Compute_metric_zeta_EdgeJ(i,j,k,dxInv,z_node_heights);

            Real stress_xx_lo  = half_value * ( stress_xx(i  , j  , k  ) + stress_xx(i-1, j  , k  ) );
            Real stress_xx_hi  = half_value * ( stress_xx(i  , j  , k+1) + stress_xx(i-1, j  , k+1) );
            Real stress_xx_bar = Real(1.5)*stress_xx_lo - half_value*stress_xx_hi;

            Real stress_xy_lo  = half_value * ( shear_stress_12(i  , j  , k  ) + shear_stress_12(i  , j+1, k  ) );
            Real stress_xy_hi  = half_value * ( shear_stress_12(i  , j  , k+1) + shear_stress_12(i  , j+1, k+1) );
            Real stress_xy_bar = Real(1.5)*stress_xy_lo - half_value*stress_xy_hi;

            Real visc_tot = fourth*( rho_visc(i-1, j, k  ) + rho_visc(i, j, k  )
                                 + rho_visc(i-1, j, k-1) + rho_visc(i, j, k-1) );

            stress13_mf(i,j,k) -= metric_xi*mfx*stress_xx_bar + metric_eta*mfy*stress_xy_bar;
            stress13_mf(i,j,k) *= -visc_tot;
            if (stress_xz_implicit) { stress_xz_implicit(i,j,k) *= -visc_tot; }

            stress_zx(i,j,k) *= -visc_tot*metric_zeta/mfy;
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            Real mfx = mf_v_xface(i,j,0);
            Real mfy = mapfac_vy(i,j,0);

            Real metric_xi,metric_eta,metric_zeta;
            metric_xi   = Eval_metric_xi_I_edge  (i,j,k,dxInv,z_node_heights);
            metric_eta  = Eval_metric_eta_I_edge (i,j,k,dxInv,z_node_heights);
            metric_zeta = Compute_metric_zeta_EdgeI(i,j,k,dxInv,z_node_heights);

            Real stress_yx_lo  = half_value * ( stress_yx(i  , j  , k  ) + stress_yx(i+1, j  , k  ) );
            Real stress_yx_hi  = half_value * ( stress_yx(i  , j  , k+1) + stress_yx(i+1, j  , k+1) );
            Real stress_yx_bar = Real(1.5)*stress_yx_lo - half_value*stress_yx_hi;

            Real stress_yy_lo  = half_value * ( stress_yy(i  , j  , k  ) + stress_yy(i  , j-1, k  ) );
            Real stress_yy_hi  = half_value * ( stress_yy(i  , j  , k+1) + stress_yy(i  , j-1, k+1) );
            Real stress_yy_bar = Real(1.5)*stress_yy_lo - half_value*stress_yy_hi;

            Real visc_tot = fourth*( rho_visc(i, j-1, k  ) + rho_visc(i, j, k  )
                                 + rho_visc(i, j-1, k-1) + rho_visc(i, j, k-1) );

            stress23_mf(i,j,k) -= metric_xi*mfx*stress_yx_bar + metric_eta*mfy*stress_yy_bar;
            stress23_mf(i,j,k) *= -visc_tot;
            if (stress_yz_implicit) { stress_yz_implicit(i,j,k) *= -visc_tot; }

            stress_zy(i,j,k) *= -visc_tot*metric_zeta/mfx;
        });
    }
    {
        Box xz_plane = xz_stress_box; xz_plane.setSmall(2, xz_plane.bigEnd(2) );
        xz_stress_box.growHi(2,-1);
        Box yz_plane = yz_stress_box; yz_plane.setSmall(2, yz_plane.bigEnd(2) );
        yz_stress_box.growHi(2,-1);
        ParallelFor(xz_plane,yz_plane,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            Real mfx = mapfac_ux(i,j,0);
            Real mfy = mf_u_yface(i,j,0);

            Real metric_xi,metric_eta,metric_zeta;
            metric_xi   = Eval_metric_xi_J_edge  (i,j,k,dxInv,z_node_heights);
            metric_eta  = Eval_metric_eta_J_edge (i,j,k,dxInv,z_node_heights);
            metric_zeta = Compute_metric_zeta_EdgeJ(i,j,k,dxInv,z_node_heights);

            Real stress_xx_lo  = half_value * ( stress_xx(i  , j  , k-2) + stress_xx(i-1, j  , k-2) );
            Real stress_xx_hi  = half_value * ( stress_xx(i  , j  , k-1) + stress_xx(i-1, j  , k-1) );
            Real stress_xx_bar = Real(1.5)*stress_xx_hi - half_value*stress_xx_lo;

            Real stress_xy_lo  = half_value * ( shear_stress_12(i  , j  , k-2) + shear_stress_12(i  , j+1, k-2) );
            Real stress_xy_hi  = half_value * ( shear_stress_12(i  , j  , k-1) + shear_stress_12(i  , j+1, k-1) );
            Real stress_xy_bar = Real(1.5)*stress_xy_hi - half_value*stress_xy_lo;

            Real visc_tot = fourth*( rho_visc(i-1, j, k  ) + rho_visc(i, j, k  )
                                 + rho_visc(i-1, j, k-1) + rho_visc(i, j, k-1) );

            stress13_mf(i,j,k) -= metric_xi*mfx*stress_xx_bar + metric_eta*mfy*stress_xy_bar;
            stress13_mf(i,j,k) *= -visc_tot;
            if (stress_xz_implicit) { stress_xz_implicit(i,j,k) *= -visc_tot; }

            stress_zx(i,j,k) *= -visc_tot*metric_zeta/mfy;
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            Real mfx = mf_v_xface(i,j,0);
            Real mfy = mapfac_vy(i,j,0);

            Real metric_xi,metric_eta,metric_zeta;
            metric_xi   = Eval_metric_xi_I_edge  (i,j,k,dxInv,z_node_heights);
            metric_eta  = Eval_metric_eta_I_edge (i,j,k,dxInv,z_node_heights);
            metric_zeta = Compute_metric_zeta_EdgeI(i,j,k,dxInv,z_node_heights);

            Real stress_yx_lo  = half_value * ( stress_yx(i  , j  , k-2) + stress_yx(i+1, j  , k-2) );
            Real stress_yx_hi  = half_value * ( stress_yx(i  , j  , k-1) + stress_yx(i+1, j  , k-1) );
            Real stress_yx_bar = Real(1.5)*stress_yx_hi - half_value*stress_yx_lo;

            Real stress_yy_lo  = half_value * ( stress_yy(i  , j  , k-2) + stress_yy(i  , j-1, k-2) );
            Real stress_yy_hi  = half_value * ( stress_yy(i  , j  , k-1) + stress_yy(i  , j-1, k-1) );
            Real stress_yy_bar = Real(1.5)*stress_yy_hi - half_value*stress_yy_lo;

            Real visc_tot = fourth*( rho_visc(i, j-1, k  ) + rho_visc(i, j, k  )
                                 + rho_visc(i, j-1, k-1) + rho_visc(i, j, k-1) );

            stress23_mf(i,j,k) -= metric_xi*mfx*stress_yx_bar + metric_eta*mfy*stress_yy_bar;
            stress23_mf(i,j,k) *= -visc_tot;
            if (stress_yz_implicit) { stress_yz_implicit(i,j,k) *= -visc_tot; }

            stress_zy(i,j,k) *= -visc_tot*metric_zeta/mfx;
        });
    }

    ParallelFor(xz_stress_box,yz_stress_box,
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        Real mfx = mapfac_ux(i,j,0);
        Real mfy = mf_u_yface(i,j,0);

        Real metric_xi,metric_eta,metric_zeta;
        metric_xi   = Eval_metric_xi_J_edge  (i,j,k,dxInv,z_node_heights);
        metric_eta  = Eval_metric_eta_J_edge (i,j,k,dxInv,z_node_heights);
        metric_zeta = Compute_metric_zeta_EdgeJ(i,j,k,dxInv,z_node_heights);

        Real stress_xx_bar = fourth * ( stress_xx(i  , j  , k  ) + stress_xx(i-1, j  , k  )
                                 + stress_xx(i  , j  , k-1) + stress_xx(i-1, j  , k-1) );
        Real stress_xy_bar = fourth * ( shear_stress_12(i  , j  , k  ) + shear_stress_12(i  , j+1, k  )
                                 + shear_stress_12(i  , j  , k-1) + shear_stress_12(i  , j+1, k-1) );
        Real visc_tot = fourth * ( rho_visc(i-1, j  , k  ) + rho_visc(i  , j  , k  )
                               + rho_visc(i-1, j  , k-1) + rho_visc(i  , j  , k-1) );

        stress13_mf(i,j,k) -= metric_xi*mfx*stress_xx_bar + metric_eta*mfy*stress_xy_bar;
        stress13_mf(i,j,k) *= -visc_tot;
        if (stress_xz_implicit) {
            const Real metric = (terrain_implicit) ?
                MomTerrainWeight(0, metric_xi, metric_eta, mfx, mfy) : zero;
            stress_xz_implicit(i,j,k) *= -(visc_tot + visc_tot*metric);
        }

        stress_zx(i,j,k) *= -visc_tot*metric_zeta/mfy;
    },
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        Real mfx = mf_v_xface(i,j,0);
        Real mfy = mapfac_vy(i,j,0);

        Real metric_xi,metric_eta,metric_zeta;
        metric_xi   = Eval_metric_xi_I_edge  (i,j,k,dxInv,z_node_heights);
        metric_eta  = Eval_metric_eta_I_edge (i,j,k,dxInv,z_node_heights);
        metric_zeta = Compute_metric_zeta_EdgeI(i,j,k,dxInv,z_node_heights);

        Real stress_yx_bar = fourth * ( stress_yx(i  , j  , k  ) + stress_yx(i+1, j  , k  )
                                 + stress_yx(i  , j  , k-1) + stress_yx(i+1, j  , k-1) );
        Real stress_yy_bar = fourth * ( stress_yy(i  , j  , k  ) + stress_yy(i  , j-1, k  )
                                 + stress_yy(i  , j  , k-1) + stress_yy(i  , j-1, k-1) );
        Real visc_tot = fourth * ( rho_visc(i  , j-1, k  ) + rho_visc(i  , j  , k  )
                               + rho_visc(i  , j-1, k-1) + rho_visc(i  , j  , k-1) );

        stress23_mf(i,j,k) -= metric_xi*mfx*stress_yx_bar + metric_eta*mfy*stress_yy_bar;
        stress23_mf(i,j,k) *= -visc_tot;
        if (stress_yz_implicit) {
            const Real metric = (terrain_implicit) ?
                MomTerrainWeight(1, metric_xi, metric_eta, mfx, mfy) : zero;
            stress_yz_implicit(i,j,k) *= -(visc_tot + visc_tot*metric);
        }

        stress_zy(i,j,k) *= -visc_tot*metric_zeta/mfx;
    });

    ParallelFor(bx_zone,xy_stress_box,
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        Real mfx = mf_scale_x(i,j,0);
        Real mfy = mf_scale_y(i,j,0);

        Real metric_zeta = detJ(i,j,k);
        Real visc_tot = rho_visc(i,j,k);

        stress_xx(i,j,k) *= -visc_tot*metric_zeta/mfy;
        stress_yy(i,j,k) *= -visc_tot*metric_zeta/mfx;
    },
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        Real mfy = half_value * (mf_u_yface(i,j,0) + mf_u_yface(i  ,j-1,0));
        Real mfx = half_value * (mf_v_xface(i,j,0) + mf_v_xface(i-1,j  ,0));

        Real metric_zeta = Compute_metric_zeta_EdgeK(i,j,k,dxInv,z_node_heights);

        Real visc_tot = fourth*( rho_visc(i-1, j  , k) + rho_visc(i, j  , k)
                             + rho_visc(i-1, j-1, k) + rho_visc(i, j-1, k) );

        shear_stress_12(i,j,k) *= -visc_tot*metric_zeta/mfx;
        stress_yx(i,j,k) *= -visc_tot*metric_zeta/mfy;
    });
}

void
ComputeStressVariableViscosity_T (Box bx_zone, Box xy_stress_box, Box xz_stress_box, Box yz_stress_box, Real visc_eff,
                        const Array4<const Real>& visc_turb,
                        const Array4<const Real>& cell_values,
                        const Array4<const Real>& dilatation_arr,
                        const Array4<const Real>& z_node_heights,
                        const Array4<const Real>& detJ,
                        const GpuArray<Real, AMREX_SPACEDIM>& dxInv,
                        const Array4<const Real>& mf_scale_x,
                        const Array4<const Real>& mapfac_ux,
                        const Array4<const Real>& mf_v_xface,
                        const Array4<const Real>& mf_scale_y,
                        const Array4<const Real>& mf_u_yface,
                        const Array4<const Real>& mapfac_vy,
                        Array4<Real>& stress_xx, Array4<Real>& stress_yy, Array4<Real>& stress_zz,
                        Array4<Real>& shear_stress_12, Array4<Real>& stress_yx,
                        Array4<Real>& stress13_mf, Array4<Real>& stress_zx,
                        Array4<Real>& stress23_mf, Array4<Real>& stress_zy,
                        Array4<Real>& stress_xz_implicit,
                        Array4<Real>& stress_yz_implicit,
                        const bool terrain_implicit)
{

    FArrayBox temp;
    Box gbx = bx_zone;
    gbx.grow(IntVect(0,0,1));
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

    Box cell_box_trimmed  = bx_zone;
    cell_box_trimmed.grow(IntVect(-1,-1,0));

    Real DivTraceCoef   = (one/three);
    ParallelFor(bx_zone, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {

        stress_xx(i,j,k) -= DivTraceCoef*dilatation_arr(i,j,k);
        stress_yy(i,j,k) -= DivTraceCoef*dilatation_arr(i,j,k);
        stress_zz(i,j,k) -= DivTraceCoef*dilatation_arr(i,j,k);
    });

    ParallelFor(cell_box_trimmed,
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        Real mfx = mf_scale_x(i,j,0);
        Real mfy = mf_scale_y(i,j,0);

        Real metric_xi,metric_eta;
        metric_xi   = Evaluate_Metric_xi_AtCellCenter  (i,j,k,dxInv,z_node_heights);
        metric_eta  = Evaluate_Metric_eta_AtCellCenter (i,j,k,dxInv,z_node_heights);

        Real stress_zx_bar = fourth * ( stress_zx(i  , j  , k  ) + stress_zx(i+1, j  , k  )
                                 + stress_zx(i  , j  , k+1) + stress_zx(i+1, j  , k+1) );
        Real stress_zy_bar = fourth * ( stress_zy(i  , j  , k  ) + stress_zy(i  , j+1, k  )
                                 + stress_zy(i  , j  , k+1) + stress_zy(i  , j+1, k+1) );

        Real visc_tot   = rho_visc(i,j,k) + two*visc_turb(i, j, k, EddyCoeffIds::Viscosity_v);

        stress_zz(i,j,k) -= metric_xi*mfx*stress_zx_bar + metric_eta*mfy*stress_zy_bar;
        stress_zz(i,j,k) *= -visc_tot;

    });

    Box hflux_box = xy_stress_box;
    hflux_box.setSmall(0, amrex::min(xz_stress_box.smallEnd(0), yz_stress_box.smallEnd(0)));
    hflux_box.setSmall(1, amrex::min(xz_stress_box.smallEnd(1), yz_stress_box.smallEnd(1)));
    hflux_box.setBig  (0, amrex::max(xz_stress_box.bigEnd(0)  , yz_stress_box.bigEnd(0)+1));
    hflux_box.setBig  (1, amrex::max(xz_stress_box.bigEnd(1)+1, yz_stress_box.bigEnd(1)  ));
    FArrayBox hflux_11_fab(bx_zone,1,The_Async_Arena()), hflux_22_fab(bx_zone,1,The_Async_Arena());
    FArrayBox hflux_12_fab(hflux_box,1,The_Async_Arena()), hflux_21_fab(hflux_box,1,The_Async_Arena());
    const Array4<Real> hflux_11 = hflux_11_fab.array();
    const Array4<Real> hflux_22 = hflux_22_fab.array();
    const Array4<Real> hflux_12 = hflux_12_fab.array();
    const Array4<Real> hflux_21 = hflux_21_fab.array();
    ParallelFor(bx_zone, hflux_box,
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        Real visc_h_tot = rho_visc(i,j,k) + two*visc_turb(i, j, k, EddyCoeffIds::Viscosity_h);
        hflux_11(i,j,k) = visc_h_tot*stress_xx(i,j,k);
        hflux_22(i,j,k) = visc_h_tot*stress_yy(i,j,k);
    },
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        Real visc_bar = fourth * ( visc_turb(i-1, j  , k, EddyCoeffIds::Viscosity_h) + visc_turb(i, j  , k, EddyCoeffIds::Viscosity_h)
                               + visc_turb(i-1, j-1, k, EddyCoeffIds::Viscosity_h) + visc_turb(i, j-1, k, EddyCoeffIds::Viscosity_h) );
        Real rho_visc_bar = fourth * ( rho_visc(i-1, j  , k) + rho_visc(i, j  , k)
                                     + rho_visc(i-1, j-1, k) + rho_visc(i, j-1, k) );
        Real visc_h_tot = rho_visc_bar + two*visc_bar;
        hflux_12(i,j,k) = visc_h_tot*shear_stress_12(i,j,k);
        hflux_21(i,j,k) = visc_h_tot*stress_yx(i,j,k);
    });

    {
        Box xz_plane = xz_stress_box; xz_plane.setBig(2, xz_plane.smallEnd(2) );
        xz_stress_box.growLo(2,-1);
        Box yz_plane = yz_stress_box; yz_plane.setBig(2, yz_plane.smallEnd(2) );
        yz_stress_box.growLo(2,-1);
        ParallelFor(xz_plane,yz_plane,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            Real mfx = mapfac_ux(i,j,0);
            Real mfy = mf_u_yface(i,j,0);

            Real metric_xi,metric_eta,metric_zeta;
            metric_xi   = Eval_metric_xi_J_edge  (i,j,k,dxInv,z_node_heights);
            metric_eta  = Eval_metric_eta_J_edge (i,j,k,dxInv,z_node_heights);
            metric_zeta = Compute_metric_zeta_EdgeJ(i,j,k,dxInv,z_node_heights);

            Real stress_xx_lo  = half_value * ( hflux_11(i  , j  , k  ) + hflux_11(i-1, j  , k  ) );
            Real stress_xx_hi  = half_value * ( hflux_11(i  , j  , k+1) + hflux_11(i-1, j  , k+1) );
            Real stress_xx_bar = Real(1.5)*stress_xx_lo - half_value*stress_xx_hi;

            Real stress_xy_lo  = half_value * ( hflux_12(i  , j  , k  ) + hflux_12(i  , j+1, k  ) );
            Real stress_xy_hi  = half_value * ( hflux_12(i  , j  , k+1) + hflux_12(i  , j+1, k+1) );
            Real stress_xy_bar = Real(1.5)*stress_xy_lo - half_value*stress_xy_hi;

            Real visc_bar = fourth * ( visc_turb(i-1, j, k  , EddyCoeffIds::Viscosity_v) + visc_turb(i, j, k  , EddyCoeffIds::Viscosity_v)
                                   + visc_turb(i-1, j, k-1, EddyCoeffIds::Viscosity_v) + visc_turb(i, j, k-1, EddyCoeffIds::Viscosity_v) );
            Real rho_visc_bar = fourth * ( rho_visc(i-1, j, k  ) + rho_visc(i, j, k  )
                                         + rho_visc(i-1, j, k-1) + rho_visc(i, j, k-1) );
            Real visc_tot = rho_visc_bar + two*visc_bar;

            stress13_mf(i,j,k) *= -visc_tot;
            stress13_mf(i,j,k) += metric_xi*mfx*stress_xx_bar + metric_eta*mfy*stress_xy_bar;
            if (stress_xz_implicit) { stress_xz_implicit(i,j,k) *= -visc_tot; }

            stress_zx(i,j,k) *= -visc_tot*metric_zeta/mfy;
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            Real mfx = mf_v_xface(i,j,0);
            Real mfy = mapfac_vy(i,j,0);

            Real metric_xi,metric_eta,metric_zeta;
            metric_xi   = Eval_metric_xi_I_edge  (i,j,k,dxInv,z_node_heights);
            metric_eta  = Eval_metric_eta_I_edge (i,j,k,dxInv,z_node_heights);
            metric_zeta = Compute_metric_zeta_EdgeI(i,j,k,dxInv,z_node_heights);

            Real stress_yx_lo  = half_value * ( hflux_21(i  , j  , k  ) + hflux_21(i+1, j  , k  ) );
            Real stress_yx_hi  = half_value * ( hflux_21(i  , j  , k+1) + hflux_21(i+1, j  , k+1) );
            Real stress_yx_bar = Real(1.5)*stress_yx_lo - half_value*stress_yx_hi;

            Real stress_yy_lo  = half_value * ( hflux_22(i  , j  , k  ) + hflux_22(i  , j-1, k  ) );
            Real stress_yy_hi  = half_value * ( hflux_22(i  , j  , k+1) + hflux_22(i  , j-1, k+1) );
            Real stress_yy_bar = Real(1.5)*stress_yy_lo - half_value*stress_yy_hi;

            Real visc_bar = fourth * ( visc_turb(i, j-1, k  , EddyCoeffIds::Viscosity_v) + visc_turb(i, j, k  , EddyCoeffIds::Viscosity_v)
                                   + visc_turb(i, j-1, k-1, EddyCoeffIds::Viscosity_v) + visc_turb(i, j, k-1, EddyCoeffIds::Viscosity_v) );
            Real rho_visc_bar = fourth * ( rho_visc(i, j-1, k  ) + rho_visc(i, j, k  )
                                         + rho_visc(i, j-1, k-1) + rho_visc(i, j, k-1) );
            Real visc_tot = rho_visc_bar + two*visc_bar;

            stress23_mf(i,j,k) *= -visc_tot;
            stress23_mf(i,j,k) += metric_xi*mfx*stress_yx_bar + metric_eta*mfy*stress_yy_bar;
            if (stress_yz_implicit) { stress_yz_implicit(i,j,k) *= -visc_tot; }

            stress_zy(i,j,k) *= -visc_tot*metric_zeta/mfx;
        });
    }
    {
        Box xz_plane = xz_stress_box; xz_plane.setSmall(2, xz_plane.bigEnd(2) );
        xz_stress_box.growHi(2,-1);
        Box yz_plane = yz_stress_box; yz_plane.setSmall(2, yz_plane.bigEnd(2) );
        yz_stress_box.growHi(2,-1);
        ParallelFor(xz_plane,yz_plane,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            Real mfx = mapfac_ux(i,j,0);
            Real mfy = mf_u_yface(i,j,0);

            Real metric_xi,metric_eta,metric_zeta;
            metric_xi   = Eval_metric_xi_J_edge  (i,j,k,dxInv,z_node_heights);
            metric_eta  = Eval_metric_eta_J_edge (i,j,k,dxInv,z_node_heights);
            metric_zeta = Compute_metric_zeta_EdgeJ(i,j,k,dxInv,z_node_heights);

            Real stress_xx_lo  = half_value * ( hflux_11(i  , j  , k-2) + hflux_11(i-1, j  , k-2) );
            Real stress_xx_hi  = half_value * ( hflux_11(i  , j  , k-1) + hflux_11(i-1, j  , k-1) );
            Real stress_xx_bar = Real(1.5)*stress_xx_hi - half_value*stress_xx_lo;

            Real stress_xy_lo  = half_value * ( hflux_12(i  , j  , k-2) + hflux_12(i  , j+1, k-2) );
            Real stress_xy_hi  = half_value * ( hflux_12(i  , j  , k-1) + hflux_12(i  , j+1, k-1) );
            Real stress_xy_bar = Real(1.5)*stress_xy_hi - half_value*stress_xy_lo;

            Real visc_bar = fourth * ( visc_turb(i-1, j, k  , EddyCoeffIds::Viscosity_v) + visc_turb(i, j, k  , EddyCoeffIds::Viscosity_v)
                                   + visc_turb(i-1, j, k-1, EddyCoeffIds::Viscosity_v) + visc_turb(i, j, k-1, EddyCoeffIds::Viscosity_v) );
            Real rho_visc_bar = fourth * ( rho_visc(i-1, j, k  ) + rho_visc(i, j, k  )
                                         + rho_visc(i-1, j, k-1) + rho_visc(i, j, k-1) );
            Real visc_tot = rho_visc_bar + two*visc_bar;

            stress13_mf(i,j,k) *= -visc_tot;
            stress13_mf(i,j,k) += metric_xi*mfx*stress_xx_bar + metric_eta*mfy*stress_xy_bar;
            if (stress_xz_implicit) { stress_xz_implicit(i,j,k) *= -visc_tot; }

            stress_zx(i,j,k) *= -visc_tot*metric_zeta/mfy;
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            Real mfx = mf_v_xface(i,j,0);
            Real mfy = mapfac_vy(i,j,0);

            Real metric_xi,metric_eta,metric_zeta;
            metric_xi   = Eval_metric_xi_I_edge  (i,j,k,dxInv,z_node_heights);
            metric_eta  = Eval_metric_eta_I_edge (i,j,k,dxInv,z_node_heights);
            metric_zeta = Compute_metric_zeta_EdgeI(i,j,k,dxInv,z_node_heights);

            Real stress_yx_lo  = half_value * ( hflux_21(i  , j  , k-2) + hflux_21(i+1, j  , k-2) );
            Real stress_yx_hi  = half_value * ( hflux_21(i  , j  , k-1) + hflux_21(i+1, j  , k-1) );
            Real stress_yx_bar = Real(1.5)*stress_yx_hi - half_value*stress_yx_lo;

            Real stress_yy_lo  = half_value * ( hflux_22(i  , j  , k-2) + hflux_22(i  , j-1, k-2) );
            Real stress_yy_hi  = half_value * ( hflux_22(i  , j  , k-1) + hflux_22(i  , j-1, k-1) );
            Real stress_yy_bar = Real(1.5)*stress_yy_hi - half_value*stress_yy_lo;

            Real visc_bar = fourth * ( visc_turb(i, j-1, k  , EddyCoeffIds::Viscosity_v) + visc_turb(i, j, k  , EddyCoeffIds::Viscosity_v)
                                   + visc_turb(i, j-1, k-1, EddyCoeffIds::Viscosity_v) + visc_turb(i, j, k-1, EddyCoeffIds::Viscosity_v) );
            Real rho_visc_bar = fourth * ( rho_visc(i, j-1, k  ) + rho_visc(i, j, k  )
                                         + rho_visc(i, j-1, k-1) + rho_visc(i, j, k-1) );
            Real visc_tot = rho_visc_bar + two*visc_bar;

            stress23_mf(i,j,k) *= -visc_tot;
            stress23_mf(i,j,k) += metric_xi*mfx*stress_yx_bar + metric_eta*mfy*stress_yy_bar;
            if (stress_yz_implicit) { stress_yz_implicit(i,j,k) *= -visc_tot; }

            stress_zy(i,j,k) *= -visc_tot*metric_zeta/mfx;
        });
    }

    ParallelFor(xz_stress_box,yz_stress_box,
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        Real mfx = mapfac_ux(i,j,0);
        Real mfy = mf_u_yface(i,j,0);

        Real metric_xi,metric_eta,metric_zeta;
        metric_xi   = Eval_metric_xi_J_edge  (i,j,k,dxInv,z_node_heights);
        metric_eta  = Eval_metric_eta_J_edge (i,j,k,dxInv,z_node_heights);
        metric_zeta = Compute_metric_zeta_EdgeJ(i,j,k,dxInv,z_node_heights);

        Real stress_xx_bar = fourth * ( hflux_11(i  , j  , k  ) + hflux_11(i-1, j  , k  )
                               + hflux_11(i  , j  , k-1) + hflux_11(i-1, j  , k-1) );
        Real stress_xy_bar = fourth * ( hflux_12(i  , j  , k  ) + hflux_12(i  , j+1, k  )
                               + hflux_12(i  , j  , k-1) + hflux_12(i  , j+1, k-1) );

        Real visc_bar = fourth * ( visc_turb(i-1, j  , k  , EddyCoeffIds::Viscosity_v) + visc_turb(i  , j  , k  , EddyCoeffIds::Viscosity_v)
                               + visc_turb(i-1, j  , k-1, EddyCoeffIds::Viscosity_v) + visc_turb(i  , j  , k-1, EddyCoeffIds::Viscosity_v) );
        Real rho_visc_bar = fourth * ( rho_visc(i-1, j  , k  ) + rho_visc(i  , j  , k  )
                                     + rho_visc(i-1, j  , k-1) + rho_visc(i  , j  , k-1) );
        Real visc_tot = rho_visc_bar + two*visc_bar;

        stress13_mf(i,j,k) *= -visc_tot;
        stress13_mf(i,j,k) += metric_xi*mfx*stress_xx_bar + metric_eta*mfy*stress_xy_bar;
        if (stress_xz_implicit) {
            Real terrain_coef = zero;
            if (terrain_implicit) {
                Real visc_h_bar = fourth * ( visc_turb(i-1, j  , k  , EddyCoeffIds::Viscosity_h) + visc_turb(i  , j  , k  , EddyCoeffIds::Viscosity_h)
                                         + visc_turb(i-1, j  , k-1, EddyCoeffIds::Viscosity_h) + visc_turb(i  , j  , k-1, EddyCoeffIds::Viscosity_h) );
                terrain_coef = (rho_visc_bar + two*visc_h_bar)
                            * MomTerrainWeight(0, metric_xi, metric_eta, mfx, mfy);
            }
            stress_xz_implicit(i,j,k) *= -(visc_tot + terrain_coef);
        }

        stress_zx(i,j,k) *= -visc_tot*metric_zeta/mfy;
    },
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        Real mfx = mf_v_xface(i,j,0);
        Real mfy = mapfac_vy(i,j,0);

        Real metric_xi,metric_eta,metric_zeta;
        metric_xi   = Eval_metric_xi_I_edge  (i,j,k,dxInv,z_node_heights);
        metric_eta  = Eval_metric_eta_I_edge (i,j,k,dxInv,z_node_heights);
        metric_zeta = Compute_metric_zeta_EdgeI(i,j,k,dxInv,z_node_heights);

        Real stress_yx_bar = fourth * ( hflux_21(i  , j  , k  ) + hflux_21(i+1, j  , k  )
                                 + hflux_21(i  , j  , k-1) + hflux_21(i+1, j  , k-1) );
        Real stress_yy_bar = fourth * ( hflux_22(i  , j  , k  ) + hflux_22(i  , j-1, k  )
                                 + hflux_22(i  , j  , k-1) + hflux_22(i  , j-1, k-1) );

        Real visc_bar = fourth * ( visc_turb(i  , j-1, k  , EddyCoeffIds::Viscosity_v) + visc_turb(i  , j  , k  , EddyCoeffIds::Viscosity_v)
                               + visc_turb(i  , j-1, k-1, EddyCoeffIds::Viscosity_v) + visc_turb(i  , j  , k-1, EddyCoeffIds::Viscosity_v) );
        Real rho_visc_bar = fourth * ( rho_visc(i  , j-1, k  ) + rho_visc(i  , j  , k  )
                                     + rho_visc(i  , j-1, k-1) + rho_visc(i  , j  , k-1) );
        Real visc_tot = rho_visc_bar + two*visc_bar;

        stress23_mf(i,j,k) *= -visc_tot;
        stress23_mf(i,j,k) += metric_xi*mfx*stress_yx_bar + metric_eta*mfy*stress_yy_bar;
        if (stress_yz_implicit) {
            Real terrain_coef = zero;
            if (terrain_implicit) {
                Real visc_h_bar = fourth * ( visc_turb(i  , j-1, k  , EddyCoeffIds::Viscosity_h) + visc_turb(i  , j  , k  , EddyCoeffIds::Viscosity_h)
                                         + visc_turb(i  , j-1, k-1, EddyCoeffIds::Viscosity_h) + visc_turb(i  , j  , k-1, EddyCoeffIds::Viscosity_h) );
                terrain_coef = (rho_visc_bar + two*visc_h_bar)
                            * MomTerrainWeight(1, metric_xi, metric_eta, mfx, mfy);
            }
            stress_yz_implicit(i,j,k) *= -(visc_tot + terrain_coef);
        }

        stress_zy(i,j,k) *= -visc_tot*metric_zeta/mfx;
    });

    ParallelFor(bx_zone,xy_stress_box,
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        Real mfx = mf_scale_x(i,j,0);
        Real mfy = mf_scale_y(i,j,0);

        Real metric_zeta = detJ(i,j,k);

        Real visc_tot = rho_visc(i,j,k) + two*visc_turb(i, j, k, EddyCoeffIds::Viscosity_h);

        stress_xx(i,j,k) *= -visc_tot*metric_zeta/mfy;
        stress_yy(i,j,k) *= -visc_tot*metric_zeta/mfx;
    },
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        Real mfy = half_value * (mf_u_yface(i,j,0) + mf_u_yface(i  ,j-1,0));
        Real mfx = half_value * (mf_v_xface(i,j,0) + mf_v_xface(i-1,j  ,0));

        Real metric_zeta = Compute_metric_zeta_EdgeK(i,j,k,dxInv,z_node_heights);

        Real visc_bar = fourth * ( visc_turb(i-1, j  , k, EddyCoeffIds::Viscosity_h) + visc_turb(i, j  , k, EddyCoeffIds::Viscosity_h)
                               + visc_turb(i-1, j-1, k, EddyCoeffIds::Viscosity_h) + visc_turb(i, j-1, k, EddyCoeffIds::Viscosity_h) );
        Real rho_visc_bar = fourth * ( rho_visc(i-1, j  , k) + rho_visc(i, j  , k)
                                     + rho_visc(i-1, j-1, k) + rho_visc(i, j-1, k) );
        Real visc_tot = rho_visc_bar + two*visc_bar;

        shear_stress_12(i,j,k) *= -visc_tot*metric_zeta/mfx;
        stress_yx(i,j,k) *= -visc_tot*metric_zeta/mfy;
    });
}
