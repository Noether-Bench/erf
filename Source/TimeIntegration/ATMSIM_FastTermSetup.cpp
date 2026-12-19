#include <AMReX.H>
#include "AtmSim_Constants.H"

#include <ATMSIM_Integrator_fast_headers.H>
#include <ATMSIM_TerrainGeometry.H>
#include <AtmSim_BetaSStabilityLimit.H>

using namespace amrex;


void fill_fast_terms (int  ,
                       MultiFab& fast_terms,
                       Vector<MultiFab>& S_rk_state,
                       const MultiFab& S_rk_prim,
                       const MultiFab& pi_rk,
                       const amrex::Geometry geom,
                       bool l_vapor_active,
                       MeshType grid_kind,
                       Real gravity, Real c_p,
                       std::unique_ptr<MultiFab>& jacobian_cc,
                       const double fast_timestep,
                       Real acoustic_offcenter,
                       const MultiFab* z_phys_center,
                       const MultiFab* z_phys_nd,
                       bool use_cc_face_metric,
                       bool use_variable_offcenter,
                       Real lambda,
                       amrex::GpuArray<ATMSIM_BC, AMREX_SPACEDIM*2> &physical_bc_kind)
{
    BL_PROFILE_VAR("fill_fast_terms()",fill_fast_terms);

    Real c_v = c_p - R_d;

    const GpuArray<Real, AMREX_SPACEDIM> dxInv = geom.InvCellSizeArray();
    Real dzi = dxInv[2];

    const Box &domain = geom.Domain();

    MultiFab tri_A_mf(fast_terms, amrex::make_alias, 0, 1);
    MultiFab tri_B_mf(fast_terms, amrex::make_alias, 1, 1);
    MultiFab tri_C_mf(fast_terms, amrex::make_alias, 2, 1);
    MultiFab pres_P_mf(fast_terms, amrex::make_alias, 3, 1);
    MultiFab pres_Q_mf(fast_terms, amrex::make_alias, 4, 1);
    MultiFab  offcenter_mf(fast_terms, amrex::make_alias, 5, 1);

    const bool has_nodal_z = (z_phys_nd != nullptr);
    const bool l_cc_face_metric = use_cc_face_metric && (z_phys_center != nullptr);


    const    Array<Real,AMREX_SPACEDIM> gravitational_accel{zero, zero, -gravity};
    const GpuArray<Real,AMREX_SPACEDIM> gravity_device{gravitational_accel[0], gravitational_accel[1], gravitational_accel[2]};

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    {

    for ( MFIter mfi(S_rk_state[InteriorVarIds::cons],TileXYOnly()); mfi.isValid(); ++mfi)
    {
        Box bx  = mfi.tilebox();
        Box tbz = surroundingNodes(bx,2);

        const Array4<const Real> & stage_cons_arr = S_rk_state[InteriorVarIds::cons].const_array(mfi);
        const Array4<const Real> & prim_state_view       = S_rk_prim.const_array(mfi);

        const Array4<const Real>& detJ        = (grid_kind != MeshType::UniformSpacing) ?
                                                jacobian_cc->const_array(mfi) : Array4<const Real>{};
        const Array4<const Real>& pi_rk_ca = pi_rk.const_array(mfi);

        FArrayBox fwd_sweep_fab; fwd_sweep_fab.resize(surroundingNodes(bx,2),1,The_Async_Arena());

        auto const& tri_A_a  = tri_A_mf.array(mfi);
        auto const& tri_B_a  = tri_B_mf.array(mfi);
        auto const& tri_C_a  = tri_C_mf.array(mfi);
        auto const& pres_P_a  = pres_P_mf.array(mfi);
        auto const& pres_Q_a  = pres_Q_mf.array(mfi);
        auto const&    fwd_sweep_a  = fwd_sweep_fab.array();
        auto const& offcenter_a  = offcenter_mf.array(mfi);

        const Array4<const Real>& z_node_heights = (has_nodal_z) ? z_phys_nd->const_array(mfi)
                                                    : Array4<const Real>{};
        const Array4<const Real>& z_cc_field = (has_nodal_z) ? z_phys_center->const_array(mfi)
                                                    : Array4<const Real>{};

        ParallelFor(tbz, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            if (use_variable_offcenter) {
                const Real h_xi   = (has_nodal_z) ? Compute_scale_xi_AtKface (i, j, k, dxInv, z_node_heights) : zero;
                const Real h_eta  = (has_nodal_z) ? Compute_scale_eta_AtKface(i, j, k, dxInv, z_node_heights) : zero;
                const Real sigma2 = h_xi*h_xi + h_eta*h_eta;
                const Real slope_sq_floored = amrex::max(sigma2, Real(1.0e-4));

                const Real slope_frac  = sigma2 / (two + sigma2);
                const Real crit_height  = two * std::sqrt(one + sigma2)
                                  / (slope_sq_floored * half_value * (one + slope_frac));

                const Real rho_kface   = half_value * ( stage_cons_arr(i, j, k  , ConsDensity_comp     )
                                             + stage_cons_arr(i, j, k-1, ConsDensity_comp     ) );
                const Real rhoth_face = half_value * ( stage_cons_arr(i, j, k  , RhoPotTemp_comp)
                                             + stage_cons_arr(i, j, k-1, RhoPotTemp_comp) );
                const Real qv_face  = (l_vapor_active) ? half_value * ( stage_cons_arr(i, j, k  , RhoMoist1_comp)
                                                                + stage_cons_arr(i, j, k-1, RhoMoist1_comp) ) / rho_kface
                                                     : zero;
                const Real p      = getPressureFromRhoTheta(rhoth_face, qv_face);
                const Real cs     = std::sqrt(Gamma * p / rho_kface);
                const Real dz_face  = z_cc_field(i,j,k) - z_cc_field(i,j,k-1);
                const Real k_frac   = two * cs * static_cast<Real>(fast_timestep) / dz_face;

                const Real a       = one - lambda*lambda;
                const Real b       = -two * (one + lambda*lambda + sigma2);
                const Real c       = one - lambda*lambda + two*sigma2;
                const Real offcenter_lo = two*c / (-b + std::sqrt(b*b - four*a*c));
                const Real offcenter_hi = OffCenterCourantLimit(sigma2, lambda);
                const Real alpha   = half_value;
                const Real s       = amrex::Clamp((k_frac - alpha*crit_height) / ((one - alpha)*crit_height), Real(0.0), Real(1.0));
                const Real w       = s*s*(three - two*s);
                offcenter_a(i,j,k)    = offcenter_lo + w*(offcenter_hi - offcenter_lo);
            } else {
                offcenter_a(i,j,k) = acoustic_offcenter;
            }
        });


        Box inner_box_k = bx;
        int klo = tbz.smallEnd(2);
        int khi = tbz.bigEnd(2);
        inner_box_k.setSmall(2,klo+1);
        inner_box_k.setBig(2,khi-1);

        Real half_grav = std::abs(half_value * gravity_device[2]);

        if (grid_kind != MeshType::UniformSpacing)
        {
            ParallelFor(inner_box_k, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                Real exner_face_avg =  half_value * (pi_rk_ca(i,j,k-1) + pi_rk_ca(i,j,k));

                Real     detJ_avg_face = (l_cc_face_metric) ? (z_cc_field(i,j,k) - z_cc_field(i,j,k-1)) * dzi
                                                       : half_value * (detJ(i,j,k) + detJ(i,j,k-1));
                Real inv_detJ_avg_face = one / detJ_avg_face;

                Real qv_edge_p = (l_vapor_active) ? prim_state_view(i,j,k  ,PrimMoist1_comp) : zero;
                Real qv_edge_q = (l_vapor_active) ? prim_state_view(i,j,k-1,PrimMoist1_comp) : zero;

                Real Theta_moist_hi = stage_cons_arr(i,j,k  ,RhoPotTemp_comp) * (one + vapor_over_dry_r*qv_edge_p);
                Real Theta_moist_lo = stage_cons_arr(i,j,k-1,RhoPotTemp_comp) * (one + vapor_over_dry_r*qv_edge_q);
                Real Theta_moist_grad = dzi * inv_detJ_avg_face * ( Theta_moist_hi - Theta_moist_lo );

                Real pres_P = -Gamma * R_d * dzi * inv_detJ_avg_face * exner_face_avg * (one + vapor_over_dry_r*qv_edge_p)
                             -  Gamma * R_d * R_d * Theta_moist_grad * half_value * pi_rk_ca(i,j,k  ) /
                             (  c_v * stage_cons_arr(i,j,k  ,RhoPotTemp_comp) );

                Real pres_Q =  Gamma * R_d * dzi * inv_detJ_avg_face * exner_face_avg * (one + vapor_over_dry_r*qv_edge_q)
                             -  Gamma * R_d * R_d * Theta_moist_grad * half_value * pi_rk_ca(i,j,k-1) /
                             (  c_v * stage_cons_arr(i,j,k-1,RhoPotTemp_comp) );

                if (l_vapor_active) {
                    Real q = half_value * ( prim_state_view(i,j,k,PrimMoist1_comp) + prim_state_view(i,j,k-1,PrimMoist1_comp)
                                      + prim_state_view(i,j,k,PrimMoist2_comp) + prim_state_view(i,j,k-1,PrimMoist2_comp) );
                    pres_P /= (one + q);
                    pres_Q /= (one + q);
                }

                pres_P_a(i,j,k) = pres_P;
                pres_Q_a(i,j,k) = pres_Q;

                Real th_t_lower  = half_value * ( prim_state_view(i,j,k-2,PrimPotTemp_comp) + prim_state_view(i,j,k-1,PrimPotTemp_comp) );
                Real theta_mid = half_value * ( prim_state_view(i,j,k-1,PrimPotTemp_comp) + prim_state_view(i,j,k  ,PrimPotTemp_comp) );
                Real th_t_upper  = half_value * ( prim_state_view(i,j,k  ,PrimPotTemp_comp) + prim_state_view(i,j,k+1,PrimPotTemp_comp) );

                Real offcenter_half_km1 = half_value * (one + offcenter_a(i,j,k-1));
                Real offcenter_half_k   = half_value * (one + offcenter_a(i,j,k  ));
                Real offcenter_half_kp1 = half_value * (one + offcenter_a(i,j,k+1));
                Real D_A = offcenter_half_km1 * offcenter_half_k   * dzi * static_cast<Real>(fast_timestep * fast_timestep);
                Real D_B = offcenter_half_k   * offcenter_half_k   * dzi * static_cast<Real>(fast_timestep * fast_timestep);
                Real D_C = offcenter_half_k   * offcenter_half_kp1 * dzi * static_cast<Real>(fast_timestep * fast_timestep);
                tri_A_a(i,j,k) = D_A * (one/detJ(i,j,k-1)) * ( half_grav - pres_Q * th_t_lower );
                tri_C_a(i,j,k) = D_C * (one/detJ(i,j,k  )) * (-half_grav + pres_P * th_t_upper );

                tri_B_a(i,j,k) = one + D_B * ( (pres_Q/detJ(i,j,k-1) - pres_P/detJ(i,j,k)) * theta_mid
                                      + half_grav * (one/detJ(i,j,k) - one/detJ(i,j,k-1)) );
            });

        } else {

            ParallelFor(inner_box_k, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                Real exner_face_avg =  half_value * (pi_rk_ca(i,j,k-1) + pi_rk_ca(i,j,k));

                Real inv_zscale_face = (l_cc_face_metric) ? one / ((z_cc_field(i,j,k) - z_cc_field(i,j,k-1)) * dzi) : one;

                Real qv_edge_p = (l_vapor_active) ? prim_state_view(i,j,k  ,PrimMoist1_comp) : zero;
                Real qv_edge_q = (l_vapor_active) ? prim_state_view(i,j,k-1,PrimMoist1_comp) : zero;

                Real Theta_moist_hi = stage_cons_arr(i,j,k  ,RhoPotTemp_comp) * (one + vapor_over_dry_r*qv_edge_p);
                Real Theta_moist_lo = stage_cons_arr(i,j,k-1,RhoPotTemp_comp) * (one + vapor_over_dry_r*qv_edge_q);
                Real Theta_moist_grad = dzi * inv_zscale_face * ( Theta_moist_hi - Theta_moist_lo );

                Real pres_P = -Gamma * R_d * dzi * inv_zscale_face * exner_face_avg * (one + vapor_over_dry_r*qv_edge_p)
                             -  Gamma * R_d * R_d * Theta_moist_grad * half_value * pi_rk_ca(i,j,k  ) /
                             (  c_v * stage_cons_arr(i,j,k  ,RhoPotTemp_comp) );

                Real pres_Q =  Gamma * R_d * dzi * inv_zscale_face * exner_face_avg * (one + vapor_over_dry_r*qv_edge_q)
                             -  Gamma * R_d * R_d * Theta_moist_grad * half_value * pi_rk_ca(i,j,k-1) /
                             (  c_v * stage_cons_arr(i,j,k-1,RhoPotTemp_comp) );

                if (l_vapor_active) {
                    Real q = half_value * ( prim_state_view(i,j,k,PrimMoist1_comp) + prim_state_view(i,j,k-1,PrimMoist1_comp)
                                      + prim_state_view(i,j,k,PrimMoist2_comp) + prim_state_view(i,j,k-1,PrimMoist2_comp) );
                    pres_P /= (one + q);
                    pres_Q /= (one + q);
                }

                pres_P_a(i,j,k) = pres_P;
                pres_Q_a(i,j,k) = pres_Q;

                Real th_t_lower  = half_value * ( prim_state_view(i,j,k-2,PrimPotTemp_comp) + prim_state_view(i,j,k-1,PrimPotTemp_comp) );
                Real theta_mid = half_value * ( prim_state_view(i,j,k-1,PrimPotTemp_comp) + prim_state_view(i,j,k  ,PrimPotTemp_comp) );
                Real th_t_upper  = half_value * ( prim_state_view(i,j,k  ,PrimPotTemp_comp) + prim_state_view(i,j,k+1,PrimPotTemp_comp) );

                Real offcenter_half_km1 = half_value * (one + offcenter_a(i,j,k-1));
                Real offcenter_half_k   = half_value * (one + offcenter_a(i,j,k  ));
                Real offcenter_half_kp1 = half_value * (one + offcenter_a(i,j,k+1));
                Real D_A = offcenter_half_km1 * offcenter_half_k   * dzi * static_cast<Real>(fast_timestep * fast_timestep);
                Real D_B = offcenter_half_k   * offcenter_half_k   * dzi * static_cast<Real>(fast_timestep * fast_timestep);
                Real D_C = offcenter_half_k   * offcenter_half_kp1 * dzi * static_cast<Real>(fast_timestep * fast_timestep);
                tri_A_a(i,j,k) = D_A * ( half_grav - pres_Q * th_t_lower );
                tri_C_a(i,j,k) = D_C * (-half_grav + pres_P * th_t_upper );

                tri_B_a(i,j,k) = one + D_B * (pres_Q - pres_P) * theta_mid;
            });
        }

        amrex::Box b2d = tbz;
        b2d.setRange(2,0);

        auto const lo = amrex::lbound(bx);
        auto const hi = amrex::ubound(bx);

        auto const domhi = amrex::ubound(domain);

        {
        BL_PROFILE("make_coeffs_b2d_loop");
#ifdef AMREX_USE_GPU
        ParallelFor(b2d, [=] AMREX_GPU_DEVICE (int i, int j, int) {

            tri_A_a(i,j,lo.z) =  zero;
            tri_B_a(i,j,lo.z) =  one;
            tri_C_a(i,j,lo.z) =  zero;

            tri_A_a(i,j,hi.z+1) =  zero;
            tri_B_a(i,j,hi.z+1) =  one;
            tri_C_a(i,j,hi.z+1) =  zero;

            if ( (hi.z == domhi.z) &&
                 (physical_bc_kind[5] == ATMSIM_BC::outflow or physical_bc_kind[5] == ATMSIM_BC::high_order_outflow) )
            {
                tri_A_a(i,j,hi.z+1) =  -one;
            }

            fwd_sweep_a(i,j,lo.z) = tri_C_a(i,j,lo.z) / tri_B_a(i,j,lo.z);
            for (int k = lo.z+1; k <= hi.z+1; k++) {
                tri_B_a(i,j,k) = one / ( tri_B_a(i,j,k) - tri_A_a(i,j,k)*fwd_sweep_a(i,j,k-1) );
                fwd_sweep_a(i,j,k)    = tri_C_a(i,j,k) * tri_B_a(i,j,k);
            }
        });
#else
        for (int j = lo.y; j <= hi.y; ++j) {
            AMREX_PRAGMA_SIMD
            for (int i = lo.x; i <= hi.x; ++i) {
                tri_A_a(i,j,lo.z) =  zero;
                tri_B_a(i,j,lo.z) =  one;
                tri_C_a(i,j,lo.z) =  zero;
                fwd_sweep_a(i,j,lo.z)    = tri_C_a(i,j,lo.z) / tri_B_a(i,j,lo.z);
            }
        }
        for (int j = lo.y; j <= hi.y; ++j) {
            AMREX_PRAGMA_SIMD
            for (int i = lo.x; i <= hi.x; ++i) {

                tri_A_a(i,j,hi.z+1) =  zero;
                tri_B_a(i,j,hi.z+1) =  one;
                tri_C_a(i,j,hi.z+1) =  zero;

                if ( (hi.z == domhi.z) &&
                     (physical_bc_kind[5] == ATMSIM_BC::outflow or physical_bc_kind[5] == ATMSIM_BC::high_order_outflow) )
                {
                    tri_A_a(i,j,hi.z+1) =  -one;
                }
            }
        }
        for (int k = lo.z+1; k <= hi.z+1; ++k) {
            for (int j = lo.y; j <= hi.y; ++j) {
                AMREX_PRAGMA_SIMD
                for (int i = lo.x; i <= hi.x; ++i) {
                    tri_B_a(i,j,k) = one / ( tri_B_a(i,j,k) - tri_A_a(i,j,k)*fwd_sweep_a(i,j,k-1) );
                    fwd_sweep_a(i,j,k)    = tri_C_a(i,j,k) * tri_B_a(i,j,k);
                }
            }
        }
#endif
        }
    }
    }
}
