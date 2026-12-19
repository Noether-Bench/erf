
#include <ATMSIM_Integrator_fast_headers.H>
#include "AtmSim_Constants.H"

using namespace amrex;

namespace {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real face_zeta_derivative (const Array4<const Real>& a, int i0, int j0, int i1, int j1, int k, Real dzi)
{
    return (k == 0) ?
       half_value  * dzi * ( a(i0,j0,k+1) + a(i1,j1,k+1)
                       - a(i0,j0,k  ) - a(i1,j1,k  ) ) :
       fourth  * dzi * ( a(i0,j0,k+1) + a(i1,j1,k+1)
                       - a(i0,j0,k-1) - a(i1,j1,k-1) );
}

}


void atmsim_substep_MT (int step, int  ,
                     int level, int finest_level,
                     Vector<MultiFab>& state_slow_rhs,
                     const Vector<MultiFab>& state_prev,
                     Vector<MultiFab>& rk_data,
                     const MultiFab& rk_prim,
                     const MultiFab& qt,
                     const MultiFab& pi_rk,
                     const MultiFab& stage_pressure,
                     const MultiFab& fast_terms,
                     Vector<MultiFab>& S_data,
                     MultiFab& lagged_rt_increment,
                     MultiFab& mean_xmom,
                     MultiFab& mean_ymom,
                     MultiFab& mean_zmom,
                     const MultiFab& center_source,
                     const MultiFab& xmom_forcing,
                     const MultiFab& ymom_forcing,
                     const MultiFab& zmom_forcing,
                     const Geometry geom,
                     const Real gravity,
                     const bool use_lagged_rt_delta,
                     std::unique_ptr<MultiFab>& z_t_rk_mf,
                     const MultiFab* z_pert_mf,
                     std::unique_ptr<MultiFab>& z_phys_node_old,
                     std::unique_ptr<MultiFab>& z_node_new_mf,
                     std::unique_ptr<MultiFab>& z_phys_node_rk,
                     std::unique_ptr<MultiFab>& metric_jac_cell_old,
                     std::unique_ptr<MultiFab>& jacobian_cc_new,
                     std::unique_ptr<MultiFab>& metric_jac_cell_rk,
                     const double fast_dt_d,
                     const Real avg_weight_inv,
                     Vector<std::unique_ptr<MultiFab>>& mapfac,
                     YAFluxRegister* fr_as_crse,
                     YAFluxRegister* fr_as_fine,
                     bool l_vapor_active,
                     bool l_flux_corr,
                     bool  ,
                     const Real* sponge_profile_d,
                     const Real l_sponge_rate,
                     const Real damp_coef,
                     const GpuArray<bool,4>& side_wall_flags)
{
    BL_PROFILE_REGION("atmsim_substep_MT()");

    Real fast_timestep = static_cast<Real>(fast_dt_d);

    bool l_sponge_implicit_w = (sponge_profile_d != nullptr);

    const Real* dx = geom.CellSize();
    const GpuArray<Real, AMREX_SPACEDIM> dxInv = geom.InvCellSizeArray();
    const int domlo_z = geom.Domain().smallEnd(2);
    const int domhi_z = geom.Domain().bigEnd(2);

    const int ilo = geom.Domain().smallEnd(0);
    const int ihi = geom.Domain().bigEnd(0) + 1;
    const int jlo = geom.Domain().smallEnd(1);
    const int jhi = geom.Domain().bigEnd(1) + 1;
    const bool xlo_solid = side_wall_flags[0];
    const bool xhi_solid = side_wall_flags[1];
    const bool ylo_solid = side_wall_flags[2];
    const bool yhi_solid = side_wall_flags[3];

    Real dxi = dxInv[0];
    Real dyi = dxInv[1];
    Real dzi = dxInv[2];

    MultiFab     tri_A_mf(fast_terms, make_alias, 0, 1);
    MultiFab inv_diag_coef_mf(fast_terms, make_alias, 1, 1);
    MultiFab     tri_C_mf(fast_terms, make_alias, 2, 1);
    MultiFab     pres_P_mf(fast_terms, make_alias, 3, 1);
    MultiFab     pres_Q_mf(fast_terms, make_alias, 4, 1);

    MultiFab      offcenter_mf(fast_terms, make_alias, 5, 1);

    const    Array<Real,AMREX_SPACEDIM> gravitational_accel{zero, zero, -gravity};
    const GpuArray<Real,AMREX_SPACEDIM> gravity_device{gravitational_accel[0], gravitational_accel[1], gravitational_accel[2]};

    MultiFab extrap(S_data[InteriorVarIds::cons].boxArray(),S_data[InteriorVarIds::cons].DistributionMap(),1,1);

    MultiFab Omega(S_data[InteriorVarIds::zmom].boxArray(), S_data[InteriorVarIds::zmom].DistributionMap(), 1, 1);

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    {
    FArrayBox scratch_rhs_fab;

    FArrayBox source_vec_fab;
    FArrayBox solution_fab;

    std::array<FArrayBox,AMREX_SPACEDIM> flux;

    for ( MFIter mfi(rk_data[InteriorVarIds::cons],false); mfi.isValid(); ++mfi)
    {
        Box bx  = mfi.tilebox();
        Box tbx = surroundingNodes(bx,0);
        Box tby = surroundingNodes(bx,1);
        Box tbz = surroundingNodes(bx,2);

        Box vbx = mfi.validbox();
        const auto& vbx_upper_idx = ubound(vbx);

        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(vbx.smallEnd(2) == domlo_z && vbx.bigEnd(2) == domhi_z,
            "atmsim_substep_MT: DeformingMesh requires every grid to span the full height of the domain");

        const Array4<Real const>& xmom_forcing_arr   = xmom_forcing.const_array(mfi);
        const Array4<Real const>& ymom_forcing_arr   = ymom_forcing.const_array(mfi);
        const Array4<Real const>& zmom_forcing_arr   = zmom_forcing.const_array(mfi);
        const Array4<Real const>& cell_src_arr     = center_source.const_array(mfi);

        const Array4<const Real> & stg_cons_arr = rk_data[InteriorVarIds::cons].const_array(mfi);
        const Array4<const Real> & rk_xmom = rk_data[InteriorVarIds::xmom].const_array(mfi);
        const Array4<const Real> & rk_ymom = rk_data[InteriorVarIds::ymom].const_array(mfi);
        const Array4<const Real> & rk_zmom = rk_data[InteriorVarIds::zmom].const_array(mfi);
        const Array4<const Real> & prim_state_view     = rk_prim.const_array(mfi);
        const Array4<const Real> & total_water_arr   = qt.const_array(mfi);

        const Array4<const Real>& slow_rhs_conserved  = state_slow_rhs[InteriorVarIds::cons].const_array(mfi);
        const Array4<const Real>& slow_rhs_xmom = state_slow_rhs[InteriorVarIds::xmom].const_array(mfi);
        const Array4<const Real>& slow_rhs_ymom = state_slow_rhs[InteriorVarIds::ymom].const_array(mfi);
        const Array4<const Real>& slow_rhs_zmom = state_slow_rhs[InteriorVarIds::zmom].const_array(mfi);

        const Array4<Real>& working_cons = S_data[InteriorVarIds::cons].array(mfi);
        const Array4<Real>& working_xmom = S_data[InteriorVarIds::xmom].array(mfi);
        const Array4<Real>& working_ymom = S_data[InteriorVarIds::ymom].array(mfi);
        const Array4<Real>& working_zmom = S_data[InteriorVarIds::zmom].array(mfi);

        const Array4<Real>& theta_delta_hist = lagged_rt_increment.array(mfi);

        const Array4<const Real>& old_conserved = state_prev[InteriorVarIds::cons].const_array(mfi);
        const Array4<const Real>& old_xmom = state_prev[InteriorVarIds::xmom].const_array(mfi);
        const Array4<const Real>& old_ymom = state_prev[InteriorVarIds::ymom].const_array(mfi);
        const Array4<const Real>& old_zmom = state_prev[InteriorVarIds::zmom].const_array(mfi);

        const Array4<Real>& accum_xmom_arr = mean_xmom.array(mfi);
        const Array4<Real>& accum_ymom_arr = mean_ymom.array(mfi);
        const Array4<Real>& accum_zmom_arr = mean_zmom.array(mfi);

        const Array4<const Real>& z_node_old = z_phys_node_old->const_array(mfi);
        const Array4<const Real>& z_node_new = z_node_new_mf->const_array(mfi);
        const Array4<const Real>& z_node_rk = z_phys_node_rk->const_array(mfi);
        const Array4<const Real>& metric_jac_old =   metric_jac_cell_old->const_array(mfi);
        const Array4<const Real>& jac_det_new =   jacobian_cc_new->const_array(mfi);
        const Array4<const Real>& metric_jac_rk =   metric_jac_cell_rk->const_array(mfi);

        const Array4<const Real>& z_height_arr  = z_t_rk_mf->const_array(mfi);
        const Array4<const Real>& z_pert_arr = z_pert_mf->const_array(mfi);

        const Array4<      Real>& contra_w_arr = Omega.array(mfi);

        const Array4<const Real>& mf_scale_x = mapfac[MapFactorField::m_x]->const_array(mfi);
        const Array4<const Real>& mf_scale_y = mapfac[MapFactorField::m_y]->const_array(mfi);
        const Array4<const Real>& mapfac_ux = mapfac[MapFactorField::u_x]->const_array(mfi);
        const Array4<const Real>& mf_u_yface = mapfac[MapFactorField::u_y]->const_array(mfi);
        const Array4<const Real>& mf_v_xface = mapfac[MapFactorField::v_x]->const_array(mfi);
        const Array4<const Real>& mapfac_vy = mapfac[MapFactorField::v_y]->const_array(mfi);

        Box node_centered_region = mfi.nodaltilebox(2);
        {
        BL_PROFILE("fast_MT_making_omega");
        Box bottom_slab_box = node_centered_region; bottom_slab_box.setBig(2,0);
        ParallelFor(bottom_slab_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            contra_w_arr(i,j,k) = zero;
        });
        Box top_slab_box = node_centered_region; top_slab_box.setSmall(2,node_centered_region.bigEnd(2));
        ParallelFor(top_slab_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real dens_on_face = half_value * (old_conserved(i,j,k,ConsDensity_comp) + old_conserved(i,j,k-1,ConsDensity_comp));
            Real rk_dens_face = half_value * (stg_cons_arr(i,j,k,ConsDensity_comp) + stg_cons_arr(i,j,k-1,ConsDensity_comp));
            contra_w_arr(i,j,k) = old_zmom(i,j,k) - rk_zmom(i,j,k) - dens_on_face * z_pert_arr(i,j,k)
                             - (dens_on_face - rk_dens_face) * z_height_arr(i,j,k);
        });

        Box mid_slab_box = node_centered_region;
        mid_slab_box.setSmall(2, std::max(node_centered_region.smallEnd(2), 1));
        mid_slab_box.setBig  (2, node_centered_region.bigEnd(2)-1);

        ParallelFor(mid_slab_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real dens_on_face = half_value * (old_conserved(i,j,k,ConsDensity_comp) + old_conserved(i,j,k-1,ConsDensity_comp));
            Real rk_dens_face = half_value * (stg_cons_arr(i,j,k,ConsDensity_comp) + stg_cons_arr(i,j,k-1,ConsDensity_comp));
            contra_w_arr(i,j,k) =
                ( ContravariantVelFromW(i,j,k,old_zmom(i,j,k),old_xmom,old_ymom,mapfac_ux,mapfac_vy,z_node_old,dxInv)
                 -ContravariantVelFromW(i,j,k, rk_zmom(i,j,k), rk_xmom, rk_ymom,mapfac_ux,mapfac_vy,z_node_rk,dxInv) )
                - dens_on_face * z_pert_arr(i,j,k)
                - (dens_on_face - rk_dens_face) * z_height_arr(i,j,k);
        });
        }

        const Array4<const Real>& pi_rk_ca = pi_rk.const_array(mfi);

        const Array4<Real>& theta_forecast = extrap.array(mfi);

        Box gbx   = mfi.tilebox();  gbx.grow(1);
        Box gtbx  = mfi.nodaltilebox(0); gtbx.grow(1); gtbx.setSmall(2,0);
        Box y_nodal_grown_box  = mfi.nodaltilebox(1); y_nodal_grown_box.grow(1); y_nodal_grown_box.setSmall(2,0);

        if (step == 0) {
            ParallelFor(gbx,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                working_cons(i,j,k,ConsDensity_comp)      = old_conserved(i,j,k,ConsDensity_comp);
                working_cons(i,j,k,RhoPotTemp_comp) = old_conserved(i,j,k,RhoPotTemp_comp);

                Real delta_thetadens  =  working_cons(i,j,k,RhoPotTemp_comp) - stg_cons_arr(i,j,k,RhoPotTemp_comp);
                theta_forecast(i,j,k) = delta_thetadens;

                Real qv = (l_vapor_active) ? prim_state_view(i,j,k,PrimMoist1_comp) : zero;
                theta_forecast(i,j,k) *= (one + vapor_over_dry_r*qv);

                theta_delta_hist(i,j,k) = delta_thetadens;
            });
        } else if (use_lagged_rt_delta) {
            ParallelFor(gbx,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                Real delta_thetadens = working_cons(i,j,k,RhoPotTemp_comp) - stg_cons_arr(i,j,k,RhoPotTemp_comp);
                theta_forecast(i,j,k) = delta_thetadens + damp_coef * (delta_thetadens - theta_delta_hist(i,j,k));

                Real qv = (l_vapor_active) ? prim_state_view(i,j,k,PrimMoist1_comp) : zero;
                theta_forecast(i,j,k) *= (one + vapor_over_dry_r*qv);

                theta_delta_hist(i,j,k) = delta_thetadens;
            });
        } else {
            ParallelFor(gbx,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                theta_forecast(i,j,k) = working_cons(i,j,k,RhoPotTemp_comp) - stg_cons_arr(i,j,k,RhoPotTemp_comp);

                Real qv = (l_vapor_active) ? prim_state_view(i,j,k,PrimMoist1_comp) : zero;
                theta_forecast(i,j,k) *= (one + vapor_over_dry_r*qv);
            });
        }

        source_vec_fab.resize     (tbz,1, The_Async_Arena());
        solution_fab.resize    (tbz,1, The_Async_Arena());
        scratch_rhs_fab.resize(tbz,2, The_Async_Arena());

        auto const& source_vec_arr        =      source_vec_fab.array();
        auto const& solution_arr       =     solution_fab.array();
        auto const& scratch_rhs_arr = scratch_rhs_fab.array();

        auto const&     tri_A_a =     tri_A_mf.array(mfi);
        auto const& inv_diag_coef_a = inv_diag_coef_mf.array(mfi);
        auto const&     tri_C_a =     tri_C_mf.array(mfi);
        auto const&     pres_P_a =     pres_P_mf.array(mfi);
        auto const&     pres_Q_a =     pres_Q_mf.array(mfi);
        auto const&     offcenter_a =      offcenter_mf.const_array(mfi);

        const Array4<const Real>& rk_press_a = stage_pressure.const_array(mfi);

        {
        BL_PROFILE("substep_xymom_T");
        ParallelFor(tbx, tby,
        [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
                Real scale_xi_old   = Evaluate_Metric_xi_AtIface(i, j, k, dxInv, z_node_old);
                Real scale_zeta_old = Evaluate_Metric_zeta_AtIface(i, j, k, dxInv, z_node_old);
                Real theta_grad_xi = (theta_forecast(i,j,k) - theta_forecast(i-1,j,k)) * dxi;
                Real theta_grad_zeta_on_iface = face_zeta_derivative(theta_forecast, i-1, j, i, j, k, dzi);
                Real gpx = scale_zeta_old * theta_grad_xi - scale_xi_old * theta_grad_zeta_on_iface;
                gpx *= mapfac_ux(i,j,0);

                Real q = (l_vapor_active) ? half_value * (total_water_arr(i-1,j,k) + total_water_arr(i,j,k)) : zero;

                Real exner_face_avg =  half_value * (pi_rk_ca(i-1,j,k) + pi_rk_ca(i  ,j,k));
                Real fast_rhs_xmom = -Gamma * R_d * exner_face_avg * gpx / (one + q);

                Real scale_xi_diff   = scale_xi_old   - Evaluate_Metric_xi_AtIface  (i, j, k, dxInv, z_node_rk);
                Real scale_zeta_diff = scale_zeta_old - Evaluate_Metric_zeta_AtIface(i, j, k, dxInv, z_node_rk);
                Real rk_press_grad_xi = (rk_press_a(i,j,k) - rk_press_a(i-1,j,k)) * dxi;
                Real rk_press_grad_zeta_on_iface = face_zeta_derivative(rk_press_a, i-1, j, i, j, k, dzi);
                fast_rhs_xmom -= (scale_zeta_diff * rk_press_grad_xi - scale_xi_diff * rk_press_grad_zeta_on_iface) * mapfac_ux(i,j,0) / (one + q);

                working_xmom(i,j,k) = scale_zeta_old * old_xmom(i,j,k) + fast_timestep * fast_rhs_xmom
                                                                + fast_timestep * slow_rhs_xmom(i,j,k)
                                                                + fast_timestep * xmom_forcing_arr(i,j,k);
                if ((xlo_solid && i == ilo) || (xhi_solid && i == ihi)) {
                    working_xmom(i,j,k) = rk_xmom(i,j,k) * Evaluate_Metric_zeta_AtIface(i, j, k, dxInv, z_node_rk);
                }
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
                Real scale_eta_old  = Evaluate_Metric_eta_AtJface(i, j, k, dxInv, z_node_old);
                Real scale_zeta_old = Evaluate_Metric_zeta_AtJface(i, j, k, dxInv, z_node_old);
                Real theta_grad_eta = (theta_forecast(i,j,k) -theta_forecast(i,j-1,k)) * dyi;
                Real theta_grad_zeta_on_jface = face_zeta_derivative(theta_forecast, i, j, i, j-1, k, dzi);
                Real gpy = scale_zeta_old * theta_grad_eta - scale_eta_old  * theta_grad_zeta_on_jface;
                gpy *= mapfac_vy(i,j,0);

                Real q = (l_vapor_active) ? half_value * (total_water_arr(i,j-1,k) + total_water_arr(i,j,k)) : zero;

                Real exner_face_avg =  half_value * (pi_rk_ca(i,j-1,k) + pi_rk_ca(i,j  ,k));
                Real fast_rhs_ymom = -Gamma * R_d * exner_face_avg * gpy / (one + q);

                Real scale_eta_diff  = scale_eta_old  - Evaluate_Metric_eta_AtJface (i, j, k, dxInv, z_node_rk);
                Real scale_zeta_diff = scale_zeta_old - Evaluate_Metric_zeta_AtJface(i, j, k, dxInv, z_node_rk);
                Real rk_press_grad_eta = (rk_press_a(i,j,k) - rk_press_a(i,j-1,k)) * dyi;
                Real rk_press_grad_zeta_on_jface = face_zeta_derivative(rk_press_a, i, j, i, j-1, k, dzi);
                fast_rhs_ymom -= (scale_zeta_diff * rk_press_grad_eta - scale_eta_diff * rk_press_grad_zeta_on_jface) * mapfac_vy(i,j,0) / (one + q);

                working_ymom(i, j, k) = scale_zeta_old * old_ymom(i,j,k) + fast_timestep * fast_rhs_ymom
                                                                  + fast_timestep * slow_rhs_ymom(i,j,k)
                                                                  + fast_timestep * ymom_forcing_arr(i,j,k);
                if ((ylo_solid && j == jlo) || (yhi_solid && j == jhi)) {
                    working_ymom(i,j,k) = rk_ymom(i,j,k) * Evaluate_Metric_zeta_AtJface(i, j, k, dxInv, z_node_rk);
                }
        });
        }

        for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
            flux[dir].resize(surroundingNodes(bx,dir),2,The_Async_Arena());
            flux[dir].setVal<RunOn::Device>(0);
        }
        const GpuArray<const Array4<Real>, AMREX_SPACEDIM>
            face_flux_arr{{AMREX_D_DECL(flux[0].array(), flux[1].array(), flux[2].array())}};

        {
        BL_PROFILE("fast_T_making_rho_rhs");
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            Real scale_zeta_rk_xlo = Evaluate_Metric_zeta_AtIface(i,  j  , k, dxInv, z_node_rk);
            Real scale_zeta_rk_xhi = Evaluate_Metric_zeta_AtIface(i+1,j  , k, dxInv, z_node_rk);
            Real xface_flux_lo = (working_xmom(i  ,j,k) - rk_xmom(i  ,j,k)*scale_zeta_rk_xlo) / mf_u_yface(i  ,j,0);
            Real xface_flux_hi = (working_xmom(i+1,j,k) - rk_xmom(i+1,j,k)*scale_zeta_rk_xhi) / mf_u_yface(i+1,j,0);

            Real scale_zeta_rk_yhi = Evaluate_Metric_zeta_AtJface(i,  j+1, k, dxInv, z_node_rk);
            Real scale_zeta_rk_ylo = Evaluate_Metric_zeta_AtJface(i,  j  , k, dxInv, z_node_rk);
            Real yface_flux_lo = (working_ymom(i,j  ,k) - rk_ymom(i,j  ,k)*scale_zeta_rk_ylo) / mf_v_xface(i,j  ,0);
            Real yface_flux_hi = (working_ymom(i,j+1,k) - rk_ymom(i,j+1,k)*scale_zeta_rk_yhi) / mf_v_xface(i,j+1,0);

            Real map_area_factor = mf_scale_x(i,j,0) * mf_scale_y(i,j,0);

            scratch_rhs_arr(i,j,k,0) = ( xface_flux_hi - xface_flux_lo ) * dxi * map_area_factor + ( yface_flux_hi - yface_flux_lo ) * dyi * map_area_factor;
            scratch_rhs_arr(i,j,k,1) = (( xface_flux_hi * (prim_state_view(i,j,k,0) + prim_state_view(i+1,j,k,0)) -
                                       xface_flux_lo * (prim_state_view(i,j,k,0) + prim_state_view(i-1,j,k,0)) ) * dxi * map_area_factor +
                                     ( yface_flux_hi * (prim_state_view(i,j,k,0) + prim_state_view(i,j+1,k,0)) -
                                       yface_flux_lo * (prim_state_view(i,j,k,0) + prim_state_view(i,j-1,k,0)) ) * dyi * map_area_factor) * half_value;

            if (l_flux_corr) {
                (face_flux_arr[0])(i,j,k,0) = xface_flux_lo;
                (face_flux_arr[0])(i,j,k,1) = (face_flux_arr[0])(i  ,j,k,0) * half_value * (prim_state_view(i,j,k,0) + prim_state_view(i-1,j,k,0));

                (face_flux_arr[1])(i,j,k,0) = yface_flux_lo;
                (face_flux_arr[1])(i,j,k,1) = (face_flux_arr[1])(i,j  ,k,0) * half_value * (prim_state_view(i,j,k,0) + prim_state_view(i,j-1,k,0));

                if (i == vbx_upper_idx.x) {
                    (face_flux_arr[0])(i+1,j,k,0) = xface_flux_hi;
                    (face_flux_arr[0])(i+1,j,k,1) = (face_flux_arr[0])(i+1,j,k,0) * half_value * (prim_state_view(i,j,k,0) + prim_state_view(i+1,j,k,0));
                }
                if (j == vbx_upper_idx.y) {
                    (face_flux_arr[1])(i,j+1,k,0) = yface_flux_hi;
                    (face_flux_arr[1])(i,j+1,k,1) = (face_flux_arr[1])(i,j+1,k,0) * half_value * (prim_state_view(i,j,k,0) + prim_state_view(i,j+1,k,0));
                }
            }
        });
        }

        ParallelFor(tbx, tby,
        [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            Real scale_zeta_new = Evaluate_Metric_zeta_AtIface(i, j, k, dxInv, z_node_new);
            working_xmom(i, j, k) /= scale_zeta_new;
            accum_xmom_arr(i,j,k) += avg_weight_inv*(working_xmom(i,j,k) - rk_xmom(i,j,k)) / mf_u_yface(i,j,0);
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            Real scale_zeta_new = Evaluate_Metric_zeta_AtJface(i, j, k, dxInv, z_node_new);
            working_ymom(i, j, k) /= scale_zeta_new;
            accum_ymom_arr(i,j,k) += avg_weight_inv*(working_ymom(i,j,k) - rk_ymom(i,j,k)) / mf_v_xface(i,j,0);
        });

        Box inner_box_k = bx;
        int klo = tbz.smallEnd(2);
        int khi = tbz.bigEnd(2);
        inner_box_k.setSmall(2,klo+1);
        inner_box_k.setBig(2,khi-1);

        Real half_grav = std::abs(half_value * gravity_device[2]);

        {
        BL_PROFILE("fast_loop_on_shrunk_t");
        ParallelFor(inner_box_k, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            Real metric_jac_new_k   = jac_det_new(i,j,k  );
            Real metric_jac_new_km1 = jac_det_new(i,j,k-1);

            Real metric_jac_old_kface = half_value * (metric_jac_old(i,j,k) + metric_jac_old(i,j,k-1));
            Real metric_jac_new_kface = half_value * (jac_det_new(i,j,k) + jac_det_new(i,j,k-1));
            Real metric_jac_rk_kface = half_value * (metric_jac_rk(i,j,k) + metric_jac_rk(i,j,k-1));

            Real jac_old_ratio_kface = metric_jac_old_kface / metric_jac_new_kface;
            Real jac_rk_ratio_kface = metric_jac_rk_kface / metric_jac_new_kface;

            Real pres_P = pres_P_a(i,j,k);
            Real pres_Q = pres_Q_a(i,j,k);

            Real th_t_lower  = half_value * ( prim_state_view(i,j,k-2,PrimPotTemp_comp) + prim_state_view(i,j,k-1,PrimPotTemp_comp) );
            Real theta_mid = half_value * ( prim_state_view(i,j,k-1,PrimPotTemp_comp) + prim_state_view(i,j,k  ,PrimPotTemp_comp) );
            Real th_t_upper  = half_value * ( prim_state_view(i,j,k  ,PrimPotTemp_comp) + prim_state_view(i,j,k+1,PrimPotTemp_comp) );

            Real rhs_base_tmp  = pres_P * ( working_cons(i,j,k  ,RhoPotTemp_comp) - stg_cons_arr(i,j,k  ,RhoPotTemp_comp) )
                         + pres_Q * ( working_cons(i,j,k-1,RhoPotTemp_comp) - stg_cons_arr(i,j,k-1,RhoPotTemp_comp) )
                         - half_grav   * ( working_cons(i,j,k,ConsDensity_comp) + working_cons(i,j,k-1,ConsDensity_comp) ) * jac_old_ratio_kface
                         + half_grav   * ( stg_cons_arr(i,j,k,ConsDensity_comp) + stg_cons_arr(i,j,k-1,ConsDensity_comp) ) * jac_rk_ratio_kface;

            Real jac_rk_ratio_k   = metric_jac_rk(i,j,k  ) / jac_det_new(i,j,k  );
            Real jac_rk_ratio_km1 = metric_jac_rk(i,j,k-1) / jac_det_new(i,j,k-1);
            Real rhs_corr_tmp = - half_grav * ( jac_rk_ratio_k  *slow_rhs_conserved(i,j,k  ,ConsDensity_comp)
                                    + jac_rk_ratio_km1*slow_rhs_conserved(i,j,k-1,ConsDensity_comp))
                          + pres_P * jac_rk_ratio_k  *slow_rhs_conserved(i,j,k  ,RhoPotTemp_comp)
                          + pres_Q * jac_rk_ratio_km1*slow_rhs_conserved(i,j,k-1,RhoPotTemp_comp);

            Real jac_rate_k     = (jac_det_new(i,j,k  ) - metric_jac_old(i,j,k  )) / (jac_det_new(i,j,k  ) * fast_timestep);
            Real jac_rate_km1   = (jac_det_new(i,j,k-1) - metric_jac_old(i,j,k-1)) / (jac_det_new(i,j,k-1) * fast_timestep);
            Real jac_rate_kface = (one - jac_old_ratio_kface) / fast_timestep;
            rhs_corr_tmp += half_grav * ( working_cons(i,j,k,ConsDensity_comp) * jac_rate_k + working_cons(i,j,k-1,ConsDensity_comp) * jac_rate_km1 )
                    - half_grav * ( working_cons(i,j,k,ConsDensity_comp) + working_cons(i,j,k-1,ConsDensity_comp) ) * jac_rate_kface
                    - pres_P * working_cons(i,j,k  ,RhoPotTemp_comp) * jac_rate_k
                    - pres_Q * working_cons(i,j,k-1,RhoPotTemp_comp) * jac_rate_km1;

            Real contra_w_kp1 = contra_w_arr(i,j,k+1);
            Real contra_w_k   = contra_w_arr(i,j,k  );
            Real contra_w_km1 = contra_w_arr(i,j,k-1);

            Real explicit_wt      = half_value * (one - offcenter_a(i,j,k));
            Real explicit_wt_delta_kp1 = half_value * (one - offcenter_a(i,j,k+1)) - explicit_wt;
            Real explicit_wt_delta_km1 = half_value * (one - offcenter_a(i,j,k-1)) - explicit_wt;

            Real metric_jac_diff = (metric_jac_new_k - metric_jac_new_km1) / (metric_jac_new_k*metric_jac_new_km1);

            rhs_corr_tmp += half_grav * ( explicit_wt * dzi * (contra_w_kp1/metric_jac_new_k + metric_jac_diff*contra_w_k - contra_w_km1/metric_jac_new_km1)
                              + dzi * (explicit_wt_delta_kp1*contra_w_kp1/metric_jac_new_k - explicit_wt_delta_km1*contra_w_km1/metric_jac_new_km1)
                              + scratch_rhs_arr(i,j,k,ConsDensity_comp)/metric_jac_new_k + scratch_rhs_arr(i,j,k-1,ConsDensity_comp)/metric_jac_new_km1 );

            rhs_corr_tmp += -(
                 pres_P/metric_jac_new_k   * ( explicit_wt * dzi * (contra_w_kp1*th_t_upper - contra_w_k*theta_mid)
                                      + dzi * explicit_wt_delta_kp1*contra_w_kp1*th_t_upper
                                      + scratch_rhs_arr(i,j,k  ,RhoPotTemp_comp) ) +
                 pres_Q/metric_jac_new_km1 * ( explicit_wt * dzi * (contra_w_k*theta_mid - contra_w_km1*th_t_lower)
                                      - dzi * explicit_wt_delta_km1*contra_w_km1*th_t_lower
                                      + scratch_rhs_arr(i,j,k-1,RhoPotTemp_comp) ) );

            Real implicit_wt      = half_value * (one + offcenter_a(i,j,k));
            Real implicit_wt_delta_kp1 = half_value * (one + offcenter_a(i,j,k+1)) - implicit_wt;
            Real implicit_wt_delta_km1 = half_value * (one + offcenter_a(i,j,k-1)) - implicit_wt;

            Real cur_dens_face_kp1 = half_value * (working_cons(i,j,k+1,ConsDensity_comp) + working_cons(i,j,k  ,ConsDensity_comp));
            Real cur_dens_face_k   = half_value * (working_cons(i,j,k  ,ConsDensity_comp) + working_cons(i,j,k-1,ConsDensity_comp));
            Real cur_dens_face_km1 = half_value * (working_cons(i,j,k-1,ConsDensity_comp) + working_cons(i,j,k-2,ConsDensity_comp));
            Real rk_dens_face_kp1 = half_value * (stg_cons_arr(i,j,k+1,ConsDensity_comp) + stg_cons_arr(i,j,k  ,ConsDensity_comp));
            Real rk_dens_face_k   = half_value * (stg_cons_arr(i,j,k  ,ConsDensity_comp) + stg_cons_arr(i,j,k-1,ConsDensity_comp));
            Real rk_dens_face_km1 = half_value * (stg_cons_arr(i,j,k-1,ConsDensity_comp) + stg_cons_arr(i,j,k-2,ConsDensity_comp));
            Real zterm_kp1 = -cur_dens_face_kp1 * z_pert_arr(i,j,k+1) - (cur_dens_face_kp1 - rk_dens_face_kp1) * z_height_arr(i,j,k+1);
            Real Z_k   = -cur_dens_face_k   * z_pert_arr(i,j,k  ) - (cur_dens_face_k   - rk_dens_face_k  ) * z_height_arr(i,j,k  );
            Real zterm_km1 = -cur_dens_face_km1 * z_pert_arr(i,j,k-1) - (cur_dens_face_km1 - rk_dens_face_km1) * z_height_arr(i,j,k-1);
            rhs_corr_tmp += half_grav * implicit_wt * dzi * (zterm_kp1/metric_jac_new_k + metric_jac_diff*Z_k - zterm_km1/metric_jac_new_km1);
            rhs_corr_tmp += half_grav * dzi * (implicit_wt_delta_kp1*zterm_kp1/metric_jac_new_k - implicit_wt_delta_km1*zterm_km1/metric_jac_new_km1);
            rhs_corr_tmp += -( pres_P/metric_jac_new_k   * implicit_wt * dzi * (zterm_kp1*th_t_upper  - Z_k  *theta_mid)
                       + pres_Q/metric_jac_new_km1 * implicit_wt * dzi * (Z_k  *theta_mid - zterm_km1*th_t_lower ) );
            rhs_corr_tmp += -( pres_P/metric_jac_new_k   * dzi * implicit_wt_delta_kp1*zterm_kp1*th_t_upper
                       - pres_Q/metric_jac_new_km1 * dzi * implicit_wt_delta_km1*zterm_km1*th_t_lower );

            source_vec_arr(i,j,k) = fast_timestep * slow_rhs_zmom(i,j,k) / metric_jac_new_kface
                         + fast_timestep * zmom_forcing_arr(i,j,k) * jac_old_ratio_kface;

            source_vec_arr(i,j,k) += fast_timestep * rhs_base_tmp;

            source_vec_arr(i,j,k) += fast_timestep * fast_timestep*implicit_wt*rhs_corr_tmp;

            Real contra_w_rk = ContravariantVelFromW(i,j,k,rk_zmom(i,j,k),rk_xmom,rk_ymom,mapfac_ux,mapfac_vy,z_node_rk,dxInv);
            source_vec_arr(i,j,k) += jac_old_ratio_kface * old_zmom(i,j,k) - contra_w_rk
                          + ContravariantVelFromW(i,j,k,zero,working_xmom,working_ymom,mapfac_ux,mapfac_vy,z_node_new,dxInv);
        });
        }

        Box b2d = tbz;
        b2d.setRange(2,0);

        auto const lo = lbound(bx);
        auto const hi = ubound(bx);

        {
        BL_PROFILE("substep_b2d_loop_t");

#ifdef AMREX_USE_GPU
        ParallelFor(b2d, [=] AMREX_GPU_DEVICE (int i, int j, int)
        {
            Real dens_on_bdy = half_value * ( old_conserved(i,j,lo.z) + old_conserved(i,j,lo.z-1) );
            Real rk_dens_bdy = half_value * ( stg_cons_arr(i,j,lo.z) + stg_cons_arr(i,j,lo.z-1) );
            source_vec_arr(i,j,lo.z) = dens_on_bdy * z_pert_arr(i,j,lo.z) + (dens_on_bdy - rk_dens_bdy) * z_height_arr(i,j,lo.z);

            solution_arr(i,j,lo.z) = source_vec_arr(i,j,lo.z) * inv_diag_coef_a(i,j,lo.z);

            source_vec_arr(i,j,hi.z+1) = (hi.z == domhi_z)
                                ? zero
                                : fast_timestep * (slow_rhs_zmom(i,j,hi.z+1) + zmom_forcing_arr(i,j,hi.z+1));

            for (int k = lo.z+1; k <= hi.z+1; k++) {
                solution_arr(i,j,k) = (source_vec_arr(i,j,k)-tri_A_a(i,j,k)*solution_arr(i,j,k-1)) * inv_diag_coef_a(i,j,k);
            }

            for (int k = hi.z; k >= lo.z; k--) {
                solution_arr(i,j,k) -= ( tri_C_a(i,j,k) * inv_diag_coef_a(i,j,k) ) * solution_arr(i,j,k+1);
            }

            working_zmom(i,j,hi.z+1) = rk_zmom(i,j,hi.z+1) + solution_arr(i,j,hi.z+1);
        });
#else
        for (int j = lo.y; j <= hi.y; ++j) {
             AMREX_PRAGMA_SIMD
             for (int i = lo.x; i <= hi.x; ++i) {

                 Real dens_on_bdy = half_value * ( old_conserved(i,j,lo.z) + old_conserved(i,j,lo.z-1) );
                 Real rk_dens_bdy = half_value * ( stg_cons_arr(i,j,lo.z) + stg_cons_arr(i,j,lo.z-1) );
                 source_vec_arr(i,j,lo.z) = dens_on_bdy * z_pert_arr(i,j,lo.z) + (dens_on_bdy - rk_dens_bdy) * z_height_arr(i,j,lo.z);

                 solution_arr(i,j,lo.z) = source_vec_arr(i,j,lo.z) * inv_diag_coef_a(i,j,lo.z);
             }
        }

        for (int j = lo.y; j <= hi.y; ++j) {
             AMREX_PRAGMA_SIMD
             for (int i = lo.x; i <= hi.x; ++i) {
                 source_vec_arr(i,j,hi.z+1) = (hi.z == domhi_z)
                                     ? zero
                                     : fast_timestep * (slow_rhs_zmom(i,j,hi.z+1) + zmom_forcing_arr(i,j,hi.z+1));
             }
        }
        for (int k = lo.z+1; k <= hi.z+1; ++k) {
             for (int j = lo.y; j <= hi.y; ++j) {
                 AMREX_PRAGMA_SIMD
                 for (int i = lo.x; i <= hi.x; ++i) {
                     solution_arr(i,j,k) = (source_vec_arr(i,j,k)-tri_A_a(i,j,k)*solution_arr(i,j,k-1)) * inv_diag_coef_a(i,j,k);
                 }
           }
        }
        for (int k = hi.z; k >= lo.z; --k) {
             for (int j = lo.y; j <= hi.y; ++j) {
                 AMREX_PRAGMA_SIMD
                 for (int i = lo.x; i <= hi.x; ++i) {
                     solution_arr(i,j,k) -= ( tri_C_a(i,j,k) * inv_diag_coef_a(i,j,k) ) * solution_arr(i,j,k+1);
                 }
             }
        }

        for (int j = lo.y; j <= hi.y; ++j) {
             AMREX_PRAGMA_SIMD
             for (int i = lo.x; i <= hi.x; ++i) {
                working_zmom(i,j,hi.z+1) = rk_zmom(i,j,hi.z+1) + solution_arr(i,j,hi.z+1);
            }
        }
#endif
        }

        {
        BL_PROFILE("substep_new_drhow");
        tbz.setBig(2,hi.z);
        ParallelFor(tbz, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            Real dens_on_face = half_value * (working_cons(i,j,k,ConsDensity_comp) + working_cons(i,j,k-1,ConsDensity_comp));

            if (k == lo.z) {
                working_zmom(i,j,k) = OmegaToWind(i,j,k,dens_on_face*(z_height_arr(i,j,k)+z_pert_arr(i,j,k)),
                                             working_xmom,working_ymom,mapfac_ux,mapfac_vy,z_node_new,dxInv);

                solution_arr(i,j,k) = zero;

            } else {

                Real contra_w_rk = ContravariantVelFromW(i,j,k,rk_zmom(i,j,k),rk_xmom,rk_ymom,mapfac_ux,mapfac_vy,z_node_rk,dxInv);
                Real contra_w_new = solution_arr(i,j,k) + contra_w_rk;
                working_zmom(i,j,k) = OmegaToWind(i,j,k,contra_w_new,working_xmom,working_ymom,mapfac_ux,mapfac_vy,z_node_new,dxInv);

                Real rk_dens_face = half_value * (stg_cons_arr(i,j,k,ConsDensity_comp) + stg_cons_arr(i,j,k-1,ConsDensity_comp));
                solution_arr(i,j,k) -= dens_on_face * z_pert_arr(i,j,k) + (dens_on_face - rk_dens_face) * z_height_arr(i,j,k);
            }

            if (l_sponge_implicit_w && k > 0) {
              Real sponge_step_coef = l_sponge_rate * fast_timestep * sponge_profile_d[k];
              working_zmom(i,j,k) /= (one + sponge_step_coef);
            }
        });
        }

        {
        BL_PROFILE("fast_rho_final_update");
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
              Real zface_flux_lo = half_value * (one + offcenter_a(i,j,k  )) * solution_arr(i,j,k  )
                            + half_value * (one - offcenter_a(i,j,k  )) * contra_w_arr(i,j,k  );
              Real zface_flux_hi = half_value * (one + offcenter_a(i,j,k+1)) * solution_arr(i,j,k+1)
                            + half_value * (one - offcenter_a(i,j,k+1)) * contra_w_arr(i,j,k+1);

              accum_zmom_arr(i,j,k)      += avg_weight_inv*zface_flux_lo / (mf_scale_x(i,j,0) * mf_scale_y(i,j,0));
              if (l_flux_corr) {
                  (face_flux_arr[2])(i,j,k,0) =        zface_flux_lo / (mf_scale_x(i,j,0) * mf_scale_y(i,j,0));
              }

              Real fast_rhs_dens = -(scratch_rhs_arr(i,j,k,0) + ( zface_flux_hi - zface_flux_lo ) * dzi);
              Real fast_rhs_thetadens = -( scratch_rhs_arr(i,j,k,1) + half_value *
                                        ( zface_flux_hi * (prim_state_view(i,j,k) + prim_state_view(i,j,k+1))
                                        - zface_flux_lo * (prim_state_view(i,j,k) + prim_state_view(i,j,k-1)) ) * dzi );

              working_cons(i,j,k,0) *= (metric_jac_old(i,j,k)/jac_det_new(i,j,k));
              working_cons(i,j,k,1) *= (metric_jac_old(i,j,k)/jac_det_new(i,j,k));

              const Real sw = metric_jac_rk(i,j,k) / jac_det_new(i,j,k);
              working_cons(i,j,k,0) += fast_timestep * ( sw*slow_rhs_conserved(i,j,k,0) + fast_rhs_dens      / jac_det_new(i,j,k));
              working_cons(i,j,k,1) += fast_timestep * ( sw*slow_rhs_conserved(i,j,k,1) + fast_rhs_thetadens / jac_det_new(i,j,k));

              if (l_flux_corr) {
                  (face_flux_arr[2])(i,j,k,1) = (face_flux_arr[2])(i,j,k,0) * half_value * (prim_state_view(i,j,k) + prim_state_view(i,j,k-1));
              }

              if (k == vbx_upper_idx.z) {
                  accum_zmom_arr(i,j,k+1)      += avg_weight_inv * zface_flux_hi / (mf_scale_x(i,j,0) * mf_scale_y(i,j,0));
                  if (l_flux_corr) {
                      (face_flux_arr[2])(i,j,k+1,0) =          zface_flux_hi / (mf_scale_x(i,j,0) * mf_scale_y(i,j,0));
                      (face_flux_arr[2])(i,j,k+1,1) = (face_flux_arr[2])(i,j,k+1,0) * half_value * (prim_state_view(i,j,k) + prim_state_view(i,j,k+1));
                  }
              }

              working_cons(i,j,k,ConsDensity_comp)      += fast_timestep * cell_src_arr(i,j,k,ConsDensity_comp);
              working_cons(i,j,k,RhoPotTemp_comp) += fast_timestep * cell_src_arr(i,j,k,RhoPotTemp_comp);
        });
        }

        if (l_flux_corr) {
            int reflux_lo_comp = 0;
            int  reflux_comp_count = 2;
            if (level < finest_level) {
                fr_as_crse->CrseAdd(mfi,
                    {{AMREX_D_DECL(&(flux[0]), &(flux[1]), &(flux[2]))}},
                    dx, fast_timestep, reflux_lo_comp, reflux_lo_comp, reflux_comp_count, RunOn::Device);
            }
            if (level > 0) {
                fr_as_fine->FineAdd(mfi,
                    {{AMREX_D_DECL(&(flux[0]), &(flux[1]), &(flux[2]))}},
                    dx, fast_timestep, reflux_lo_comp, reflux_lo_comp, reflux_comp_count, RunOn::Device);
            }

            Gpu::streamSynchronize();

        }

    }
    }
}
