
#include <ATMSIM_Integrator_fast_headers.H>
#include "AtmSim_Constants.H"

using namespace amrex;

namespace {
AMREX_GPU_DEVICE AMREX_FORCE_INLINE Real
coarse_fine_omega_stage (int i, int j, int k, int klo, int khi,
                const Array4<const Real>& base_zmom,
                const Array4<const Real>& base_xmom,
                const Array4<const Real>& base_ymom,
                const Array4<const Real>& mapfac_ux,
                const Array4<const Real>& mapfac_vy,
                const Array4<const Real>& z_node_heights,
                const GpuArray<Real, AMREX_SPACEDIM>& dxInv)
{
    if (k == klo)   { return zero; }
    if (k == khi+1) { return base_zmom(i,j,k); }
    return ContravariantVelFromW(i,j,k,base_zmom(i,j,k),base_xmom,base_ymom,mapfac_ux,mapfac_vy,z_node_heights,dxInv);
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE Real
fast_face_momentum_rhs (Real grad_p, int i, int j, int k, int il, int jl, bool vapor_active,
                        const Array4<const Real>& total_water_arr,
                        const Array4<const Real>& pi_rk_ca)
{
    Real q = (vapor_active) ? half_value * (total_water_arr(i,j,k) + total_water_arr(il,jl,k)) : zero;

    Real exner_face_avg =  half_value * (pi_rk_ca(il,jl,k,0) + pi_rk_ca(i,j,k,0));
    return -Gamma * R_d * exner_face_avg * grad_p / (one + q);
}
}


void atmsim_substep_T (int step, int  ,
                    int level, int finest_level,
                    Vector<MultiFab>& state_slow_rhs,
                    const Vector<MultiFab>& state_prev,
                    Vector<MultiFab>& S_rk_state,
                    const MultiFab& S_rk_prim,
                    const MultiFab& qt,
                    const MultiFab& pi_rk,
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
                    std::unique_ptr<MultiFab>& z_phys_nd,
                    std::unique_ptr<MultiFab>& jacobian_cc,
                    const MultiFab& ax,
                    const MultiFab& ay,
                    const double fast_dt_d,
                    const Real avg_weight_inv,
                    Vector<std::unique_ptr<MultiFab>>& mapfac,
                    YAFluxRegister* fr_as_crse,
                    YAFluxRegister* fr_as_fine,
                    bool l_vapor_active,
                    bool l_flux_corr,
                    bool l_data_bc,
                    const Real* sponge_profile_d,
                    const Real l_sponge_rate,
                    const Real damp_coef,
                    const CoarseFineFaceFluxes& amr_face_fluxes,
                    const GpuArray<bool,4>& side_wall_flags)
{
    BL_PROFILE_REGION("atmsim_substep_T()");

    Real fast_timestep = static_cast<Real>(fast_dt_d);

    const Box& domain = geom.Domain();
    auto const domlo = lbound(domain);
    auto const domhi = ubound(domain);

    int ilo = domlo.x;
    int ihi = domhi.x + 1;
    int jlo = domlo.y;
    int jhi = domhi.y + 1;

    const bool xlo_solid = side_wall_flags[0];
    const bool xhi_solid = side_wall_flags[1];
    const bool ylo_solid = side_wall_flags[2];
    const bool yhi_solid = side_wall_flags[3];

    Real GasConstantRatio = R_v / R_d;

    bool l_sponge_implicit_w = (sponge_profile_d != nullptr);

    const Real* dx = geom.CellSize();
    const GpuArray<Real, AMREX_SPACEDIM> dxInv = geom.InvCellSizeArray();

    const    Array<Real,AMREX_SPACEDIM> gravitational_accel{zero, zero, -gravity};
    const GpuArray<Real,AMREX_SPACEDIM> gravity_device{gravitational_accel[0], gravitational_accel[1], gravitational_accel[2]};

    Real dxi = dxInv[0];
    Real dyi = dxInv[1];
    Real dzi = dxInv[2];
    const auto& ba = S_rk_state[InteriorVarIds::cons].boxArray();
    const auto& dm = S_rk_state[InteriorVarIds::cons].DistributionMap();

    MultiFab Rho_change_u(    convert(ba,IntVect(1,0,0)), dm, 1, 1);
    MultiFab Rho_change_v(    convert(ba,IntVect(0,1,0)), dm, 1, 1);
    MultiFab delta_zmom_mf(    convert(ba,IntVect(0,0,1)), dm, 1, IntVect(1,1,0));
    MultiFab Rho_change  (            ba                , dm, 1, 1);
    MultiFab delta_thetadens_mf(        ba                , dm, 1, 1);

    MultiFab New_rho_change_u(convert(ba,IntVect(1,0,0)), dm, 1, 1);
    MultiFab New_rho_change_v(convert(ba,IntVect(0,1,0)), dm, 1, 1);

    MultiFab     tri_A_mf(fast_terms, make_alias, 0, 1);
    MultiFab inv_diag_coef_mf(fast_terms, make_alias, 1, 1);
    MultiFab     tri_C_mf(fast_terms, make_alias, 2, 1);
    MultiFab     pres_P_mf(fast_terms, make_alias, 3, 1);
    MultiFab     pres_Q_mf(fast_terms, make_alias, 4, 1);

    MultiFab      offcenter_mf(fast_terms, make_alias, 5, 1);

    MultiFab Omega(S_data[InteriorVarIds::zmom].boxArray(), dm, 1, 1);

    MultiFab extrap(S_data[InteriorVarIds::cons].boxArray(),S_data[InteriorVarIds::cons].DistributionMap(),1,1);

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(S_rk_state[InteriorVarIds::cons],TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Array4<Real>       & working_cons  = S_data[InteriorVarIds::cons].array(mfi);
        const Array4<const Real>& old_conserved  = state_prev[InteriorVarIds::cons].const_array(mfi);
        const Array4<const Real>& stage_cons_arr = S_rk_state[InteriorVarIds::cons].const_array(mfi);
        const Array4<Real>& theta_delta_hist_arr       = lagged_rt_increment.array(mfi);

        const Array4<Real>& old_rho_change       = Rho_change.array(mfi);
        const Array4<Real>& old_rho_change_u     = Rho_change_u.array(mfi);
        const Array4<Real>& old_rho_change_v     = Rho_change_v.array(mfi);
        const Array4<Real>& old_rho_change_w     = delta_zmom_mf.array(mfi);
        const Array4<Real>& old_rhotheta_change = delta_thetadens_mf.array(mfi);

        const Array4<const Real>&  old_xmom = state_prev[InteriorVarIds::xmom].const_array(mfi);
        const Array4<const Real>&  old_ymom = state_prev[InteriorVarIds::ymom].const_array(mfi);
        const Array4<const Real>&  old_zmom = state_prev[InteriorVarIds::zmom].const_array(mfi);

        const Array4<const Real>& base_xmom = S_rk_state[InteriorVarIds::xmom].const_array(mfi);
        const Array4<const Real>& base_ymom = S_rk_state[InteriorVarIds::ymom].const_array(mfi);
        const Array4<const Real>& base_zmom = S_rk_state[InteriorVarIds::zmom].const_array(mfi);

        const Array4<Real>& theta_forecast = extrap.array(mfi);
        const Array4<const Real>& prim_state_view   = S_rk_prim.const_array(mfi);

        Box  bx = mfi.validbox();

        Box gbx = mfi.growntilebox(1);

        if (step == 0) {
            ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                working_cons(i,j,k,ConsDensity_comp)      = old_conserved(i,j,k,ConsDensity_comp);
                working_cons(i,j,k,RhoPotTemp_comp) = old_conserved(i,j,k,RhoPotTemp_comp);
            });
        }

        Box gtbx = mfi.grownnodaltilebox(0,IntVect(1,1,0));
        Box y_nodal_grown_box = mfi.grownnodaltilebox(1,IntVect(1,1,0));
        Box z_nodal_grown_box = mfi.grownnodaltilebox(2,IntVect(1,1,0));

        const auto& region_lo = lbound(bx);
        const auto& region_hi = ubound(bx);

        ParallelFor(gtbx, y_nodal_grown_box, z_nodal_grown_box,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            old_rho_change_u(i,j,k) = old_xmom(i,j,k) - base_xmom(i,j,k);
            if (k == region_lo.z && k != domlo.z) {
                old_rho_change_u(i,j,k-1) = old_rho_change_u(i,j,k);
            }
            if (k == region_hi.z) {
                old_rho_change_u(i,j,k+1) = old_rho_change_u(i,j,k);
            }
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            old_rho_change_v(i,j,k) = old_ymom(i,j,k) - base_ymom(i,j,k);
            if (k == region_lo.z && k != domlo.z) {
                old_rho_change_v(i,j,k-1) = old_rho_change_v(i,j,k);
            }
            if (k == region_hi.z) {
                old_rho_change_v(i,j,k+1) = old_rho_change_v(i,j,k);
            }
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            old_rho_change_w(i,j,k) = old_zmom(i,j,k) - base_zmom(i,j,k);
        });

        ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            old_rho_change(i,j,k)       = working_cons(i,j,k,ConsDensity_comp)      - stage_cons_arr(i,j,k,ConsDensity_comp);
            old_rhotheta_change(i,j,k) = working_cons(i,j,k,RhoPotTemp_comp) - stage_cons_arr(i,j,k,RhoPotTemp_comp);

            if (step == 0) {
                theta_forecast(i,j,k) = old_rhotheta_change(i,j,k);
            } else {
                theta_forecast(i,j,k) = old_rhotheta_change(i,j,k) + damp_coef *
                  ( old_rhotheta_change(i,j,k) - theta_delta_hist_arr(i,j,k) );
            }

            Real qv = (l_vapor_active) ? prim_state_view(i,j,k,PrimMoist1_comp) : zero;
            theta_forecast(i,j,k) *= (one + GasConstantRatio*qv);

            theta_delta_hist_arr(i,j,k) = old_rhotheta_change(i,j,k);
        });
    }

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(S_rk_state[InteriorVarIds::cons],TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        Box  bx = mfi.validbox();
        Box tbx = mfi.nodaltilebox(0);
        Box tby = mfi.nodaltilebox(1);

        const Array4<Real const>& xmom_forcing_arr   = xmom_forcing.const_array(mfi);
        const Array4<Real const>& ymom_forcing_arr   = ymom_forcing.const_array(mfi);

        const Array4<const Real> & base_xmom = S_rk_state[InteriorVarIds::xmom].const_array(mfi);
        const Array4<const Real> & base_ymom = S_rk_state[InteriorVarIds::ymom].const_array(mfi);
        const Array4<const Real> & total_water_arr     = qt.const_array(mfi);

        const Array4<Real>& old_rho_change_u     = Rho_change_u.array(mfi);
        const Array4<Real>& old_rho_change_v     = Rho_change_v.array(mfi);

        const Array4<const Real>& slow_rhs_xmom = state_slow_rhs[InteriorVarIds::xmom].const_array(mfi);
        const Array4<const Real>& slow_rhs_ymom = state_slow_rhs[InteriorVarIds::ymom].const_array(mfi);

        const Array4<Real>& delta_xmom_new = New_rho_change_u.array(mfi);
        const Array4<Real>& delta_ymom_new = New_rho_change_v.array(mfi);

        const Array4<Real>& working_xmom = S_data[InteriorVarIds::xmom].array(mfi);
        const Array4<Real>& working_ymom = S_data[InteriorVarIds::ymom].array(mfi);

        const Array4<Real>& accum_xmom_arr = mean_xmom.array(mfi);
        const Array4<Real>& accum_ymom_arr = mean_ymom.array(mfi);

        const Array4<const Real>& z_node_heights   = z_phys_nd->const_array(mfi);
        const Array4<const Real>& x_metric_arr = ax.const_array(mfi);
        const Array4<const Real>& y_metric_arr = ay.const_array(mfi);

        const Array4<const Real>& pi_rk_ca = pi_rk.const_array(mfi);

        const Array4<Real>& theta_forecast = extrap.array(mfi);

        const Array4<const Real>& mapfac_ux = mapfac[MapFactorField::u_x]->const_array(mfi);
        const Array4<const Real>& mf_u_yface = mapfac[MapFactorField::u_y]->const_array(mfi);
        const Array4<const Real>& mf_v_xface = mapfac[MapFactorField::v_x]->const_array(mfi);
        const Array4<const Real>& mapfac_vy = mapfac[MapFactorField::v_y]->const_array(mfi);


        {
        BL_PROFILE("substep_xymom_T");

        const auto& region_lo = lbound(bx);
        const auto& region_hi = ubound(bx);

        ParallelFor(tbx, tby,
        [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
                Real metric_xi   = Evaluate_Metric_xi_AtIface  (i, j, k, dxInv, z_node_heights);
                Real metric_zeta = Evaluate_Metric_zeta_AtIface(i, j, k, dxInv, z_node_heights);
                Real theta_grad_xi = (theta_forecast(i,j,k) - theta_forecast(i-1,j,k)) * dxi;
                Real theta_grad_zeta_on_iface = (k == 0) ?
                   half_value  * dzi * ( theta_forecast(i-1,j,k+1) + theta_forecast(i,j,k+1)
                                   - theta_forecast(i-1,j,k  ) - theta_forecast(i,j,k  ) ) :
                   fourth  * dzi * ( theta_forecast(i-1,j,k+1) + theta_forecast(i,j,k+1)
                                   - theta_forecast(i-1,j,k-1) - theta_forecast(i,j,k-1) );
                Real gpx = (l_data_bc && (level==0) && (i==ilo || i==ihi)) ? Real(0.) :
                  theta_grad_xi - (metric_xi / metric_zeta) * theta_grad_zeta_on_iface;

                gpx *= mapfac_ux(i,j,0);

                Real fast_rhs_xmom = fast_face_momentum_rhs(gpx, i, j, k, i-1, j, l_vapor_active,
                                                            total_water_arr, pi_rk_ca);

                delta_xmom_new(i, j, k) = old_rho_change_u(i,j,k) + fast_timestep * fast_rhs_xmom
                                                        + fast_timestep * slow_rhs_xmom(i,j,k)
                                                        + fast_timestep * xmom_forcing_arr(i,j,k);
                if ((xlo_solid && i == ilo) || (xhi_solid && i == ihi)) {
                    delta_xmom_new(i,j,k) = zero;
                }
                if (k == region_lo.z && k != domlo.z) {
                    delta_xmom_new(i,j,k-1) = delta_xmom_new(i,j,k);
                }
                if (k == region_hi.z) {
                    delta_xmom_new(i,j,k+1) = delta_xmom_new(i,j,k);
                }

                accum_xmom_arr(i,j,k) += avg_weight_inv * delta_xmom_new(i,j,k) * x_metric_arr(i,j,k) / mf_u_yface(i,j,0);

                working_xmom(i,j,k) = base_xmom(i,j,k) + delta_xmom_new(i,j,k);
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                Real metric_eta  = Evaluate_Metric_eta_AtJface(i, j, k, dxInv, z_node_heights);
                Real metric_zeta = Evaluate_Metric_zeta_AtJface(i, j, k, dxInv, z_node_heights);
                Real theta_grad_eta = (theta_forecast(i,j,k) - theta_forecast(i,j-1,k)) * dyi;
                Real theta_grad_zeta_on_jface = (k == 0) ?
                    half_value  * dzi * ( theta_forecast(i,j,k+1) + theta_forecast(i,j-1,k+1)
                                    - theta_forecast(i,j,k  ) - theta_forecast(i,j-1,k  ) ) :
                    fourth  * dzi * ( theta_forecast(i,j,k+1) + theta_forecast(i,j-1,k+1)
                                    - theta_forecast(i,j,k-1) - theta_forecast(i,j-1,k-1) );
                Real gpy = (l_data_bc && (level==0) && (j==jlo || j==jhi)) ? Real(0.) :
                  theta_grad_eta - (metric_eta / metric_zeta) * theta_grad_zeta_on_jface;

                gpy *= mapfac_vy(i,j,0);

                Real fast_rhs_ymom = fast_face_momentum_rhs(gpy, i, j, k, i, j-1, l_vapor_active,
                                                            total_water_arr, pi_rk_ca);

                delta_ymom_new(i, j, k) = old_rho_change_v(i,j,k) + fast_timestep * fast_rhs_ymom
                                                        + fast_timestep * slow_rhs_ymom(i,j,k)
                                                        + fast_timestep * ymom_forcing_arr(i,j,k);
                if ((ylo_solid && j == jlo) || (yhi_solid && j == jhi)) {
                    delta_ymom_new(i,j,k) = zero;
                }

                if (k == region_lo.z && k != domlo.z) {
                    delta_ymom_new(i,j,k-1) = delta_ymom_new(i,j,k);
                }
                if (k == region_hi.z) {
                    delta_ymom_new(i,j,k+1) = delta_ymom_new(i,j,k);
                }

                accum_ymom_arr(i,j,k) += avg_weight_inv * delta_ymom_new(i,j,k) * y_metric_arr(i,j,k) / mf_v_xface(i,j,0);

                working_ymom(i,j,k) = base_ymom(i,j,k) + delta_ymom_new(i,j,k);
            });

            for (int dir = 0; dir < 2; ++dir) {
                if (!amr_face_fluxes.tgt[dir] && !amr_face_fluxes.rec[dir]) { continue; }
                const bool has_target = (amr_face_fluxes.tgt[dir] != nullptr);
                const bool has_recorded = (amr_face_fluxes.rec[dir] != nullptr);
                const Box& fbx = (dir == 0) ? tbx : tby;
                const Array4<const Real> tgt = (has_target) ? amr_face_fluxes.tgt[dir]->const_array(mfi) : Array4<const Real>{};
                const Array4<      Real> rec = (has_recorded) ? amr_face_fluxes.rec[dir]->array(mfi)       : Array4<Real>{};
                const Array4<Real>& disturb_view  = (dir == 0) ? delta_xmom_new : delta_ymom_new;
                const Array4<Real>& cur   = (dir == 0) ? working_xmom   : working_ymom;
                const Array4<Real>& avg   = (dir == 0) ? accum_xmom_arr : accum_ymom_arr;
                const Array4<const Real>& stage = (dir == 0) ? base_xmom : base_ymom;
                const Array4<const Real>& mf    = (dir == 0) ? mf_u_yface : mf_v_xface;
                const Array4<const Real>& area  = (dir == 0) ? x_metric_arr : y_metric_arr;
                ParallelFor(fbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    Real h_zeta = area(i,j,k);
                    if (has_target && tgt(i,j,k,1) > half_value) {
                        Real updated_pert = tgt(i,j,k,0) * mf(i,j,0) / h_zeta - stage(i,j,k);
                        avg(i,j,k) += avg_weight_inv * (updated_pert - disturb_view(i,j,k)) * h_zeta / mf(i,j,0);
                        disturb_view(i,j,k) = updated_pert;
                        if (k == region_lo.z && k != domlo.z) {
                            disturb_view(i,j,k-1) = updated_pert;
                        } else if (k == region_hi.z) {
                            disturb_view(i,j,k+1) = updated_pert;
                        }
                        cur(i,j,k) = stage(i,j,k) + updated_pert;
                    }
                    if (has_recorded) {
                        rec(i,j,k) = (stage(i,j,k) + disturb_view(i,j,k)) * h_zeta / mf(i,j,0);
                    }
                });
            }
        }
    }

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    {
    std::array<FArrayBox,AMREX_SPACEDIM> flux;
    for ( MFIter mfi(S_rk_state[InteriorVarIds::cons],TileXYOnly()); mfi.isValid(); ++mfi)
    {
        Box bx  = mfi.tilebox();
        Box tbz = surroundingNodes(bx,2);

        Box vbx = mfi.validbox();
        const auto& vbx_upper_idx = ubound(vbx);

        const auto& region_hi = ubound(bx);

        const Array4<Real const>& zmom_forcing_arr   = zmom_forcing.const_array(mfi);
        const Array4<Real const>& cell_src_arr     = center_source.const_array(mfi);

        const Array4<const Real> & base_xmom = S_rk_state[InteriorVarIds::xmom].const_array(mfi);
        const Array4<const Real> & base_ymom = S_rk_state[InteriorVarIds::ymom].const_array(mfi);
        const Array4<const Real> & base_zmom = S_rk_state[InteriorVarIds::zmom].const_array(mfi);
        const Array4<const Real> & prim_state_view       = S_rk_prim.const_array(mfi);

        const Array4<Real>& old_rho_change_u     = Rho_change_u.array(mfi);
        const Array4<Real>& old_rho_change_v     = Rho_change_v.array(mfi);
        const Array4<Real>& old_rho_change_w     = delta_zmom_mf.array(mfi);
        const Array4<Real>& old_rho_change       = Rho_change.array(mfi);
        const Array4<Real>& old_rhotheta_change = delta_thetadens_mf.array(mfi);

        const Array4<const Real>& slow_rhs_conserved  = state_slow_rhs[InteriorVarIds::cons].const_array(mfi);
        const Array4<const Real>& slow_rhs_zmom = state_slow_rhs[InteriorVarIds::zmom].const_array(mfi);

        const Array4<Real>& delta_xmom_new = New_rho_change_u.array(mfi);
        const Array4<Real>& delta_ymom_new = New_rho_change_v.array(mfi);

        const Array4<Real>& working_cons = S_data[InteriorVarIds::cons].array(mfi);
        const Array4<Real>& working_zmom = S_data[InteriorVarIds::zmom].array(mfi);

        const Array4<Real>& accum_zmom_arr = mean_zmom.array(mfi);

        const Array4<const Real>& z_node_heights   = z_phys_nd->const_array(mfi);
        const Array4<const Real>& detJ   = jacobian_cc->const_array(mfi);
        const Array4<const Real>& x_metric_arr = ax.const_array(mfi);
        const Array4<const Real>& y_metric_arr = ay.const_array(mfi);

        const Array4<      Real>& contra_w_arr = Omega.array(mfi);

        const Array4<const Real>& mf_scale_x = mapfac[MapFactorField::m_x]->const_array(mfi);
        const Array4<const Real>& mf_scale_y = mapfac[MapFactorField::m_y]->const_array(mfi);
        const Array4<const Real>& mapfac_ux = mapfac[MapFactorField::u_x]->const_array(mfi);
        const Array4<const Real>& mf_u_yface = mapfac[MapFactorField::u_y]->const_array(mfi);
        const Array4<const Real>& mf_v_xface = mapfac[MapFactorField::v_x]->const_array(mfi);
        const Array4<const Real>& mapfac_vy = mapfac[MapFactorField::v_y]->const_array(mfi);


        FArrayBox scratch_rhs_fab;
        FArrayBox source_vec_fab;
        FArrayBox solution_fab;

        source_vec_fab.resize     (tbz,1,The_Async_Arena());
        solution_fab.resize    (tbz,1,The_Async_Arena());
        scratch_rhs_fab.resize(tbz,2,The_Async_Arena());

        auto const& source_vec_arr        =      source_vec_fab.array();
        auto const& solution_arr       =     solution_fab.array();
        auto const& scratch_rhs_arr = scratch_rhs_fab.array();

        auto const&     tri_A_a =     tri_A_mf.array(mfi);
        auto const& inv_diag_coef_a = inv_diag_coef_mf.array(mfi);
        auto const&     tri_C_a =     tri_C_mf.array(mfi);
        auto const&     pres_P_a =     pres_P_mf.array(mfi);
        auto const&     pres_Q_a =     pres_Q_mf.array(mfi);
        auto const&     offcenter_a =      offcenter_mf.const_array(mfi);

        for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
            flux[dir].resize(surroundingNodes(bx,dir),2,The_Async_Arena());
            flux[dir].setVal<RunOn::Device>(0);
        }
        const GpuArray<const Array4<Real>, AMREX_SPACEDIM>
            face_flux_arr{{AMREX_D_DECL(flux[0].array(), flux[1].array(), flux[2].array())}};

        {
        BL_PROFILE("fast_T_making_rho_rhs");
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real xface_flux_lo = delta_xmom_new(i  ,j,k)*x_metric_arr(i  ,j,k) / mf_u_yface(i  ,j,0);
            Real xface_flux_hi = delta_xmom_new(i+1,j,k)*x_metric_arr(i+1,j,k) / mf_u_yface(i+1,j,0);
            Real yface_flux_lo = delta_ymom_new(i,j  ,k)*y_metric_arr(i,j  ,k) / mf_v_xface(i,j  ,0);
            Real yface_flux_hi = delta_ymom_new(i,j+1,k)*y_metric_arr(i,j+1,k) / mf_v_xface(i,j+1,0);

            Real map_area_factor = mf_scale_x(i,j,0) * mf_scale_y(i,j,0);

            scratch_rhs_arr(i,j,k,0) =  ( xface_flux_hi - xface_flux_lo ) * dxi * map_area_factor +
                                     ( yface_flux_hi - yface_flux_lo ) * dyi * map_area_factor;
            scratch_rhs_arr(i,j,k,1) = (( xface_flux_hi * (prim_state_view(i,j,k,0) + prim_state_view(i+1,j,k,0)) -
                                       xface_flux_lo * (prim_state_view(i,j,k,0) + prim_state_view(i-1,j,k,0)) ) * dxi * map_area_factor+
                                     ( yface_flux_hi * (prim_state_view(i,j,k,0) + prim_state_view(i,j+1,k,0)) -
                                       yface_flux_lo * (prim_state_view(i,j,k,0) + prim_state_view(i,j-1,k,0)) ) * dyi * map_area_factor) * half_value;

            if (l_flux_corr) {
                (face_flux_arr[0])(i,j,k,0) = xface_flux_lo;
                (face_flux_arr[0])(i,j,k,1) = (face_flux_arr[0])(i  ,j,k,0) * half_value * (prim_state_view(i,j,k,0) + prim_state_view(i-1,j,k,0));

                (face_flux_arr[1])(i,j,k,0) = yface_flux_lo;
                (face_flux_arr[1])(i,j,k,1) = (face_flux_arr[1])(i,j  ,k,0) * half_value * (prim_state_view(i,j,k,0) + prim_state_view(i,j-1,k,0));

                if (i == region_hi.x) {
                    (face_flux_arr[0])(i+1,j,k,0) = xface_flux_hi;
                    (face_flux_arr[0])(i+1,j,k,1) = (face_flux_arr[0])(i+1,j,k,0) * half_value * (prim_state_view(i,j,k,0) + prim_state_view(i+1,j,k,0));
                }
                if (j == region_hi.y) {
                    (face_flux_arr[1])(i,j+1,k,0) = yface_flux_hi;
                    (face_flux_arr[1])(i,j+1,k,1) = (face_flux_arr[1])(i,j+1,k,0) * half_value * (prim_state_view(i,j,k,0) + prim_state_view(i,j+1,k,0));
                }
            }
        });
        }

        {
        Box node_centered_region = mfi.nodaltilebox(2);
        Box mid_slab_box = node_centered_region;

        if (node_centered_region.smallEnd(2) == domlo.z) {
            Box bottom_slab_box = node_centered_region; bottom_slab_box.setBig(2,node_centered_region.smallEnd(2));
            mid_slab_box.setSmall(2,node_centered_region.smallEnd(2)+1);
            ParallelFor(bottom_slab_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                contra_w_arr(i,j,k) = zero;
            });
        }
        if (node_centered_region.bigEnd(2) == domhi.z+1) {
            Box top_slab_box = node_centered_region; top_slab_box.setSmall(2,node_centered_region.bigEnd(2));
            mid_slab_box.setBig(2,node_centered_region.bigEnd(2)-1);
            ParallelFor(top_slab_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                contra_w_arr(i,j,k) = old_rho_change_w(i,j,k);
            });
        }
        ParallelFor(mid_slab_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            contra_w_arr(i,j,k) = ContravariantVelFromW(i,j,k,old_rho_change_w(i,j,k),
                                          old_rho_change_u,old_rho_change_v,
                                          mapfac_ux,mapfac_vy,z_node_heights,dxInv);
        });
        }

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
            Real pres_P = pres_P_a(i,j,k);
            Real pres_Q = pres_Q_a(i,j,k);

            Real th_t_lower  = half_value * ( prim_state_view(i,j,k-2,PrimPotTemp_comp) + prim_state_view(i,j,k-1,PrimPotTemp_comp) );
            Real theta_mid = half_value * ( prim_state_view(i,j,k-1,PrimPotTemp_comp) + prim_state_view(i,j,k  ,PrimPotTemp_comp) );
            Real th_t_upper  = half_value * ( prim_state_view(i,j,k  ,PrimPotTemp_comp) + prim_state_view(i,j,k+1,PrimPotTemp_comp) );

            Real rhs_base_tmp  =  -half_grav * old_rho_change(i,j,k  ) + pres_P * old_rhotheta_change(i,j,k  )
                            -half_grav * old_rho_change(i,j,k-1) + pres_Q * old_rhotheta_change(i,j,k-1);

            Real rhs_corr_tmp =  -half_grav * (  slow_rhs_conserved(i,j,k  ,ConsDensity_comp) + slow_rhs_conserved(i,j,k-1,ConsDensity_comp) );

                 rhs_corr_tmp +=  pres_P * slow_rhs_conserved(i,j,k  ,RhoPotTemp_comp)
                          + pres_Q * slow_rhs_conserved(i,j,k-1,RhoPotTemp_comp);

            Real contra_w_kp1 = contra_w_arr(i,j,k+1);
            Real contra_w_k   = contra_w_arr(i,j,k  );
            Real contra_w_km1 = contra_w_arr(i,j,k-1);

            Real explicit_wt      = half_value * (one - offcenter_a(i,j,k));
            Real explicit_wt_delta_kp1 = half_value * (one - offcenter_a(i,j,k+1)) - explicit_wt;
            Real explicit_wt_delta_km1 = half_value * (one - offcenter_a(i,j,k-1)) - explicit_wt;

            Real metric_jac_diff = (detJ(i,j,k) - detJ(i,j,k-1)) / (detJ(i,j,k)*detJ(i,j,k-1));

            rhs_corr_tmp += half_grav * ( explicit_wt * dzi * (contra_w_kp1/detJ(i,j,k) + metric_jac_diff*contra_w_k - contra_w_km1/detJ(i,j,k-1))
                              + dzi * (explicit_wt_delta_kp1*contra_w_kp1/detJ(i,j,k) - explicit_wt_delta_km1*contra_w_km1/detJ(i,j,k-1))
                              + scratch_rhs_arr(i,j,k,ConsDensity_comp)/detJ(i,j,k) + scratch_rhs_arr(i,j,k-1,ConsDensity_comp)/detJ(i,j,k-1) );

            rhs_corr_tmp += -( pres_P/detJ(i,j,k  ) * ( explicit_wt * dzi * (contra_w_kp1*th_t_upper - contra_w_k*theta_mid) + dzi * explicit_wt_delta_kp1*contra_w_kp1*th_t_upper + scratch_rhs_arr(i,j,k  ,RhoPotTemp_comp) )
                       + pres_Q/detJ(i,j,k-1) * ( explicit_wt * dzi * (contra_w_k*theta_mid - contra_w_km1*th_t_lower) - dzi * explicit_wt_delta_km1*contra_w_km1*th_t_lower + scratch_rhs_arr(i,j,k-1,RhoPotTemp_comp) ) );

            Real implicit_wt = half_value * (one + offcenter_a(i,j,k));
            source_vec_arr(i,j,k) = fast_timestep * (slow_rhs_zmom(i,j,k) + zmom_forcing_arr(i,j,k) + rhs_base_tmp + fast_timestep*implicit_wt*rhs_corr_tmp);

            source_vec_arr(i,j,k) += old_rho_change_w(i,j,k) + ContravariantVelFromW(i,j,k,zero,
                                                           delta_xmom_new,delta_ymom_new,
                                                           mapfac_ux,mapfac_vy,z_node_heights,dxInv);
        });
        }

        Box b2d = tbz;
        b2d.setRange(2,0);
        auto const lo = lbound(bx);
        auto const hi = ubound(bx);

        const bool has_target_z = (amr_face_fluxes.tgt[2] != nullptr);
        const bool has_recv_z = (amr_face_fluxes.rec[2] != nullptr);
        const Array4<const Real> target_z  = (has_target_z) ? amr_face_fluxes.tgt[2]->const_array(mfi) : Array4<const Real>{};
        const Array4<const Real> target_omega_arr = (has_target_z) ? amr_face_fluxes.tgt_vface_mf->const_array(mfi)  : Array4<const Real>{};
        const Array4<      Real> recv_z  = (has_recv_z) ? amr_face_fluxes.rec[2]->array(mfi)       : Array4<Real>{};
        const Array4<      Real> recorded_omega_arr = (has_recv_z) ? amr_face_fluxes.recorded_omega->array(mfi)        : Array4<Real>{};
        const bool has_recorded_omega_old = (amr_face_fluxes.recorded_omega_old != nullptr);
        const Array4<      Real> recorded_omega_old_arr = (has_recorded_omega_old) ? amr_face_fluxes.recorded_omega_old->array(mfi) : Array4<Real>{};
        const int kdom_lo = domlo.z;
        const int kdom_hi = domhi.z;
#define COARSE_FINE_OMEGA_STAGE(I,J,K) coarse_fine_omega_stage(I,J,K,kdom_lo,kdom_hi,base_zmom,base_xmom,base_ymom,mapfac_ux,mapfac_vy,z_node_heights,dxInv)

        {
        BL_PROFILE("substep_b2d_loop_t");

        ParallelFor(b2d, [=] AMREX_GPU_DEVICE (int i, int j, int)
        {
            int k_face_lo = lo.z;
            int k_face_hi = hi.z+1;
            source_vec_arr(i,j,lo.z  ) = (lo.z == domlo.z)
                              ? zero
                              : old_rho_change_w(i,j,lo.z  ) + ContravariantVelFromW(i,j,k_face_lo,zero,
                                                                    delta_xmom_new,delta_ymom_new,
                                                                    mapfac_ux,mapfac_vy,z_node_heights,dxInv)
                              + fast_timestep * slow_rhs_zmom(i,j,lo.z  )
                              + fast_timestep *   zmom_forcing_arr(i,j,lo.z  );
            source_vec_arr(i,j,hi.z+1) = (hi.z == domhi.z)
                              ? zero
                              : old_rho_change_w(i,j,hi.z+1) + ContravariantVelFromW(i,j,k_face_hi,zero,
                                                                    delta_xmom_new,delta_ymom_new,
                                                                    mapfac_ux,mapfac_vy,z_node_heights,dxInv)
                              + fast_timestep * slow_rhs_zmom(i,j,hi.z+1)
                              + fast_timestep *   zmom_forcing_arr(i,j,hi.z+1);

            if (has_target_z) {
                if (target_z(i,j,lo.z  ,1) > half_value) { source_vec_arr(i,j,lo.z  ) = target_omega_arr(i,j,lo.z  ) - COARSE_FINE_OMEGA_STAGE(i,j,lo.z  ); }
                if (target_z(i,j,hi.z+1,1) > half_value) { source_vec_arr(i,j,hi.z+1) = target_omega_arr(i,j,hi.z+1) - COARSE_FINE_OMEGA_STAGE(i,j,hi.z+1); }
            }
        });

#ifdef AMREX_USE_GPU
        ParallelFor(b2d, [=] AMREX_GPU_DEVICE (int i, int j, int)
        {
            solution_arr(i,j,lo.z) = source_vec_arr(i,j,lo.z) * inv_diag_coef_a(i,j,lo.z);

            for (int k = lo.z+1; k <= hi.z+1; k++) {
                solution_arr(i,j,k) = (source_vec_arr(i,j,k)-tri_A_a(i,j,k)*solution_arr(i,j,k-1)) * inv_diag_coef_a(i,j,k);
            }

            for (int k = hi.z; k >= lo.z; k--) {
                solution_arr(i,j,k) -= ( tri_C_a(i,j,k) * inv_diag_coef_a(i,j,k) ) *solution_arr(i,j,k+1);
            }
        });
#else
        for (int j = lo.y; j <= hi.y; ++j) {
            AMREX_PRAGMA_SIMD
            for (int i = lo.x; i <= hi.x; ++i) {
                solution_arr(i,j,lo.z) = source_vec_arr(i,j,lo.z) * inv_diag_coef_a(i,j,lo.z);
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
#endif
        }

        ParallelFor(tbz, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            Real wpp;
            if (k == domhi.z+1) {
                wpp = solution_arr(i,j,k);
            } else {
                wpp = OmegaToWind(i,j,k,solution_arr(i,j,k),
                                 delta_xmom_new,delta_ymom_new,
                                 mapfac_ux,mapfac_vy,z_node_heights,dxInv);
            }

            working_zmom(i,j,k) = base_zmom(i,j,k) + wpp;

            const bool imposed = has_target_z && (target_z(i,j,k,1) > half_value);
            if (k > domlo.z && !imposed && l_sponge_implicit_w) {
                Real sponge_step_coef = l_sponge_rate * fast_timestep * sponge_profile_d[k];
                working_zmom(i,j,k) /= (one + sponge_step_coef);
            }
        });

        {
        BL_PROFILE("fast_rho_final_update");
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
              Real zface_flux_lo = half_value * (one + offcenter_a(i,j,k  )) * solution_arr(i,j,k  )
                            + half_value * (one - offcenter_a(i,j,k  )) * contra_w_arr(i,j,k  );
              Real zface_flux_hi = half_value * (one + offcenter_a(i,j,k+1)) * solution_arr(i,j,k+1)
                            + half_value * (one - offcenter_a(i,j,k+1)) * contra_w_arr(i,j,k+1);

              if (has_target_z) {
                  Real map_area_factor = mf_scale_x(i,j,0) * mf_scale_y(i,j,0);
                  if (target_z(i,j,k  ,1) > half_value) { zface_flux_lo = target_z(i,j,k  ,0) * map_area_factor - COARSE_FINE_OMEGA_STAGE(i,j,k  ); }
                  if (target_z(i,j,k+1,1) > half_value) { zface_flux_hi = target_z(i,j,k+1,0) * map_area_factor - COARSE_FINE_OMEGA_STAGE(i,j,k+1); }
              }

              if (has_recv_z) {
                  Real map_area_factor = mf_scale_x(i,j,0) * mf_scale_y(i,j,0);
                  Real omega_k = COARSE_FINE_OMEGA_STAGE(i,j,k);
                  recv_z (i,j,k) = (zface_flux_lo + omega_k) / map_area_factor;
                  recorded_omega_arr(i,j,k) = omega_k + solution_arr(i,j,k);
                  if (has_recorded_omega_old) { recorded_omega_old_arr(i,j,k) = omega_k + contra_w_arr(i,j,k); }
                  if (k == vbx_upper_idx.z) {
                      Real omega_kp1 = COARSE_FINE_OMEGA_STAGE(i,j,k+1);
                      recv_z (i,j,k+1) = (zface_flux_hi + omega_kp1) / map_area_factor;
                      recorded_omega_arr(i,j,k+1) = omega_kp1 + solution_arr(i,j,k+1);
                      if (has_recorded_omega_old) { recorded_omega_old_arr(i,j,k+1) = omega_kp1 + contra_w_arr(i,j,k+1); }
                  }
              }

              accum_zmom_arr(i,j,k)      += avg_weight_inv*zface_flux_lo / (mf_scale_x(i,j,0) * mf_scale_y(i,j,0));
              if (l_flux_corr) {
                  (face_flux_arr[2])(i,j,k,0) =        zface_flux_lo / (mf_scale_x(i,j,0) * mf_scale_y(i,j,0));
              }

              if (k == vbx_upper_idx.z) {
                  accum_zmom_arr(i,j,k+1)      += avg_weight_inv * zface_flux_hi / (mf_scale_x(i,j,0) * mf_scale_y(i,j,0));
                  if (l_flux_corr) {
                      (face_flux_arr[2])(i,j,k+1,0) =          zface_flux_hi / (mf_scale_x(i,j,0) * mf_scale_y(i,j,0));
                      (face_flux_arr[2])(i,j,k+1,1) = (face_flux_arr[2])(i,j,k+1,0) * half_value * (prim_state_view(i,j,k) + prim_state_view(i,j,k+1));
                  }
              }

              Real fast_rhs_dens = -(scratch_rhs_arr(i,j,k,0) + ( zface_flux_hi - zface_flux_lo ) * dzi) / detJ(i,j,k);

              working_cons(i,j,k,0) += fast_timestep * (slow_rhs_conserved(i,j,k,0) + fast_rhs_dens);

              Real fast_rhs_thetadens = -( scratch_rhs_arr(i,j,k,1) + half_value *
                ( zface_flux_hi * (prim_state_view(i,j,k) + prim_state_view(i,j,k+1)) -
                  zface_flux_lo * (prim_state_view(i,j,k) + prim_state_view(i,j,k-1)) ) * dzi ) / detJ(i,j,k);

              working_cons(i,j,k,1) += fast_timestep * (slow_rhs_conserved(i,j,k,1) + fast_rhs_thetadens);

              if (l_flux_corr) {
                  (face_flux_arr[2])(i,j,k,1) = (face_flux_arr[2])(i,j,k,0) * half_value * (prim_state_view(i,j,k) + prim_state_view(i,j,k-1));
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
#undef COARSE_FINE_OMEGA_STAGE
    }
    }
}
