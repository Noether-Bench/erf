
#include <ATMSIM_Integrator_fast_headers.H>
#include "AtmSim_Constants.H"

using namespace amrex;

namespace {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real face_theta_gradient (const Array4<Real>& theta_forecast, int i, int j, int k, int il, int jl,
                          Real inv_face_spacing, bool zero_at_edge,
                          bool has_mismatch, const Array4<const Real>& mismatch, Real mismatch_inv_spacing)
{
    Real grad = zero_at_edge ? Real(0.) :
      (theta_forecast(i,j,k) - theta_forecast(il,jl,k))*inv_face_spacing;
    if (has_mismatch) {
        if (mismatch(i,j,k,1) > half_value) {
            grad = (theta_forecast(i,j,k) - mismatch(i,j,k,0)) * mismatch_inv_spacing;
        } else if (mismatch(i,j,k,1) < -half_value) {
            grad = (mismatch(i,j,k,0) - theta_forecast(il,jl,k)) * mismatch_inv_spacing;
        }
    }
    return grad;
}

}


void atmsim_substep_NS (int step, int nrk,
                     int level, int finest_level,
                     Vector<MultiFab>& state_slow_rhs,
                     const Vector<MultiFab>& state_prev,
                     Vector<MultiFab>& S_rk_state,
                     const  MultiFab & S_rk_prim,
                     const  MultiFab & qt,
                     const  MultiFab & pi_rk,
                     const  MultiFab &fast_terms,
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
                     amrex::Gpu::DeviceVector<amrex::Real>& stretch_dz_dev,
                     const double fast_dt_d,
                     const Real avg_weight_inv,
                     Vector<std::unique_ptr<MultiFab>>& mapfac,
                     YAFluxRegister* fr_as_crse,
                     YAFluxRegister* fr_as_fine,
                     bool l_vapor_active,
                     bool l_flux_corr,
                     bool l_data_bc,
                     const amrex::Real* sponge_profile_d,
                     const Real l_sponge_rate,
                     const Real damp_coef,
                     const CoarseFineFaceFluxes& amr_face_fluxes,
                     const GpuArray<bool,4>& side_wall_flags)
{

    BL_PROFILE_REGION("atmsim_substep_NS()");

    Real fast_timestep = static_cast<Real>(fast_dt_d);

    const Box& domain = geom.Domain();
    auto const domlo  = lbound(domain);
    auto const domhi  = ubound(domain);

    int ilo = domlo.x;
    int ihi = domhi.x + 1;
    int jlo = domlo.y;
    int jhi = domhi.y + 1;

    const bool xlo_solid = side_wall_flags[0];
    const bool xhi_solid = side_wall_flags[1];
    const bool ylo_solid = side_wall_flags[2];
    const bool yhi_solid = side_wall_flags[3];

    bool l_sponge_implicit_w = (sponge_profile_d != nullptr);

    const Real* dx = geom.CellSize();
    const GpuArray<Real, AMREX_SPACEDIM> dxInv = geom.InvCellSizeArray();

    Real dxi = dxInv[0];
    Real dyi = dxInv[1];
    Real dzi = dxInv[2];

    auto z_spacing_ptr = stretch_dz_dev.data();
    const bool l_is_stretched = (SolverSettings::grid_kind != MeshType::UniformSpacing);

    const auto& ba = S_rk_state[InteriorVarIds::cons].boxArray();
    const auto& dm = S_rk_state[InteriorVarIds::cons].DistributionMap();

    MultiFab delta_thetadens_mf(        ba                , dm, 1, 1);
    MultiFab delta_zmom_mf    (convert(ba,IntVect(0,0,1)), dm, 1, IntVect(1,1,0));

    MultiFab     tri_A_mf(fast_terms, make_alias, 0, 1);
    MultiFab inv_diag_coef_mf(fast_terms, make_alias, 1, 1);
    MultiFab     tri_C_mf(fast_terms, make_alias, 2, 1);
    MultiFab     pres_P_mf(fast_terms, make_alias, 3, 1);
    MultiFab     pres_Q_mf(fast_terms, make_alias, 4, 1);

    MultiFab      offcenter_mf(fast_terms, make_alias, 5, 1);

    const    Array<Real,AMREX_SPACEDIM> gravitational_accel{zero, zero, -gravity};
    const GpuArray<Real,AMREX_SPACEDIM> gravity_device{gravitational_accel[0], gravitational_accel[1], gravitational_accel[2]};

    MultiFab extrap(S_data[InteriorVarIds::cons].boxArray(),S_data[InteriorVarIds::cons].DistributionMap(),1,1);

    MultiFab scratch_rhs(S_rk_state[InteriorVarIds::zmom].boxArray(),S_rk_state[InteriorVarIds::zmom].DistributionMap(),2,0);

    MultiFab scratch_cur_xmom(S_rk_state[InteriorVarIds::xmom].boxArray(),S_rk_state[InteriorVarIds::xmom].DistributionMap(),1,0);
    MultiFab scratch_cur_ymom(S_rk_state[InteriorVarIds::ymom].boxArray(),S_rk_state[InteriorVarIds::ymom].DistributionMap(),1,0);

    AMREX_ALWAYS_ASSERT(nrk > 0 || step == 0);


#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(S_rk_state[InteriorVarIds::cons],TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Array4<const Real>& old_conserved  = state_prev[InteriorVarIds::cons].const_array(mfi);
        const Array4<const Real>& old_zmom =  state_prev[InteriorVarIds::zmom].const_array(mfi);

        const Array4<const Real>& stage_cons_arr = S_rk_state[InteriorVarIds::cons].const_array(mfi);
        const Array4<const Real>& base_zmom = S_rk_state[InteriorVarIds::zmom].const_array(mfi);

        const Array4<Real>& old_delta_zmom     = delta_zmom_mf.array(mfi);
        const Array4<Real>& old_delta_thetadens = delta_thetadens_mf.array(mfi);
        const Array4<Real>& theta_delta_hist_arr      = lagged_rt_increment.array(mfi);
        const Array4<Real>& theta_forecast    = extrap.array(mfi);
        const Array4<const Real>& prim_state_view      = S_rk_prim.const_array(mfi);

        Box gbx = mfi.growntilebox(1);
        ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            old_delta_thetadens(i,j,k) = old_conserved(i,j,k,RhoPotTemp_comp) - stage_cons_arr(i,j,k,RhoPotTemp_comp);

            if (step == 0) {
                theta_forecast(i,j,k) = old_delta_thetadens(i,j,k);
            } else {
                theta_forecast(i,j,k) = old_delta_thetadens(i,j,k) + damp_coef *
                  ( old_delta_thetadens(i,j,k) - theta_delta_hist_arr(i,j,k) );
            }

            Real qv = (l_vapor_active) ? prim_state_view(i,j,k,PrimMoist1_comp) : zero;
            theta_forecast(i,j,k) *= (one + vapor_over_dry_r*qv);

            theta_delta_hist_arr(i,j,k) = old_delta_thetadens(i,j,k);
        });

        Box z_nodal_grown_box = mfi.grownnodaltilebox(2,IntVect(1,1,0));
        ParallelFor(z_nodal_grown_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            old_delta_zmom(i,j,k) = old_zmom(i,j,k) - base_zmom(i,j,k);
        });
    }


#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(S_rk_state[InteriorVarIds::cons],TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        Box tbx = mfi.nodaltilebox(0);
        Box tby = mfi.nodaltilebox(1);

        const Array4<Real const>& xmom_forcing_arr   = xmom_forcing.const_array(mfi);
        const Array4<Real const>& ymom_forcing_arr   = ymom_forcing.const_array(mfi);

        const Array4<const Real> & base_xmom = S_rk_state[InteriorVarIds::xmom].const_array(mfi);
        const Array4<const Real> & base_ymom = S_rk_state[InteriorVarIds::ymom].const_array(mfi);
        const Array4<const Real> & total_water_arr     = qt.const_array(mfi);

        const Array4<const Real>& slow_rhs_xmom = state_slow_rhs[InteriorVarIds::xmom].const_array(mfi);
        const Array4<const Real>& slow_rhs_ymom = state_slow_rhs[InteriorVarIds::ymom].const_array(mfi);

        const Array4<Real>& scratch_cur_xmom_arr  = scratch_cur_xmom.array(mfi);
        const Array4<Real>& scratch_cur_ymom_arr  = scratch_cur_ymom.array(mfi);

        const Array4<const Real>& old_xmom = state_prev[InteriorVarIds::xmom].const_array(mfi);
        const Array4<const Real>& old_ymom = state_prev[InteriorVarIds::ymom].const_array(mfi);

        const Array4<      Real>& accum_xmom_arr = mean_xmom.array(mfi);
        const Array4<      Real>& accum_ymom_arr = mean_ymom.array(mfi);

        const Array4<const Real>& pi_rk_ca = pi_rk.const_array(mfi);

        const Array4<Real>& theta_forecast = extrap.array(mfi);

        const bool has_mismatch_x = (amr_face_fluxes.cmp[0] != nullptr);
        const bool has_mismatch_y = (amr_face_fluxes.cmp[1] != nullptr);
        const Array4<const Real> mismatch_x = (has_mismatch_x) ? amr_face_fluxes.cmp[0]->const_array(mfi) : Array4<const Real>{};
        const Array4<const Real> mismatch_y = (has_mismatch_y) ? amr_face_fluxes.cmp[1]->const_array(mfi) : Array4<const Real>{};
        const Real mismatch_dxi = dxi * amr_face_fluxes.mismatch_fac[0];
        const Real mismatch_dyi = dyi * amr_face_fluxes.mismatch_fac[1];

        const Array4<const Real>& mapfac_ux = mapfac[MapFactorField::u_x]->const_array(mfi);
        const Array4<const Real>& mf_u_yface = mapfac[MapFactorField::u_y]->const_array(mfi);
        const Array4<const Real>& mf_v_xface = mapfac[MapFactorField::v_x]->const_array(mfi);
        const Array4<const Real>& mapfac_vy = mapfac[MapFactorField::v_y]->const_array(mfi);

        if (nrk == 0 and step == 0) {
            ParallelFor(tbx, tby,
            [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                Real h_zeta = z_spacing_ptr[k] * dzi;
                Real delta_xmom_new = fast_timestep * slow_rhs_xmom(i,j,k) + fast_timestep * xmom_forcing_arr(i,j,k);
                if ((xlo_solid && i == ilo) || (xhi_solid && i == ihi)) { delta_xmom_new = zero; }
                accum_xmom_arr(i,j,k) += avg_weight_inv * delta_xmom_new * h_zeta / mf_u_yface(i,j,0);
                scratch_cur_xmom_arr(i,j,k) = base_xmom(i,j,k) + delta_xmom_new;
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                Real h_zeta = z_spacing_ptr[k] * dzi;
                Real delta_ymom_new = fast_timestep * slow_rhs_ymom(i,j,k) + fast_timestep * ymom_forcing_arr(i,j,k);
                if ((ylo_solid && j == jlo) || (yhi_solid && j == jhi)) { delta_ymom_new = zero; }
                accum_ymom_arr(i,j,k) += avg_weight_inv * delta_ymom_new * h_zeta / mf_v_xface(i,j,0);
                scratch_cur_ymom_arr(i,j,k) = base_ymom(i,j,k) + delta_ymom_new;
            });
        } else {
            ParallelFor(tbx, tby,
            [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                Real gpx = face_theta_gradient(theta_forecast, i, j, k, i-1, j, dxi,
                                               l_data_bc && (level==0) && (i==ilo || i==ihi),
                                               has_mismatch_x, mismatch_x, mismatch_dxi);
                gpx *= mapfac_ux(i,j,0);

                Real q = (l_vapor_active) ? half_value * (total_water_arr(i,j,k) + total_water_arr(i-1,j,k)) : zero;

                Real exner_face_avg =  half_value * (pi_rk_ca(i-1,j,k,0) + pi_rk_ca(i,j,k,0));
                Real fast_rhs_xmom = -Gamma * R_d * exner_face_avg * gpx / (one + q);

                Real delta_xmom_new = old_xmom(i,j,k) - base_xmom(i,j,k)
                                + fast_timestep * fast_rhs_xmom + fast_timestep * slow_rhs_xmom(i,j,k)
                                + fast_timestep * xmom_forcing_arr(i,j,k);
                if ((xlo_solid && i == ilo) || (xhi_solid && i == ihi)) { delta_xmom_new = zero; }

                Real h_zeta = z_spacing_ptr[k] * dzi;
                accum_xmom_arr(i,j,k) += avg_weight_inv * delta_xmom_new * h_zeta / mf_u_yface(i,j,0);

                scratch_cur_xmom_arr(i,j,k) = base_xmom(i,j,k) + delta_xmom_new;
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                Real gpy = face_theta_gradient(theta_forecast, i, j, k, i, j-1, dyi,
                                               l_data_bc && (level==0) && (j==jlo || j==jhi),
                                               has_mismatch_y, mismatch_y, mismatch_dyi);
                gpy *= mapfac_vy(i,j,0);

                Real q = (l_vapor_active) ? half_value * (total_water_arr(i,j,k) + total_water_arr(i,j-1,k)) : zero;

                Real exner_face_avg =  half_value * (pi_rk_ca(i,j-1,k,0) + pi_rk_ca(i,j,k,0));
                Real fast_rhs_ymom = -Gamma * R_d * exner_face_avg * gpy / (one + q);

                Real delta_ymom_new = old_ymom(i,j,k) - base_ymom(i,j,k)
                                + fast_timestep * fast_rhs_ymom + fast_timestep * slow_rhs_ymom(i,j,k)
                                + fast_timestep * ymom_forcing_arr(i,j,k);
                if ((ylo_solid && j == jlo) || (yhi_solid && j == jhi)) { delta_ymom_new = zero; }

                Real h_zeta = z_spacing_ptr[k] * dzi;
                accum_ymom_arr(i,j,k) += avg_weight_inv * delta_ymom_new * h_zeta / mf_v_xface(i,j,0);

                scratch_cur_ymom_arr(i,j,k) = base_ymom(i,j,k) + delta_ymom_new;
            });
        }

        for (int dir = 0; dir < 2; ++dir) {
            if (!amr_face_fluxes.tgt[dir]) { continue; }
            const Box& fbx = (dir == 0) ? tbx : tby;
            const Array4<const Real>& tgt = amr_face_fluxes.tgt[dir]->const_array(mfi);
            const Array4<Real>& cur = (dir == 0) ? scratch_cur_xmom_arr : scratch_cur_ymom_arr;
            const Array4<Real>& avg = (dir == 0) ? accum_xmom_arr      : accum_ymom_arr;
            const Array4<const Real>& mf = (dir == 0) ? mf_u_yface : mf_v_xface;
            ParallelFor(fbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                if (tgt(i,j,k,1) > half_value) {
                    Real target_mom_val = tgt(i,j,k,0) * mf(i,j,0);
                    Real h_zeta  = z_spacing_ptr[k] * dzi;
                    avg(i,j,k) += avg_weight_inv * (target_mom_val - cur(i,j,k)) * h_zeta / mf(i,j,0);
                    cur(i,j,k)  = target_mom_val;
                }
            });
        }

        for (int dir = 0; dir < 2; ++dir) {
            if (!amr_face_fluxes.rec[dir]) { continue; }
            const Box& fbx = (dir == 0) ? tbx : tby;
            const Array4<Real>& rec = amr_face_fluxes.rec[dir]->array(mfi);
            const Array4<const Real>& cur = (dir == 0) ? scratch_cur_xmom_arr : scratch_cur_ymom_arr;
            const Array4<const Real>& mf  = (dir == 0) ? mf_u_yface : mf_v_xface;
            ParallelFor(fbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                rec(i,j,k) = cur(i,j,k) / mf(i,j,0);
            });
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

        const Array4<const Real>& base_xmom = S_rk_state[InteriorVarIds::xmom].const_array(mfi);
        const Array4<const Real>& base_ymom = S_rk_state[InteriorVarIds::ymom].const_array(mfi);
        const Array4<const Real>& base_zmom = S_rk_state[InteriorVarIds::zmom].const_array(mfi);
        const Array4<const Real> & prim_state_view       = S_rk_prim.const_array(mfi);

        const Array4<const Real>& old_delta_thetadens = delta_thetadens_mf.array(mfi);

        const Array4<const Real>& old_conserved  = state_prev[InteriorVarIds::cons].const_array(mfi);
        const Array4<const Real>& stage_cons_arr = S_rk_state[InteriorVarIds::cons].const_array(mfi);

        const Array4<const Real>& slow_rhs_conserved  = state_slow_rhs[InteriorVarIds::cons].const_array(mfi);
        const Array4<const Real>& slow_rhs_zmom = state_slow_rhs[InteriorVarIds::zmom].const_array(mfi);

        const Array4<const Real>& old_zmom = state_prev[InteriorVarIds::zmom].const_array(mfi);
        const Array4<      Real>&  working_zmom = S_data[InteriorVarIds::zmom].array(mfi);

        const Array4<Real>& scratch_cur_xmom_arr  = scratch_cur_xmom.array(mfi);
        const Array4<Real>& scratch_cur_ymom_arr  = scratch_cur_ymom.array(mfi);

        const Array4<      Real>& accum_zmom_arr = mean_zmom.array(mfi);

        const Array4<const Real>& mf_scale_x = mapfac[MapFactorField::m_x]->const_array(mfi);
        const Array4<const Real>& mf_scale_y = mapfac[MapFactorField::m_y]->const_array(mfi);
        const Array4<const Real>& mf_u_yface = mapfac[MapFactorField::u_y]->const_array(mfi);
        const Array4<const Real>& mf_v_xface = mapfac[MapFactorField::v_x]->const_array(mfi);

        FArrayBox source_vec_fab;
        source_vec_fab.resize(tbz,1, The_Async_Arena());

        FArrayBox solution_fab;
        solution_fab.resize(tbz,1, The_Async_Arena());

        auto const& source_vec_arr  = source_vec_fab.array();
        auto const& solution_arr = solution_fab.array();

        auto const& scratch_rhs_arr = scratch_rhs.array(mfi);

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

        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real xface_flux_lo = (scratch_cur_xmom_arr(i  ,j,k) - base_xmom(i  ,j,k)) / mf_u_yface(i  ,j,0);
            Real xface_flux_hi = (scratch_cur_xmom_arr(i+1,j,k) - base_xmom(i+1,j,k)) / mf_u_yface(i+1,j,0);
            Real yface_flux_lo = (scratch_cur_ymom_arr(i,j  ,k) - base_ymom(i,j  ,k)) / mf_v_xface(i,j  ,0);
            Real yface_flux_hi = (scratch_cur_ymom_arr(i,j+1,k) - base_ymom(i,j+1,k)) / mf_v_xface(i,j+1,0);

            Real map_area_factor = mf_scale_x(i,j,0) * mf_scale_y(i,j,0);

            scratch_rhs_arr(i,j,k,ConsDensity_comp     ) =  ( xface_flux_hi - xface_flux_lo ) * dxi * map_area_factor
                                               + ( yface_flux_hi - yface_flux_lo ) * dyi * map_area_factor;
            scratch_rhs_arr(i,j,k,RhoPotTemp_comp) = (( xface_flux_hi * (prim_state_view(i,j,k,0) + prim_state_view(i+1,j,k,0)) -
                                                   xface_flux_lo * (prim_state_view(i,j,k,0) + prim_state_view(i-1,j,k,0)) ) * dxi * map_area_factor +
                                                 ( yface_flux_hi * (prim_state_view(i,j,k,0) + prim_state_view(i,j+1,k,0)) -
                                                   yface_flux_lo * (prim_state_view(i,j,k,0) + prim_state_view(i,j-1,k,0)) ) * dyi * map_area_factor) * half_value;

            if (l_flux_corr) {
                const Real h_zeta = (l_is_stretched) ? z_spacing_ptr[k] * dzi : one;

                (face_flux_arr[0])(i,j,k,0) = xface_flux_lo * h_zeta;
                (face_flux_arr[0])(i,j,k,1) = (face_flux_arr[0])(i  ,j,k,0) * half_value * (prim_state_view(i,j,k,0) + prim_state_view(i-1,j,k,0));

                (face_flux_arr[1])(i,j,k,0) = yface_flux_lo * h_zeta;
                (face_flux_arr[1])(i,j,k,1) = (face_flux_arr[1])(i,j  ,k,0) * half_value * (prim_state_view(i,j,k,0) + prim_state_view(i,j-1,k,0));

                if (i == region_hi.x) {
                    (face_flux_arr[0])(i+1,j,k,0) = xface_flux_hi * h_zeta;
                    (face_flux_arr[0])(i+1,j,k,1) = (face_flux_arr[0])(i+1,j,k,0) * half_value * (prim_state_view(i,j,k,0) + prim_state_view(i+1,j,k,0));
                }
                if (j == region_hi.y) {
                    (face_flux_arr[1])(i,j+1,k,0) = yface_flux_hi * h_zeta;
                    (face_flux_arr[1])(i,j+1,k,1) = (face_flux_arr[1])(i,j+1,k,0) * half_value * (prim_state_view(i,j,k,0) + prim_state_view(i,j+1,k,0));
                }
            }
        });

        Box inner_box_k = bx;
        int klo = tbz.smallEnd(2);
        int khi = tbz.bigEnd(2);
        inner_box_k.setSmall(2,klo+1);
        inner_box_k.setBig(2,khi-1);

        Real half_grav = std::abs(half_value * gravity_device[2]);

        ParallelFor(inner_box_k, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            Real pres_P = pres_P_a(i,j,k);
            Real pres_Q = pres_Q_a(i,j,k);

            Real th_t_lower  = half_value * ( prim_state_view(i,j,k-2,PrimPotTemp_comp) + prim_state_view(i,j,k-1,PrimPotTemp_comp) );
            Real theta_mid = half_value * ( prim_state_view(i,j,k-1,PrimPotTemp_comp) + prim_state_view(i,j,k  ,PrimPotTemp_comp) );
            Real th_t_upper  = half_value * ( prim_state_view(i,j,k  ,PrimPotTemp_comp) + prim_state_view(i,j,k+1,PrimPotTemp_comp) );

            Real contra_w_kp1 = old_zmom(i,j,k+1) - base_zmom(i,j,k+1);
            Real contra_w_k   = old_zmom(i,j,k  ) - base_zmom(i,j,k  );
            Real contra_w_km1 = old_zmom(i,j,k-1) - base_zmom(i,j,k-1);

            Real old_delta_dens_k   = old_conserved(i,j,k  ,ConsDensity_comp) - stage_cons_arr(i,j,k  ,ConsDensity_comp);
            Real old_delta_dens_km1 = old_conserved(i,j,k-1,ConsDensity_comp) - stage_cons_arr(i,j,k-1,ConsDensity_comp);
            Real rhs_base_tmp = pres_P * old_delta_thetadens(i,j,k) + pres_Q * old_delta_thetadens(i,j,k-1)
                         - half_grav * ( old_delta_dens_k + old_delta_dens_km1 );

            Real rhs_corr_tmp =  half_grav * (-slow_rhs_conserved(i,j,k  ,ConsDensity_comp) - slow_rhs_conserved(i,j,k-1,ConsDensity_comp)
                                    + scratch_rhs_arr(i,j,k  ,ConsDensity_comp) +  scratch_rhs_arr(i,j,k-1,ConsDensity_comp) )
                + ( pres_P * (slow_rhs_conserved(i,j,k  ,RhoPotTemp_comp) - scratch_rhs_arr(i,j,k  ,RhoPotTemp_comp)) +
                    pres_Q * (slow_rhs_conserved(i,j,k-1,RhoPotTemp_comp) - scratch_rhs_arr(i,j,k-1,RhoPotTemp_comp)) );

            Real explicit_wt      = half_value * (one - offcenter_a(i,j,k));
            Real explicit_wt_delta_kp1 = half_value * (one - offcenter_a(i,j,k+1)) - explicit_wt;
            Real explicit_wt_delta_km1 = half_value * (one - offcenter_a(i,j,k-1)) - explicit_wt;

            rhs_corr_tmp +=  explicit_wt * ( ( (contra_w_kp1 - contra_w_k) / z_spacing_ptr[k] + (contra_w_k - contra_w_km1) / z_spacing_ptr[k-1] ) * half_grav
                                 +(-(contra_w_kp1*th_t_upper  - contra_w_k  *theta_mid) * pres_P / z_spacing_ptr[k]
                                   -(contra_w_k  *theta_mid - contra_w_km1*th_t_lower ) * pres_Q / z_spacing_ptr[k-1]) )
                     + ( ( explicit_wt_delta_kp1*contra_w_kp1 / z_spacing_ptr[k] - explicit_wt_delta_km1*contra_w_km1 / z_spacing_ptr[k-1] ) * half_grav
                        -  explicit_wt_delta_kp1*contra_w_kp1*th_t_upper * pres_P / z_spacing_ptr[k]
                        +  explicit_wt_delta_km1*contra_w_km1*th_t_lower * pres_Q / z_spacing_ptr[k-1] );

            Real implicit_wt = half_value * (one + offcenter_a(i,j,k));
            source_vec_arr(i,j,k) = contra_w_k + fast_timestep * (slow_rhs_zmom(i,j,k) + rhs_base_tmp + fast_timestep * implicit_wt * rhs_corr_tmp + zmom_forcing_arr(i,j,k));

        });

        Box b2d = tbz;
        b2d.setRange(2,0);

        auto const lo = lbound(bx);
        auto const hi = ubound(bx);

        ParallelFor(b2d, [=] AMREX_GPU_DEVICE (int i, int j, int)
        {
            source_vec_arr (i,j,lo.z) = (lo.z == domlo.z)
                             ? zero
                             : old_zmom(i,j,lo.z) - base_zmom(i,j,lo.z)
                             + fast_timestep * slow_rhs_zmom(i,j,lo.z)
                             + fast_timestep * zmom_forcing_arr(i,j,lo.z);

            source_vec_arr (i,j,hi.z+1) = (hi.z == domhi.z)
                               ? zero
                               : old_zmom(i,j,hi.z+1) - base_zmom(i,j,hi.z+1)
                               + fast_timestep * slow_rhs_zmom(i,j,hi.z+1)
                               + fast_timestep * zmom_forcing_arr(i,j,hi.z+1);
        });

        if (amr_face_fluxes.tgt_vface_mf) {
            const Array4<const Real>& tgt   = amr_face_fluxes.tgt[2]->const_array(mfi);
            const Array4<const Real>& tgt_vface_mf = amr_face_fluxes.tgt_vface_mf->const_array(mfi);
            ParallelFor(b2d, [=] AMREX_GPU_DEVICE (int i, int j, int)
            {
                if (tgt(i,j,lo.z,1) > half_value) {
                    source_vec_arr(i,j,lo.z) = tgt_vface_mf(i,j,lo.z) - base_zmom(i,j,lo.z);
                }
                if (tgt(i,j,hi.z+1,1) > half_value) {
                    source_vec_arr(i,j,hi.z+1) = tgt_vface_mf(i,j,hi.z+1) - base_zmom(i,j,hi.z+1);
                }
            });
        }

#ifdef AMREX_USE_GPU
        ParallelFor(b2d, [=] AMREX_GPU_DEVICE (int i, int j, int)
        {
            solution_arr(i,j,lo.z) = source_vec_arr(i,j,lo.z) * inv_diag_coef_a(i,j,lo.z);
          working_zmom(i,j,lo.z) = base_zmom(i,j,lo.z) + solution_arr(i,j,lo.z);

          for (int k = lo.z+1; k <= hi.z+1; k++) {
              solution_arr(i,j,k) = (source_vec_arr(i,j,k)-tri_A_a(i,j,k)*solution_arr(i,j,k-1)) * inv_diag_coef_a(i,j,k);
          }

          working_zmom(i,j,hi.z+1) = base_zmom(i,j,hi.z+1) + solution_arr(i,j,hi.z+1);

          for (int k = hi.z; k >= lo.z; k--) {
              solution_arr(i,j,k) -= ( tri_C_a(i,j,k) * inv_diag_coef_a(i,j,k) ) *solution_arr(i,j,k+1);
              working_zmom(i,j,k) = base_zmom(i,j,k) + solution_arr(i,j,k);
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
        for (int j = lo.y; j <= hi.y; ++j) {
            AMREX_PRAGMA_SIMD
            for (int i = lo.x; i <= hi.x; ++i) {
                working_zmom(i,j,hi.z+1) = base_zmom(i,j,hi.z+1) + solution_arr(i,j,hi.z+1);
            }
        }
        for (int k = hi.z; k >= lo.z; --k) {
            for (int j = lo.y; j <= hi.y; ++j) {
                AMREX_PRAGMA_SIMD
                for (int i = lo.x; i <= hi.x; ++i) {
                    solution_arr(i,j,k) -= ( tri_C_a(i,j,k) * inv_diag_coef_a(i,j,k) ) * solution_arr(i,j,k+1);
                    working_zmom(i,j,k) = base_zmom(i,j,k) + solution_arr(i,j,k);
                }
            }
        }
#endif
        if (l_sponge_implicit_w) {
            const bool has_target_w = (amr_face_fluxes.tgt_vface_mf != nullptr);
            const Array4<const Real> target_flag = (has_target_w) ? amr_face_fluxes.tgt[2]->const_array(mfi) : Array4<const Real>{};
            ParallelFor(tbz, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
              const bool imposed = has_target_w && (target_flag(i,j,k,1) > half_value);
              if (k > domlo.z && !imposed) {
                  Real sponge_step_coef = l_sponge_rate * fast_timestep * sponge_profile_d[k];
                  working_zmom(i,j,k) /= (one + sponge_step_coef);
              }
            });
        }

        const Array4<Real>&  old_delta_zmom = delta_zmom_mf.array(mfi);
        const bool has_target_z = (amr_face_fluxes.tgt[2] != nullptr);
        const bool has_recv_z = (amr_face_fluxes.rec[2] != nullptr);
        const Array4<const Real> target_z = (has_target_z) ? amr_face_fluxes.tgt[2]->const_array(mfi) : Array4<const Real>{};
        const Array4<      Real> recv_z = (has_recv_z) ? amr_face_fluxes.rec[2]->array(mfi)       : Array4<Real>{};
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            Real zface_flux_lo = half_value * (one + offcenter_a(i,j,k  )) * solution_arr(i,j,k  )
                          + half_value * (one - offcenter_a(i,j,k  )) * old_delta_zmom(i,j,k  );
            Real zface_flux_hi = half_value * (one + offcenter_a(i,j,k+1)) * solution_arr(i,j,k+1)
                          + half_value * (one - offcenter_a(i,j,k+1)) * old_delta_zmom(i,j,k+1);

            if (has_target_z) {
                Real map_area_factor = mf_scale_x(i,j,0) * mf_scale_y(i,j,0);
                if (target_z(i,j,k  ,1) > half_value) { zface_flux_lo = target_z(i,j,k  ,0) * map_area_factor - base_zmom(i,j,k  ); }
                if (target_z(i,j,k+1,1) > half_value) { zface_flux_hi = target_z(i,j,k+1,0) * map_area_factor - base_zmom(i,j,k+1); }
            }

            if (has_recv_z) {
                Real map_area_factor = mf_scale_x(i,j,0) * mf_scale_y(i,j,0);
                recv_z(i,j,k) = (zface_flux_lo + base_zmom(i,j,k)) / map_area_factor;
                if (k == vbx_upper_idx.z) {
                    recv_z(i,j,k+1) = (zface_flux_hi + base_zmom(i,j,k+1)) / map_area_factor;
                }
            }

            accum_zmom_arr(i,j,k)      += avg_weight_inv*zface_flux_lo / (mf_scale_x(i,j,0) * mf_scale_y(i,j,0));
            if (l_flux_corr) {
                (face_flux_arr[2])(i,j,k,0) =        zface_flux_lo / (mf_scale_x(i,j,0) * mf_scale_y(i,j,0));
                (face_flux_arr[2])(i,j,k,1) = (face_flux_arr[2])(i,j,k,0) * half_value * (prim_state_view(i,j,k) + prim_state_view(i,j,k-1));
            }

            if (k == vbx_upper_idx.z) {
                accum_zmom_arr(i,j,k+1)      += avg_weight_inv * zface_flux_hi / (mf_scale_x(i,j,0) * mf_scale_y(i,j,0));
                if (l_flux_corr) {
                    (face_flux_arr[2])(i,j,k+1,0) =          zface_flux_hi / (mf_scale_x(i,j,0) * mf_scale_y(i,j,0));
                    (face_flux_arr[2])(i,j,k+1,1) = (face_flux_arr[2])(i,j,k+1,0) * half_value * (prim_state_view(i,j,k) + prim_state_view(i,j,k+1));
                }
            }

            Real inv_stretched_dz = one / z_spacing_ptr[k];
            scratch_rhs_arr(i,j,k,ConsDensity_comp     ) += inv_stretched_dz * ( zface_flux_hi - zface_flux_lo );
            scratch_rhs_arr(i,j,k,RhoPotTemp_comp) += half_value * inv_stretched_dz * ( zface_flux_hi * (prim_state_view(i,j,k) + prim_state_view(i,j,k+1))
                                                                   - zface_flux_lo * (prim_state_view(i,j,k) + prim_state_view(i,j,k-1)) );
        });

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

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(S_rk_state[InteriorVarIds::cons],TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();

        const Array4<      Real>&  working_cons = S_data[InteriorVarIds::cons].array(mfi);
        const Array4<const Real>& old_conserved = state_prev[InteriorVarIds::cons].const_array(mfi);
        auto const& scratch_rhs_arr     = scratch_rhs.const_array(mfi);
        auto const& slow_rhs_conserved    = state_slow_rhs[InteriorVarIds::cons].const_array(mfi);
        const Array4<Real const>& cell_src_arr   = center_source.const_array(mfi);

        if (step == 0) {
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                working_cons(i,j,k,ConsDensity_comp)      = old_conserved(i,j,k,ConsDensity_comp) +
                                                fast_timestep * (slow_rhs_conserved(i,j,k,ConsDensity_comp) - scratch_rhs_arr(i,j,k,ConsDensity_comp));
                working_cons(i,j,k,RhoPotTemp_comp) = old_conserved(i,j,k,RhoPotTemp_comp) +
                                                fast_timestep * (slow_rhs_conserved(i,j,k,RhoPotTemp_comp) - scratch_rhs_arr(i,j,k,RhoPotTemp_comp));

                working_cons(i,j,k,ConsDensity_comp)      += fast_timestep * cell_src_arr(i,j,k,ConsDensity_comp);
                working_cons(i,j,k,RhoPotTemp_comp) += fast_timestep * cell_src_arr(i,j,k,RhoPotTemp_comp);
            });
        } else {
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                working_cons(i,j,k,ConsDensity_comp)      += fast_timestep * (slow_rhs_conserved(i,j,k,ConsDensity_comp) - scratch_rhs_arr(i,j,k,ConsDensity_comp));
                working_cons(i,j,k,RhoPotTemp_comp) += fast_timestep * (slow_rhs_conserved(i,j,k,RhoPotTemp_comp) - scratch_rhs_arr(i,j,k,RhoPotTemp_comp));

                working_cons(i,j,k,ConsDensity_comp)      += fast_timestep * cell_src_arr(i,j,k,ConsDensity_comp);
                working_cons(i,j,k,RhoPotTemp_comp) += fast_timestep * cell_src_arr(i,j,k,RhoPotTemp_comp);
            });
        }

        const Array4<Real>& working_xmom = S_data[InteriorVarIds::xmom].array(mfi);
        const Array4<Real>& working_ymom = S_data[InteriorVarIds::ymom].array(mfi);

        const Array4<Real const>& scratch_cur_xmom_arr = scratch_cur_xmom.const_array(mfi);
        const Array4<Real const>& scratch_cur_ymom_arr = scratch_cur_ymom.const_array(mfi);

        Box tbx = surroundingNodes(bx,0);
        Box tby = surroundingNodes(bx,1);

        ParallelFor(tbx, tby,
        [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            working_xmom(i,j,k) = scratch_cur_xmom_arr(i,j,k);
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            working_ymom(i,j,k) = scratch_cur_ymom_arr(i,j,k);
        });

    }
}
