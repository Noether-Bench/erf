#include <AMReX_Reduce.H>
#include "AtmSim_Constants.H"

#include <ATMSIM_STATE_LAW.H>
#include <ATMSIM_Utils.H>
#include <ATMSIM_StepSizeUtils.H>
#include <ATMSIM_TerrainGeometry.H>
#include "Diffusion/ATMSIM_TerrainRateBounds.H"
#include <ATMSIM.H>
#include "Diffusion/ATMSIM_EnclosureWallFlux.H"
#include "TimeIntegration/ATMSIM_CloudChamberWallDtGuard.H"
#include "TimeIntegration/ATMSIM_FixedDtCFLLimit.H"
#include "TimeIntegration/AtmSim_BetaSStabilityLimit.H"
#include "AncillaryState/ATMSIM_AuxiliaryMappedTransport.H"
#include "Microphysics/SBM/ATMSIM_SBMSpectralDriver.H"

#include <cmath>
#include <limits>
#include <sstream>

using namespace amrex;

void
ATMSIM::ComputeDt (int step, double elapsed_sim_time)
{
    Vector<double> dt_tmp(finest_level+1);

    const bool diffusive_check_enabled = (viscous_dt_check || viscous_dt_limit);
    Vector<Real> diff_rate_mom (finest_level+1, zero);
    Vector<Real> diff_rate_scal(finest_level+1, zero);
    Vector<TimeStepEstimate> dt_records(finest_level+1);

    slope_rpt_grids.resize(finest_level+1);
    slope_rpt_scale.resize(finest_level+1, zero);
    sloped_face_grids.resize(finest_level+1);

    const bool fitted = (solveConfig.terrain_mode == TerrainKind::StaticConforming ||
                         solveConfig.terrain_mode == TerrainKind::DeformingMesh);
    const bool moving = (solveConfig.terrain_mode == TerrainKind::DeformingMesh);

    for (int lev = 0; lev <= finest_level; ++lev)
    {
        const TurbulenceConfig& tc = solveConfig.turbSettings[lev];
        const bool terrain_slope_log_on = fitted && tc.use_eddy_diffusivity && tc.diffusivity_is_anisotropic() &&
            (diffusive_check_enabled || tc.planar_smag_slope_limiter || tc.planar_smag_kh_cap > zero);
        if (terrain_slope_log_on) {
            const bool new_grids = (slope_rpt_grids[lev] != grids[lev]);
            if (SlopeLogDue(new_grids, moving)) {
                LogTerrainSlope(lev, new_grids);
                slope_rpt_grids[lev] = grids[lev];
            }
        }

        ValidateBetaSFactor(lev);

        if (sloped_face_grids[lev] != grids[lev]) {
            FlagSlopeAtOpenFaces(lev);
            sloped_face_grids[lev] = grids[lev];
        }

        MultiFab sbm_mix_density_mf;
        if (sbm_transport_obj && sbm_transport_obj->has_particle_mixing()) {
            populate_sbm_mixing_density(lev, sbm_mix_density_mf);
        }

        dt_tmp[lev] = estTimeStep(lev, mri_substep_ratio[lev], dt_records[lev],
                                  sbm_mix_density_mf.ok() ? &sbm_mix_density_mf : nullptr);

        if (diffusive_check_enabled) {
            EstimateDiffusionRates(lev, diff_rate_mom[lev], diff_rate_scal[lev]);
            const Real rate = amrex::max(diff_rate_mom[lev], diff_rate_scal[lev]);
            if (viscous_dt_limit && pinned_dt[lev] <= zero) {
                if (rate > zero) {
                    const double dt_diffusive = static_cast<double>(viscous_cfl) / static_cast<double>(rate);
                    if (verbose) {
                        Print() << "Diffusive dt at level " << lev << ":  " << dt_diffusive
                                << " (sim.viscous_cfl = " << viscous_cfl << ")" << std::endl;
                    }
                    dt_tmp[lev] = std::min(dt_tmp[lev], dt_diffusive);
                } else if (viscous_first_call && !restart_chkfile.empty() && istep[lev] > 0) {
                    dt_tmp[lev] = std::min(dt_tmp[lev], dt[lev]);
                }
            }
        }
    }

    if (pinned_dt[0] > zero) {
        Vector<double> courant_rate(finest_level+1);
        for (int lev = 0; lev <= finest_level; ++lev) { courant_rate[lev] = dt_records[lev].courant_rate; }
        if (VerifyFixedDtCourantLimit(courant_rate, 0, false)) {
            for (int lev = 0; lev <= finest_level; ++lev) {
                dt_tmp[lev] = pinned_dt[lev];
                DeriveSubcycleFactor(lev, dt_records[lev].timestep_est_acoustic, mri_substep_ratio[lev]);
            }
        }
        for (int lev = 0; lev <= finest_level; ++lev) {
            VerifyFixedDtBounds(lev, dt_records[lev]);
        }
    }

    ParallelDescriptor::ReduceRealMin(&dt_tmp[0], dt_tmp.size());

    double dt_0 = dt_tmp[0];
    int n_factor = 1;
    for (int lev = 0; lev <= finest_level; ++lev) {
        dt_tmp[lev] = amrex::min(dt_tmp[lev], static_cast<double>(change_max*dt[lev]));
        n_factor *= nsubsteps[lev];
        dt_0 = std::min(dt_0, static_cast<double>(n_factor*dt_tmp[lev]));

    }
    if (step == 0) {
        dt_0 *= first_step_dt_scale;
        if (verbose && first_step_dt_scale != one) {
            Print() << "Timestep 0: shrink level 0 initial dt by " << first_step_dt_scale << std::endl;
        }
    }
    const double eps = 1.e-3*dt_0;
    if (elapsed_sim_time + dt_0 > (stop_time - start_time) - eps) {
        const double dt_to_stop_time = (stop_time - start_time) - elapsed_sim_time;
        if (std::abs(dt_to_stop_time - dt_0) > 1.e-6*dt_0) {
            dt_0 = dt_to_stop_time;
        }
    }

    dt[0] = dt_0;
    for (int lev = 1; lev <= finest_level; ++lev) {
        dt[lev] = dt[lev-1] / nsubsteps[lev];
    }

    viscous_first_call = false;

    if (!viscous_dt_check) { return; }

    if (static_cast<int>(viscous_fourier_warned.size()) < finest_level+1) {
        viscous_fourier_warned.resize(finest_level+1, zero);
    }
    for (int lev = 0; lev <= finest_level; ++lev) {
        const Real Fourier_mom  = static_cast<Real>(dt[lev]) * diff_rate_mom[lev];
        const Real Fourier_scal = static_cast<Real>(dt[lev]) * diff_rate_scal[lev];
        const Real F      = amrex::max(Fourier_mom, Fourier_scal);
        if (verbose > 1) {
            Print() << "Diffusive Fourier number at level " << lev << ": " << F
                    << " (momentum " << Fourier_mom << ", scalars " << Fourier_scal << ")" << std::endl;
        }
        if (F > viscous_cfl && F > Real(1.5) * viscous_fourier_warned[lev]) {
            Print() << "WARNING: explicit diffusion at level " << lev
                    << " has Fourier number dt * rate = " << F
                    << " (momentum " << Fourier_mom << ", scalars " << Fourier_scal
                    << ") > sim.viscous_cfl = " << viscous_cfl
                    << " with dt = " << dt[lev] << ".\n"
                    << "         The rate is a conservative estimate of the horizontal, terrain-metric and"
                    << " explicit vertical eddy and molecular diffusion; the run may go unstable.  Consider"
                    << " sim.viscous_dt_limit = true (adaptive dt), a smaller sim.pinned_dt, or for"
                    << " PlanarSmagorinsky sim.planar_smag_slope_limiter / sim.planar_smag_kh_cap; on a terrain-fitted"
                    << " mesh, sim.implicit_terrain_coupling = true with sim.vert_implicit_factor = 1 1 1."
                    << "  Repeated only if it grows by half." << std::endl;
            viscous_fourier_warned[lev] = F;
        }
    }
}

void
ATMSIM::EstimateDiffusionRates (int lev, Real& diff_rate_mom, Real& diff_rate_scal) const
{
    diff_rate_mom  = zero;
    diff_rate_scal = zero;
    const DiffusionSettings& dc = solveConfig.diffusionSettings;
    const bool eddy_present  = (turbDiffusivity_lev[lev] != nullptr);
    const bool has_molecular = (dc.transport_coeff_mode != TransportCoeffMode::None);
    if (!eddy_present && !has_molecular) { return; }

    const auto dxinv       = geom[lev].InvCellSizeArray();
    const bool dz_varies = (SolverSettings::grid_kind != MeshType::UniformSpacing);

    const auto& fac = solveConfig.vert_implicit_factor[lev];
    const int rk_stage_total = (solveConfig.compressibility_mode[lev] != CompressionMode::DensityEvolving &&
                         solveConfig.stepping_scheme[lev] == IntegratorKind::MidPoint) ? 2 : 3;
    const Real expl_uv = ExplicitStageWeight(rk_stage_total, fac, solveConfig.run_implicit_momentum_mixing(lev));
    const Real th_frac = ExplicitStageWeight(rk_stage_total, fac, solveConfig.run_implicit_thermal_mixing(lev));
    const Real ke_frac = ExplicitStageWeight(rk_stage_total, fac, solveConfig.run_implicit_ke_mixing(lev));
    const Real e_q  = ExplicitStageWeight(rk_stage_total, fac, solveConfig.run_implicit_moisture_mixing(lev));
    TransportRateOptions set;
    set.dz_varies = dz_varies;
    set.has_moisture_terms       = (solveConfig.moist_physics_kind != MoistureScheme::None);
    set.has_tke_diff      = solveConfig.turbSettings[lev].has_tke_field;
    set.has_tracer  = solveConfig.transport_passive;
    set.terrain_implicit = solveConfig.implicit_terrain_coupling;
    set.expl_uv = expl_uv; set.th_frac = th_frac; set.e_q = e_q; set.ke_frac = ke_frac;
    set.eddy_present = eddy_present;
    set.x_multi_cell = (geom[0].Domain().length(0) > 1);
    set.y_multi_cell = (geom[0].Domain().length(1) > 1);
    if (dc.transport_coeff_mode == TransportCoeffMode::Constant) {
        set.molec_mom = dc.shear_viscosity;
        set.molec_theta  = dc.rhoDiffusivity_T;
        set.molec_conc   = dc.rhoDiffusivity_C;
    } else if (dc.transport_coeff_mode == TransportCoeffMode::ThermalDiffusivity) {
        set.molec_mom = dc.shear_viscosity / dc.transport_ref_density;
        set.molec_theta  = dc.thermal_diffusivity;
        set.molec_conc   = dc.scalar_diffusivity;
        set.molec_rho_scaled = true;
    }

    const MultiFab& S = vars_next[lev][Vars::cons];
    AMREX_ALWAYS_ASSERT(S.nGrowVect().min() >= 1);
    AMREX_ALWAYS_ASSERT(!eddy_present || turbDiffusivity_lev[lev]->nGrowVect().min() >= 1);

    ReduceOps<ReduceOpMax, ReduceOpMax> reduce_op;
    ReduceData<Real, Real> reduce_data(reduce_op);
    using ReduceTuple = typename decltype(reduce_data)::Type;

    for (MFIter mfi(S, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        const Array4<const Real> s_arr = S.const_array(mfi);
        const Array4<const Real> k_index_arr = eddy_present ? turbDiffusivity_lev[lev]->const_array(mfi)
                                                  : Array4<const Real>{};
        const Array4<const Real> z_node_heights  = z_phys_nd[lev]->const_array(mfi);
        const Array4<const Real> mf_scale_x = mapfac[lev][MapFactorField::m_x]->const_array(mfi);
        const Array4<const Real> mf_scale_y = mapfac[lev][MapFactorField::m_y]->const_array(mfi);

        reduce_op.eval(bx, reduce_data, [=] AMREX_GPU_DEVICE (int i, int j, int k) -> ReduceTuple
        {
            Real rm = zero, rs = zero;
            CellTransportRates(i, j, k, s_arr, k_index_arr, z_node_heights, mf_scale_x(i,j,0), mf_scale_y(i,j,0), dxinv, set, rm, rs);
            return {rm, rs};
        });
    }

    ReduceTuple hv = reduce_data.value(reduce_op);
    diff_rate_mom  = amrex::get<0>(hv);
    diff_rate_scal = amrex::get<1>(hv);
    ParallelDescriptor::ReduceRealMax(diff_rate_mom);
    ParallelDescriptor::ReduceRealMax(diff_rate_scal);
}

void
ATMSIM::LogTerrainSlope (int lev, bool force)
{
    AMREX_ALWAYS_ASSERT(z_phys_nd[lev]);
    const TurbulenceConfig& tc = solveConfig.turbSettings[lev];

    const MultiFab& S = vars_next[lev][Vars::cons];

    ReduceOps<ReduceOpMax, ReduceOpSum> reduce_op;
    ReduceData<Real, Long> reduce_data(reduce_op);
    using ReduceTuple = typename decltype(reduce_data)::Type;

    for (MFIter mfi(S, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        const Array4<const Real> z_node_heights = z_phys_nd[lev]->const_array(mfi);
        reduce_op.eval(bx, reduce_data, [=] AMREX_GPU_DEVICE (int i, int j, int k) -> ReduceTuple
        {
            const Real alpha = SlopeLimitFactor(ComputeTerrainCellDiffs(i,j,k,z_node_heights));
            return {alpha, (alpha > one) ? Long(1) : Long(0)};
        });
    }

    ReduceTuple hv = reduce_data.value(reduce_op);
    Real slope_factor_max = amrex::get<0>(hv);
    Long steep_count   = amrex::get<1>(hv);
    ParallelDescriptor::ReduceRealMax(slope_factor_max);

    if (!SlopeLogPrint(force, slope_factor_max, slope_rpt_scale[lev])) { return; }
    ParallelDescriptor::ReduceLongSum(steep_count);
    slope_rpt_scale[lev] = slope_factor_max;

    Print() << "Terrain slope factor alpha = h dx/dz at level " << lev << ": max " << slope_factor_max
            << ", alpha > 1 in " << steep_count << " of " << grids[lev].numPts() << " cells" << std::endl;
    if (slope_factor_max > one) {
        Print() << "    the explicit terrain-metric diffusion K h^2 d2/dz2 limits dt to about"
                << " dz^2 / (4 K_m h^2) for momentum and dz^2 / (2 K_s h^2) for scalars";
        if (tc.large_eddy_model == SubgridType::StrainEddy && tc.planar_smag) {
            Print() << ",\n    i.e. 1 / (4 Cs^2 |S| alpha^2) and turb_prandtl_num / (2 Cs^2 |S| alpha^2) for PlanarSmagorinsky"
                    << " without the MESO slope limiter (";
            if (tc.planar_smag_slope_limiter) {
                Print() << "on here: K_h is divided by alpha or alpha^2)";
            } else {
                Print() << "off here)";
            }
        }
        Print() << std::endl;
    }
}

void
ATMSIM::ValidateBetaSFactor (int lev)
{
    slope_grid_snapshot.resize(finest_level+1);

    const bool fitted = (solveConfig.terrain_mode == TerrainKind::StaticConforming ||
                         solveConfig.terrain_mode == TerrainKind::DeformingMesh);
    const bool moving = (solveConfig.terrain_mode == TerrainKind::DeformingMesh);
    const bool new_grids = (slope_grid_snapshot[lev] != grids[lev]);
    slope_grid_snapshot[lev] = grids[lev];

    if (!fitted || !solveConfig.auto_raise_offcenter || solveConfig.use_variable_offcenter ||
        solveConfig.stepping_scheme[lev] != IntegratorKind::Split_Implicit ||
        !(new_grids || moving)) {
        return;
    }

    const Real max_slope_sq = FindMaxTerrainSlope(lev);
    const Real beta_s_minimum = StableConstantOffCenter(solveConfig.acoustic_offcenter, max_slope_sq,
                                                   solveConfig.acoustic_offcenter_margin);
    if (beta_s_minimum > solveConfig.acoustic_offcenter) {
        Print() << "Level " << lev << ": sim.acoustic_offcenter = " << solveConfig.acoustic_offcenter
                << " is below the acoustic stability limit " << beta_s_minimum
                << " (largest sigma^2 = h_xi^2 + h_eta^2 = " << max_slope_sq
                << ", sim.acoustic_offcenter_margin = " << solveConfig.acoustic_offcenter_margin
                << "); raising acoustic_offcenter to " << beta_s_minimum << " on all levels"
                << " (set sim.use_variable_offcenter = false to keep sim.acoustic_offcenter,"
                << " or true for a acoustic_offcenter that varies with the terrain)" << std::endl;
        solveConfig.acoustic_offcenter = beta_s_minimum;
    }
}

Real
ATMSIM::FindMaxTerrainSlope (int lev)
{
    AMREX_ALWAYS_ASSERT(z_phys_nd[lev]);

    const GpuArray<Real, AMREX_SPACEDIM> dxInv = geom[lev].InvCellSizeArray();

    const MultiFab& w = vars_next[lev][Vars::zvel];

    ReduceOps<ReduceOpMax> reduce_op;
    ReduceData<Real> reduce_data(reduce_op);
    using ReduceTuple = typename decltype(reduce_data)::Type;

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(w, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        const Array4<const Real> z_node_heights = z_phys_nd[lev]->const_array(mfi);
        reduce_op.eval(bx, reduce_data, [=] AMREX_GPU_DEVICE (int i, int j, int k) -> ReduceTuple
        {
            const Real h_xi   = Compute_scale_xi_AtKface (i, j, k, dxInv, z_node_heights);
            const Real h_eta  = Compute_scale_eta_AtKface(i, j, k, dxInv, z_node_heights);
            const Real sigma2 = h_xi*h_xi + h_eta*h_eta;
            return {sigma2};
        });
    }

    ReduceTuple hv = reduce_data.value(reduce_op);
    Real max_slope_sq = amrex::get<0>(hv);
    ParallelDescriptor::ReduceRealMax(max_slope_sq);
    return max_slope_sq;
}

double
ATMSIM::estTimeStep (int level,
                  long& fast_substep_ratio,
                  TimeStepEstimate& info,
                  const MultiFab* sbm_mix_density_mf,
                  bool courant_rate_only) const
{
    BL_PROFILE("ATMSIM::estTimeStep()");

    double timestep_est_comp_T = sentinel_large_value;
    double dt_bound_acoustic_N = sentinel_large_value;
    double dt_bound_advect_T = sentinel_large_value;
    double dt_bound_advect_N = sentinel_large_value;

    const int nxc = geom[0].Domain().length(0);
    const int nyc = geom[0].Domain().length(1);

    auto const dxinv = geom[level].InvCellSizeArray();
    auto inv_cell_size_eb = dxinv; inv_cell_size_eb[2] = one / min_vert_spacing[level];

    MultiFab const& S_new = vars_next[level][Vars::cons];

    MultiFab cell_vel_full(grids[level],dmap[level],7,0);
    MultiFab cell_vel_xyz(grids[level],dmap[level],3,0);

    int klo = geom[level].Domain().smallEnd(2);
    int khi = geom[level].Domain().bigEnd(2);
    MultiFab omega(convert(grids[level],IntVect(0,0,1)),dmap[level],1,0);
    for (MFIter mfi(vars_next[level][Vars::zvel]); mfi.isValid(); ++mfi)
    {
        Box vbx = mfi.validbox();

        const Array4<      Real>& contra_w_arr = omega.array(mfi);
        const Array4<const Real>& u_comp_view     = vars_next[level][InteriorVarIds::xmom].const_array(mfi);
        const Array4<const Real>& v_comp_view     = vars_next[level][InteriorVarIds::ymom].const_array(mfi);
        const Array4<const Real>& w_comp_view     = vars_next[level][InteriorVarIds::zmom].const_array(mfi);

        const Array4<const Real>& z_node_arr  = z_phys_nd[level]->const_array(mfi);

        const Array4<const Real>& mapfac_ux     = mapfac[level][MapFactorField::u_x]->const_array(mfi);
        const Array4<const Real>& mapfac_vy     = mapfac[level][MapFactorField::v_y]->const_array(mfi);

        ParallelFor(vbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (k==klo || k==(khi+1)) {
                contra_w_arr(i,j,k) = zero;
            } else {
                contra_w_arr(i,j,k) = ContravariantVelFromW(i,j,k,w_comp_view(i,j,k),
                                              u_comp_view,v_comp_view,mapfac_ux,mapfac_vy,
                                              z_node_arr,dxinv);
            }
        });
    }

    average_face_to_cellcenter(cell_vel_xyz,0,
                               Array<const MultiFab*,3>{&vars_next[level][Vars::xvel],
                                                        &vars_next[level][Vars::yvel],
                                                        &omega});
    average_face_to_cellcenter(cell_vel_full,0,
                               Array<const MultiFab*,3>{&vars_next[level][Vars::xvel],
                                                        &vars_next[level][Vars::yvel],
                                                        &vars_next[level][Vars::zvel],});

    const bool chamber_carries_moisture = chamber_setup.active &&
        chamber_setup.vapor_on;
    const Real rdOverCp = solveConfig.rdOverCp;
    const MultiFab& chamber_reference_state = background_state[level];
    for (MFIter mfi(S_new); mfi.isValid(); ++mfi) {
        const Array4<const Real> state = S_new.const_array(mfi);
        const Array4<const Real> base = chamber_reference_state.const_array(mfi);
        const Array4<Real> velocity = cell_vel_full.array(mfi);
        const Box bx = mfi.validbox();
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const Real rho = state(i,j,k,ConsDensity_comp);
            velocity(i,j,k,3) = state(i,j,k,RhoPotTemp_comp) / rho;
            velocity(i,j,k,4) = chamber_carries_moisture ?
                state(i,j,k,RhoMoist1_comp) / rho : Real(0.0);
            velocity(i,j,k,5) = base(i,j,k,ReferenceProfile::pbase_comp);
            velocity(i,j,k,6) = rdOverCp;
        });
    }

    bool l_implicit_inner_step = (solveConfig.stepping_scheme[level] == IntegratorKind::Split_Implicit);
    int  l_reduced_compr   = solveConfig.compressibility_mode[level] != CompressionMode::DensityEvolving;

    bool l_acoustic_inner_diag = (verbose && l_implicit_inner_step && !l_reduced_compr && solveConfig.cycle_diag);

    Real dt_bound_acoustic_inv_N, dt_bound_acoustic_inv_T;
    Real dt_bound_advect_inv_N, dt_bound_advect_inv_T;
    Real dt_bound_vertical_acoustic_inv, dt_bound_vertical_advect_inv;

    const MultiFab& z_node_mf = *z_phys_nd[level];

    if (l_implicit_inner_step && (nxc==1) && (nyc==1)) {
        dt_bound_acoustic_inv_T = std::numeric_limits<Real>::min();
        dt_bound_acoustic_inv_N = dt_bound_acoustic_inv_T;
    }
    else if (solveConfig.terrain_mode == TerrainKind::EB)
    {
        const eb_& eb_level_data = get_level_embedded_boundary(level);
        const MultiFab& detJ = (eb_level_data.get_readonly_eb_factory())->getVolFrac();

        ReduceOps<ReduceOpMax> reduce_op;
        ReduceData<Real>       reduce_data(reduce_op);

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(S_new,TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box& bx = mfi.tilebox();

            const Array4<const Real>& s     = S_new.const_array(mfi);
            const Array4<const Real>& u     = cell_vel_full.const_array(mfi);
            const Array4<const Real>& vf    = detJ.const_array(mfi);
            const Array4<const Real>& z_node_heights  = z_node_mf.const_array(mfi);
            const Array4<const Real>& mf_scale_x = mapfac[level][MapFactorField::m_x]->const_array(mfi);
            const Array4<const Real>& mf_scale_y = mapfac[level][MapFactorField::m_y]->const_array(mfi);
            const CellRateGrid rate_grid{z_node_heights, inv_cell_size_eb, nxc, nyc};

            reduce_op.eval(bx, reduce_data,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept -> GpuTuple<Real>
            {
               Real new_acoustic_rate = -sentinel_large_value;
               if (vf(i,j,k) > zero)
               {
                   const Real rho      = s(i, j, k, ConsDensity_comp);
                   const Real masstheta = s(i, j, k, RhoPotTemp_comp);

                   Real pressure = getPressureFromRhoTheta(masstheta);
                   Real c = std::sqrt(Gamma * pressure / rho);

                   new_acoustic_rate = Acoustic_Cell_Rate(i,j,k, c,
                                     u(i,j,k,0), u(i,j,k,1), u(i,j,k,2),
                                     mf_scale_x(i,j,0), mf_scale_y(i,j,0), rate_grid,
                                     false, l_implicit_inner_step);
               }
               return {new_acoustic_rate};
            });
        }

        dt_bound_acoustic_inv_N = amrex::get<0>(reduce_data.value(reduce_op));

        dt_bound_acoustic_inv_T = dt_bound_acoustic_inv_N;

    } else {
        ReduceOps<ReduceOpMax,ReduceOpMax> reduce_op;
        ReduceData<Real,Real>              reduce_data(reduce_op);

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(S_new,TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box& bx = mfi.tilebox();

            const Array4<const Real>& s     = S_new.const_array(mfi);
            const Array4<const Real>& u_T   = cell_vel_xyz.const_array(mfi);
            const Array4<const Real>& u_N   = cell_vel_full.const_array(mfi);
            const Array4<const Real>& z_node_heights  = z_node_mf.const_array(mfi);
            const Array4<const Real>& mf_scale_x = mapfac[level][MapFactorField::m_x]->const_array(mfi);
            const Array4<const Real>& mf_scale_y = mapfac[level][MapFactorField::m_y]->const_array(mfi);
            const CellRateGrid rate_grid{z_node_heights, dxinv, nxc, nyc};

            reduce_op.eval(bx, reduce_data,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept -> GpuTuple<Real,Real>
            {
                const Real rho      = s(i,j,k,ConsDensity_comp);
                const Real masstheta = s(i,j,k,RhoPotTemp_comp);

                Real pressure = getPressureFromRhoTheta(masstheta);
                Real c = std::sqrt(Gamma * pressure / rho);

                Real cell_rate_T = Acoustic_Cell_Rate(i,j,k, c,
                                    u_T(i,j,k,0), u_T(i,j,k,1), u_T(i,j,k,2),
                                    mf_scale_x(i,j,0), mf_scale_y(i,j,0), rate_grid,
                                    true, l_implicit_inner_step);

                Real cell_rate_N = Acoustic_Cell_Rate(i,j,k, c,
                                    u_N(i,j,k,0), u_N(i,j,k,1), u_N(i,j,k,2),
                                    mf_scale_x(i,j,0), mf_scale_y(i,j,0), rate_grid,
                                    false, l_implicit_inner_step);

                return {cell_rate_T, cell_rate_N};
            });
        }

        GpuTuple<Real,Real> hv = reduce_data.value(reduce_op);
        dt_bound_acoustic_inv_T       = amrex::get<0>(hv);
        dt_bound_acoustic_inv_N       = amrex::get<1>(hv);
    }

    {
        Real acoustic_rate_pair[2] = {dt_bound_acoustic_inv_T, dt_bound_acoustic_inv_N};
        ParallelDescriptor::ReduceRealMax(acoustic_rate_pair,2);
        dt_bound_acoustic_inv_T = acoustic_rate_pair[0];
        dt_bound_acoustic_inv_N = acoustic_rate_pair[1];
    }

    timestep_est_comp_T = (dt_bound_acoustic_inv_T > zero) ? (cfl / dt_bound_acoustic_inv_T) : sentinel_large_value;
    dt_bound_acoustic_N = (dt_bound_acoustic_inv_N > zero) ? (cfl / dt_bound_acoustic_inv_N) : sentinel_large_value;

    if (solveConfig.terrain_mode == TerrainKind::EB)
    {
        ReduceOps<ReduceOpMax> reduce_op;
        ReduceData<Real>       reduce_data(reduce_op);

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(cell_vel_full,TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box& bx = mfi.tilebox();

            const Array4<const Real>& u     = cell_vel_full.const_array(mfi);
            const Array4<const Real>& z_node_heights  = z_node_mf.const_array(mfi);
            const Array4<const Real>& mf_scale_x = mapfac[level][MapFactorField::m_x]->const_array(mfi);
            const Array4<const Real>& mf_scale_y = mapfac[level][MapFactorField::m_y]->const_array(mfi);
            const CellRateGrid rate_grid{z_node_heights, inv_cell_size_eb, nxc, nyc};

            reduce_op.eval(bx, reduce_data,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept -> GpuTuple<Real>
            {
                Real cell_rate_advect_N = Advect_Cell_Rate(i,j,k,
                                             u(i,j,k,0), u(i,j,k,1), u(i,j,k,2),
                                             mf_scale_x(i,j,0), mf_scale_y(i,j,0),
                                             rate_grid, false);
                return {cell_rate_advect_N};
            });
        }

        dt_bound_advect_inv_N = amrex::get<0>(reduce_data.value(reduce_op));

        dt_bound_advect_inv_T = dt_bound_advect_inv_N;

    } else {

        ReduceOps<ReduceOpMax,ReduceOpMax> reduce_op;
        ReduceData<Real,Real>              reduce_data(reduce_op);

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(cell_vel_xyz,TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box& bx = mfi.tilebox();

            const Array4<const Real>& u_T   = cell_vel_xyz.const_array(mfi);
            const Array4<const Real>& u_N   = cell_vel_full.const_array(mfi);
            const Array4<const Real>& z_node_heights  = z_node_mf.const_array(mfi);
            const Array4<const Real>& mf_scale_x = mapfac[level][MapFactorField::m_x]->const_array(mfi);
            const Array4<const Real>& mf_scale_y = mapfac[level][MapFactorField::m_y]->const_array(mfi);
            const CellRateGrid rate_grid{z_node_heights, dxinv, nxc, nyc};

            reduce_op.eval(bx, reduce_data,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept -> GpuTuple<Real,Real>
            {
                Real cell_rate_T = Advect_Cell_Rate(i,j,k,
                                    u_T(i,j,k,0), u_T(i,j,k,1), u_T(i,j,k,2),
                                    mf_scale_x(i,j,0), mf_scale_y(i,j,0), rate_grid, true);

                Real cell_rate_N = Advect_Cell_Rate(i,j,k,
                                    u_N(i,j,k,0), u_N(i,j,k,1), u_N(i,j,k,2),
                                    mf_scale_x(i,j,0), mf_scale_y(i,j,0), rate_grid, false);

                return {cell_rate_T, cell_rate_N};
            });
        }

        GpuTuple<Real,Real> hv = reduce_data.value(reduce_op);
        dt_bound_advect_inv_T       = amrex::get<0>(hv);
        dt_bound_advect_inv_N       = amrex::get<1>(hv);
    }

    {
        Real advect_rate_pair[2] = {dt_bound_advect_inv_T, dt_bound_advect_inv_N};
        ParallelDescriptor::ReduceRealMax(advect_rate_pair,2);
        dt_bound_advect_inv_T = advect_rate_pair[0];
        dt_bound_advect_inv_N = advect_rate_pair[1];
    }

    if (dt_bound_advect_inv_T > zero) { dt_bound_advect_T = cfl / dt_bound_advect_inv_T; }
    if (dt_bound_advect_inv_N > zero) { dt_bound_advect_N = cfl / dt_bound_advect_inv_N; }

    {
        const Real rate = l_reduced_compr ? dt_bound_advect_inv_T : dt_bound_acoustic_inv_T;
        info.courant_rate = (rate > zero) ? static_cast<double>(rate) : 0.0;
    }
    if (courant_rate_only) { return pinned_dt[level]; }

    if (solveConfig.moist_physics_kind == MoistureScheme::SBM) {
        const BoxArray& cell_grids = S_new.boxArray();
        const DistributionMapping& cell_distmap = S_new.DistributionMap();
        const BoxArray xface_boxarray = convert(
            cell_grids, IntVect::TheDimensionVector(0));
        const BoxArray yface_boxarray = convert(
            cell_grids, IntVect::TheDimensionVector(1));
        const BoxArray zface_boxarray = convert(
            cell_grids, IntVect::TheDimensionVector(2));

        MultiFab x_momentum_arr(xface_boxarray, cell_distmap, 1, 2);
        MultiFab y_momentum_arr(yface_boxarray, cell_distmap, 1, 2);
        MultiFab rho_zface_store(zface_boxarray, cell_distmap, 1, 2);
        x_momentum_arr.setVal(Real(0.0));
        y_momentum_arr.setVal(Real(0.0));
        rho_zface_store.setVal(Real(0.0));

        const IntVect zero_face_extent(0);
        const auto& flow_u = vars_next[level][Vars::xvel];
        const auto& flow_v = vars_next[level][Vars::yvel];
        const auto& flow_w = vars_next[level][Vars::zvel];
        ComposeMomentumComps(flow_u, zero_face_extent, flow_v, zero_face_extent,
                           flow_w, zero_face_extent, S_new, x_momentum_arr, y_momentum_arr, rho_zface_store,
                           geom[level].Domain(), domain_bc_records, nullptr);
        x_momentum_arr.FillBoundary(geom[level].periodicity());
        y_momentum_arr.FillBoundary(geom[level].periodicity());
        rho_zface_store.FillBoundary(geom[level].periodicity());

        atmsim_ancillary::FaceFluxRate mapped_face_flux_rate;
        mapped_face_flux_rate.define(cell_grids, cell_distmap, 1, 0);
        std::string sbm_diag_text;
        MultiFab sbm_zface_flux(zface_boxarray, cell_distmap, 1, 0);
        const bool mesh_is_fitted =
            solveConfig.grid_kind == MeshType::VaryingSpacing;
        const int zlo = geom[level].Domain().smallEnd(2);
        const int zhi = geom[level].Domain().bigEnd(2);
        const auto inv_dx = geom[level].InvCellSizeArray();
        const MultiFab& z_node_heights = *z_phys_nd[level];
        const MultiFab& mapfac_ux = *mapfac[level][MapFactorField::u_x];
        const MultiFab& mapfac_vy = *mapfac[level][MapFactorField::v_y];
        for (MFIter mfi(sbm_zface_flux, TilingIfNotGPU());
             mfi.isValid(); ++mfi) {
            const Box bx = mfi.tilebox();
            const auto ru = x_momentum_arr.const_array(mfi);
            const auto rv = y_momentum_arr.const_array(mfi);
            const auto rw = rho_zface_store.const_array(mfi);
            const auto ux = mapfac_ux.const_array(mfi);
            const auto vy = mapfac_vy.const_array(mfi);
            const auto z = z_node_heights.const_array(mfi);
            const auto out = sbm_zface_flux.array(mfi);
            const bool fitted = mesh_is_fitted;
            const int bottom = zlo;
            const int top = zhi + 1;
            const auto dx = inv_dx;
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                if (!fitted) {
                    out(i, j, k, 0) = rw(i, j, k, 0);
                } else if (k == bottom) {
                    out(i, j, k, 0) = Real(0.0);
                } else if (k == top) {
                    out(i, j, k, 0) = rw(i, j, k, 0);
                } else {
                    out(i, j, k, 0) = ContravariantVelFromW(i, j, k, rw(i, j, k, 0),
                                                  ru, rv, ux, vy, z, dx);
                }
            });
        }
        const bool carrier_flux_valid =
            atmsim_ancillary::BuildDryAirFaceRate(
                mapped_face_flux_rate, x_momentum_arr, y_momentum_arr, sbm_zface_flux,
                *ax[level], *ay[level], *az[level],
                *mapfac[level][MapFactorField::u_y],
                *mapfac[level][MapFactorField::v_x],
                *mapfac[level][MapFactorField::m_x],
                *mapfac[level][MapFactorField::m_y], sbm_diag_text);
        if (!carrier_flux_valid) {
            Abort("SBM M3 current mapped carrier_fields: " + sbm_diag_text);
        }

        if (sbm_transport_obj == nullptr || !sbm_transport_obj->is_defined(level) ||
            !sbm_transport_obj->is_measure_built(level)) {
            Abort("SBM M3 upwind_value timestep estimate requires a ready static measure");
        }
        const MultiFab& measure = sbm_transport_obj->level_cell_measure(level);

        const bool sbm_mix_active = sbm_transport_obj->has_particle_mixing();
        Real sbm_max_outflow_rate = Real(0.0);
        bool rate_is_valid = false;
        if (sbm_mix_active) {
            const auto inputs = atmsim_sbm::build_mixing_operands(
                *sbm_transport_obj, turbDiffusivity_lev[level].get(), mapfac[level],
                ax[level].get(), ay[level].get(), stretch_dz_dev[level].data(),
                z_phys_nd[level].get(), z_phys_center[level].get());
            AMREX_ALWAYS_ASSERT(sbm_mix_density_mf != nullptr &&
                                sbm_mix_density_mf->boxArray() == cell_grids &&
                                sbm_mix_density_mf->nGrowVect().allGE(IntVect(1)));
            atmsim_ancillary::FaceConductanceField face_transfer_coef;
            face_transfer_coef.define(cell_grids, cell_distmap, 1, 0);
            const auto mixing_edge = atmsim_sbm::particle_exchange_boundary(
                sbm_transport_obj->domain_edge_config(),
                {&mapped_face_flux_rate.dir(0), &mapped_face_flux_rate.dir(1), &mapped_face_flux_rate.dir(2)});
            if (!atmsim_sbm::build_particle_exchange_transmissibility(
                    sbm_transport_obj->mixing_config(), geom[level], inputs.metrics,
                    *sbm_mix_density_mf, ConsDensity_comp, inputs.turbulent_diffusivity, mixing_edge,
                    face_transfer_coef, sbm_diag_text)) {
                Abort("SBM particle mixing timestep estimate: " + sbm_diag_text);
            }
            rate_is_valid = atmsim_ancillary::ComputeMaxCombinedOutflowRate(
                mapped_face_flux_rate, face_transfer_coef, measure, S_new, ConsDensity_comp, dxinv,
                sbm_max_outflow_rate, sbm_diag_text);
        } else {
            rate_is_valid = atmsim_ancillary::ComputeMaxOutgoingRate(
                mapped_face_flux_rate, measure, S_new, ConsDensity_comp, dxinv,
                sbm_max_outflow_rate, sbm_diag_text);
        }
        if (!rate_is_valid) {
            Abort(std::string(sbm_mix_active ? "SBM combined advection-diffusion rate estimate: "
                                         : "SBM M3 current upwind_value-rate estimate: ") +
                  sbm_diag_text);
        }
        double sbm_outflow_dt_limit = std::numeric_limits<double>::infinity();
        if (sbm_max_outflow_rate > Real(0.0)) {
            sbm_outflow_dt_limit = static_cast<double>(amrex::min(cfl, Real(1.0)) /
                                                  sbm_max_outflow_rate);
        }
        const bool frozen_mixing_coeffs =
            sbm_mix_active && sbm_transport_obj->mixing_config().policy ==
                              atmsim_sbm::ParticleExchangePolicy::HostTracer;
        if (frozen_mixing_coeffs && viscous_first_call && !restart_chkfile.empty() &&
            istep[level] > 0) {
            sbm_outflow_dt_limit = std::min(sbm_outflow_dt_limit, dt[level]);
        }
        if (sbm_outflow_dt_limit < std::numeric_limits<double>::infinity()) {
            timestep_est_comp_T = std::min(timestep_est_comp_T, sbm_outflow_dt_limit);
            dt_bound_acoustic_N = std::min(dt_bound_acoustic_N, sbm_outflow_dt_limit);
            dt_bound_advect_T = std::min(dt_bound_advect_T, sbm_outflow_dt_limit);
            dt_bound_advect_N = std::min(dt_bound_advect_N, sbm_outflow_dt_limit);

            info.sbm_outflow_rate   = sbm_max_outflow_rate;
            info.sbm_mix_active = sbm_mix_active;

            if (verbose) {
                double sbm_donor_dt_limit = std::numeric_limits<double>::infinity();
                atmsim_ancillary::FixedDtExceedsDonorLimit(
                    static_cast<double>(pinned_dt[level]), sbm_max_outflow_rate, sbm_donor_dt_limit);
                Print() << "SBM mapped upwind_value dt at level " << level << ": "
                        << sbm_outflow_dt_limit << " (hard fixed-dt limit "
                        << sbm_donor_dt_limit << ")" << std::endl;
            }
        }
    }

     Real peak_wall_rate = Real(0.0);
     Real dt_bound_wall = sentinel_large_value;
     if (chamber_setup.active &&
         chamber_setup.phys_init_enabled &&
         chamber_setup.has_wall_source_term()) {
         const auto walls = chamber_setup.wall_boundary_set();
         const Box domain = geom[level].Domain();
         peak_wall_rate = ReduceMax(cell_vel_full, 0,
         [=] AMREX_GPU_HOST_DEVICE (Box const& b,
                                    Array4<Real const> const& velocity) -> Real
         {
             Real rate = Real(0.0);
             amrex::Loop(b, [=,&rate] (int i, int j, int k) noexcept
             {
                 rate = amrex::max(rate, atmsim_enclosure_wall_flux::rate_for_cell_faces(
                     i, j, k, domain, walls, dxinv, velocity));
             });
             return rate;
         });
         ParallelDescriptor::ReduceRealMax(peak_wall_rate);
         if (peak_wall_rate > Real(0.0)) {
             dt_bound_wall = atmsim_enclosure_wall_flux::dt_from_peak_rate(peak_wall_rate);
         }
     }
     const double dt_bound_wall_host = static_cast<double>(dt_bound_wall);
     timestep_est_comp_T = std::min(timestep_est_comp_T, dt_bound_wall_host);
     dt_bound_acoustic_N = std::min(dt_bound_acoustic_N, dt_bound_wall_host);
     dt_bound_advect_T = std::min(dt_bound_advect_T, dt_bound_wall_host);
     dt_bound_advect_N = std::min(dt_bound_advect_N, dt_bound_wall_host);

     info.wall_dt_limit   = dt_bound_wall_host;
     info.wall_rate_val = peak_wall_rate;

     if (l_acoustic_inner_diag) {
         dt_bound_vertical_acoustic_inv = ReduceMax(S_new, cell_vel_xyz, z_node_mf, 0,
         [=] AMREX_GPU_HOST_DEVICE (Box const& b,
                                    Array4<Real const> const& s,
                                    Array4<Real const> const& u,
                                    Array4<Real const> const& z_node_heights) -> Real
         {
             Real new_acoustic_rate = -sentinel_large_value;
             amrex::Loop(b, [=,&new_acoustic_rate] (int i, int j, int k) noexcept
             {
                 {
                     const Real rho      = s(i, j, k, ConsDensity_comp);
                     const Real masstheta = s(i, j, k, RhoPotTemp_comp);

                     Real pressure = getPressureFromRhoTheta(masstheta);
                     Real c = std::sqrt(Gamma * pressure / rho);

                     Real h_zeta  = Evaluate_Metric_zeta_AtCellCenter(i,j,k,dxinv,z_node_heights);
                     Real inv_dz_local = dxinv[2] / h_zeta;

                     new_acoustic_rate = amrex::max((amrex::Math::abs(u(i,j,k,2)) + c) * inv_dz_local, new_acoustic_rate);
                 }
             });
             return new_acoustic_rate;
         });

         dt_bound_vertical_advect_inv = ReduceMax(cell_vel_xyz, z_node_mf, 0,
         [=] AMREX_GPU_HOST_DEVICE (Box const& b,
                                    Array4<Real const> const& u,
                                    Array4<Real const> const& z_node_heights) -> Real
         {
             Real new_advect_rate = -sentinel_large_value;
             amrex::Loop(b, [=,&new_advect_rate] (int i, int j, int k) noexcept
             {
                 Real h_zeta  = Evaluate_Metric_zeta_AtCellCenter(i,j,k,dxinv,z_node_heights);
                 Real inv_dz_local = dxinv[2] / h_zeta;
                 new_advect_rate = amrex::max((amrex::Math::abs(u(i,j,k,2))) * inv_dz_local, new_advect_rate);
             });
             return new_advect_rate;
         });

         ParallelDescriptor::ReduceRealMax(dt_bound_vertical_acoustic_inv);
         ParallelDescriptor::ReduceRealMax(dt_bound_vertical_advect_inv);
     }

     if (verbose) {
         if (pinned_dt[level] <= zero) {
             const Real map_scale_x_max = mapfac[level][MapFactorField::m_x]->max(0);
             const Real map_scale_y_max = mapfac[level][MapFactorField::m_y]->max(0);
             Print() << "Using cfl = " << cfl << " and dx/dy/min_vert_spacing = " <<
               one/(map_scale_x_max*dxinv[0]) << " " << one/(map_scale_y_max*dxinv[1]) << " " << min_vert_spacing[level] << std::endl;
             Print() << "Compressible dt at level " << level << ":  "
                     << timestep_est_comp_T << " (terrain aware)  "
                     << dt_bound_acoustic_N << " (terrain unaware)" << std::endl;
             if (dt_bound_advect_inv_T > 0.0_rt) {
                 Print() << "BaseDensityWeighted   dt at level " << level << ":  "
                         << dt_bound_advect_T << " (terrain aware)  "
                         << dt_bound_advect_N << " (terrain unaware)" << std::endl;
             } else {
                 Print() << "BaseDensityWeighted dt at level " << level << ": undefined " << std::endl;
             }
         }

         if (pinned_dt[level] > zero) {
             Print() << "Based on cfl of one " << std::endl;
             Print() << "Compressible dt at level " << level << " would be:  "
                     << timestep_est_comp_T/cfl << " (terrain aware)  "
                     << dt_bound_acoustic_N/cfl << " (terrain unaware)" << std::endl;
             if (dt_bound_advect_inv_T > zero) {
                 Print() << "BaseDensityWeighted    dt at level " << level << " would be:  "
                         << dt_bound_advect_T/cfl << " (terrain aware)  "
                         << dt_bound_advect_N/cfl << " (terrain unaware)" << std::endl;
             } else {
                 Print() << "BaseDensityWeighted    dt at level " << level << " would be undefined " << std::endl;
             }
             Print() << "Fixed dt at level " << level << "       is:  " << pinned_dt[level] << std::endl;
             if (pinned_fast_dt[level] > zero) {
                 Print() << "Fixed fast dt at level " << level << "       is:  " << pinned_fast_dt[level] << std::endl;
             }
         }
     }

     info.timestep_est_acoustic = timestep_est_comp_T;
     DeriveSubcycleFactor(level, timestep_est_comp_T, fast_substep_ratio);

     if (l_acoustic_inner_diag) {
         double dt_for_report = (pinned_dt[level] > zero) ? pinned_dt[level] : static_cast<double>(timestep_est_comp_T);
         int  ns      = (pinned_mri_dt_ratio > zero) ? pinned_mri_dt_ratio : fast_substep_ratio;

         Print() << "effective horiz,vert acoustic CFL with " << ns << " substeps : "
            << (dt_for_report / ns) * dt_bound_acoustic_inv_T << " "
            << (dt_for_report / ns) * dt_bound_vertical_acoustic_inv << std::endl;

         Print() << "effective vert advective CFL : "
            << dt_for_report * dt_bound_vertical_advect_inv << std::endl;
     }

     if (pinned_dt[level] > zero) {
         return pinned_dt[level];
     } else {
         if (l_reduced_compr) {

            dt_bound_advect_T = std::min(dt_bound_advect_T, dt_max);

            if (istep[level] == 0) {
                return std::min(initial_max_timestep, dt_bound_advect_T);
            } else {
                return dt_bound_advect_T;
            }


         } else {
             return timestep_est_comp_T;
         }
     }
}

void
ATMSIM::DeriveSubcycleFactor (int level, double timestep_est_comp_T, long& fast_substep_ratio) const
{
    if (solveConfig.stepping_scheme[level] == IntegratorKind::Split_Implicit) {
        if (pinned_dt[level] > zero && pinned_fast_dt[level] > zero) {
            fast_substep_ratio = static_cast<long>( pinned_dt[level] / pinned_fast_dt[level] );
            if (fast_substep_ratio < 1) {
                Abort("Invalid pinned_fast_dt: must be <= pinned_dt so mri_dt_ratio >= 1");
            }
        } else if (pinned_dt[level] > zero) {
            const double inner_step_dt_max = static_cast<double>(timestep_est_comp_T * (third/cfl) * sub_cfl_frac);
            auto check_inner_step_value = [&] (const char* what, double value)
            {
                std::ostringstream message;
                message.precision(17);
                message << "DeriveSubcycleFactor: cannot form the acoustic substep ratio at level "
                        << level << ": " << what << " = " << value
                        << " (pinned_dt=" << pinned_dt[level]
                        << ", timestep_est_comp_T=" << timestep_est_comp_T
                        << ", cfl=" << cfl << ", substepping_cfl=" << sub_cfl_frac << ")."
                        << " The compressible time-step estimate came back zero or"
                           " non-finite, so the state this level was handed is not usable.";
                Abort(message.str());
            };

            if (std::isnan(inner_step_dt_max) || (inner_step_dt_max <= 0.0)) {
                check_inner_step_value("inner_step_dt_max", inner_step_dt_max);
            }
            const double inner_step_count = std::max(std::ceil(pinned_dt[level]/inner_step_dt_max), double(4.0));
            if (!std::isfinite(inner_step_count) || (inner_step_count > 1.0e9)) {
                check_inner_step_value("mri_dt_ratio", inner_step_count);
            }
            fast_substep_ratio = static_cast<long>(inner_step_count);
        } else {
            const double inner_step_count = std::max(std::ceil((cfl/third)/sub_cfl_frac), Real(4.0));
            fast_substep_ratio = static_cast<long>(inner_step_count);
        }

        if (solveConfig.force_stage1_single_cycle) {
            if ( fast_substep_ratio%2 != 0) fast_substep_ratio += 1;
        } else {
            if ( fast_substep_ratio%6 != 0) {
                Print() << "mri_dt_ratio = " << fast_substep_ratio
                        << " not divisible by 6 for N/3 substeps in stage 1" << std::endl;
                fast_substep_ratio = static_cast<int>(std::ceil(fast_substep_ratio/Real(6.0)) * 6);
            }
        }

        if (verbose) {
            Print() << "smallest even ratio is: " << fast_substep_ratio << std::endl;
        }
    }
}

bool
ATMSIM::VerifyFixedDtCourantLimit (const Vector<double>& courant_rate, int lev_min, bool regrid_just_done)
{
    pinned_dt_check_grids.resize(finest_level+1);
    pinned_dt_cfl_warned.resize(finest_level+1, 0);
    const double limit = Courant_Bound_From_Cfl(static_cast<double>(cfl));

    double scale = 1.0;
    int limiting_level = lev_min;
    for (int lev = lev_min; lev <= finest_level; ++lev) {
        if (Same_Box_Layout(pinned_dt_check_grids[lev], grids[lev])) { continue; }
        pinned_dt_check_grids[lev] = grids[lev];
        pinned_dt_cfl_warned[lev] = 0;
        if (!pinned_dt_cfl_limit) { continue; }
        const double s = Courant_Shrink_Factor(pinned_dt[lev], courant_rate[lev], static_cast<double>(cfl));
        if (s < scale) { scale = s; limiting_level = lev; }
    }

    const bool lowered = (scale < 1.0);
    if (lowered) {
        const double dt_prescale  = pinned_dt[0];
        const double cfl_number = pinned_dt[limiting_level] * courant_rate[limiting_level];
        for (int lev = 0; lev <= max_level; ++lev) {
            pinned_dt[lev] *= scale;
            if (pinned_fast_dt[lev] > zero) { pinned_fast_dt[lev] *= scale; }
        }
        Print() << "Fixed dt at level 0 = " << dt_prescale << " exceeds the CFL limit min(sim.cfl, 0.8) = " << limit
                << " (Courant number " << cfl_number << " at level " << limiting_level
                << (regrid_just_done ? " after a regrid" : "")
                << "); lowering the fixed dt on all levels, to " << pinned_dt[0]
                << " at level 0 (Courant number " << limit << ")"
                << (regrid_just_done ? " from the next coarse step; the coarse step under way keeps the old dt" : "")
                << "; set sim.pinned_dt_cfl_limit = false to keep sim.pinned_dt" << std::endl;
    }

    for (int lev = lev_min; lev <= finest_level; ++lev) {
        if (pinned_dt_cfl_warned[lev]) { continue; }
        if (pinned_dt[lev] * courant_rate[lev] > 1.1 * limit) {
            pinned_dt_cfl_warned[lev] = 1;
            Print() << "WARNING: fixed dt at level " << lev << " = " << pinned_dt[lev]
                    << " exceeds the CFL limit min(sim.cfl, 0.8) = " << limit << " (Courant number "
                    << pinned_dt[lev] * courant_rate[lev] << "); "
                    << (pinned_dt_cfl_limit ? "the fixed dt is checked only when the grids change"
                                           : "sim.pinned_dt_cfl_limit = false keeps it")
                    << std::endl;
        }
    }

    return lowered;
}

void
ATMSIM::VerifyFixedDtCourantLimitAfterRegrid (int lev)
{
    if (pinned_dt[0] <= zero) { return; }
    pinned_dt_check_grids.resize(finest_level+1);
    Vector<double> courant_rate(finest_level+1, 0.0);
    for (int k = lev+1; k <= finest_level; ++k) {
        if (Same_Box_Layout(pinned_dt_check_grids[k], grids[k])) { continue; }
        long fast_substep_ratio = 0;
        TimeStepEstimate info;
        estTimeStep(k, fast_substep_ratio, info, nullptr, true);
        courant_rate[k] = info.courant_rate;
    }
    VerifyFixedDtCourantLimit(courant_rate, lev+1, true);
}

void
ATMSIM::VerifyFixedDtBounds (int lev, const TimeStepEstimate& info) const
{
    if (info.sbm_outflow_rate > Real(0.0)) {
        double sbm_donor_dt_limit = std::numeric_limits<double>::infinity();
        if (atmsim_ancillary::FixedDtExceedsDonorLimit(
                static_cast<double>(pinned_dt[lev]), info.sbm_outflow_rate, sbm_donor_dt_limit)) {
            std::ostringstream message;
            message.precision(17);
            message << (info.sbm_mix_active
                            ? "SBM fixed timestep exceeds the combined advection-diffusion "
                              "positivity limit: pinned_dt="
                            : "SBM M3 fixed timestep exceeds upwind_value positivity "
                              "limit: pinned_dt=")
                    << pinned_dt[lev]
                    << " donor_dt_cap=" << sbm_donor_dt_limit
                    << " peak_out_rate=" << info.sbm_outflow_rate;
            Abort(message.str());
        }
    }

    atmsim_cloud_chamber_wall_dt_guard::check_fixed_dt_limit(
        lev, static_cast<double>(pinned_dt[lev]), info.wall_dt_limit, info.wall_rate_val);
}
