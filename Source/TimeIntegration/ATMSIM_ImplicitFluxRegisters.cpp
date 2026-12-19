#include <ATMSIM.H>
#include <AtmSim_Diffusion.H>
#include <ATMSIM_Integrator_slow_headers.H>

using namespace amrex;

void
ATMSIM::AccumulateImplicitVerticalFluxes (int level, int nrk, Real slow_stage_dt,
                                           const MultiFab& cons,
                                           const Vector<int>& comps,
                                           YAFluxRegister* fr_as_crse,
                                           YAFluxRegister* fr_as_fine)
{
    if (!IsFluxRegisterStage(nrk, level, finest_level, solveConfig) || comps.empty() ||
        solveConfig.terrain_mode == TerrainKind::EB)
    {
        return;
    }
    if (fr_as_crse == nullptr && fr_as_fine == nullptr) { return; }

    BL_PROFILE("AccumulateImplicitVerticalFluxes()");

    const Geometry& fine_geom = geom[level];

    const Real l_stage_frac = solveConfig.vert_implicit_factor[level][nrk];
    const Real step_size  = FluxRegisterStageWeight(nrk, level, finest_level, solveConfig) * slow_stage_dt;
    const bool l_is_stretched = (solveConfig.grid_kind == MeshType::GradedSpacing);
    const bool uses_fitted_terrain = (solveConfig.grid_kind != MeshType::UniformSpacing);
    const bool l_metric_terms_implicit = solveConfig.implicit_terrain_coupling &&
                                   uses_fitted_terrain;
    const bool turbulence_on = solveConfig.turbSettings[level].use_eddy_diffusivity;
    const MultiFab* turbDiffusivity = turbDiffusivity_lev[level].get();
    const Real* dx_len = fine_geom.CellSize();
    const GpuArray<Real, AMREX_SPACEDIM> l_inv_cell_size = fine_geom.InvCellSizeArray();

    const int l_comp_count = static_cast<int>(comps.size());

    for (MFIter mfi(cons, false); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.validbox();

        FArrayBox fx(surroundingNodes(bx,0), l_comp_count, The_Async_Arena());
        FArrayBox fy(surroundingNodes(bx,1), l_comp_count, The_Async_Arena());
        FArrayBox fz(surroundingNodes(bx,2), l_comp_count, The_Async_Arena());
        fx.setVal<RunOn::Device>(zero);
        fy.setVal<RunOn::Device>(zero);

        const Array4<const Real>& cell_values = cons.const_array(mfi);
        const Array4<const Real>& visc_turb   = turbulence_on ? turbDiffusivity->const_array(mfi)
                                                     : Array4<const Real>{};
        const Array4<const Real>& mf_scale_x = mapfac[level][MapFactorField::m_x]->const_array(mfi);
        const Array4<const Real>& mf_scale_y = mapfac[level][MapFactorField::m_y]->const_array(mfi);

        for (int m = 0; m < l_comp_count; ++m) {
            const int c = comps[m];
            const Array4<Real> fz_arr(fz.array(), m, 1);
            if (l_is_stretched) {
                ComputeImplicitRefluxFlux_S(bx, fine_geom.Domain(), level, c, l_stage_frac, cell_values,
                                                stretch_dz_dev[level], visc_turb, solveConfig,
                                                mf_scale_x, mf_scale_y, fz_arr);
            } else if (uses_fitted_terrain) {
                ComputeImplicitRefluxFlux_T(bx, fine_geom.Domain(), level, c, l_stage_frac, cell_values,
                                                z_phys_nd[level]->const_array(mfi), l_inv_cell_size, visc_turb,
                                                solveConfig, mf_scale_x, mf_scale_y, l_metric_terms_implicit,
                                                fz_arr);
            } else {
                ComputeImplicitRefluxFlux_N(bx, fine_geom.Domain(), level, c, l_stage_frac, cell_values,
                                                l_inv_cell_size, visc_turb, solveConfig, mf_scale_x, mf_scale_y,
                                                fz_arr);
            }
        }

        for (int m = 0; m < l_comp_count; ) {
            int len = 1;
            while (m + len < l_comp_count && comps[m+len] == comps[m] + len) {
                ++len;
            }
            if (fr_as_crse) {
                fr_as_crse->CrseAdd(mfi, {{AMREX_D_DECL(&fx, &fy, &fz)}}, dx_len, step_size,
                                    m, comps[m], len, RunOn::Device);
            }
            if (fr_as_fine) {
                fr_as_fine->FineAdd(mfi, {{AMREX_D_DECL(&fx, &fy, &fz)}}, dx_len, step_size,
                                    m, comps[m], len, RunOn::Device);
            }
            m += len;
        }
    }
}
