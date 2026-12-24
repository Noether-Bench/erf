#include "ATMSIM.H"
#include "ATMSIM_Utils.H"
#include "ATMSIM_SolverUtils.H"
#include <AMReX_MLMG.H>
#include <AMReX_MLPoisson.H>

using namespace amrex;

bool
has_dirichlet_bc (Array<LinOpBCType,AMREX_SPACEDIM> bcs)
{
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        if (bcs[dir] == LinOpBCType::Dirichlet) return true;
    }
    return false;
}

void ATMSIM::project_velocity_thin_body (int lev, double proj_time_step, Vector<MultiFab>& vmf)
{
    BL_PROFILE("ATMSIM::project_velocity_thin_body()");
    Real step_size = static_cast<Real>(proj_time_step);
    AMREX_ALWAYS_ASSERT(solveConfig.grid_kind == MeshType::UniformSpacing);
    if (any_mapfac_not_unity(lev)) {
        amrex::Abort("The thin-body projection does not support map factors other than one");
    }

    Vector<BoxArray>            scratch_boxarrays;   scratch_boxarrays.push_back(vmf[Vars::cons].boxArray());
    Vector<DistributionMapping> scratch_dmaps;   scratch_dmaps.push_back(vmf[Vars::cons].DistributionMap());
    Vector<Geometry>          scratch_geoms; scratch_geoms.push_back(geom[lev]);

    LPInfo info;
    std::unique_ptr<MLPoisson> poisson_linop;
    {
        poisson_linop = std::make_unique<MLPoisson>(scratch_geoms, scratch_boxarrays, scratch_dmaps, info);
    }

    auto bclo = build_lo_poisson_bc(geom[lev],side_bc_kind);
    auto bchi = build_hi_poisson_bc(geom[lev],side_bc_kind);

    bool needs_rhs_shift = (has_dirichlet_bc(bclo) || has_dirichlet_bc(bchi)) ? false : true;
    poisson_linop->setDomainBC(bclo, bchi);

    if (lev > 0) {
        poisson_linop->setCoarseFineBC(nullptr, ref_ratio[lev-1], LinOpBCType::Neumann);
    }

    poisson_linop->setLevelBC(0, nullptr);

    Vector<MultiFab> rhs;
    Vector<MultiFab> phi;
    Vector<Array<MultiFab,AMREX_SPACEDIM> > fluxes;
    Vector<Array<MultiFab,AMREX_SPACEDIM> > flux_correction;
    Vector<Array<MultiFab,AMREX_SPACEDIM> > trial_velocity_faces;

    Array<MultiFab const*, AMREX_SPACEDIM> u;

    rhs.resize(1);
    phi.resize(1);
    fluxes.resize(1);
    flux_correction.resize(1);
    trial_velocity_faces.resize(1);

    rhs[0].define(scratch_boxarrays[0], scratch_dmaps[0], 1, 0);
    phi[0].define(scratch_boxarrays[0], scratch_dmaps[0], 1, 0);
    rhs[0].setVal(0.0);
    phi[0].setVal(0.0);

    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
             fluxes[0][idim].define(convert(scratch_boxarrays[0], IntVect::TheDimensionVector(idim)), scratch_dmaps[0], 1, 0);
        trial_velocity_faces[0][idim].define(convert(scratch_boxarrays[0], IntVect::TheDimensionVector(idim)), scratch_dmaps[0], 1, 0);

             flux_correction[0][idim].define(convert(scratch_boxarrays[0], IntVect::TheDimensionVector(idim)), scratch_dmaps[0], 1, 0);
             flux_correction[0][idim].setVal(0.0);
    }


    for (int itp = 0; itp < solveConfig.corr_passes; ++itp)
    {
        for (int idim = 0; idim < 3; ++idim) {
            MultiFab::Copy(trial_velocity_faces[0][idim], flux_correction[0][idim], 0, 0, 1, 0);
            trial_velocity_faces[0][idim].mult(-step_size,0,1,0);
        }
        MultiFab::Add(trial_velocity_faces[0][0], vmf[Vars::xvel], 0, 0, 1, 0);
        MultiFab::Add(trial_velocity_faces[0][1], vmf[Vars::yvel], 0, 0, 1, 0);
        MultiFab::Add(trial_velocity_faces[0][2], vmf[Vars::zvel], 0, 0, 1, 0);

        u[0] = &(trial_velocity_faces[0][0]);
        u[1] = &(trial_velocity_faces[0][1]);
        u[2] = &(trial_velocity_faces[0][2]);
        computeDivergence(rhs[0], u, scratch_geoms[0]);


        if (needs_rhs_shift) {
            bool local = false;
            Real offset = densWeightedSumMF(lev,rhs[0],0,*jacobian_cc[lev],*mapfac[lev][MapFactorField::m_x],*mapfac[lev][MapFactorField::m_y],false,local);
            rhs[0].plus(-offset, 0, 1);
        }

        phi[0].setVal(0.0);

        MLMG mlmg(*poisson_linop);
        int max_iter = 100;
        mlmg.setMaxIter(max_iter);

        mlmg.setVerbose(mg_verbose);

        mlmg.solve(GetVecOfPtrs(phi),
                   GetVecOfConstPtrs(rhs),
                   solveConfig.elliptic_rel_tol,
                   solveConfig.elliptic_abs_tol);

        mlmg.getFluxes(GetVecOfArrOfPtrs(fluxes));

        if (shell_xforce_mf[lev]) {
            MultiFab::Copy(   flux_correction[0][0], fluxes[0][0], 0, 0, 1, 0);
            ApplyComplementMask(flux_correction[0][0], *xflux_mask_mf[lev]);
        }
        if (shell_yforce_mf[lev]) {
            MultiFab::Copy(   flux_correction[0][1], fluxes[0][1], 0, 0, 1, 0);
            ApplyComplementMask(flux_correction[0][1], *yflux_mask_mf[lev]);
        }
        if (shell_zforce_mf[lev]) {
            MultiFab::Copy(   flux_correction[0][2], fluxes[0][2], 0, 0, 1, 0);
            ApplyComplementMask(flux_correction[0][2], *zflux_mask_mf[lev]);
        }


        MultiFab::Saxpy(pp_incr[lev], one/step_size, phi[0],0,0,1,0);

        MultiFab::Saxpy(pressure_grad[lev][PressureGradIds::gpx],-one/step_size,fluxes[0][0],0,0,1,0);
        MultiFab::Saxpy(pressure_grad[lev][PressureGradIds::gpy],-one/step_size,fluxes[0][1],0,0,1,0);
        MultiFab::Saxpy(pressure_grad[lev][PressureGradIds::gpz],-one/step_size,fluxes[0][2],0,0,1,0);

        Real beta = one;
        MultiFab::Saxpy(vmf[Vars::xvel], beta, fluxes[0][0], 0, 0, 1, 0);
        MultiFab::Saxpy(vmf[Vars::yvel], beta, fluxes[0][1], 0, 0, 1, 0);
        MultiFab::Saxpy(vmf[Vars::zvel], beta, fluxes[0][2], 0, 0, 1, 0);
        if (shell_xforce_mf[lev]) {
            MultiplyByMask(vmf[Vars::xvel], *xflux_mask_mf[lev]);
        }
        if (shell_yforce_mf[lev]) {
            MultiplyByMask(vmf[Vars::yvel], *yflux_mask_mf[lev]);
        }
        if (shell_zforce_mf[lev]) {
            MultiplyByMask(vmf[Vars::zvel], *zflux_mask_mf[lev]);
        }
    }

    pressure_grad[lev][PressureGradIds::gpx].FillBoundary(scratch_geoms[0].periodicity());
    pressure_grad[lev][PressureGradIds::gpy].FillBoundary(scratch_geoms[0].periodicity());
    pressure_grad[lev][PressureGradIds::gpz].FillBoundary(scratch_geoms[0].periodicity());


}
