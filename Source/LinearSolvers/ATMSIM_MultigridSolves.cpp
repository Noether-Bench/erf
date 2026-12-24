#include "ATMSIM.H"
#include "ATMSIM_Utils.H"
#include "ATMSIM_SolverUtils.H"
#include <AMReX_MLABecLaplacian.H>
#include <AMReX_MLMG.H>
#include <AMReX_MLPoisson.H>
#include <limits>
#include <memory>
#include <string>
#include <AMReX_GMRES_MLMG.H>
#include <AMReX_MLTerrainPoisson.H>
#include "ATMSIM_EMBBOUND.H"
#include <AMReX_MLEBABecLap.H>

using namespace amrex;

namespace {

class AnisoPoissonOp : public MLPoisson {
public:
    AnisoPoissonOp (const Vector<Geometry>& a_geom, const Vector<BoxArray>& a_grids,
                    const Vector<DistributionMapping>& a_dmap, const LPInfo& a_info)
    {
        mg_independent_coarsening = true;
        define(a_geom, a_grids, a_dmap, a_info);
    }
};

class AnisoBecOp : public MLABecLaplacian {
public:
    AnisoBecOp (const Vector<Geometry>& a_geom, const Vector<BoxArray>& a_grids,
                          const Vector<DistributionMapping>& a_dmap, const LPInfo& a_info)
    {
        mg_independent_coarsening = true;
        define(a_geom, a_grids, a_dmap, a_info);
    }
};

bool
has_aniso_cells (const Geometry& geom, const LPInfo& info)
{
    const Real* dx = geom.CellSize();
    Real hmin = std::numeric_limits<Real>::max();
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        if (idim != info.hidden_direction) { hmin = std::min(hmin, dx[idim]); }
    }
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        if (idim != info.hidden_direction && dx[idim] >= Real(1.5)*hmin) { return true; }
    }
    return false;
}

int
coarsen_limit_aniso (const Geometry& geom, const BoxArray& grids, const LPInfo& info)
{
    const int hidden = info.hidden_direction;
    const Real* dx = geom.CellSize();
    const Box& domain = geom.Domain();
    IntVect rr(1);
    int nlev = 0;
    for (int lev = 0; lev < info.max_coarsening_level; ++lev) {
        Real dx_min_all = std::numeric_limits<Real>::max();
        Real dx_coarsen_min = std::numeric_limits<Real>::max();
        IntVect coarsen_flags(0);
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
            if (idim == hidden) { continue; }
            const Real h = dx[idim]*Real(rr[idim]);
            IntVect rr2 = rr; rr2[idim] *= 2;
            IntVect min_width(0); min_width[idim] = 2;
            coarsen_flags[idim] = (domain.coarsenable(rr2, min_width) &&
                                 grids.coarsenable(rr2, min_width)) ? 1 : 0;
            dx_min_all = std::min(dx_min_all, h);
            if (coarsen_flags[idim]) { dx_coarsen_min = std::min(dx_coarsen_min, h); }
        }
        if (dx_coarsen_min == std::numeric_limits<Real>::max() || dx_min_all*Real(1.5) <= dx_coarsen_min) { break; }
        IntVect rr_level(1);
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
            if (coarsen_flags[idim] && dx[idim]*Real(rr[idim]) < Real(1.5)*dx_coarsen_min) { rr_level[idim] = 2; }
        }
        rr *= rr_level;
        ++nlev;
    }
    return nlev;
}

}

void
solve_multigrid (int lev, Vector<MultiFab>& rhs, Vector<MultiFab>& phi,
                 Vector<Array<MultiFab,AMREX_SPACEDIM>>& fluxes,
                 const Geometry& geom, const Vector<IntVect>& ref_ratio,
                 Array<std::string,2*AMREX_SPACEDIM> side_bc_kind,
                 int mg_verbose, Real reltol, Real abstol)
{
    BL_PROFILE("ATMSIM::solve_multigrid()");

    auto const dom_lo = lbound(geom.Domain());
    auto const dom_hi = ubound(geom.Domain());

    LPInfo info;
    if (dom_lo.x == dom_hi.x) {
        info.setHiddenDirection(0);
    } else if (dom_lo.y == dom_hi.y) {
        info.setHiddenDirection(1);
    }

    const bool aniso = has_aniso_cells(geom, info);
    if (aniso) {
        info.setMaxCoarseningLevel(coarsen_limit_aniso(geom, rhs[0].boxArray(), info));
    }

    Vector<BoxArray>            scratch_boxarrays;   scratch_boxarrays.push_back(rhs[0].boxArray());
    Vector<DistributionMapping> scratch_dmaps;   scratch_dmaps.push_back(rhs[0].DistributionMap());
    Vector<Geometry>          scratch_geoms; scratch_geoms.push_back(geom);

    auto bclo = build_lo_poisson_bc(geom,side_bc_kind);
    auto bchi = build_hi_poisson_bc(geom,side_bc_kind);



    std::unique_ptr<MLPoisson> poisson_owner = aniso
        ? std::make_unique<AnisoPoissonOp>(scratch_geoms, scratch_boxarrays, scratch_dmaps, info)
        : std::make_unique<MLPoisson>(scratch_geoms, scratch_boxarrays, scratch_dmaps, info);
    MLPoisson& mlpoisson = *poisson_owner;
    mlpoisson.setDomainBC(bclo, bchi);
    if (lev > 0) {
        mlpoisson.setCoarseFineBC(nullptr, ref_ratio[lev-1], LinOpBCType::Neumann);
    }
    mlpoisson.setLevelBC(0, nullptr);

    mlpoisson.setMaxOrder(2);

    MLMG mlmg(mlpoisson);
    int max_iter = 100;
    mlmg.setMaxIter(max_iter);

    mlmg.setVerbose(mg_verbose);
    mlmg.setBottomVerbose(0);

    mlmg.solve(GetVecOfPtrs(phi),
               GetVecOfConstPtrs(rhs),
               reltol, abstol);
    mlmg.getFluxes(GetVecOfArrOfPtrs(fluxes));

}

void
ATMSIM::solve_flat_mlmg (int lev, const Box& subdomain, MultiFab& rhs, MultiFab& phi,
                           Array<MultiFab,AMREX_SPACEDIM>& fluxes,
                           const MultiFab& xarea_sub, const MultiFab& yarea_sub, const MultiFab& zarea_sub,
                           const MultiFab& jacobian_det_sub, const MultiFab& znd_sub_mf)
{
    BL_PROFILE("ATMSIM::solve_flat_mlmg()");

    AMREX_ALWAYS_ASSERT(solveConfig.grid_kind != MeshType::VaryingSpacing);

    const Geometry& lev_geom = Geom(lev);
    const Box& domain = lev_geom.Domain();
    const BoxArray& ba = rhs.boxArray();
    const DistributionMapping& dm = rhs.DistributionMap();

    LPInfo info;
    if (domain.length(0) == 1 && lev_geom.isPeriodic(0)) {
        info.setHiddenDirection(0);
    } else if (domain.length(1) == 1 && lev_geom.isPeriodic(1)) {
        info.setHiddenDirection(1);
    }
    const bool aniso = has_aniso_cells(lev_geom, info);
    if (aniso) {
        info.setMaxCoarseningLevel(coarsen_limit_aniso(lev_geom, ba, info));
    }

    Array<MultiFab,AMREX_SPACEDIM> bcoef;
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        bcoef[idim].define(convert(ba, IntVect::TheDimensionVector(idim)), dm, 1, 0);
    }
    MultiFab::Copy(bcoef[0], xarea_sub, 0, 0, 1, 0);
    MultiFab::Copy(bcoef[1], yarea_sub, 0, 0, 1, 0);
    if (info.hasHiddenDimension()) {
        bcoef[info.hidden_direction].setVal(Real(0.0));
    }
    const Real dz = lev_geom.CellSize(2);
    for (MFIter mfi(bcoef[2]); mfi.isValid(); ++mfi) {
        const Array4<Real      >& bz  = bcoef[2].array(mfi);
        const Array4<Real const>& az_ = zarea_sub.const_array(mfi);
        const Array4<Real const>& zp  = znd_sub_mf.const_array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const Real dzc = Real(0.125) * ( (zp(i,j,k+1) + zp(i+1,j,k+1) + zp(i,j+1,k+1) + zp(i+1,j+1,k+1))
                                            -(zp(i,j,k-1) + zp(i+1,j,k-1) + zp(i,j+1,k-1) + zp(i+1,j+1,k-1)) );
            bz(i,j,k) = az_(i,j,k) * dz / dzc;
        });
    }

    MultiFab rhs_jac_scaled(ba, dm, 1, 0);
    MultiFab::Copy(rhs_jac_scaled, rhs, 0, 0, 1, 0);
    MultiFab::Multiply(rhs_jac_scaled, jacobian_det_sub, 0, 0, 1, 0);
    rhs_jac_scaled.mult(Real(-1.0));

    Vector<Geometry>            scratch_geoms; scratch_geoms.push_back(lev_geom);
    Vector<BoxArray>            scratch_boxarrays;   scratch_boxarrays.push_back(ba);
    Vector<DistributionMapping> scratch_dmaps;   scratch_dmaps.push_back(dm);

    std::unique_ptr<MLABecLaplacian> bec_owner = aniso
        ? std::make_unique<AnisoBecOp>(scratch_geoms, scratch_boxarrays, scratch_dmaps, info)
        : std::make_unique<MLABecLaplacian>(scratch_geoms, scratch_boxarrays, scratch_dmaps, info);
    MLABecLaplacian& mlabec = *bec_owner;
    mlabec.setDomainBC(build_lo_poisson_bc(lev_geom, side_bc_kind),
                       build_hi_poisson_bc(lev_geom, side_bc_kind));
    if (lev > 0) {
        mlabec.setCoarseFineBC(nullptr, ref_ratio[lev-1], LinOpBCType::Neumann);
    }
    mlabec.setLevelBC(0, nullptr);
    mlabec.setMaxOrder(2);
    mlabec.setScalars(Real(0.0), Real(1.0));
    mlabec.setBCoeffs(0, GetArrOfConstPtrs(bcoef));

    MLMG mlmg(mlabec);
    mlmg.setMaxIter(100);
    mlmg.setVerbose(mg_verbose);
    mlmg.setBottomVerbose(0);

    mlmg.solve({&phi}, {&rhs_jac_scaled}, solveConfig.elliptic_rel_tol, solveConfig.elliptic_abs_tol);
    mlmg.getFluxes({GetArrOfPtrs(fluxes)});

    const Array<MultiFab const*,AMREX_SPACEDIM> area{&xarea_sub, &yarea_sub, &zarea_sub};
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        if (idim == info.hidden_direction) {
            fluxes[idim].setVal(Real(0.0));
        } else {
            MultiFab::Divide(fluxes[idim], *area[idim], 0, 0, 1, 0);
        }
    }

    ApplyPhiBoundary(lev, phi, subdomain);
}

void
ATMSIM::solve_if_mlmg (int lev, Vector<MultiFab>& rhs, Vector<MultiFab>& phi,
                         Vector<Array<MultiFab,AMREX_SPACEDIM>>& fluxes,
                         Array<MultiFab const*,AMREX_SPACEDIM> const& sigma)
{
    BL_PROFILE("ATMSIM::solve_if_mlmg()");

    const Geometry& lev_geom = Geom(lev);
    auto const dom_lo = lbound(lev_geom.Domain());
    auto const dom_hi = ubound(lev_geom.Domain());
    const BoxArray& ba = rhs[0].boxArray();
    const DistributionMapping& dm = rhs[0].DistributionMap();

    LPInfo info;
    if (dom_lo.x == dom_hi.x) {
        info.setHiddenDirection(0);
    } else if (dom_lo.y == dom_hi.y) {
        info.setHiddenDirection(1);
    }

    const bool aniso = has_aniso_cells(lev_geom, info);
    if (aniso) {
        info.setMaxCoarseningLevel(coarsen_limit_aniso(lev_geom, ba, info));
    }

    Vector<BoxArray>            scratch_boxarrays;   scratch_boxarrays.push_back(ba);
    Vector<DistributionMapping> scratch_dmaps;   scratch_dmaps.push_back(dm);
    Vector<Geometry>            scratch_geoms; scratch_geoms.push_back(lev_geom);

    std::unique_ptr<MLABecLaplacian> linop_owner = aniso
        ? std::make_unique<AnisoBecOp>(scratch_geoms, scratch_boxarrays, scratch_dmaps, info)
        : std::make_unique<MLABecLaplacian>(scratch_geoms, scratch_boxarrays, scratch_dmaps, info);
    MLABecLaplacian& linop = *linop_owner;
    linop.setMaxOrder(2);
    linop.setDomainBC(build_lo_poisson_bc(lev_geom, side_bc_kind),
                      build_hi_poisson_bc(lev_geom, side_bc_kind));
    if (lev > 0) {
        linop.setCoarseFineBC(nullptr, ref_ratio[lev-1], LinOpBCType::Neumann);
    }
    linop.setLevelBC(0, nullptr);

    linop.setScalars(Real(0.0), Real(1.0));
    Array<MultiFab,AMREX_SPACEDIM> bcoef;
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        bcoef[idim].define(sigma[idim]->boxArray(), sigma[idim]->DistributionMap(), 1, 0);
        MultiFab::Copy(bcoef[idim], *sigma[idim], 0, 0, 1, 0);
    }
    if (info.hasHiddenDimension()) {
        bcoef[info.hidden_direction].setVal(Real(0.0));
    }
    linop.setBCoeffs(0, GetArrOfConstPtrs(bcoef));

    MultiFab rhs_jac_scaled(ba, dm, 1, 0);
    MultiFab::Copy(rhs_jac_scaled, rhs[0], 0, 0, 1, 0);
    rhs_jac_scaled.mult(Real(-1.0));

    MLMG mlmg(linop);
    mlmg.setMaxIter(100);
    mlmg.setVerbose(mg_verbose);
    mlmg.setBottomVerbose(0);
    mlmg.setBottomToleranceAbs(Real(1.e-4) * solveConfig.elliptic_abs_tol);

    mlmg.setThrowException(true);
    try {
        mlmg.solve({&phi[0]}, {&rhs_jac_scaled},
                   solveConfig.elliptic_rel_tol, solveConfig.elliptic_abs_tol);
    } catch (MLMG::error const& err) {
        amrex::Abort(std::string("sim.immersed_implicit_projection, multigrid at level ") + std::to_string(lev)
                     + ": " + err.what() + "  Loosen sim.elliptic_rel_tol / sim.elliptic_abs_tol.");
    }

    mlmg.getGradSolution({GetArrOfPtrs(fluxes[0])});
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        if (idim == info.hidden_direction) {
            fluxes[0][idim].setVal(Real(0.0));
        } else {
            fluxes[0][idim].mult(Real(-1.0));
        }
    }
}

void ATMSIM::solve_terrain_system (int lev, const Box& subdomain, MultiFab& rhs, MultiFab& phi,
                                   Array<MultiFab,AMREX_SPACEDIM>& fluxes,
                                   MultiFab& xarea_sub, MultiFab& yarea_sub, MultiFab& zarea_sub,
                                   MultiFab& jacobian_det_sub, MultiFab& znd_sub_mf, bool use_gmres)
{
    BL_PROFILE("ATMSIM::solve_terrain_system()");

    Real reltol = solveConfig.elliptic_rel_tol;
    Real abstol = solveConfig.elliptic_abs_tol;

    const Geometry& lev_geom = Geom(lev);
    const Box& domain = lev_geom.Domain();
    auto const dom_lo = lbound(domain);
    auto const dom_hi = ubound(domain);
    auto const piece_lo_idx = lbound(subdomain);
    auto const piece_hi_idx = ubound(subdomain);
    auto dx = lev_geom.CellSizeArray();

    Array<int,AMREX_SPACEDIM> is_per; is_per[0] = 0; is_per[1] = 0; is_per[2] = 0;
    if (lev_geom.isPeriodic(0) && piece_lo_idx.x == dom_lo.x && piece_hi_idx.x == dom_hi.x) { is_per[0] = 1; }
    if (lev_geom.isPeriodic(1) && piece_lo_idx.y == dom_lo.y && piece_hi_idx.y == dom_hi.y) { is_per[1] = 1; }
    Geometry level_geometries;
    if (subdomain == domain) {
        level_geometries.define(domain, lev_geom.ProbDomain(), 0, is_per);
    } else {
        RealBox rb( piece_lo_idx.x   *dx[0],  piece_lo_idx.y   *dx[1],  piece_lo_idx.z   *dx[2],
                   (piece_hi_idx.x+1)*dx[0], (piece_hi_idx.y+1)*dx[1], (piece_hi_idx.z+1)*dx[2]);
        level_geometries.define(subdomain, rb, 0, is_per);
    }

    Array<LinOpBCType,AMREX_SPACEDIM> bclo, bchi;
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        if (level_geometries.isPeriodic(dir)) {
            bclo[dir] = LinOpBCType::Periodic;
            bchi[dir] = LinOpBCType::Periodic;
            continue;
        }
        const std::string& bc_name_lo = side_bc_kind[Orientation(dir,Orientation::low)];
        const std::string& bc_name_hi = side_bc_kind[Orientation(dir,Orientation::high)];
        const bool at_lo_edge = (subdomain.smallEnd(dir) == domain.smallEnd(dir));
        const bool at_hi_edge = (subdomain.bigEnd(dir)   == domain.bigEnd(dir));
        const bool real_bc_allowed = (dir == 2 || !solveConfig.use_file_driven_bcs);
        bclo[dir] = (at_lo_edge && real_bc_allowed && (bc_name_lo == "Outflow" || bc_name_lo == "Open")) ? LinOpBCType::Dirichlet
                                                                                      : LinOpBCType::Neumann;
        bchi[dir] = (at_hi_edge && real_bc_allowed && (bc_name_hi == "Outflow" || bc_name_hi == "Open")) ? LinOpBCType::Dirichlet
                                                                                      : LinOpBCType::Neumann;
    }

    LPInfo info;
    if (piece_lo_idx.x == piece_hi_idx.x && is_per[0]) {
        info.setHiddenDirection(0);
    } else if (piece_lo_idx.y == piece_hi_idx.y && is_per[1]) {
        info.setHiddenDirection(1);
    }

    Vector<Geometry>            scratch_geoms; scratch_geoms.push_back(level_geometries);
    Vector<BoxArray>            scratch_boxarrays;   scratch_boxarrays.push_back(rhs.boxArray());
    Vector<DistributionMapping> scratch_dmaps;   scratch_dmaps.push_back(rhs.DistributionMap());

    MLTerrainPoisson linop(scratch_geoms, scratch_boxarrays, scratch_dmaps, info);
    linop.setDomainBC(bclo, bchi);
    linop.setLevelBC(0, nullptr);
    linop.setZPhys(0, znd_sub_mf);
    linop.setAreas(0, {&xarea_sub, &yarea_sub, &zarea_sub});
    linop.setDetJ(0, jacobian_det_sub);

    MLMG mlmg(linop);
    mlmg.setVerbose(mg_verbose);
    mlmg.setBottomVerbose(0);
    mlmg.setMaxIter(100);

    if (use_gmres) {
        GMRESMLMG gmres(mlmg);
        gmres.usePrecond(true);
        gmres.setVerbose(mg_verbose);
        gmres.setMaxIters(100);
        gmres.solve(phi, rhs, reltol, abstol);
    } else {
        mlmg.setThrowException(true);
        try {
            mlmg.solve({&phi}, {&rhs}, reltol, abstol);
        } catch (MLMG::error const& err) {
            if (solveConfig.grid_kind != MeshType::VaryingSpacing) {
                amrex::Abort(std::string("The multigrid projection (map factors other than one, a "
                             "pseudo-incompressible level, or grid stretching with "
                             "sim.immersed_implicit_projection) at level ") + std::to_string(lev)
                             + ": " + err.what() + "  Loosen sim.elliptic_rel_tol / sim.elliptic_abs_tol.");
            }
            amrex::Abort(std::string("sim.terrain_elliptic_method = mlmg at level ") + std::to_string(lev)
                         + ": " + err.what() + "  Loosen sim.elliptic_rel_tol / sim.elliptic_abs_tol, or use "
                         + "sim.terrain_elliptic_method = krylov_mlmg or krylov_fft, which continue with "
                         + "the last iterate.");
        }
    }

    mlmg.getFluxes({{&fluxes[0], &fluxes[1], &fluxes[2]}}, {&phi});

    ApplyPhiBoundary(lev, phi, subdomain, true);
}

template <typename T>
void
PopulateNullAreaFaceFluxes (MultiFab& phi,
                        Array<MultiFab,AMREX_SPACEDIM>& fluxes,
                        const Geometry& geom,
                        EBFArrayBoxFactory const& ebfact,
                        T const& embedded_face_factory_u,
                        T const& embedded_face_factory_v,
                        T const& embedded_face_factory_w);

template <typename T>
void
solve_with_embedded_mlmg (int lev, Vector<MultiFab>& rhs, Vector<MultiFab>& phi,
                    Vector<Array<MultiFab,AMREX_SPACEDIM>>& fluxes,
                    EBFArrayBoxFactory const& ebfact,
                    T const& embedded_face_factory_u,
                    T const& embedded_face_factory_v,
                    T const& embedded_face_factory_w,
                    const Geometry& geom, const Vector<amrex::IntVect>& ref_ratio,
                    Array<std::string,2*AMREX_SPACEDIM> side_bc_kind,
                    int mg_verbose, Real reltol, Real abstol,
                    const Array<MultiFab,AMREX_SPACEDIM>* beta)

{
    BL_PROFILE("ATMSIM::solve_with_embedded_mlmg()");

    auto const dom_lo = lbound(geom.Domain());
    auto const dom_hi = ubound(geom.Domain());

    LPInfo info;
    if (dom_lo.x == dom_hi.x) {
        info.setHiddenDirection(0);
    } else if (dom_lo.y == dom_hi.y) {
        info.setHiddenDirection(1);
    }

    Vector<BoxArray>            scratch_boxarrays;   scratch_boxarrays.push_back(rhs[0].boxArray());
    Vector<DistributionMapping> scratch_dmaps;   scratch_dmaps.push_back(rhs[0].DistributionMap());
    Vector<Geometry>          scratch_geoms; scratch_geoms.push_back(geom);

    auto bclo = build_lo_poisson_bc(geom,side_bc_kind);
    auto bchi = build_hi_poisson_bc(geom,side_bc_kind);

    amrex::Print() << "BCLO " << bclo[0] << " " << bclo[1] << " " << bclo[2] << std::endl;
    amrex::Print() << "BCHI " << bchi[0] << " " << bchi[1] << " " << bchi[2] << std::endl;


    MLEBABecLap mleb (scratch_geoms, scratch_boxarrays, scratch_dmaps, info, {&ebfact});

    mleb.setMaxOrder(2);
    mleb.setDomainBC(bclo, bchi);
    if (lev > 0) {
        mleb.setCoarseFineBC(nullptr, ref_ratio[lev-1], LinOpBCType::Neumann);
    }
    mleb.setLevelBC(0, nullptr);

    mleb.setScalars(zero, one);

    Array<MultiFab,AMREX_SPACEDIM> bcoef;
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        bcoef[idim].define(convert(scratch_boxarrays[0],IntVect::TheDimensionVector(idim)),
                            scratch_dmaps[0], 1, 0, MFInfo(), ebfact);
        if (beta) {
            MultiFab::Copy(bcoef[idim], (*beta)[idim], 0, 0, 1, 0);
            bcoef[idim].mult(-one);
        } else {
            bcoef[idim].setVal(-1.0);
        }
    }
    mleb.setBCoeffs(0, amrex::GetArrOfConstPtrs(bcoef));

    MLMG mlmg(mleb);

    int max_iter = 100;
    mlmg.setMaxIter(max_iter);
    mlmg.setVerbose(mg_verbose);
    mlmg.setBottomVerbose(0);

    mlmg.setBottomToleranceAbs(Real(1.e-4) * abstol);

    mlmg.solve(GetVecOfPtrs(phi), GetVecOfConstPtrs(rhs), reltol, abstol);

    mlmg.getFluxes(GetVecOfArrOfPtrs(fluxes));

    if (beta) {
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
            MultiFab::Divide(fluxes[0][idim], (*beta)[idim], 0, 0, 1, 0);
        }
    }

    MultiFab potential_ghosted(phi[0].boxArray(), phi[0].DistributionMap(), 1, 3);
    MultiFab::Copy(potential_ghosted, phi[0], 0, 0, 1, 0);
    potential_ghosted.FillBoundary(geom.periodicity());

    PopulateNullAreaFaceFluxes(potential_ghosted, fluxes[0], geom, ebfact, embedded_face_factory_u, embedded_face_factory_v, embedded_face_factory_w);


    fluxes[0][0].mult(-one);
    fluxes[0][1].mult(-one);
    fluxes[0][2].mult(-one);
}

template void solve_with_embedded_mlmg (int, Vector<MultiFab>&, Vector<MultiFab>&,
                                 Vector<Array<MultiFab,AMREX_SPACEDIM>>&,
                                 EBFArrayBoxFactory const&,
                                 EBFArrayBoxFactory const&,
                                 EBFArrayBoxFactory const&,
                                 EBFArrayBoxFactory const&,
                                 const Geometry&, const Vector<amrex::IntVect>&,
                                 Array<std::string,2*AMREX_SPACEDIM>, int, Real, Real,
                                 const Array<MultiFab,AMREX_SPACEDIM>*);
template void solve_with_embedded_mlmg (int, Vector<MultiFab>&, Vector<MultiFab>&,
                                 Vector<Array<MultiFab,AMREX_SPACEDIM>>&,
                                 EBFArrayBoxFactory const&,
                                 cutcell_data_ const&,
                                 cutcell_data_ const&,
                                 cutcell_data_ const&,
                                 const Geometry&, const Vector<amrex::IntVect>&,
                                 Array<std::string,2*AMREX_SPACEDIM>, int, Real, Real,
                                 const Array<MultiFab,AMREX_SPACEDIM>*);
