
#include <ATMSIM.H>
#include <ATMSIM_STATE_LAW.H>
#include <AtmSim_Constants.H>
#include <ATMSIM_Utils.H>

#include <AMReX_MultiFabUtil.H>

using namespace amrex;

bool
ATMSIM::has_nest_base_state (int lev)
{
    if (lev >= max_level) { return false; }
    if (!solveConfig.apply_gravity) { return false; }

    const bool flat = (SolverSettings::grid_kind == MeshType::GradedSpacing) ||
                      (SolverSettings::grid_kind == MeshType::UniformSpacing &&
                       solveConfig.terrain_mode == TerrainKind::None);
    if (!flat && !metrics_inherited(lev)) { return false; }

    if (solveConfig.startup_mode == InitialSource::Sounding_File) {
        return (solveConfig.sounding_profile_type != ProfileKind::HomogeneousDensity);
    }
    return (solveConfig.startup_mode == InitialSource::ThetaUniform);
}

void
ATMSIM::build_nested_reference_state (int lev, MultiFab& bs)
{
    AMREX_ALWAYS_ASSERT(has_nest_base_state(lev));
    AMREX_ALWAYS_ASSERT(bs.boxArray() == z_phys_center[lev]->boxArray() &&
                        bs.DistributionMap() == z_phys_center[lev]->DistributionMap());

    const Box& domain = geom[lev].Domain();
    const IntVect ngb = bs.nGrowVect();
    const IntVect ngc = z_phys_center[lev]->nGrowVect();
    const IntVect ngn = z_phys_nd[lev]->nGrowVect();
    const int grow    = std::max({ngb[0], ngb[1], ngc[0], ngc[1]});
    const int ngz     = ngc[2];
    const Real time   = t_new[lev];
    AMREX_ALWAYS_ASSERT(ngn[2] >= ngz);

    BoxList bl;
    for (int n = 0; n < static_cast<int>(bs.boxArray().size()); ++n) {
        Box b = bs.boxArray()[n];
        b.grow(0, grow); b.grow(1, grow);
        b.setRange(2, domain.smallEnd(2), domain.length(2));
        bl.push_back(b & domain);
    }
    BoxArray ba_profile(std::move(bl));
    ba_profile.removeOverlap();
    const DistributionMapping dm_profile(ba_profile);

    auto boxes_at = [&] (int l) {
        BoxArray boxes_level(ba_profile);
        if (l <= lev) {
            IntVect rr(1);
            for (int m = l; m < lev; ++m) { rr *= refRatio(m); }
            boxes_level.coarsen(rr);
        } else {
            IntVect rr(1);
            for (int m = lev; m < l; ++m) { rr *= refRatio(m); }
            boxes_level.refine(rr);
        }
        return boxes_level;
    };

    std::unique_ptr<MultiFab> node_height_coarse, znd;
    if (SolverSettings::grid_kind == MeshType::VaryingSpacing) {
        znd = std::make_unique<MultiFab>(convert(boxes_at(0), IntVect(1)), dm_profile, 1, ngn);
        znd->ParallelCopy(*z_phys_nd[0], 0, 0, 1, z_phys_nd[0]->nGrowVect(), ngn);
        znd->ParallelCopy(*z_phys_nd[0], 0, 0, 1, IntVect(0), ngn);

        for (int l = 1; l <= max_level; ++l) {
            if (l == lev+1) { node_height_coarse = std::move(znd); }
            auto node_height_lvl = std::make_unique<MultiFab>(convert(boxes_at(l), IntVect(1)), dm_profile, 1, ngn);
            assemble_node_heights(l, (l == lev+1) ? node_height_coarse.get() : znd.get(), *node_height_lvl, time);
            node_height_lvl->FillBoundary(geom[l].periodicity());
            znd = std::move(node_height_lvl);
        }
    } else {
        node_height_coarse = std::make_unique<MultiFab>(convert(boxes_at(lev), IntVect(1)), dm_profile, 1, ngn);
        znd     = std::make_unique<MultiFab>(convert(boxes_at(max_level), IntVect(1)), dm_profile, 1, ngn);
        uniform_height_nodes(lev, *node_height_coarse);
        uniform_height_nodes(max_level, *znd);
    }
    AMREX_ALWAYS_ASSERT(node_height_coarse != nullptr);

    const BoxArray ba_f = boxes_at(max_level);
    auto cell_height_fine = std::make_unique<MultiFab>(ba_f, dm_profile, 1, 1);
    build_cell_z(geom[max_level], *znd, *cell_height_fine);

    MultiFab fine_base(ba_f, dm_profile, ReferenceProfile::num_comps, 1);
    fine_base.setVal(zero);
    if (solveConfig.startup_mode == InitialSource::Sounding_File) {
        fill_reference_from_sounding_on(max_level, fine_base, *znd, cell_height_fine.get());
    } else {
        MultiFab r (fine_base, make_alias, ReferenceProfile::base_density_comp,  1);
        MultiFab pr(fine_base, make_alias, ReferenceProfile::pbase_comp,  1);
        MultiFab pi(fine_base, make_alias, ReferenceProfile::ref_exner_comp, 1);
        MultiFab th(fine_base, make_alias, ReferenceProfile::base_theta_comp, 1);
        MultiFab qv(fine_base, make_alias, ReferenceProfile::base_vapor_comp, 1);
        prob->atmsim_init_hydrostatic_dry_density(r, znd, cell_height_fine, geom[max_level], stretch_dz_host[max_level],
                                    SolverSettings::grid_kind == MeshType::UniformSpacing,
                                    SolverSettings::grid_kind == MeshType::GradedSpacing,
                                    solveConfig.gravity);
        atmsim_enforce_hse(max_level, r, pr, pi, th, qv, cell_height_fine);
    }

    enum { cJ = 0, cR, cRT, cRQ, n_average_comps };
    auto U = std::make_unique<MultiFab>(ba_f, dm_profile, n_average_comps, 0);
    {
        MultiFab J_f(ba_f, dm_profile, 1, 0);
        build_jacobian(geom[max_level], *znd, J_f);
        for (MFIter mfi(*U, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const Box& bx = mfi.tilebox();
            const auto& u = U->array(mfi);
            const auto& b = fine_base.const_array(mfi);
            const auto& J = J_f.const_array(mfi);
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                const Real Jr = J(i,j,k) * b(i,j,k,ReferenceProfile::base_density_comp);
                u(i,j,k,cJ ) = J(i,j,k);
                u(i,j,k,cR ) = Jr;
                u(i,j,k,cRT) = Jr * b(i,j,k,ReferenceProfile::base_theta_comp);
                u(i,j,k,cRQ) = Jr * b(i,j,k,ReferenceProfile::base_vapor_comp);
            });
        }
    }
    znd.reset();

    for (int l = max_level; l > lev; --l) {
        auto U_c = std::make_unique<MultiFab>(boxes_at(l-1), dm_profile, n_average_comps, 0);
        average_down(*U, *U_c, 0, n_average_comps, refRatio(l-1));
        U = std::move(U_c);
    }

    MultiFab column_base(ba_profile, dm_profile, ReferenceProfile::num_comps, 0);
    for (MFIter mfi(column_base, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        const auto& u = U->const_array(mfi);
        const auto& b = column_base.array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            b(i,j,k,ReferenceProfile::base_density_comp ) = u(i,j,k,cR ) / u(i,j,k,cJ);
            b(i,j,k,ReferenceProfile::base_theta_comp) = u(i,j,k,cRT) / u(i,j,k,cR);
            b(i,j,k,ReferenceProfile::base_vapor_comp) = u(i,j,k,cRQ) / u(i,j,k,cR);
        });
    }
    U.reset();
    refresh_hse_pressure_exner(column_base, solveConfig.rdOverCp);

    MultiFab cell_height_col(ba_profile, dm_profile, 1, IntVect(0,0,ngz));
    build_cell_z(geom[lev], *node_height_coarse, cell_height_col);

    const int bottom_k = domain.smallEnd(2);
    const int top_idx = domain.bigEnd(2);
    const Real gravitational_accel = GRAVITY_ACCEL;

    MultiFab bad(ba_profile, dm_profile, 1, 0);
    bad.setVal(zero);
    for (MFIter mfi(cell_height_col); mfi.isValid(); ++mfi) {
        Box slab = mfi.validbox(); slab.makeSlab(2, bottom_k);
        const auto& z   = cell_height_col.array(mfi);
        const auto& b   = column_base.const_array(mfi);
        const auto& zn  = node_height_coarse->const_array(mfi);
        const auto& nb  = bad.array(mfi);
        ParallelFor(slab, [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept
        {
            const Real z_column_bot = z(i,j,bottom_k);
            const Real z_column_top = z(i,j,top_idx);
            for (int k = bottom_k+1; k <= top_idx; ++k) {
                const Real rho_tot_bot = b(i,j,k-1,ReferenceProfile::base_density_comp) * (one + b(i,j,k-1,ReferenceProfile::base_vapor_comp));
                const Real rho_tot_top = b(i,j,k  ,ReferenceProfile::base_density_comp) * (one + b(i,j,k  ,ReferenceProfile::base_vapor_comp));
                z(i,j,k) = z(i,j,k-1) - (b(i,j,k,ReferenceProfile::pbase_comp) - b(i,j,k-1,ReferenceProfile::pbase_comp))
                                        / (gravitational_accel * half_value * (rho_tot_bot + rho_tot_top));
            }
            for (int kk = 1; kk <= ngz; ++kk) {
                z(i,j,bottom_k-kk) += z(i,j,bottom_k) - z_column_bot;
                z(i,j,top_idx+kk) += z(i,j,top_idx) - z_column_top;
            }
            for (int k = bottom_k; k <= top_idx; ++k) {
                const Real zlo = amrex::min(amrex::min(zn(i,j,k  ), zn(i+1,j,k  )), amrex::min(zn(i,j+1,k  ), zn(i+1,j+1,k  )));
                const Real zhi = amrex::max(amrex::max(zn(i,j,k+1), zn(i+1,j,k+1)), amrex::max(zn(i,j+1,k+1), zn(i+1,j+1,k+1)));
                if (!(z(i,j,k) > zlo && z(i,j,k) < zhi)) { nb(i,j,k) = one; }
            }
        });
    }
    node_height_coarse.reset();
    if (bad.max(0) > zero) {
        const IntVect loc = bad.maxIndex(0);
        Abort("build_nested_reference_state: at level " + std::to_string(lev) +
              ", the height that holds the nested base state in balance lies outside its cell " +
              "at " + std::to_string(loc[0]) + " " + std::to_string(loc[1]) + " " + std::to_string(loc[2]));
    }

    MultiFab cell_height_old(z_phys_center[lev]->boxArray(), z_phys_center[lev]->DistributionMap(), 1, ngc);
    build_cell_z(geom[lev], *z_phys_nd[lev], cell_height_old);

    bs.ParallelCopy(column_base, 0, 0, ReferenceProfile::num_comps, IntVect(0), ngb, geom[lev].periodicity());
    z_phys_center[lev]->ParallelCopy(cell_height_col, 0, 0, 1, IntVect(0,0,ngz), ngc, geom[lev].periodicity());

    Box domain_geometry_box(domain);
    for (int dir = 0; dir < 2; ++dir) {
        if (geom[lev].isPeriodic(dir)) { domain_geometry_box.grow(dir, std::max(ngb[dir], ngc[dir])); }
    }
    const auto dlo = lbound(domain_geometry_box);
    const auto dhi = ubound(domain_geometry_box);
    const int nc = ReferenceProfile::num_comps;
    for (MFIter mfi(bs); mfi.isValid(); ++mfi) {
        const auto& d  = bs.array(mfi);
        const auto& z  = z_phys_center[lev]->array(mfi);
        const auto& zo = cell_height_old.const_array(mfi);
        Box gb = mfi.fabbox(); gb.setRange(2, domain.smallEnd(2), domain.length(2));
        ParallelFor(gb, nc, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            const int ii = amrex::min(amrex::max(i, dlo.x), dhi.x);
            const int jj = amrex::min(amrex::max(j, dlo.y), dhi.y);
            if (ii != i || jj != j) { d(i,j,k,n) = d(ii,jj,k,n); }
        });
        Box gz = mfi.validbox(); gz.grow(ngc);
        ParallelFor(gz, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const int ii = amrex::min(amrex::max(i, dlo.x), dhi.x);
            const int jj = amrex::min(amrex::max(j, dlo.y), dhi.y);
            if (ii != i || jj != j) { z(i,j,k) = z(ii,jj,k) + (zo(i,j,k) - zo(ii,jj,k)); }
        });
    }
    Gpu::streamSynchronize();

    if (bcfuncs_base[lev]) {
        (*bcfuncs_base[lev])(bs, 0, bs.nComp(), bs.nGrowVect());
    }

    if (static_cast<int>(solveConfig.cell_center_metric_levels.size()) <= lev) {
        solveConfig.cell_center_metric_levels.resize(lev+1, 0);
    }
    solveConfig.cell_center_metric_levels[lev] = 1;
}

void
ATMSIM::uniform_height_nodes (int lev, MultiFab& z_node_heights)
{
    const Real lower_height = geom[lev].ProbLo(2);
    const Real dz   = geom[lev].CellSize(2);
    const bool stretched = (SolverSettings::grid_kind == MeshType::GradedSpacing);
    const int  nzs = stretched ? static_cast<int>(level_heights_stag[lev].size()) : 0;
    Gpu::DeviceVector<Real> device_stag_heights(nzs);
    if (stretched) {
        AMREX_ALWAYS_ASSERT(nzs >= 2);
        Gpu::copy(Gpu::hostToDevice, level_heights_stag[lev].begin(), level_heights_stag[lev].end(), device_stag_heights.begin());
    }
    const Real* zs = device_stag_heights.data();
    for (MFIter mfi(z_node_heights); mfi.isValid(); ++mfi) {
        const auto& z = z_node_heights.array(mfi);
        ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (stretched) {
                if (k < 0) {
                    z(i,j,k) = zs[0] + static_cast<Real>(k) * (zs[1] - zs[0]);
                } else if (k > nzs-1) {
                    z(i,j,k) = zs[nzs-1] + static_cast<Real>(k-nzs+1) * (zs[nzs-1] - zs[nzs-2]);
                } else {
                    z(i,j,k) = zs[k];
                }
            } else {
                z(i,j,k) = lower_height + static_cast<Real>(k) * dz;
            }
        });
    }
    Gpu::streamSynchronize();
}
