#include <ATMSIM.H>
#include <iomanip>
#include <sstream>
#include <ATMSIM_STATE_LAW.H>
#include <AtmSim_Constants.H>
#include <ATMSIM_Utils.H>
#include <AtmSim_HSEUtils.H>
#include <AtmSim_ColumnBands.H>
#include <ATMSIM_HorizontalTiles.H>

using namespace amrex;

void
refresh_hse_pressure_exner (MultiFab& reference_state_mf, const Real rd_cp_ratio)
{
    for (MFIter mfi(reference_state_mf, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        Box bx = mfi.tilebox();

        const Array4<Real>& bs = reference_state_mf.array(mfi);

        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            Real masstheta = bs(i,j,k,ReferenceProfile::base_density_comp) * bs(i,j,k,ReferenceProfile::base_theta_comp);
            bs(i,j,k,ReferenceProfile::pbase_comp)  = getPressureFromRhoTheta(masstheta, bs(i,j,k,ReferenceProfile::base_vapor_comp));
            bs(i,j,k,ReferenceProfile::ref_exner_comp) = getExnerFromRhoTheta(masstheta, rd_cp_ratio, bs(i,j,k,ReferenceProfile::base_vapor_comp));
        });
    }
}

void
ATMSIM::make_base_state_padded (int lev, const MultiFab& bs, int grow, const IntVect& ng,
                                     MultiFab& grid_ref_mf,
                                     std::unique_ptr<MultiFab>& z_node_g_mf,
                                     std::unique_ptr<MultiFab>& z_cc_grown_mf)
{
    const IntVect ngb = bs.nGrowVect();
    AMREX_ALWAYS_ASSERT(grow <= ngb[0] && grow <= ngb[1] && ng[2] <= ngb[2]);
    AMREX_ALWAYS_ASSERT(z_phys_nd[lev] != nullptr);
    AMREX_ALWAYS_ASSERT(z_phys_nd[lev]->nGrowVect().allGE(IntVect(grow, grow, ng[2])));

    const Box& domain_geometry_box = geom[lev].Domain();
    const bool whole_columns = (solveConfig.grid_kind != MeshType::VaryingSpacing);
    BoxList bl;
    for (int n = 0; n < static_cast<int>(bs.boxArray().size()); ++n) {
        Box b = bs.boxArray()[n];
        b.grow(0, grow); b.grow(1, grow);
        if (whole_columns) {
            b.setRange(2, domain_geometry_box.smallEnd(2), domain_geometry_box.length(2));
        } else {
            b.setRange(2, bs.boxArray()[n].smallEnd(2), bs.boxArray()[n].length(2));
        }
        bl.push_back(b & domain_geometry_box);
    }
    const BoxArray grown_boxes(std::move(bl));
    const DistributionMapping& dm = bs.DistributionMap();

    grid_ref_mf.define(grown_boxes, dm, bs.nComp(), ng);
    grid_ref_mf.ParallelCopy(bs, 0, 0, bs.nComp(), ngb, ng);
    grid_ref_mf.ParallelCopy(bs, 0, 0, bs.nComp(), IntVect(0), ng);

    for (MFIter mfi(grid_ref_mf); mfi.isValid(); ++mfi) {
        const Box vb = mfi.validbox();
        const Box sb = bs.boxArray()[mfi.index()];
        const auto lo = lbound(vb);
        const auto hi = ubound(vb);
        const int k_floor_s = amrex::max(sb.smallEnd(2) - ngb[2], vb.smallEnd(2) - ng[2]);
        const int k_ceil_s = amrex::min(sb.bigEnd(2)   + ngb[2], vb.bigEnd(2)   + ng[2]);
        const auto& b = grid_ref_mf.array(mfi);
        ParallelFor(mfi.fabbox(), grid_ref_mf.nComp(), [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            const int ii = amrex::min(amrex::max(i, lo.x), hi.x);
            const int jj = amrex::min(amrex::max(j, lo.y), hi.y);
            const int kk = amrex::min(amrex::max(k, k_floor_s), k_ceil_s);
            if (ii != i || jj != j || kk != k) { b(i,j,k,n) = b(ii,jj,kk,n); }
        });
    }

    BoxArray ba_nodal(grown_boxes);
    ba_nodal.surroundingNodes();
    z_node_g_mf = std::make_unique<MultiFab>(ba_nodal, dm, 1, ng);
    {
        const Real lower_height = geom[lev].ProbLo(2);
        const Real dz   = geom[lev].CellSize(2);
        const bool stretched = (solveConfig.grid_kind == MeshType::GradedSpacing);
        const int  nzs = stretched ? static_cast<int>(level_heights_stag[lev].size()) : 0;
        Gpu::DeviceVector<Real> device_stag_heights(nzs);
        if (stretched) {
            AMREX_ALWAYS_ASSERT(nzs >= 2);
            Gpu::copy(Gpu::hostToDevice, level_heights_stag[lev].begin(), level_heights_stag[lev].end(), device_stag_heights.begin());
        }
        const Real* zs = device_stag_heights.data();
        for (MFIter mfi(*z_node_g_mf); mfi.isValid(); ++mfi) {
            const auto& z = z_node_g_mf->array(mfi);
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
    z_node_g_mf->ParallelCopy(*z_phys_nd[lev], 0, 0, 1, z_phys_nd[lev]->nGrowVect(), ng);
    z_node_g_mf->ParallelCopy(*z_phys_nd[lev], 0, 0, 1, IntVect(0), ng);

    z_cc_grown_mf = std::make_unique<MultiFab>(grown_boxes, dm, 1, ng);
    build_cell_z(geom[lev], *z_node_g_mf, *z_cc_grown_mf);
}

void
ATMSIM::transfer_base_state_from_grown (int lev, MultiFab& bs, const MultiFab& grid_ref_mf)
{
    const IntVect ngb = bs.nGrowVect();
    const int     ngz = std::min(ngb[2], grid_ref_mf.nGrowVect()[2]);
    const int     nc  = bs.nComp();

    bs.ParallelCopy(grid_ref_mf, 0, 0, nc, IntVect(0,0,ngz), ngb, geom[lev].periodicity());

    for (MFIter mfi(bs); mfi.isValid(); ++mfi) {
        const Box vb = amrex::grow(mfi.validbox(), IntVect(0,0,ngz));
        const auto& d = bs.array(mfi);
        const auto& g = grid_ref_mf.const_array(mfi);
        ParallelFor(vb, nc, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            d(i,j,k,n) = g(i,j,k,n);
        });
    }

    bs.FillBoundary(geom[lev].periodicity());

    Box domain_geometry_box(geom[lev].Domain());
    for (int dir = 0; dir < 2; ++dir) {
        if (geom[lev].isPeriodic(dir)) { domain_geometry_box.grow(dir, ngb[dir]); }
    }
    const auto dlo = lbound(domain_geometry_box);
    const auto dhi = ubound(domain_geometry_box);
    for (MFIter mfi(bs); mfi.isValid(); ++mfi) {
        const auto& d = bs.array(mfi);
        ParallelFor(mfi.fabbox(), nc, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            const int ii = amrex::min(amrex::max(i, dlo.x), dhi.x);
            const int jj = amrex::min(amrex::max(j, dlo.y), dhi.y);
            if (ii != i || jj != j) { d(i,j,k,n) = d(ii,jj,k,n); }
        });
    }
}

void
ATMSIM::refresh_ref_state (int lev)
{
    AMREX_ALWAYS_ASSERT(lev > 0);

    if (solveConfig.startup_mode == InitialSource::Sounding_File &&
        solveConfig.sounding_profile_type != ProfileKind::HomogeneousDensity)
    {
        background_state[lev-1].FillBoundary(geom[lev-1].periodicity());
        InterpFromCoarseLevel(background_state[lev], background_state[lev].nGrowVect(),
                              IntVect(0,0,0),
                              background_state[lev-1], 0, 0, background_state[lev].nComp(),
                              geom[lev-1], geom[lev],
                              refRatio(lev-1), &cell_cons_interp,
                              domain_bc_records, ReferenceBoundaryIds::ref_density_bc_comp);
        (*bcfuncs_base[lev])(background_state[lev],0,background_state[lev].nComp(),background_state[lev].nGrowVect());

        refresh_ref_state_sounding(lev, background_state[lev]);
        (*bcfuncs_base[lev])(background_state[lev],0,background_state[lev].nComp(),background_state[lev].nGrowVect());
    }
    else if (solveConfig.startup_mode == InitialSource::MESOInput)
    {
    }
    else if (solveConfig.startup_mode == InitialSource::PreprocFiles ||
             solveConfig.startup_mode == InitialSource::DatasetFile  ||
             solveConfig.startup_mode == InitialSource::RawBinary)
    {
        refresh_ref_state_coarse(lev);
    }
    else
    {
        setupHydrostaticState(lev);
    }

    background_state[lev].FillBoundary(geom[lev].periodicity());

    assert_hse_base_state(lev, "after a regrid");
}

void
ATMSIM::refresh_ref_state_coarse (int lev)
{
    AMREX_ALWAYS_ASSERT(lev > 0);

    resample_base_state_from_coarse(lev);

    if (!solveConfig.apply_gravity) { return; }

    const BoxArray& ba = background_state[lev].boxArray();
    const DistributionMapping& dm = background_state[lev].DistributionMap();
    const Box& domain = geom[lev].Domain();

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(z_band_lower_bounds(ba).size() == 1,
        "Rebuilding the base state of a regridded level from the coarser level requires "
        "every grid of the level to span the level's full height (no split in z)");

    const IntVect ngb = background_state[lev].nGrowVect();
    BoxList bl;
    for (int n = 0; n < static_cast<int>(ba.size()); ++n) {
        Box b = ba[n];
        b.grow(0,ngb[0]); b.grow(1,ngb[1]);
        b &= domain;
        bl.push_back(b);
    }
    const BoxArray gba(std::move(bl));
    BoxArray grown_nodal_boxes(gba); grown_nodal_boxes.surroundingNodes();

    const int ncomp = ReferenceProfile::num_comps;
    MultiFab work(gba, dm, ncomp, 0);
    work.ParallelCopy(background_state[lev], 0, 0, ncomp, background_state[lev].nGrowVect(), IntVect(0));

    MultiFab z_node_heights(grown_nodal_boxes, dm, 1, 0);
    z_node_heights.ParallelCopy(*z_phys_nd[lev], 0, 0, 1, z_phys_nd[lev]->nGrowVect(), IntVect(0));

    enum { Pc = 0, Thc, Qvc, Zc, n_coarse_comps };
    MultiFab crse(background_state[lev-1].boxArray(), background_state[lev-1].DistributionMap(), n_coarse_comps, 1);
    background_state[lev-1].FillBoundary(geom[lev-1].periodicity());
    MultiFab::Copy(crse, background_state[lev-1], ReferenceProfile::pbase_comp,  Pc,  1, 1);
    MultiFab::Copy(crse, background_state[lev-1], ReferenceProfile::base_theta_comp, Thc, 1, 1);
    MultiFab::Copy(crse, background_state[lev-1], ReferenceProfile::base_vapor_comp, Qvc, 1, 1);
    MultiFab::Copy(crse, *z_phys_center[lev-1], 0, Zc, 1, 1);

    MultiFab seed(gba, dm, n_coarse_comps, 0);
    Vector<BCRec> bcs(n_coarse_comps, domain_bc_records[BoundaryFieldIds::state_bc]);
    InterpFromCoarseLevel(seed, IntVect(0), IntVect(0), crse, 0, 0, n_coarse_comps,
                          geom[lev-1], geom[lev], refRatio(lev-1), &pc_interp, bcs, 0);

    const Real gravitational_accel = GRAVITY_ACCEL;

    for (MFIter mfi(work); mfi.isValid(); ++mfi)
    {
        const int klo = mfi.validbox().smallEnd(2);
        Box slab = mfi.validbox(); slab.makeSlab(2, klo);

        const Array4<Real      >& w   = work.array(mfi);
        const Array4<Real const>& s   = seed.const_array(mfi);
        const Array4<Real const>& zna = z_node_heights.const_array(mfi);

        ParallelFor(slab, [=,kappa_dev=dry_r_over_spheat] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const Real P_bot  = s(i,j,k,Pc);
            const Real Theta_bot = s(i,j,k,Thc);
            const Real qv_bot = s(i,j,k,Qvc);
            const Real lower_height  = s(i,j,k,Zc);

            const Real upper_height = Real(0.125) * (zna(i,j,k  ) + zna(i+1,j,k  ) + zna(i,j+1,k  ) + zna(i+1,j+1,k  )
                                            +zna(i,j,k+1) + zna(i+1,j,k+1) + zna(i,j+1,k+1) + zna(i+1,j+1,k+1));
            const Real dz = upper_height - lower_height;

            const Real R_bot = getRhoFromThetaPressure(Theta_bot, P_bot, kappa_dev, qv_bot);
            const Real C    = -P_bot + half_value * R_bot * (one + qv_bot) * gravitational_accel * dz;

            const Real Theta_top = w(i,j,k,ReferenceProfile::base_theta_comp);
            const Real qv_upper = w(i,j,k,ReferenceProfile::base_vapor_comp);
            Real P_top = P_bot;
            Real Temp_hi = getTempFromPressureTheta(P_top, Theta_top, kappa_dev);
            Real R_top = getRhoFromThetaPressure(Theta_top, P_top, kappa_dev, qv_upper);
            Real F    = P_top + half_value * R_top * (one + qv_upper) * gravitational_accel * dz + C;

            HydrostaticUtils::Hydrostatic_layer_solve(kappa_dev, dz, gravitational_accel, C, Theta_top, Temp_hi,
                                         qv_upper, qv_upper, P_top, R_top, F, true);

            w(i,j,k,ReferenceProfile::base_density_comp) = R_top;
        });
    }

    MultiFab r_w (work, make_alias, ReferenceProfile::base_density_comp,  1);
    MultiFab th_wrk_mf(work, make_alias, ReferenceProfile::base_theta_comp, 1);
    MultiFab qv_work(work, make_alias, ReferenceProfile::base_vapor_comp, 1);
    const bool preserve_theta = true;
    adjust_columns_to_heights(r_w, th_wrk_mf, qv_work, qv_work, &z_node_heights, geom[lev], preserve_theta);

    refresh_hse_pressure_exner(work, solveConfig.rdOverCp);

    background_state[lev].ParallelCopy(work, 0, 0, ncomp, IntVect(0), IntVect(ngb[0],ngb[1],0));

    extend_hydrostatic_profile_vertical(lev, background_state[lev]);

    (*bcfuncs_base[lev])(background_state[lev],0,background_state[lev].nComp(),background_state[lev].nGrowVect());
}

void
ATMSIM::extend_hydrostatic_profile_vertical (int lev, MultiFab& bs)
{
    if (lev == 0 || !solveConfig.apply_gravity) { return; }
    if (solveConfig.terrain_mode == TerrainKind::EB) { return; }
    if (solveConfig.startup_mode == InitialSource::Uniform ||
        solveConfig.startup_mode == InitialSource::HomogeneousDensityLinearTheta) { return; }

    const Box&    domain = geom[lev].Domain();
    const IntVect ngb    = bs.nGrowVect();
    const int     ngz    = ngb[2];
    const int     nc     = bs.nComp();
    if (ngz == 0) { return; }

    const Real gravitational_accel  = GRAVITY_ACCEL;
    const Real rdOverCp = solveConfig.rdOverCp;

    bs.FillBoundary(geom[lev].periodicity());

    iMultiFab covered(bs.boxArray(), bs.DistributionMap(), 1, ngb);
    covered.setVal(0);
    covered.setVal(1, 0);
    covered.FillBoundary(geom[lev].periodicity());

    BoxList bl;
    for (int n = 0; n < static_cast<int>(bs.boxArray().size()); ++n) {
        Box c = bs.boxArray()[n];
        c.grow(0, ngb[0]); c.grow(1, ngb[1]);
        c.setRange(2, domain.smallEnd(2), domain.length(2));
        bl.push_back(c & domain);
    }
    BoxArray ba_profile(std::move(bl));
    ba_profile.removeOverlap();
    const DistributionMapping dm_profile(ba_profile);

    BoxList side_box_list;
    for (int n = 0; n < static_cast<int>(bs.boxArray().size()); ++n) {
        Box c = bs.boxArray()[n];
        c.grow(0, ngb[0]); c.grow(1, ngb[1]);
        side_box_list.push_back(c & domain);
    }
    const BoxArray side_boxes(std::move(side_box_list));
    MultiFab  side(side_boxes, bs.DistributionMap(), nc, 0);
    iMultiFab side_unit_mask(side_boxes, bs.DistributionMap(), 1, 0);
    side_unit_mask.setVal(1);
    for (MFIter mfi(bs); mfi.isValid(); ++mfi) {
        const Box sb = side_boxes[mfi.index()];
        side[mfi].template copy<RunOn::Device>(bs[mfi], sb, 0, sb, 0, nc);
    }

    MultiFab  col(ba_profile, dm_profile, nc, 0);
    iMultiFab col_covered_mask(ba_profile, dm_profile, 1, 0);
    iMultiFab col_side_mask(ba_profile, dm_profile, 1, 0);
    iMultiFab col_set_mask(ba_profile, dm_profile, 1, 0);
    col.setVal(zero);
    col_covered_mask.setVal(0);
    col_side_mask.setVal(0);
    col_set_mask.setVal(0);
    col.ParallelCopy(bs, 0, 0, nc, ngb, IntVect(0));
    col.ParallelCopy(side, 0, 0, nc, IntVect(0), IntVect(0));
    col_covered_mask.ParallelCopy(covered, 0, 0, 1, ngb, IntVect(0));
    col_side_mask.ParallelCopy(side_unit_mask, 0, 0, 1, IntVect(0), IntVect(0));

    const bool use_node_heights = (SolverSettings::grid_kind != MeshType::UniformSpacing);
    std::unique_ptr<MultiFab> col_node_height;
    if (use_node_heights) {
        BoxArray ba_nodal(ba_profile); ba_nodal.surroundingNodes();
        col_node_height = std::make_unique<MultiFab>(ba_nodal, dm_profile, 1, 0);
        col_node_height->setVal(zero);
        col_node_height->ParallelCopy(*z_phys_nd[lev], 0, 0, 1, z_phys_nd[lev]->nGrowVect(), IntVect(0));
    }
    const Real lower_height = geom[lev].ProbLo(2);
    const Real dz0  = geom[lev].CellSize(2);

    for (MFIter mfi(col); mfi.isValid(); ++mfi)
    {
        const Box& cb = mfi.validbox();
        const int  dlo = cb.smallEnd(2);
        const int  dhi = cb.bigEnd(2);
        Box slab = cb; slab.setRange(2, dlo);

        const Array4<Real>        b   = col.array(mfi);
        const Array4<int const>   covered_grid = col_covered_mask.const_array(mfi);
        const Array4<int const>   sid   = col_side_mask.const_array(mfi);
        const Array4<int>         set   = col_set_mask.array(mfi);
        const Array4<Real const>  zn  = (use_node_heights) ? col_node_height->const_array(mfi) : Array4<Real const>{};

        ParallelFor(slab, [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept
        {
            bool any_covered = false;
            for (int k = dlo; k <= dhi; ++k) { if (covered_grid(i,j,k)) { any_covered = true; break; } }
            auto cov = [=] (int ii, int jj, int kk) {
                return (any_covered) ? (covered_grid(ii,jj,kk) != 0) : (sid(ii,jj,kk) != 0);
            };
            if (!any_covered) {
                for (int k = dlo; k <= dhi; ++k) { if (sid(i,j,k)) { set(i,j,k) = 1; } }
            }

            auto zcc = [=] (int k) {
                if (!zn) { return lower_height + (Real(k) + half_value) * dz0; }
                return Real(0.125) * (zn(i,j,k  ) + zn(i+1,j,k  ) + zn(i,j+1,k  ) + zn(i+1,j+1,k  )
                                     +zn(i,j,k+1) + zn(i+1,j,k+1) + zn(i,j+1,k+1) + zn(i+1,j+1,k+1));
            };

            auto balance = [=] (int k, int kn) {
                const Real qv_nbr = b(i,j,kn,ReferenceProfile::base_vapor_comp);
                const Real p_n  = b(i,j,kn,ReferenceProfile::pbase_comp);
                const Real r_n  = b(i,j,kn,ReferenceProfile::base_density_comp);
                const Real th   = b(i,j,k ,ReferenceProfile::base_theta_comp);
                const Real qv   = b(i,j,k ,ReferenceProfile::base_vapor_comp);
                if (!(p_n > zero) || !(r_n > zero) || !(th > zero)) { return false; }
                const Real dz   = zcc(k) - zcc(kn);
                const Real C    = -p_n + half_value * r_n * (one + qv_nbr) * gravitational_accel * dz;

                Real P = p_n;
                Real T = getTempFromPressureTheta(P, th, rdOverCp);
                Real R = getRhoFromThetaPressure(th, P, rdOverCp, qv);
                Real F = P + half_value * R * (one + qv) * gravitational_accel * dz + C;
                HydrostaticUtils::Hydrostatic_layer_solve(rdOverCp, dz, gravitational_accel, C, th, T, qv, qv, P, R, F, true);

                b(i,j,k,ReferenceProfile::base_density_comp ) = R;
                b(i,j,k,ReferenceProfile::pbase_comp ) = P;
                b(i,j,k,ReferenceProfile::ref_exner_comp) = getExnerFromPressure(P, rdOverCp);
                return true;
            };

            const int far = ngz + 1;
            auto dist = [=] (int k, int dir) {
                for (int m = 1; m <= ngz; ++m) {
                    const int kk = k + dir*m;
                    if (kk < dlo || kk > dhi) { break; }
                    if (cov(i,j,kk)) { return m; }
                }
                return far;
            };

            for (int k = dlo; k <= dhi; ++k) {
                if (cov(i,j,k)) { continue; }
                const int db = dist(k,-1);
                if (db <= ngz && db <= dist(k,+1) && balance(k, k-1)) { set(i,j,k) = 1; }
            }
            for (int k = dhi; k >= dlo; --k) {
                if (cov(i,j,k) || set(i,j,k)) { continue; }
                const int da = dist(k,+1);
                if (da <= ngz && da < dist(k,-1) && balance(k, k+1)) { set(i,j,k) = 1; }
            }
        });
    }

    MultiFab  tmp(bs.boxArray(), bs.DistributionMap(), nc, ngb);
    iMultiFab tmp_settled(bs.boxArray(), bs.DistributionMap(), 1, ngb);
    tmp.setVal(zero);
    tmp_settled.setVal(0);
    tmp.ParallelCopy(col, 0, 0, nc, IntVect(0), ngb, geom[lev].periodicity());
    tmp_settled.ParallelCopy(col_set_mask, 0, 0, 1, IntVect(0), ngb, geom[lev].periodicity());

    for (MFIter mfi(bs); mfi.isValid(); ++mfi)
    {
        const Array4<Real>       d  = bs.array(mfi);
        const Array4<Real const> t  = tmp.const_array(mfi);
        const Array4<int  const> ts = tmp_settled.const_array(mfi);
        ParallelFor(mfi.fabbox(), nc, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            if (ts(i,j,k)) { d(i,j,k,n) = t(i,j,k,n); }
        });
    }
}

void
ATMSIM::assert_hse_base_state (int lev, const std::string& when, bool fatal_on_hse_fail)
{
    if (!solveConfig.apply_gravity) { return; }
    if (solveConfig.terrain_mode == TerrainKind::EB) { return; }
    if (solveConfig.startup_mode == InitialSource::Uniform ||
        solveConfig.startup_mode == InitialSource::HomogeneousDensityLinearTheta) { return; }

    const MultiFab& bs = background_state[lev];
    const MultiFab& zcc = *z_phys_center[lev];
    const Real gravitational_accel    = GRAVITY_ACCEL;

    const int  ngz = bs.nGrowVect()[2];
    const Box& domain = geom[lev].Domain();
    MultiFab res(bs.boxArray(), bs.DistributionMap(), 1, ngz);
    res.setVal(zero);

    iMultiFab covered(bs.boxArray(), bs.DistributionMap(), 1, IntVect(0,0,ngz));
    covered.setVal(0);
    covered.setVal(1, 0);
    covered.FillBoundary(geom[lev].periodicity());

    for (MFIter mfi(bs); mfi.isValid(); ++mfi)
    {
        const Box& vb = mfi.validbox();
        const int  klo = vb.smallEnd(2);
        const int  khi = vb.bigEnd(2);
        Box bx = vb;
        if (lev > 0) {
            if (klo   > domain.smallEnd(2)) { bx.growLo(2,1); }
            if (khi   < domain.bigEnd(2))   { bx.growHi(2,1); }
        }
        bx.growLo(2,-1);
        if (!bx.ok()) { continue; }

        const Array4<Real const>& b = bs.const_array(mfi);
        const Array4<Real const>& zc = zcc.const_array(mfi);
        const Array4<Real      >& r = res.array(mfi);
        const Array4<int  const>& cv = covered.const_array(mfi);
        const int dlo = domain.smallEnd(2);

        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (k == khi+1 && cv(i,j,k)) { return; }
            if (k == klo && k-1 < klo) {
                if (cv(i,j,k-1)) { return; }
                if (k-2 >= dlo && cv.contains(i,j,k-2) && cv(i,j,k-2)) { return; }
            }

            if (!zc.contains(i,j,k) || !zc.contains(i,j,k-1)) { return; }

            const Real dz  = zc(i,j,k) - zc(i,j,k-1);
            const Real rhi = b(i,j,k  ,ReferenceProfile::base_density_comp) * (one + b(i,j,k  ,ReferenceProfile::base_vapor_comp));
            const Real rlo = b(i,j,k-1,ReferenceProfile::base_density_comp) * (one + b(i,j,k-1,ReferenceProfile::base_vapor_comp));
            r(i,j,k) = std::abs((b(i,j,k,ReferenceProfile::pbase_comp) - b(i,j,k-1,ReferenceProfile::pbase_comp)) / dz
                                + half_value * gravitational_accel * (rhi + rlo));
        });
    }

    const Real worst_residual   = res.max(0, ngz);
    const IntVect loc    = res.maxIndex(0, ngz);

    const Real fixed_tolerance    = Real(1.e-8);
    const Real p_peak        = bs.max(ReferenceProfile::pbase_comp);
    const Real min_layer_thickness   = (lev < static_cast<int>(min_vert_spacing.size()) && min_vert_spacing[lev] > Real(0))
                            ? min_vert_spacing[lev] : geom[lev].CellSize(2);
    const Real tol_eps_term = Real(16) * std::numeric_limits<Real>::epsilon() * p_peak / min_layer_thickness;
    const Real tol          = std::max(fixed_tolerance, tol_eps_term);

    if (verbose > 0) {
        Print() << "Base state at level " << lev << " " << when
                << ": max |dp0/dz + rho0*|g|| = " << worst_residual << " at face " << loc
                << " (tolerance " << tol << ")" << std::endl;
    }
    if (!(worst_residual <= tol)) {
        std::ostringstream msg;
        msg << std::setprecision(6) << "The base state at level " << lev
            << " is out of hydrostatic balance " << when << ": max |dp0/dz + rho0*|g|| = "
            << worst_residual << " at face " << loc << " exceeds " << tol;
        if (fatal_on_hse_fail) {
            Abort(msg.str());
        } else {
            Print() << "WARNING: " << msg.str() << ".  The checkpoint may have been written "
                    << "before refined levels' base states were rebuilt in balance; the level "
                    << "keeps this base state until a regrid remakes it." << std::endl;
        }
    }
}

void
ATMSIM::fill_state_from_hydrostatic (int lev)
{
    auto& state_vec_new = vars_next[lev];

    MultiFab hydrostatic_density(background_state[lev], make_alias, ReferenceProfile::base_density_comp, 1);
    MultiFab hydrostatic_pressure(background_state[lev], make_alias, ReferenceProfile::pbase_comp, 1);

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(state_vec_new[Vars::cons], TileXYOnly()); mfi.isValid(); ++mfi)
    {
        const Box &gbx = mfi.growntilebox(1);
        const Array4<Real      >& cell_state_arr  = state_vec_new[Vars::cons].array(mfi);
        const Array4<Real const>& hse_rho_view = hydrostatic_density.const_array(mfi);
        const Array4<Real const>& hse_pressure_arr = hydrostatic_pressure.const_array(mfi);

        ParallelFor(gbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            cell_state_arr(i,j,k,ConsDensity_comp)      = hse_rho_view(i,j,k);
            cell_state_arr(i,j,k,RhoPotTemp_comp) = getRhoThetaFromPressure(hse_pressure_arr(i,j,k));
        });
    }
}
