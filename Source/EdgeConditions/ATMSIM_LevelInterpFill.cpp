#include <ATMSIM.H>
#include <AtmSim_PhysBCFunctor.H>
#include <AtmSim_IndexMap.H>
#include <ATMSIM_TimeInterpolatedData.H>
#include <AtmSim_FillPatcher.H>
#include <ATMSIM_Utils.H>
#include "AtmSim_Constants.H"
#include <algorithm>

using namespace amrex;

void
ATMSIM::FillCoarsePatch (int lev, double time)
{
    BL_PROFILE_VAR("FillCoarsePatch()",FillCoarsePatch);
    AMREX_ASSERT(lev > 0);

    bool state_only = false;
    if (lev == 1) {
        PopulateCoarseLevelPatch(lev-1, time, {&vars_next[lev-1][Vars::cons], &vars_next[lev-1][Vars::xvel],
                           &vars_next[lev-1][Vars::yvel], &vars_next[lev-1][Vars::zvel]},
                           state_only);
    } else {
        PopulateFineLevelPatch(lev-1, time, {&vars_next[lev-1][Vars::cons], &vars_next[lev-1][Vars::xvel],
                           &vars_next[lev-1][Vars::yvel], &vars_next[lev-1][Vars::zvel]},
                          {&vars_next[lev-1][Vars::cons],
                           &mom_x_new[lev-1], &mom_y_new[lev-1], &mom_z_new[lev-1]},
                           false, state_only);
    }

    const MultiFab* cell_vol_frac = nullptr;
    if (solveConfig.terrain_mode == TerrainKind::EB) {
        cell_vol_frac = &((get_level_embedded_boundary(lev-1).get_readonly_eb_factory())->getVolFrac());
    }

    ComposeMomentumComps(vars_next[lev-1][Vars::xvel], IntVect{0},
                       vars_next[lev-1][Vars::yvel], IntVect{0},
                       vars_next[lev-1][Vars::zvel], IntVect{0},
                       vars_next[lev-1][Vars::cons],
                         mom_x_new[lev-1],
                         mom_y_new[lev-1],
                         mom_z_new[lev-1],
                       Geom(lev-1).Domain(),
                       domain_bc_records, cell_vol_frac);

    mom_x_new[lev-1].FillBoundary(geom[lev-1].periodicity());
    mom_y_new[lev-1].FillBoundary(geom[lev-1].periodicity());
    mom_z_new[lev-1].FillBoundary(geom[lev-1].periodicity());

    Interpolater* face_interp_ptr = &face_cons_linear_interp;

    IntVect ghost_cons = vars_next[lev][Vars::cons].nGrowVect();
    int      state_ncomp = vars_next[lev][Vars::cons].nComp();

    RefineConsFromParent(lev, vars_next[lev][Vars::cons], ghost_cons, vars_next[lev-1][Vars::cons]);

    {
        MultiFab mf_v(vars_next[lev][Vars::cons].boxArray(), vars_next[lev][Vars::cons].DistributionMap(),
                      state_ncomp, 0);
        RefineConsFromParent(lev, mf_v, IntVect(0), vars_next[lev-1][Vars::cons], true);
        MultiFab::Copy(vars_next[lev][Vars::cons], mf_v, 0, 0, state_ncomp, 0);
    }

    if (m_plane_reader && !solveConfig.use_file_driven_bcs) {
        populate_from_boundary_planes(lev, {&vars_next[lev][Vars::cons], &vars_next[lev][Vars::xvel],
                                  &vars_next[lev][Vars::yvel], &vars_next[lev][Vars::zvel]}, time, true);
    }
    (*bcfuncs_cons[lev])(vars_next[lev][Vars::cons],vars_next[lev][Vars::xvel],vars_next[lev][Vars::yvel],
                         0,state_ncomp,ghost_cons,time,BoundaryFieldIds::state_bc,true);

    InterpFromCoarseLevel(mom_x_new[lev], IntVect{0}, IntVect{0}, mom_x_new[lev-1], 0, 0, 1,
                          geom[lev-1], geom[lev],
                          refRatio(lev-1), face_interp_ptr, domain_bc_records, BoundaryFieldIds::x_vel_bc);

    InterpFromCoarseLevel(mom_y_new[lev], IntVect{0}, IntVect{0}, mom_y_new[lev-1], 0, 0, 1,
                          geom[lev-1], geom[lev],
                          refRatio(lev-1), face_interp_ptr, domain_bc_records, BoundaryFieldIds::y_vel_bc);

    InterpFromCoarseLevel(mom_z_new[lev],  IntVect{0}, IntVect{0}, mom_z_new[lev-1], 0, 0, 1,
                          geom[lev-1], geom[lev],
                          refRatio(lev-1), face_interp_ptr, domain_bc_records, BoundaryFieldIds::z_vel_bc);
    cell_vol_frac = nullptr;
    if (solveConfig.terrain_mode == TerrainKind::EB) {
        cell_vol_frac = &((get_level_embedded_boundary(lev).get_readonly_eb_factory())->getVolFrac());
    }

    VelocityFromMomentum(vars_next[lev][Vars::xvel],
                       vars_next[lev][Vars::yvel],
                       vars_next[lev][Vars::zvel],
                       vars_next[lev][Vars::cons],
                         mom_x_new[lev],
                         mom_y_new[lev],
                         mom_z_new[lev],
                       Geom(lev).Domain(),
                       domain_bc_records, cell_vol_frac, iface_side_arrays(lev, vars_next[lev][Vars::cons]));

    IntVect ghost_vels = vars_next[lev][Vars::xvel].nGrowVect();

    if (m_plane_reader && !solveConfig.use_file_driven_bcs) {
        populate_from_boundary_planes(lev, {&vars_next[lev][Vars::cons], &vars_next[lev][Vars::xvel],
                                  &vars_next[lev][Vars::yvel], &vars_next[lev][Vars::zvel]}, time);
    }

    (*bcfuncs_u[lev])(vars_next[lev][Vars::xvel],vars_next[lev][Vars::xvel],vars_next[lev][Vars::yvel],
                      ghost_vels,time,BoundaryFieldIds::x_vel_bc,true);
    (*bcfuncs_v[lev])(vars_next[lev][Vars::yvel],vars_next[lev][Vars::xvel],vars_next[lev][Vars::yvel],
                      ghost_vels,time,BoundaryFieldIds::y_vel_bc,true);
    (*bcfuncs_w[lev])(vars_next[lev][Vars::zvel],vars_next[lev][Vars::xvel],vars_next[lev][Vars::yvel],
                      ghost_vels,time,BoundaryFieldIds::z_vel_bc,true);

}

void
ATMSIM::PopulateIntermediatePatch (int lev, double t_fill_now,
                            const Vector<MultiFab*>& mfs_velocity,
                            const Vector<MultiFab*>& mfs_momentum,
                            int cons_grow_width, int vel_grow_width, bool state_only,
                            int cons_comp_start, int state_ncomp)
{
    BL_PROFILE_VAR("PopulateIntermediatePatch()",PopulateIntermediatePatch);
    Interpolater* mapper;

    Real time = static_cast<Real>(t_fill_now);

    PhysBCFunctNoOp noop_bc;

    if (lev>0) {
        if (iface_fill_set_width > 0) {
            CellPatchers[lev-1].ApplySetRegion(*mfs_velocity[Vars::cons], t_fill_now, noop_bc, domain_bc_records);
        }
        if ( !state_only && (iface_fill_set_width >= 0) ) {
            FillSetMomentaSeam(lev, t_fill_now, *mfs_momentum[InteriorVarIds::xmom], *mfs_momentum[InteriorVarIds::ymom],
                             *mfs_momentum[InteriorVarIds::zmom]);
        }
    }


    if (!state_only) {
        AMREX_ALWAYS_ASSERT(mfs_momentum.size() == InteriorVarIds::NumTypes);
        AMREX_ALWAYS_ASSERT(mfs_velocity.size() == Vars::NumTypes);
    }

    if (!state_only) {
        if (xflux_mask_mf[lev]) {
            MultiplyByMask(*mfs_momentum[InteriorVarIds::xmom], *xflux_mask_mf[lev]);
        }
        if (yflux_mask_mf[lev]) {
            MultiplyByMask(*mfs_momentum[InteriorVarIds::ymom], *yflux_mask_mf[lev]);
        }
        if (zflux_mask_mf[lev]) {
            MultiplyByMask(*mfs_momentum[InteriorVarIds::zmom], *zflux_mask_mf[lev]);
        }
    }

    if (lev == 0)
    {

        if (!state_only)
        {
            const MultiFab* cell_vol_frac = nullptr;
            if (solveConfig.terrain_mode == TerrainKind::EB) {
                cell_vol_frac = &((get_level_embedded_boundary(lev).get_readonly_eb_factory())->getVolFrac());
            }

            VelocityFromMomentum(*mfs_velocity[Vars::xvel], *mfs_velocity[Vars::yvel], *mfs_velocity[Vars::zvel],
                               *mfs_velocity[Vars::cons],
                               *mfs_momentum[InteriorVarIds::xmom], *mfs_momentum[InteriorVarIds::ymom], *mfs_momentum[InteriorVarIds::zmom],
                                Geom(lev).Domain(), domain_bc_records, cell_vol_frac);
        }
    }
    else
    {
        MultiFab mf(mfs_velocity[Vars::cons]->boxArray(),mfs_velocity[Vars::cons]->DistributionMap(),
                    mfs_velocity[Vars::cons]->nComp()   ,mfs_velocity[Vars::cons]->nGrowVect());
        mf.setVal(sentinel_large_value);
        MultiFab::Copy(mf,*mfs_velocity[Vars::cons],ConsDensity_comp,ConsDensity_comp,1,mf.nGrowVect());

        const TimeSourceKind coarse_time_sel = pick_time_level(t_fill_now, t_old[lev-1], t_new[lev-1]);

        const double tref = t_new[lev-1];
        const Real offset_time = static_cast<Real>(t_fill_now - tref);
        Vector<Real> ctime  = {static_cast<Real>(t_old[lev-1] - tref), Real(0)};
        Vector<Real> ftime  = {offset_time, offset_time};

        Vector<MultiFab*> fmf = {mfs_velocity[Vars::cons],mfs_velocity[Vars::cons]};
        Vector<MultiFab*> cmf = pick_time_slices(coarse_time_sel, vars_prev[lev-1][Vars::cons], vars_next[lev-1][Vars::cons]);

        PopulateTwoLevelCons(lev, mf, IntVect{cons_grow_width}, offset_time, cmf, ctime, fmf, ftime,
                               cons_comp_start, cons_comp_start, state_ncomp, cons_comp_start);

        if (m_plane_reader && !solveConfig.use_file_driven_bcs) {
            populate_from_boundary_planes(lev, {&mf, mfs_velocity[Vars::xvel], mfs_velocity[Vars::yvel], mfs_velocity[Vars::zvel]},
                                t_fill_now, true);
        }
        bool do_fill_bnd = true; bool apply_terrain_correction = false;
        (*bcfuncs_cons[lev])(mf,*mfs_velocity[Vars::xvel],*mfs_velocity[Vars::yvel],
                             cons_comp_start,state_ncomp,IntVect{cons_grow_width},time,BoundaryFieldIds::state_bc,
                             do_fill_bnd, apply_terrain_correction);

        MultiFab::Copy(*mfs_velocity[Vars::cons],mf,cons_comp_start,cons_comp_start,state_ncomp,IntVect{cons_grow_width});


        if (!state_only)
        {
            const MultiFab* cell_vol_frac = nullptr;
            if (solveConfig.terrain_mode == TerrainKind::EB) {
                cell_vol_frac = &((get_level_embedded_boundary(lev).get_readonly_eb_factory())->getVolFrac());
            }

            VelocityFromMomentum(*mfs_velocity[Vars::xvel], *mfs_velocity[Vars::yvel], *mfs_velocity[Vars::zvel],
                               *mfs_velocity[Vars::cons],
                               *mfs_momentum[InteriorVarIds::xmom], *mfs_momentum[InteriorVarIds::ymom], *mfs_momentum[InteriorVarIds::zmom],
                                Geom(lev).Domain(), domain_bc_records, cell_vol_frac,
                                iface_side_arrays(lev, *mfs_velocity[Vars::cons]));

            mapper = &face_cons_linear_interp;


            MultiFab& mfu = *mfs_velocity[Vars::xvel];

            fmf = {&mfu,&mfu};
            cmf = pick_time_slices(coarse_time_sel, vars_prev[lev-1][Vars::xvel], vars_next[lev-1][Vars::xvel]);

            FillPatchTwoLevels(mfu, IntVect{vel_grow_width}, IntVect(0,0,0),
                               offset_time, cmf, ctime, fmf, ftime,
                               0, 0, 1, geom[lev-1], geom[lev],
                               refRatio(lev-1), mapper, domain_bc_records,
                               BoundaryFieldIds::x_vel_bc);


            MultiFab& mfv = *mfs_velocity[Vars::yvel];

            fmf = {&mfv,&mfv};
            cmf = pick_time_slices(coarse_time_sel, vars_prev[lev-1][Vars::yvel], vars_next[lev-1][Vars::yvel]);

            FillPatchTwoLevels(mfv, IntVect{vel_grow_width}, IntVect(0,0,0),
                               offset_time, cmf, ctime, fmf, ftime,
                               0, 0, 1, geom[lev-1], geom[lev],
                               refRatio(lev-1), mapper, domain_bc_records,
                               BoundaryFieldIds::y_vel_bc);


            MultiFab& mfw = *mfs_velocity[Vars::zvel];

            fmf = {&mfw,&mfw};
            cmf = pick_time_slices(coarse_time_sel, vars_prev[lev-1][Vars::zvel], vars_next[lev-1][Vars::zvel]);

            FillPatchTwoLevels(mfw, IntVect{vel_grow_width}, IntVect(0,0,0),
                               offset_time, cmf, ctime, fmf, ftime,
                               0, 0, 1, geom[lev-1], geom[lev],
                               refRatio(lev-1), mapper, domain_bc_records,
                               BoundaryFieldIds::z_vel_bc);
        }
    }

    IntVect ghost_cons = IntVect(cons_grow_width,cons_grow_width,cons_grow_width);
    IntVect ghost_vels = IntVect(vel_grow_width ,vel_grow_width ,vel_grow_width);

    bool do_fill_bnd = true;


    if (m_plane_reader && !solveConfig.use_file_driven_bcs) { populate_from_boundary_planes(lev,mfs_velocity,t_fill_now); }

    (*bcfuncs_cons[lev])(*mfs_velocity[Vars::cons],*mfs_velocity[Vars::xvel],*mfs_velocity[Vars::yvel],
                         cons_comp_start,state_ncomp,ghost_cons,time,BoundaryFieldIds::state_bc, do_fill_bnd);
    if (!state_only) {
        (*bcfuncs_u[lev])(*mfs_velocity[Vars::xvel],*mfs_velocity[Vars::xvel],*mfs_velocity[Vars::yvel],
                          ghost_vels,time,BoundaryFieldIds::x_vel_bc, do_fill_bnd);
        (*bcfuncs_v[lev])(*mfs_velocity[Vars::yvel],*mfs_velocity[Vars::xvel],*mfs_velocity[Vars::yvel],
                          ghost_vels,time,BoundaryFieldIds::y_vel_bc, do_fill_bnd);
        (*bcfuncs_w[lev])(*mfs_velocity[Vars::zvel],*mfs_velocity[Vars::xvel],*mfs_velocity[Vars::yvel],
                          ghost_vels,time,BoundaryFieldIds::z_vel_bc, do_fill_bnd);
    }

    if (!state_only)
    {
        const bool full_momentum_ghosts = solveConfig.use_numeric_mixing ||
                                    (solveConfig.terrain_mode == TerrainKind::EB);
        IntVect ngu = (!full_momentum_ghosts) ? IntVect(1,1,1) : mfs_velocity[Vars::xvel]->nGrowVect();
        IntVect ngv = (!full_momentum_ghosts) ? IntVect(1,1,1) : mfs_velocity[Vars::yvel]->nGrowVect();
        IntVect ngw = (!full_momentum_ghosts) ? IntVect(1,1,solveConfig.dycore_z_periodic_at(geom[lev].isPeriodic(2), lev) ? 1 : 0) : mfs_velocity[Vars::zvel]->nGrowVect();

        const MultiFab* cell_vol_frac = nullptr;
        if (solveConfig.terrain_mode == TerrainKind::EB) {
            cell_vol_frac = &((get_level_embedded_boundary(lev).get_readonly_eb_factory())->getVolFrac());
        }

        ComposeMomentumComps(*mfs_velocity[Vars::xvel], ngu,
                           *mfs_velocity[Vars::yvel], ngv,
                           *mfs_velocity[Vars::zvel], ngw,
                           *mfs_velocity[Vars::cons],
                           *mfs_momentum[InteriorVarIds::xmom], *mfs_momentum[InteriorVarIds::ymom], *mfs_momentum[InteriorVarIds::zmom],
                           Geom(lev).Domain(),
                           domain_bc_records, cell_vol_frac, iface_side_arrays(lev, *mfs_velocity[Vars::cons]));
    }

}

const iMultiFab&
ATMSIM::get_cf_solve_mask (int lev, int which, const BoxArray& ba,
                           const DistributionMapping& dm, const IntVect& ng)
{
    std::unique_ptr<iMultiFab>& mask = iface_implicit_masks[lev][which];
    if (!mask || mask->boxArray() != ba || mask->DistributionMap() != dm || mask->nGrowVect() != ng)
    {
        mask = std::make_unique<iMultiFab>(ba, dm, 1, ng);
        mask->BuildMask(geom[lev].Domain(), geom[lev].periodicity(), 0, 1, 0, 0);
    }
    return *mask;
}

void
ATMSIM::PopulateCoarseFineHaloForImplicit (int lev, double t_fill_now,
                                      MultiFab& cons,
                                      const Vector<int>& state_comp_ids,
                                      const Vector<MultiFab*>& mom)
{
    BL_PROFILE("PopulateCoarseFineHaloForImplicit()");
    AMREX_ALWAYS_ASSERT(lev > 0);

    const TimeSourceKind coarse_time_sel = pick_time_level(t_fill_now, t_old[lev-1], t_new[lev-1]);

    const double tref = t_new[lev-1];
    const Real offset_time = static_cast<Real>(t_fill_now - tref);
    Vector<Real> ctime  = {static_cast<Real>(t_old[lev-1] - tref), Real(0)};
    Vector<Real> ftime  = {offset_time, offset_time};

    auto copy_coarse_fine_halo = [&] (MultiFab& dst, const MultiFab& src, const iMultiFab& mask,
                               int scomp, int ncomp, const IntVect& ng)
    {
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(dst,TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box gbx = mfi.growntilebox(ng);
            const Array4<const int > m = mask.const_array(mfi);
            const Array4<const Real> s = src.const_array(mfi);
            const Array4<      Real> d = dst.array(mfi);
            ParallelFor(gbx, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
            {
                if (m(i,j,k)) { d(i,j,k,scomp+n) = s(i,j,k,scomp+n); }
            });
        }
    };

    const bool fill_momentum[AMREX_SPACEDIM] = {mom[0] != nullptr, mom[1] != nullptr, mom[2] != nullptr};

    const IntVect solved_ghost_width(0,0,1);
    const IntVect density_ghost_width(fill_momentum[0] ? 1 : 0, fill_momentum[1] ? 1 : 0, fill_momentum[2] ? 2 : 1);
    const IntVect ngm(0,0,1);

    const IntVect ngc(2);
    AMREX_ALWAYS_ASSERT(cons.nGrowVect().allGE(ngc));
    {
        Vector<int> comps = {ConsDensity_comp};
        for (int c : state_comp_ids) {
            AMREX_ALWAYS_ASSERT(c > ConsDensity_comp && c < cons.nComp());
            comps.push_back(c);
        }
        std::sort(comps.begin(), comps.end());
        comps.erase(std::unique(comps.begin(), comps.end()), comps.end());

        const iMultiFab& mask = get_cf_solve_mask(lev, 0, cons.boxArray(), cons.DistributionMap(), ngc);

        MultiFab tmp(cons.boxArray(), cons.DistributionMap(), cons.nComp(), ngc);
        Vector<MultiFab*> fmf = {&tmp, &tmp};
        Vector<MultiFab*> cmf = pick_time_slices(coarse_time_sel, vars_prev[lev-1][Vars::cons], vars_next[lev-1][Vars::cons]);

        const int ncomps = static_cast<int>(comps.size());
        for (int i0 = 0; i0 < ncomps; )
        {
            IntVect ngf = (comps[i0] == ConsDensity_comp) ? density_ghost_width : solved_ghost_width;
            int i1 = i0 + 1;
            while (i1 < ncomps && bc_comps_contiguous(comps[i1-1], comps[i1])) {
                ngf.max((comps[i1] == ConsDensity_comp) ? density_ghost_width : solved_ghost_width);
                ++i1;
            }
            const int scomp = comps[i0];
            const int ncomp = i1 - i0;

            MultiFab::Copy(tmp, cons, scomp, scomp, ncomp, ngf);
            FillPatchTwoLevels(tmp, ngf, IntVect(0,0,0),
                               offset_time, cmf, ctime, fmf, ftime,
                               scomp, scomp, ncomp, geom[lev-1], geom[lev],
                               refRatio(lev-1), &cell_cons_interp, domain_bc_records,
                               conserved_to_bc_comp(scomp));
            copy_coarse_fine_halo(cons, tmp, mask, scomp, ncomp, ngf);

            i0 = i1;
        }
    }

    const IntVect mask_ghost_width(1);
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
    {
        if (!fill_momentum[dir]) { continue; }
        MultiFab& momentum_dir = *mom[dir];
        AMREX_ALWAYS_ASSERT(momentum_dir.nGrowVect().allGE(mask_ghost_width));

        MultiFab vel(momentum_dir.boxArray(), momentum_dir.DistributionMap(), 1, ngm);
        vel.setVal(zero);

        Vector<MultiFab*> fmf = {&vel, &vel};
        Vector<MultiFab*> cmf = pick_time_slices(coarse_time_sel, vars_prev[lev-1][Vars::xvel+dir],
                                                       vars_next[lev-1][Vars::xvel+dir]);
        FillPatchTwoLevels(vel, ngm, IntVect(0,0,0),
                           offset_time, cmf, ctime, fmf, ftime,
                           0, 0, 1, geom[lev-1], geom[lev],
                           refRatio(lev-1), &face_cons_linear_interp, domain_bc_records,
                           BoundaryFieldIds::x_vel_bc+dir);

        const int ioff = (dir == 0) ? 1 : 0;
        const int joff = (dir == 1) ? 1 : 0;
        const int koff = (dir == 2) ? 1 : 0;

        MultiFab tmp(momentum_dir.boxArray(), momentum_dir.DistributionMap(), 1, ngm);
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(tmp,TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box gbx = mfi.growntilebox(ngm);
            const Array4<const Real> u   = vel.const_array(mfi);
            const Array4<const Real> rho = cons.const_array(mfi);
            const Array4<      Real> m   = tmp.array(mfi);
            ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                m(i,j,k) = u(i,j,k) * half_value * (rho(i,j,k,ConsDensity_comp) + rho(i-ioff,j-joff,k-koff,ConsDensity_comp));
            });
        }

        const iMultiFab& mask = get_cf_solve_mask(lev, 1+dir, momentum_dir.boxArray(),
                                                     momentum_dir.DistributionMap(), mask_ghost_width);
        copy_coarse_fine_halo(momentum_dir, tmp, mask, 0, 1, ngm);
    }
}

void
ATMSIM::PopulateBoundaryCellVels (MultiFab& mf_cc_velocity, Geometry& lev_geom)
{
    Box domain(lev_geom.Domain());

    int ilo = domain.smallEnd(0), ihi = domain.bigEnd(0);
    int jlo = domain.smallEnd(1), jhi = domain.bigEnd(1);
    int klo = domain.smallEnd(2), khi = domain.bigEnd(2);

    mf_cc_velocity.FillBoundary(lev_geom.periodicity());

    int periodic_y_flag = (lev_geom.isPeriodic(1));
    int periodic_z_flag = (lev_geom.isPeriodic(2));

    for (MFIter mfi(mf_cc_velocity, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        const Array4<Real>& cc_vel_view = mf_cc_velocity.array(mfi);

        if (!lev_geom.isPeriodic(0)) {
            if (bx.smallEnd(0) <= ilo) {
                Real bc_normal_flip = ( (physical_bc_kind[0] == ATMSIM_BC::inviscid_wall   ) ||
                               (physical_bc_kind[0] == ATMSIM_BC::viscous_wall) ||
                               (physical_bc_kind[0] == ATMSIM_BC::symmetry    ) ) ? -one : one;
                Real tangent_sign = (physical_bc_kind[0] == ATMSIM_BC::viscous_wall) ? -one : one;
                Box gbx(bx); gbx.grow(1,periodic_y_flag); gbx.grow(2,periodic_z_flag);
                ParallelFor(makeSlab(gbx,0,ilo-1), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                {
                    cc_vel_view(i,j,k,0) = bc_normal_flip*cc_vel_view(ilo,j,k,0);
                    cc_vel_view(i,j,k,1) = tangent_sign*cc_vel_view(ilo,j,k,1);
                    cc_vel_view(i,j,k,2) = tangent_sign*cc_vel_view(ilo,j,k,2);
                });
            }

            if (bx.bigEnd(0) >= domain.bigEnd(0)) {
                Real bc_normal_flip = ( (physical_bc_kind[3] == ATMSIM_BC::inviscid_wall   ) ||
                               (physical_bc_kind[3] == ATMSIM_BC::viscous_wall) ||
                               (physical_bc_kind[3] == ATMSIM_BC::symmetry    ) ) ? -one : one;
                Real tangent_sign = (physical_bc_kind[3] == ATMSIM_BC::viscous_wall) ? -one : one;
                Box gbx(bx); gbx.grow(1,periodic_y_flag); gbx.grow(2,periodic_z_flag);
                ParallelFor(makeSlab(gbx,0,ihi+1), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                {
                    cc_vel_view(i,j,k,0) = bc_normal_flip*cc_vel_view(ihi,j,k,0);
                    cc_vel_view(i,j,k,1) = tangent_sign*cc_vel_view(ihi,j,k,1);
                    cc_vel_view(i,j,k,2) = tangent_sign*cc_vel_view(ihi,j,k,2);
                });
            }
        }

        if (!lev_geom.isPeriodic(1)) {
            if (bx.smallEnd(1) <= domain.smallEnd(1)) {
                Real bc_normal_flip = ( (physical_bc_kind[1] == ATMSIM_BC::inviscid_wall   ) ||
                               (physical_bc_kind[1] == ATMSIM_BC::viscous_wall) ||
                               (physical_bc_kind[1] == ATMSIM_BC::symmetry    ) ) ? -one : one;
                Real tangent_sign = (physical_bc_kind[1] == ATMSIM_BC::viscous_wall) ? -one : one;
                Box gbx(bx); gbx.grow(0,1); gbx.grow(2,periodic_z_flag);
                ParallelFor(makeSlab(gbx,1,jlo-1), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                {
                    cc_vel_view(i,j,k,0) = tangent_sign*cc_vel_view(i,jlo,k,0);
                    cc_vel_view(i,j,k,1) = bc_normal_flip*cc_vel_view(i,jlo,k,1);
                    cc_vel_view(i,j,k,2) = tangent_sign*cc_vel_view(i,jlo,k,2);
                });
            }

            if (bx.bigEnd(1) >= domain.bigEnd(1)) {
                Real bc_normal_flip = ( (physical_bc_kind[4] == ATMSIM_BC::inviscid_wall   ) ||
                               (physical_bc_kind[4] == ATMSIM_BC::viscous_wall) ||
                               (physical_bc_kind[4] == ATMSIM_BC::symmetry    ) ) ? -one : one;
                Real tangent_sign = (physical_bc_kind[4] == ATMSIM_BC::viscous_wall) ? -one : one;
                Box gbx(bx); gbx.grow(0,1); gbx.grow(2,periodic_z_flag);
                ParallelFor(makeSlab(gbx,1,jhi+1), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                {
                    cc_vel_view(i,j,k,0) = tangent_sign*cc_vel_view(i,jhi,k,0);
                    cc_vel_view(i,j,k,1) = bc_normal_flip*cc_vel_view(i,jhi,k,1);
                    cc_vel_view(i,j,k,2) = tangent_sign*cc_vel_view(i,jhi,k,2);
                });
            }
        }

        if (!lev_geom.isPeriodic(2)) {
            if (bx.smallEnd(2) <= domain.smallEnd(2)) {
                Real bc_normal_flip = ( (physical_bc_kind[2] == ATMSIM_BC::inviscid_wall   ) ||
                               (physical_bc_kind[2] == ATMSIM_BC::viscous_wall) ||
                               (physical_bc_kind[2] == ATMSIM_BC::symmetry    ) ) ? -one : one;
                Real tangent_sign = (physical_bc_kind[2] == ATMSIM_BC::viscous_wall) ? -one : one;
                Box gbx(bx); gbx.grow(0,1); gbx.grow(1,1);
                ParallelFor(makeSlab(gbx,2,klo-1), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                {
                    cc_vel_view(i,j,k,0) = tangent_sign*cc_vel_view(i,j,klo,0);
                    cc_vel_view(i,j,k,1) = tangent_sign*cc_vel_view(i,j,klo,1);
                    cc_vel_view(i,j,k,2) = bc_normal_flip*cc_vel_view(i,j,klo,2);
                });
            }

            if (bx.bigEnd(2) >= domain.bigEnd(2)) {
                Real bc_normal_flip = ( (physical_bc_kind[5] == ATMSIM_BC::inviscid_wall   ) ||
                               (physical_bc_kind[5] == ATMSIM_BC::viscous_wall) ||
                               (physical_bc_kind[5] == ATMSIM_BC::symmetry    ) ) ? -one : one;
                Real tangent_sign = (physical_bc_kind[5] == ATMSIM_BC::viscous_wall) ? -one : one;
                Box gbx(bx); gbx.grow(0,1); gbx.grow(1,1);
                ParallelFor(makeSlab(gbx,2,khi+1), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                {
                    cc_vel_view(i,j,k,0) = tangent_sign*cc_vel_view(i,j,khi,0);
                    cc_vel_view(i,j,k,1) = tangent_sign*cc_vel_view(i,j,khi,1);
                    cc_vel_view(i,j,k,2) = bc_normal_flip*cc_vel_view(i,j,khi,2);
                });
            }
        }
    }

    mf_cc_velocity.FillBoundary(lev_geom.periodicity());
}
