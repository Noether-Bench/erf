#include <ATMSIM.H>
#include "AtmSim_Constants.H"
#include <AtmSim_PhysBCFunctor.H>
#include <AtmSim_IndexMap.H>
#include <ATMSIM_TimeInterpolatedData.H>
#include <AtmSim_FillPatcher.H>
#include <ATMSIM_Utils.H>

using namespace amrex;

void
ATMSIM::PopulateFineLevelPatch (int lev, double t_fill_now,
                         const Vector<MultiFab*>& mfs_velocity,
                         const Vector<MultiFab*>& mfs_momentum,
                         bool fill_set_enabled, bool state_only, bool perturb_interp_ok,
                         bool jac_weighted_flag)
{
    BL_PROFILE_VAR("ATMSIM::PopulateFineLevelPatch()",ATMSIM_GhostFillFineLevel);

    AMREX_ALWAYS_ASSERT(lev > 0);

    Real time = static_cast<Real>(t_fill_now);

    Interpolater* mapper = nullptr;

    PhysBCFunctNoOp noop_bc;

    IntVect ghost_cons = mfs_velocity[Vars::cons]->nGrowVect();
    IntVect ghost_vels = mfs_velocity[Vars::xvel]->nGrowVect();

    const TimeSourceKind fine_time_select = pick_time_level(t_fill_now, t_old[lev  ], t_new[lev  ]);
    const TimeSourceKind coarse_time_sel = pick_time_level(t_fill_now, t_old[lev-1], t_new[lev-1]);

    const double tref = t_new[lev-1];
    const Real offset_time = static_cast<Real>(t_fill_now - tref);
    Vector<Real> ftime  = {static_cast<Real>(t_old[lev  ] - tref), static_cast<Real>(t_new[lev  ] - tref)};
    Vector<Real> ctime  = {static_cast<Real>(t_old[lev-1] - tref), static_cast<Real>(t_new[lev-1] - tref)};

    Vector<MultiFab*> fmf = pick_time_slices(fine_time_select, vars_prev[lev  ][Vars::cons], vars_next[lev  ][Vars::cons]);
    Vector<MultiFab*> cmf = pick_time_slices(coarse_time_sel, vars_prev[lev-1][Vars::cons], vars_next[lev-1][Vars::cons]);

    if (fill_set_enabled && !state_only) {
        {
            const IntVect density_ghost_width(1,1,1);
            MultiFab density_mf(mfs_velocity[Vars::cons]->boxArray(),
                            mfs_velocity[Vars::cons]->DistributionMap(), 1, density_ghost_width);
            PopulateTwoLevelCons(lev, density_mf, density_ghost_width, offset_time, cmf, ctime, fmf, ftime,
                                   ConsDensity_comp, 0, 1, BoundaryFieldIds::state_bc, perturb_interp_ok);
            MultiFab::Copy(*mfs_velocity[Vars::cons], density_mf, 0, ConsDensity_comp, 1, density_ghost_width);
            if (m_plane_reader && !solveConfig.use_file_driven_bcs) {
                populate_from_boundary_planes(lev, mfs_velocity, t_fill_now, true);
            }
            (*bcfuncs_cons[lev])(*mfs_velocity[Vars::cons],
                                 *mfs_velocity[Vars::xvel], *mfs_velocity[Vars::yvel],
                                 ConsDensity_comp, 1, density_ghost_width, time, BoundaryFieldIds::state_bc, true);
        }
    }

    if (fill_set_enabled) {
        if (iface_fill_set_width > 0) {
            CellPatchers[lev-1].ApplySetRegion(*mfs_velocity[Vars::cons], t_fill_now, noop_bc, domain_bc_records);
        }
        if (iface_fill_set_width >= 0 && !state_only) {

            const MultiFab* cell_vol_frac = nullptr;
            if (solveConfig.terrain_mode == TerrainKind::EB) {
                cell_vol_frac = &((get_level_embedded_boundary(lev).get_readonly_eb_factory())->getVolFrac());
            }

            ComposeMomentumComps(*mfs_velocity[Vars::xvel], IntVect{0},
                               *mfs_velocity[Vars::yvel], IntVect{0},
                               *mfs_velocity[Vars::zvel], IntVect{0},
                               *mfs_velocity[Vars::cons],
                               *mfs_momentum[InteriorVarIds::xmom],
                               *mfs_momentum[InteriorVarIds::ymom],
                               *mfs_momentum[InteriorVarIds::zmom],
                               Geom(lev).Domain(),
                               domain_bc_records, cell_vol_frac);

            FillSetMomentaSeam(lev, t_fill_now, *mfs_momentum[InteriorVarIds::xmom], *mfs_momentum[InteriorVarIds::ymom],
                             *mfs_momentum[InteriorVarIds::zmom]);

            VelocityFromMomentum(*mfs_velocity[Vars::xvel], *mfs_velocity[Vars::yvel], *mfs_velocity[Vars::zvel],
                               *mfs_velocity[Vars::cons],
                               *mfs_momentum[InteriorVarIds::xmom],
                               *mfs_momentum[InteriorVarIds::ymom],
                               *mfs_momentum[InteriorVarIds::zmom],
                               Geom(lev).Domain(),
                               domain_bc_records, cell_vol_frac);
        }
    }

    MultiFab mf_c(mfs_velocity[Vars::cons]->boxArray(),mfs_velocity[Vars::cons]->DistributionMap(),
                  mfs_velocity[Vars::cons]->nComp()   ,mfs_velocity[Vars::cons]->nGrowVect());

    PopulateTwoLevelCons(lev, mf_c, ghost_cons, offset_time, cmf, ctime, fmf, ftime,
                           0, 0, mf_c.nComp(), BoundaryFieldIds::state_bc, perturb_interp_ok);

    mf_c.setDomainBndry(sentinel_large_value,geom[lev]);

    if (jac_weighted_flag) {
        MultiFab mf_v(mf_c.boxArray(), mf_c.DistributionMap(), mf_c.nComp(), 0);
        PopulateTwoLevelCons(lev, mf_v, IntVect(0), offset_time, cmf, ctime, fmf, ftime,
                               0, 0, mf_v.nComp(), BoundaryFieldIds::state_bc, perturb_interp_ok, true);
        MultiFab::Copy(mf_c, mf_v, 0, 0, mf_v.nComp(), 0);
    }

    MultiFab::Copy(*mfs_velocity[Vars::cons],mf_c,0,0,mf_c.nComp(),mf_c.nGrowVect());


    if (!state_only)
    {
            mapper = &face_cons_linear_interp;

            MultiFab& map_factor_u = *mfs_velocity[Vars::xvel];
            MultiFab& mf_v = *mfs_velocity[Vars::yvel];
            MultiFab& mf_w = *mfs_velocity[Vars::zvel];

            Vector<MultiFab*> fine_xvel_mfs; Vector<MultiFab*> fine_yvel_mfs; Vector<MultiFab*> fine_zvel_mfs;
            Vector<MultiFab*> coarse_xvel_mfs; Vector<MultiFab*> coarse_yvel_mfs; Vector<MultiFab*> coarse_zvel_mfs;


            fine_xvel_mfs = pick_time_slices(fine_time_select, vars_prev[lev  ][Vars::xvel], vars_next[lev  ][Vars::xvel]);
            fine_yvel_mfs = pick_time_slices(fine_time_select, vars_prev[lev  ][Vars::yvel], vars_next[lev  ][Vars::yvel]);
            fine_zvel_mfs = pick_time_slices(fine_time_select, vars_prev[lev  ][Vars::zvel], vars_next[lev  ][Vars::zvel]);
            coarse_xvel_mfs = pick_time_slices(coarse_time_sel, vars_prev[lev-1][Vars::xvel], vars_next[lev-1][Vars::xvel]);
            coarse_yvel_mfs = pick_time_slices(coarse_time_sel, vars_prev[lev-1][Vars::yvel], vars_next[lev-1][Vars::yvel]);
            coarse_zvel_mfs = pick_time_slices(coarse_time_sel, vars_prev[lev-1][Vars::zvel], vars_next[lev-1][Vars::zvel]);

            FillPatchTwoLevels(map_factor_u, ghost_vels, IntVect(0,0,0),
                               offset_time, coarse_xvel_mfs, ctime, fine_xvel_mfs, ftime,
                               0, 0, 1, geom[lev-1], geom[lev],
                               refRatio(lev-1), mapper, domain_bc_records,
                               BoundaryFieldIds::x_vel_bc);

            FillPatchTwoLevels(mf_v, ghost_vels, IntVect(0,0,0),
                               offset_time, coarse_yvel_mfs, ctime, fine_yvel_mfs, ftime,
                               0, 0, 1, geom[lev-1], geom[lev],
                               refRatio(lev-1), mapper, domain_bc_records,
                               BoundaryFieldIds::y_vel_bc);

            bool do_fill_bnd = true;
            (*bcfuncs_u[lev])(*mfs_velocity[Vars::xvel],*mfs_velocity[Vars::xvel],*mfs_velocity[Vars::yvel],
                              ghost_vels,time,BoundaryFieldIds::x_vel_bc, do_fill_bnd);
            (*bcfuncs_v[lev])(*mfs_velocity[Vars::yvel],*mfs_velocity[Vars::xvel],*mfs_velocity[Vars::yvel],
                              ghost_vels,time,BoundaryFieldIds::y_vel_bc, do_fill_bnd);


            FillPatchTwoLevels(mf_w, ghost_vels, IntVect(0,0,0),
                               offset_time, coarse_zvel_mfs, ctime, fine_zvel_mfs, ftime,
                               0, 0, 1, geom[lev-1], geom[lev],
                               refRatio(lev-1), mapper, domain_bc_records,
                               BoundaryFieldIds::z_vel_bc);
    }

    int cons_comp_start = 0;
    int state_ncomp = mfs_velocity[Vars::cons]->nComp();

    bool do_fill_bnd = true;

    if (m_plane_reader && !solveConfig.use_file_driven_bcs) { populate_from_boundary_planes(lev,mfs_velocity,t_fill_now); }

    (*bcfuncs_cons[lev])(*mfs_velocity[Vars::cons],*mfs_velocity[Vars::xvel],*mfs_velocity[Vars::yvel],
                         cons_comp_start,state_ncomp,ghost_cons,time,BoundaryFieldIds::state_bc, do_fill_bnd);
    if (!state_only) {
        (*bcfuncs_w[lev])(*mfs_velocity[Vars::zvel],*mfs_velocity[Vars::xvel],*mfs_velocity[Vars::yvel],
                          ghost_vels,time,BoundaryFieldIds::z_vel_bc, do_fill_bnd);
    }
}

bool
ATMSIM::jac_weighted_interp () const
{
    return (SolverSettings::grid_kind == MeshType::VaryingSpacing) &&
           (solveConfig.terrain_mode != TerrainKind::EB);
}

void
ATMSIM::PopulateCoarseLevelPatch (int lev, double t_fill_now,
                         const Vector<MultiFab*>& mfs_velocity,
                         bool state_only)
{
    BL_PROFILE_VAR("ATMSIM::PopulateCoarseLevelPatch()",ATMSIM_GhostFillCoarseLevel);

    AMREX_ALWAYS_ASSERT(lev == 0);

    Real time = static_cast<Real>(t_fill_now);

    IntVect ghost_cons = mfs_velocity[Vars::cons]->nGrowVect();
    IntVect ghost_vels = mfs_velocity[Vars::xvel]->nGrowVect();

    const TimeSourceKind fine_time_select = pick_time_level(t_fill_now, t_old[lev], t_new[lev]);

    const double tref = t_new[lev];
    const Real offset_time = static_cast<Real>(t_fill_now - tref);
    Vector<Real> ftime  = {static_cast<Real>(t_old[lev] - tref), Real(0)};


    Vector<MultiFab*> fmf;
    Vector<MultiFab*> fine_xvel_mfs;
    Vector<MultiFab*> fine_yvel_mfs;
    Vector<MultiFab*> fine_zvel_mfs;

    fmf = pick_time_slices(fine_time_select, vars_prev[lev][Vars::cons], vars_next[lev][Vars::cons]);

    const int  ncomp = mfs_velocity[Vars::cons]->nComp();

    FillPatchSingleLevel(*mfs_velocity[Vars::cons], ghost_cons, offset_time, fmf, IntVect(0,0,0), ftime,
                         0, 0, ncomp, geom[lev]);

    if (!state_only) {
        fine_xvel_mfs = pick_time_slices(fine_time_select, vars_prev[lev][Vars::xvel], vars_next[lev][Vars::xvel]);
        fine_yvel_mfs = pick_time_slices(fine_time_select, vars_prev[lev][Vars::yvel], vars_next[lev][Vars::yvel]);
        fine_zvel_mfs = pick_time_slices(fine_time_select, vars_prev[lev][Vars::zvel], vars_next[lev][Vars::zvel]);
        FillPatchSingleLevel(*mfs_velocity[Vars::xvel], ghost_vels, offset_time, fine_xvel_mfs,
                             IntVect(0,0,0), ftime,  0, 0, 1, geom[lev]);

        FillPatchSingleLevel(*mfs_velocity[Vars::yvel], ghost_vels, offset_time, fine_yvel_mfs,
                             IntVect(0,0,0), ftime,  0, 0, 1, geom[lev]);

        FillPatchSingleLevel(*mfs_velocity[Vars::zvel], ghost_vels, offset_time, fine_zvel_mfs,
                             IntVect(0,0,0), ftime,  0, 0, 1, geom[lev]);
    }

    int cons_comp_start = 0;
    int state_ncomp = mfs_velocity[Vars::cons]->nComp();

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
}

namespace {
void
offset_by_base_state (MultiFab& mf, const IntVect& ng, const Box& region, const MultiFab& bs,
               const Periodicity& period, Real sign, int ir, int irt, int iqv)
{
    MultiFab b(mf.boxArray(), mf.DistributionMap(), 3, ng);
    b.setVal(sentinel_large_value);
    b.ParallelCopy(bs, ReferenceProfile::base_density_comp , 0, 1, bs.nGrowVect(), ng, period);
    b.ParallelCopy(bs, ReferenceProfile::base_theta_comp, 1, 1, bs.nGrowVect(), ng, period);
    if (iqv >= 0) {
        b.ParallelCopy(bs, ReferenceProfile::base_vapor_comp, 2, 1, bs.nGrowVect(), ng, period);
    }

    for (MFIter mfi(mf); mfi.isValid(); ++mfi) {
        const Box bx = amrex::grow(mfi.validbox(), ng) & region;
        if (bx.isEmpty()) { continue; }
        const auto& field_view_arr = mf.array(mfi);
        const auto& base_view_arr = b.const_array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const Real r0 = base_view_arr(i,j,k,0);
            if (ir  >= 0) { field_view_arr(i,j,k,ir ) += sign * r0; }
            if (irt >= 0) { field_view_arr(i,j,k,irt) += sign * r0 * base_view_arr(i,j,k,1); }
            if (iqv >= 0) { field_view_arr(i,j,k,iqv) += sign * r0 * base_view_arr(i,j,k,2); }
        });
    }
}

void
scale_by_jacobian (MultiFab& mf, const IntVect& ng, const MultiFab& detJ, const Geometry& geom,
               bool divide, const int* skip = nullptr)
{
    MultiFab d(mf.boxArray(), mf.DistributionMap(), 1, ng);
    d.setVal(sentinel_large_value);
    d.ParallelCopy(detJ, 0, 0, 1, detJ.nGrowVect(), ng, geom.periodicity());

    const int klo   = geom.Domain().smallEnd(2);
    const int khi   = geom.Domain().bigEnd(2);
    const int ncomp = mf.nComp();
    for (MFIter mfi(mf); mfi.isValid(); ++mfi) {
        const Box bx = amrex::grow(mfi.validbox(), ng);
        const auto& field_view_arr = mf.array(mfi);
        const auto& field_arr = d.const_array(mfi);
        ParallelFor(bx, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            if (skip && skip[n]) { return; }
            const int kk = amrex::min(amrex::max(k, klo), khi);
            if (divide) {
                field_view_arr(i,j,k,n) /= field_arr(i,j,kk);
            } else {
                field_view_arr(i,j,k,n) *= field_arr(i,j,kk);
            }
        });
    }
}
struct SpecificVarMap
{
    Gpu::DeviceVector<int> mask;
    int ir = -1;
    bool any = false;

    SpecificVarMap (int scomp, int ncomp, bool moisture_flag)
    {
        Vector<int> h(ncomp, 0);
        ir = ConsDensity_comp - scomp;
        if (ir >= 0 && ir < ncomp) {
            for (int n = 0; n < ncomp; ++n) {
                const int c = scomp + n;
                if (c == ConsDensity_comp || c == RhoPotTemp_comp || (moisture_flag && c == RhoMoist1_comp)) { continue; }
                h[n] = 1;
                any  = true;
            }
        }
        mask.resize(ncomp);
        Gpu::copy(Gpu::hostToDevice, h.begin(), h.end(), mask.begin());
    }
};

void
switch_specific_form (MultiFab& mf, const IntVect& ng, const Box& region, const SpecificVarMap& sc,
                  bool to_specific_form)
{
    if (!sc.any) { return; }
    const int* mask = sc.mask.data();
    const int  ir   = sc.ir;
    const int  ncomp = mf.nComp();
    for (MFIter mfi(mf); mfi.isValid(); ++mfi) {
        const Box bx = amrex::grow(mfi.validbox(), ng) & region;
        if (bx.isEmpty()) { continue; }
        const auto& m = mf.array(mfi);
        ParallelFor(bx, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            if (!mask[n]) { return; }
            if (to_specific_form) {
                m(i,j,k,n) /= m(i,j,k,ir);
            } else {
                m(i,j,k,n) *= m(i,j,k,ir);
            }
        });
    }
}

void
rescale_to_coarse_totals (MultiFab& fine, const MultiFab& crse, const SpecificVarMap& sc, const IntVect& rr,
                   const MultiFab* fine_jacobian, const MultiFab* coarse_jacobian,
                   const Geometry& fgeom, const Geometry& cgeom)
{
    if (!sc.any) { return; }

    MultiFab Jf(fine.boxArray(), fine.DistributionMap(), 1, 0);
    Jf.setVal(one);
    if (fine_jacobian) {
        Jf.ParallelCopy(*fine_jacobian, 0, 0, 1, fine_jacobian->nGrowVect(), IntVect(0), fgeom.periodicity());
    }
    MultiFab Jc(crse.boxArray(), crse.DistributionMap(), 1, crse.nGrowVect());
    Jc.setVal(one);
    if (coarse_jacobian) {
        Jc.ParallelCopy(*coarse_jacobian, 0, 0, 1, coarse_jacobian->nGrowVect(), crse.nGrowVect(), cgeom.periodicity());
    }

    const int* mask = sc.mask.data();
    const int  ir   = sc.ir;
    const int  ncomp = fine.nComp();
    const Real nfine = static_cast<Real>(rr[0]*rr[1]*rr[2]);
    const int rx = rr[0], ry = rr[1], rz = rr[2];

    for (MFIter mfi(fine); mfi.isValid(); ++mfi) {
        const Box fbx = mfi.validbox();
        const Box cbx = amrex::coarsen(fbx, rr);
        const Box cgb = crse[mfi].box();
        const auto& f  = fine.array(mfi);
        const auto& c  = crse.const_array(mfi);
        const auto& jf = Jf.const_array(mfi);
        const auto& jc = Jc.const_array(mfi);
        const auto clo = lbound(cgb);
        const auto chi = ubound(cgb);
        ParallelFor(cbx, ncomp, [=] AMREX_GPU_DEVICE (int ic, int jc_, int kc, int n) noexcept
        {
            if (!mask[n]) { return; }
            const Box child_cells_box(IntVect(ic*rx, jc_*ry, kc*rz), IntVect(ic*rx+rx-1, jc_*ry+ry-1, kc*rz+rz-1));
            if (!fbx.contains(child_cells_box) || !cgb.contains(IntVect(ic,jc_,kc))) { return; }

            Real mass = zero, amount = zero;
            for (int k = child_cells_box.smallEnd(2); k <= child_cells_box.bigEnd(2); ++k) {
            for (int j = child_cells_box.smallEnd(1); j <= child_cells_box.bigEnd(1); ++j) {
            for (int i = child_cells_box.smallEnd(0); i <= child_cells_box.bigEnd(0); ++i) {
                mass   += jf(i,j,k) * f(i,j,k,ir);
                amount += jf(i,j,k) * f(i,j,k,n);
            }}}
            const Real Sc     = c(ic,jc_,kc,n);
            const Real target = nfine * jc(ic,jc_,kc) * c(ic,jc_,kc,ir) * Sc;
            const Real delta  = (target - amount) / mass;

            Real lo = Sc, hi = Sc;
            for (int kk = amrex::max(kc-1,clo.z); kk <= amrex::min(kc+1,chi.z); ++kk) {
            for (int jj = amrex::max(jc_-1,clo.y); jj <= amrex::min(jc_+1,chi.y); ++jj) {
            for (int ii = amrex::max(ic-1,clo.x); ii <= amrex::min(ic+1,chi.x); ++ii) {
                lo = amrex::min(lo, c(ii,jj,kk,n));
                hi = amrex::max(hi, c(ii,jj,kk,n));
            }}}

            bool in_range = true;
            for (int k = child_cells_box.smallEnd(2); k <= child_cells_box.bigEnd(2); ++k) {
            for (int j = child_cells_box.smallEnd(1); j <= child_cells_box.bigEnd(1); ++j) {
            for (int i = child_cells_box.smallEnd(0); i <= child_cells_box.bigEnd(0); ++i) {
                const Real S = f(i,j,k,n) / f(i,j,k,ir) + delta;
                if (S < lo || S > hi) { in_range = false; }
            }}}

            for (int k = child_cells_box.smallEnd(2); k <= child_cells_box.bigEnd(2); ++k) {
            for (int j = child_cells_box.smallEnd(1); j <= child_cells_box.bigEnd(1); ++j) {
            for (int i = child_cells_box.smallEnd(0); i <= child_cells_box.bigEnd(0); ++i) {
                const Real S = (in_range) ? f(i,j,k,n) / f(i,j,k,ir) + delta : Sc;
                f(i,j,k,n) = f(i,j,k,ir) * S;
            }}}
        });
    }
}
}

void
ATMSIM::PopulateTwoLevelCons (int lev, MultiFab& mf, const IntVect& nghost, Real time,
                             const Vector<MultiFab*>& cmf, const Vector<Real>& ctime,
                             const Vector<MultiFab*>& fmf, const Vector<Real>& ftime,
                             int scomp, int dcomp, int ncomp, int bccomp,
                             bool disturbance_form, bool jac_weighted_flag)
{
    AMREX_ALWAYS_ASSERT(!jac_weighted_flag || nghost == IntVect(0));

    Interpolater* mapper = &cell_cons_interp;

    const int ir  = ConsDensity_comp      - scomp;
    const int irt = RhoPotTemp_comp - scomp;
    const int iqv = RhoMoist1_comp    - scomp;
    const bool moisture_present = (solveConfig.moist_physics_kind != MoistureScheme::None);
    const bool has_density_comp  = (ir  >= 0 && ir  < ncomp);
    const bool has_rho_theta_comp = (irt >= 0 && irt < ncomp);
    const bool has_vapor_comp = moisture_present && (iqv >= 0 && iqv < ncomp);

    const bool use_perturb_interp = disturbance_interp && disturbance_form && (has_density_comp || has_rho_theta_comp || has_vapor_comp);

    if (!use_perturb_interp && !jac_weighted_flag) {
        FillPatchTwoLevels(mf, nghost, IntVect(0,0,0), time, cmf, ctime, fmf, ftime,
                           scomp, dcomp, ncomp, geom[lev-1], geom[lev],
                           refRatio(lev-1), mapper, domain_bc_records, bccomp);
        return;
    }

    const MultiFab& coarse_base_mf = background_state[lev-1];
    const MultiFab& fine_base_mf = background_state[lev  ];
    const Geometry& cgeom   = geom[lev-1];
    const Geometry& fgeom   = geom[lev  ];

    const int density_comp_p  = (has_density_comp ) ? ir  : -1;
    const int rho_theta_comp_p = (has_rho_theta_comp) ? irt : -1;
    const int vapor_comp_p = (has_vapor_comp) ? iqv : -1;

    const Box everywhere(IntVect(std::numeric_limits<int>::lowest()/2),
                         IntVect(std::numeric_limits<int>::max()/2));

    const SpecificVarMap sc(scomp, ncomp, moisture_present);
    const int* skip = (sc.any) ? sc.mask.data() : nullptr;
    std::unique_ptr<MultiFab> coarse_snapshot;
    const bool apply_jacobian = jac_weighted_flag && jac_weighted_interp();
    const MultiFab* fine_jacobian = (apply_jacobian) ? jacobian_cc[lev  ].get() : nullptr;
    const MultiFab* coarse_jacobian = (apply_jacobian) ? jacobian_cc[lev-1].get() : nullptr;

    auto pre_interp  = [&] (MultiFab& coarse_fill_buf, int, int) {
        switch_specific_form(coarse_fill_buf, IntVect(0), everywhere, sc, true);
        if (jac_weighted_flag && sc.any) {
            coarse_snapshot = std::make_unique<MultiFab>(coarse_fill_buf.boxArray(), coarse_fill_buf.DistributionMap(),
                                                    coarse_fill_buf.nComp(), 0);
            MultiFab::Copy(*coarse_snapshot, coarse_fill_buf, 0, 0, coarse_fill_buf.nComp(), 0);
        }
        if (use_perturb_interp) {
            offset_by_base_state(coarse_fill_buf, IntVect(0), everywhere, coarse_base_mf, cgeom.periodicity(), -one, density_comp_p, rho_theta_comp_p, vapor_comp_p);
        }
        if (apply_jacobian) {
            scale_by_jacobian(coarse_fill_buf, IntVect(0), *coarse_jacobian, cgeom, false, skip);
        }
    };
    auto post_interp = [&] (MultiFab& fine_fill_buf, int, int) {
        if (apply_jacobian) {
            scale_by_jacobian(fine_fill_buf, IntVect(0), *fine_jacobian, fgeom, true, skip);
        }
        if (use_perturb_interp) {
            offset_by_base_state(fine_fill_buf, IntVect(0), everywhere, fine_base_mf, fgeom.periodicity(),  one, density_comp_p, rho_theta_comp_p, vapor_comp_p);
        }
        switch_specific_form(fine_fill_buf, IntVect(0), everywhere, sc, false);
        if (coarse_snapshot) {
            rescale_to_coarse_totals(fine_fill_buf, *coarse_snapshot, sc, refRatio(lev-1),
                              fine_jacobian, coarse_jacobian, fgeom, cgeom);
            coarse_snapshot.reset();
        }
    };

    PhysBCFunctUseCoarseGhost ghostbc(*cmf[0], nghost, IntVect(0,0,0), refRatio(lev-1), mapper);
    FillPatchTwoLevels(mf, nghost, time, cmf, ctime, fmf, ftime, scomp, dcomp, ncomp,
                       cgeom, fgeom, ghostbc, 0, ghostbc, 0, refRatio(lev-1), mapper,
                       domain_bc_records, bccomp, pre_interp, post_interp);
}

void
ATMSIM::RefineConsFromParent (int lev, MultiFab& mf, const IntVect& nghost, const MultiFab& cmf,
                                bool jac_weighted_flag)
{
    AMREX_ALWAYS_ASSERT(!jac_weighted_flag || nghost == IntVect(0));

    Interpolater* mapper = &cell_cons_interp;
    const int ncomp = mf.nComp();
    const int iqv = (solveConfig.moist_physics_kind != MoistureScheme::None) ? RhoMoist1_comp : -1;

    if (!disturbance_interp && !jac_weighted_flag) {
        InterpFromCoarseLevel(mf, nghost, IntVect(0,0,0), cmf, 0, 0, ncomp,
                              geom[lev-1], geom[lev], refRatio(lev-1), mapper,
                              domain_bc_records, BoundaryFieldIds::state_bc);
        return;
    }

    AMREX_ALWAYS_ASSERT(!disturbance_interp ||
                        (mf.boxArray() == background_state[lev].boxArray() &&
                         mf.DistributionMap() == background_state[lev].DistributionMap()));

    const Geometry& cgeom = geom[lev-1];
    const Geometry& fgeom = geom[lev  ];
    const MultiFab& coarse_base_mf = background_state[lev-1];

    const Box everywhere(IntVect(std::numeric_limits<int>::lowest()/2),
                         IntVect(std::numeric_limits<int>::max()/2));
    const SpecificVarMap sc(0, ncomp, iqv >= 0);
    const int* skip = (sc.any) ? sc.mask.data() : nullptr;
    std::unique_ptr<MultiFab> coarse_snapshot;
    const bool apply_jacobian = jac_weighted_flag && jac_weighted_interp();
    const MultiFab* fine_jacobian = (apply_jacobian) ? jacobian_cc[lev  ].get() : nullptr;
    const MultiFab* coarse_jacobian = (apply_jacobian) ? jacobian_cc[lev-1].get() : nullptr;

    auto pre_interp = [&] (MultiFab& coarse_fill_buf, int, int) {
        switch_specific_form(coarse_fill_buf, coarse_fill_buf.nGrowVect(), everywhere, sc, true);
        if (jac_weighted_flag && sc.any) {
            coarse_snapshot = std::make_unique<MultiFab>(coarse_fill_buf.boxArray(), coarse_fill_buf.DistributionMap(),
                                                    coarse_fill_buf.nComp(), coarse_fill_buf.nGrowVect());
            MultiFab::Copy(*coarse_snapshot, coarse_fill_buf, 0, 0, coarse_fill_buf.nComp(), coarse_fill_buf.nGrowVect());
        }
        if (disturbance_interp) {
            offset_by_base_state(coarse_fill_buf, coarse_fill_buf.nGrowVect(), everywhere, coarse_base_mf, cgeom.periodicity(),
                          -one, ConsDensity_comp, RhoPotTemp_comp, iqv);
        }
        if (apply_jacobian) {
            scale_by_jacobian(coarse_fill_buf, coarse_fill_buf.nGrowVect(), *coarse_jacobian, cgeom, false, skip);
        }
    };
    auto post_interp = [] (FArrayBox&, const Box&, int, int) {};

    PhysBCFunctUseCoarseGhost ghostbc(cmf, nghost, IntVect(0,0,0), refRatio(lev-1), mapper);
    InterpFromCoarseLevel(mf, nghost, Real(0.0), cmf, 0, 0, ncomp, cgeom, fgeom,
                          ghostbc, 0, ghostbc, 0, refRatio(lev-1), mapper,
                          domain_bc_records, BoundaryFieldIds::state_bc, pre_interp, post_interp);

    if (apply_jacobian) {
        scale_by_jacobian(mf, IntVect(0), *fine_jacobian, fgeom, true, skip);
    }

    Box fdomain_g(fgeom.Domain());
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        if (fgeom.isPeriodic(d)) { fdomain_g.grow(d, nghost[d]); }
    }

    if (disturbance_interp) {
        offset_by_base_state(mf, nghost, fdomain_g, background_state[lev], fgeom.periodicity(),
                      one, ConsDensity_comp, RhoPotTemp_comp, iqv);
    }

    switch_specific_form(mf, nghost, fdomain_g, sc, false);
    if (coarse_snapshot) {
        rescale_to_coarse_totals(mf, *coarse_snapshot, sc, refRatio(lev-1), fine_jacobian, coarse_jacobian, fgeom, cgeom);
    }
}
