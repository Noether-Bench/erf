#include "ATMSIM.H"
#include "ATMSIM_Utils.H"
#include "ATMSIM_Integrator_slow_headers.H"

#include <AMReX_FillPatchUtil.H>
#include <AMReX_Interpolater.H>

#include <limits>

using namespace amrex;

namespace atmsim_detail_LevelSeamFaces {

std::map<int, Vector<Box>>
make_seam_zface_patches (const BoxArray& fba, const Box& fdom)
{
    std::map<int, Vector<Box>> out;
    for (int n = 0; n < fba.size(); ++n) {
        const Box& b = fba[n];
        for (int side = 0; side < 2; ++side) {
            const int kc = (side == 0) ? b.smallEnd(2) - 1 : b.bigEnd(2) + 1;
            const int kf = (side == 0) ? b.smallEnd(2)     : b.bigEnd(2) + 1;
            if (kc < fdom.smallEnd(2) || kc > fdom.bigEnd(2)) { continue; }
            Box outside(b); outside.setRange(2, kc);
            BoxList uncovered = fba.complementIn(outside);
            for (Box u : uncovered) {
                u.surroundingNodes(2);
                u.setRange(2, kf);
                out[n].push_back(u);
            }
        }
    }
    return out;
}

void
limit_outside_domain (MultiFab& mf, const Box& cdom, bool wrap_along_x, bool wrap_along_y)
{
    if (wrap_along_x && wrap_along_y) { return; }
    const IndexType ixt = mf.ixType();
    const int xlo = cdom.smallEnd(0);
    const int ylo = cdom.smallEnd(1);
    const int xhi = cdom.bigEnd(0) + (ixt.nodeCentered(0) ? 1 : 0);
    const int yhi = cdom.bigEnd(1) + (ixt.nodeCentered(1) ? 1 : 0);
    for (MFIter mfi(mf); mfi.isValid(); ++mfi) {
        const Array4<Real> a = mf.array(mfi);
        const Box bx = mfi.validbox();
        const int ilo = bx.smallEnd(0), ihi = bx.bigEnd(0);
        const int jlo = bx.smallEnd(1), jhi = bx.bigEnd(1);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            int ii = wrap_along_x ? i : amrex::min(amrex::max(i, xlo), xhi);
            int jj = wrap_along_y ? j : amrex::min(amrex::max(j, ylo), yhi);
            ii = amrex::min(amrex::max(ii, ilo), ihi);
            jj = amrex::min(amrex::max(jj, jlo), jhi);
            if (ii != i || jj != j) { a(i,j,k) = a(ii,jj,k); }
        });
    }
}

void
transfer_slabs_into (MultiFab& dst, const MultiFab& slabs, const Vector<int>& strip_box_idx)
{
    for (MFIter mfi(slabs); mfi.isValid(); ++mfi) {
        const Array4<Real      > d_a = dst.array(strip_box_idx[mfi.index()]);
        const Array4<Real const> s_a = slabs.const_array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        { d_a(i,j,k) = s_a(i,j,k); });
    }
}

void
apply_column_mapfac (MultiFab& f, const MultiFab& mx, const MultiFab& my,
                        const Periodicity& per, bool divide)
{
    BoxList bl;
    for (int n = 0; n < f.boxArray().size(); ++n) {
        const Box& b = f.boxArray()[n];
        bl.push_back(Box(IntVect(b.smallEnd(0), b.smallEnd(1), 0), IntVect(b.bigEnd(0), b.bigEnd(1), 0)));
    }
    const BoxArray ba2d(std::move(bl));
    MultiFab pmx(ba2d, f.DistributionMap(), 1, 0);
    MultiFab pmy(ba2d, f.DistributionMap(), 1, 0);
    pmx.setVal(1.0);
    pmy.setVal(1.0);
    pmx.ParallelCopy(mx, 0, 0, 1, mx.nGrowVect(), IntVect(0), per);
    pmy.ParallelCopy(my, 0, 0, 1, my.nGrowVect(), IntVect(0), per);
    for (MFIter mfi(f); mfi.isValid(); ++mfi) {
        const Array4<Real      > f_a = f.array(mfi);
        const Array4<Real const> x_a = pmx.const_array(mfi);
        const Array4<Real const> y_a = pmy.const_array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const Real m2 = x_a(i,j,0) * y_a(i,j,0);
            f_a(i,j,k) = divide ? f_a(i,j,k) / m2 : f_a(i,j,k) * m2;
        });
    }
}

}
using namespace atmsim_detail_LevelSeamFaces;

const ATMSIM::CoarseFineZFaceBoxes&
ATMSIM::iface_zface_layout (int lev)
{
    CoarseFineZFaceBoxes& L = m_coarse_fine_zface_cache[lev];
    if (!L.fba.empty() && L.fba == grids[lev] && L.fdm == dmap[lev]) { return L; }

    L = CoarseFineZFaceBoxes{};
    L.fba = grids[lev];
    L.fdm = dmap[lev];
    const BoxArray& fba = grids[lev];
    const Box& fdom = geom[lev].Domain();
    L.patches = make_seam_zface_patches(fba, fdom);

    const IntVect rr = refRatio(lev-1);
    BoxList bl_fine_z (IndexType(IntVect(0,0,1))), bl_fine_x (IndexType(IntVect(1,0,0))), bl_fine_y (IndexType(IntVect(0,1,0)));
    BoxList bl_seam_z(IndexType(IntVect(0,0,1))), bl_seam_x(IndexType(IntVect(1,0,0))), bl_seam_y(IndexType(IntVect(0,1,0)));
    BoxList bl_stencil_region;
    Vector<int> pmap;
    for (int n = 0; n < fba.size(); ++n) {
        const Box& b = fba[n];
        for (int side = 0; side < 2; ++side) {
            const int outer_k = (side == 0) ? b.smallEnd(2) - 1 : b.bigEnd(2) + 1;
            const int kf   = (side == 0) ? b.smallEnd(2)     : b.bigEnd(2) + 1;
            if (outer_k < fdom.smallEnd(2) || outer_k > fdom.bigEnd(2)) { continue; }
            Box f = amrex::surroundingNodes(b, 2); f.setRange(2, kf);
            Box x = amrex::surroundingNodes(b, 0); x.setRange(2, outer_k);
            Box y = amrex::surroundingNodes(b, 1); y.setRange(2, outer_k);
            bl_fine_z.push_back(f); bl_fine_x.push_back(x); bl_fine_y.push_back(y);
            Box c = amrex::coarsen(b, rr); c.setRange(2, kf-1, 2);
            const Box ci = amrex::grow(c, IntVect(1,1,0));
            bl_stencil_region.push_back(amrex::grow(c, IntVect(3,3,0)));
            Box cf = amrex::surroundingNodes(ci, 2); cf.setRange(2, kf);
            Box cx = amrex::surroundingNodes(ci, 0); cx.setRange(2, outer_k);
            Box cy = amrex::surroundingNodes(ci, 1); cy.setRange(2, outer_k);
            bl_seam_z.push_back(cf); bl_seam_x.push_back(cx); bl_seam_y.push_back(cy);
            pmap.push_back(dmap[lev][n]);
            L.strip_box_idx.push_back(n);
        }
    }
    if (L.strip_box_idx.empty()) { return L; }

    L.sdm   = DistributionMapping(std::move(pmap));
    L.ba_patch  = BoxArray(std::move(bl_stencil_region));
    L.ba_patch_x = amrex::convert(L.ba_patch, IntVect(1,0,0));
    L.ba_patch_y = amrex::convert(L.ba_patch, IntVect(0,1,0));
    L.ba_patch_z = amrex::convert(L.ba_patch, IntVect(0,0,1));
    L.ba_patch_xyz = amrex::convert(L.ba_patch, IntVect(1,1,1));
    BoxList boxlist_2d = L.ba_patch.boxList();
    for (auto& bb : boxlist_2d) { bb.setRange(2, 0); }
    const BoxArray ba_horizontal(std::move(boxlist_2d));
    L.ba_plane_x = amrex::convert(ba_horizontal, IntVect(1,0,0));
    L.ba_plane_y = amrex::convert(ba_horizontal, IntVect(0,1,0));
    L.ba_cfz = BoxArray(std::move(bl_seam_z));
    L.ba_cfx = BoxArray(std::move(bl_seam_x));
    L.ba_cfy = BoxArray(std::move(bl_seam_y));
    L.ba_f  = BoxArray(std::move(bl_fine_z));
    L.ba_xface  = BoxArray(std::move(bl_fine_x));
    L.ba_yface  = BoxArray(std::move(bl_fine_y));
    return L;
}

void ATMSIM::seam_zface_coarse_at (int lev, double tc, bool rho_is_conserved,
                              const MultiFab& pz, const MultiFab& pmu, const MultiFab& pmv,
                              MultiFab& cOm, MultiFab& cRu, MultiFab& cRv)
{
    const int levc = lev - 1;
    const CoarseFineZFaceBoxes& L = iface_zface_layout(lev);
    const DistributionMapping& sdm = L.sdm;
    const Periodicity coarse_domain_periodicity = geom[levc].periodicity();
    const Box& cdom = geom[levc].Domain();
    const int coarse_k_lo = cdom.smallEnd(2);
    const int coarse_k_hi = cdom.bigEnd(2);
    auto inv_dx_coarse = geom[levc].InvCellSizeArray();
    const bool wrap_along_x = geom[levc].isPeriodic(0);
    const bool wrap_along_y = geom[levc].isPeriodic(1);

    const TimeSourceKind coarse_time_sel = pick_time_level(tc, t_old[levc], t_new[levc]);
    Real time_weight_new = one, time_weight_old = zero;
    if (coarse_time_sel == TimeSourceKind::Old) {
        time_weight_new = zero; time_weight_old = one;
    } else if (coarse_time_sel == TimeSourceKind::Interp) {
        time_weight_new = static_cast<Real>((tc - t_old[levc]) / (t_new[levc] - t_old[levc]));
        time_weight_old = one - time_weight_new;
    }
    auto interp_plane_in_time = [&] (const MultiFab& momentum_old, const MultiFab& momentum_new, int comp, MultiFab& dst) {
        dst.setVal(0.0);
        if (coarse_time_sel != TimeSourceKind::Old) {
            dst.ParallelCopy(momentum_new, comp, 0, 1, IntVect(0), IntVect(0), coarse_domain_periodicity);
        }
        if (coarse_time_sel != TimeSourceKind::New) {
            MultiFab tmp(dst.boxArray(), dst.DistributionMap(), 1, 0);
            tmp.setVal(0.0);
            tmp.ParallelCopy(momentum_old, comp, 0, 1, IntVect(0), IntVect(0), coarse_domain_periodicity);
            if (coarse_time_sel == TimeSourceKind::Old) {
                MultiFab::Copy(dst, tmp, 0, 0, 1, 0);
            } else {
                MultiFab::LinComb(dst, time_weight_old, tmp, 0, time_weight_new, dst, 0, 0, 1, 0);
            }
        }
    };

    MultiFab pu(L.ba_patch_x, sdm, 1, 0);
    MultiFab pv(L.ba_patch_y, sdm, 1, 0);
    MultiFab pw(L.ba_patch_z, sdm, 1, 0);
    MultiFab pr(L.ba_patch , sdm, 1, 0);
    interp_plane_in_time(vars_prev[levc][Vars::xvel], vars_next[levc][Vars::xvel], 0, pu);
    interp_plane_in_time(vars_prev[levc][Vars::yvel], vars_next[levc][Vars::yvel], 0, pv);
    interp_plane_in_time(vars_prev[levc][Vars::zvel], vars_next[levc][Vars::zvel], 0, pw);
    if (rho_is_conserved) {
        interp_plane_in_time(vars_prev[levc][Vars::cons], vars_next[levc][Vars::cons], ConsDensity_comp, pr);
    } else {
        interp_plane_in_time(background_state[levc], background_state[levc], ReferenceProfile::base_density_comp, pr);
    }
    limit_outside_domain(pr, cdom, wrap_along_x, wrap_along_y);

    cOm.define(L.ba_cfz, sdm, 1, 0);
    cRu.define(L.ba_cfx, sdm, 1, 0);
    cRv.define(L.ba_cfy, sdm, 1, 0);

    for (MFIter mfi(pr); mfi.isValid(); ++mfi)
    {
        const Box rbx = mfi.validbox();
        const Box gx = amrex::grow(amrex::surroundingNodes(rbx, 0), IntVect(-1,0,0));
        const Box gy = amrex::grow(amrex::surroundingNodes(rbx, 1), IntVect(0,-1,0));
        FArrayBox rux(gx, 1, The_Async_Arena());
        FArrayBox rvy(gy, 1, The_Async_Arena());
        const Array4<Real> ru = rux.array();
        const Array4<Real> rv = rvy.array();
        const Array4<Real const> u_a = pu.const_array(mfi);
        const Array4<Real const> v_a = pv.const_array(mfi);
        const Array4<Real const> w_a = pw.const_array(mfi);
        const Array4<Real const> d_a = pr.const_array(mfi);
        ParallelFor(gx, gy,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            ru(i,j,k) = half_value * (d_a(i,j,k) + d_a(i-1,j,k)) * u_a(i,j,k);
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            rv(i,j,k) = half_value * (d_a(i,j,k) + d_a(i,j-1,k)) * v_a(i,j,k);
        });

        const Array4<Real> om = cOm.array(mfi);
        const Array4<Real> cu = cRu.array(mfi);
        const Array4<Real> cv = cRv.array(mfi);
        const Array4<Real const> rho_u_coarse = rux.const_array();
        const Array4<Real const> rho_v_coarse = rvy.const_array();
        const Array4<Real const> z_node_heights = pz.const_array(mfi);
        const Array4<Real const> map_factor_u = pmu.const_array(mfi);
        const Array4<Real const> mf_v = pmv.const_array(mfi);
        ParallelFor(cOm[mfi].box(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (k <= coarse_k_lo || k > coarse_k_hi) {
                om(i,j,k) = zero;
            } else {
                Real rw = half_value * (d_a(i,j,k) + d_a(i,j,k-1)) * w_a(i,j,k);
                om(i,j,k) = ContravariantVelFromW(i,j,k,rw,rho_u_coarse,rho_v_coarse,map_factor_u,mf_v,z_node_heights,inv_dx_coarse);
            }
        });
        ParallelFor(cRu[mfi].box(), cRv[mfi].box(),
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept { cu(i,j,k) = rho_u_coarse(i,j,k); },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept { cv(i,j,k) = rho_v_coarse(i,j,k); });
    }
}

bool ATMSIM::seam_zface_coarse_data (int lev, double t_fill_now, bool rho_is_conserved,
                                MultiFab& contra_zvel_mf, MultiFab& rhou_grid, MultiFab& rhov_grid,
                                Vector<int>& strip_box_idx)
{
    BL_PROFILE("ATMSIM::seam_zface_coarse_data()");
    AMREX_ALWAYS_ASSERT(lev > 0);
    const int levc = lev - 1;
    const IntVect rr = refRatio(levc);
    const CoarseFineZFaceBoxes& L = iface_zface_layout(lev);
    AMREX_ALWAYS_ASSERT(rr[2] == 1 || L.patches.empty());

    strip_box_idx = L.strip_box_idx;
    if (strip_box_idx.empty()) { return false; }
    const DistributionMapping& sdm = L.sdm;

    const Periodicity coarse_domain_periodicity = geom[levc].periodicity();
    const Box& cdom = geom[levc].Domain();
    const int coarse_k_lo = cdom.smallEnd(2);
    const int coarse_k_hi = cdom.bigEnd(2);
    const bool wrap_along_x = geom[levc].isPeriodic(0);
    const bool wrap_along_y = geom[levc].isPeriodic(1);

    MultiFab pz(L.ba_patch_xyz, sdm, 1, 0);
    pz.setVal(0.0);
    pz.ParallelCopy(*z_phys_nd[levc], 0, 0, 1, z_phys_nd[levc]->nGrowVect(), IntVect(0), coarse_domain_periodicity);
    MultiFab pmu(L.ba_plane_x, sdm, 1, 0);
    MultiFab pmv(L.ba_plane_y, sdm, 1, 0);
    pmu.setVal(1.0);
    pmv.setVal(1.0);
    pmu.ParallelCopy(*mapfac[levc][MapFactorField::u_x], 0, 0, 1, mapfac[levc][MapFactorField::u_x]->nGrowVect(), IntVect(0), coarse_domain_periodicity);
    pmv.ParallelCopy(*mapfac[levc][MapFactorField::v_y], 0, 0, 1, mapfac[levc][MapFactorField::v_y]->nGrowVect(), IntVect(0), coarse_domain_periodicity);

    MultiFab cOm, cRu, cRv;
    seam_zface_coarse_at(lev, t_fill_now, rho_is_conserved, pz, pmu, pmv, cOm, cRu, cRv);

    if (seam_anelastic_stage1(lev)) {
        MultiFab coarse_omega_old, coarse_omega_new, tu, tv;
        seam_zface_coarse_at(lev, t_old[levc], rho_is_conserved, pz, pmu, pmv, coarse_omega_old, tu, tv);
        seam_zface_coarse_at(lev, t_new[levc], rho_is_conserved, pz, pmu, pmv, coarse_omega_new, tu, tv);
        MultiFab rOm(L.ba_cfz, sdm, 1, 0);
        rOm.setVal(0.0);
        rOm.ParallelCopy(m_coarse_fine_vert_flux[levc], 0, 0, 1, IntVect(0), IntVect(0), coarse_domain_periodicity);
        const Real flux_time_factor = (solveConfig.stepping_scheme[lev] == IntegratorKind::MidPoint) ? one : Real(2);
        for (MFIter mfi(cOm); mfi.isValid(); ++mfi) {
            const Array4<Real      > om = cOm.array(mfi);
            const Array4<Real const> oo = coarse_omega_old.const_array(mfi);
            const Array4<Real const> on = coarse_omega_new.const_array(mfi);
            const Array4<Real const> ro = rOm.const_array(mfi);
            ParallelFor(cOm[mfi].box(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                if (k > coarse_k_lo && k <= coarse_k_hi) {
                    om(i,j,k) += flux_time_factor * (ro(i,j,k) - half_value * (oo(i,j,k) + on(i,j,k)));
                }
            });
        }
    }

    apply_column_mapfac(cOm, *mapfac[levc][MapFactorField::m_x], *mapfac[levc][MapFactorField::m_y], coarse_domain_periodicity, true);

    limit_outside_domain(cOm, cdom, wrap_along_x, wrap_along_y);
    limit_outside_domain(cRu, cdom, wrap_along_x, wrap_along_y);
    limit_outside_domain(cRv, cdom, wrap_along_x, wrap_along_y);

    PhysBCFunctNoOp noop_bc;
    contra_zvel_mf.define(L.ba_f, sdm, 1, 0);
    rhou_grid.define(L.ba_xface, sdm, 1, 0);
    rhov_grid.define(L.ba_yface, sdm, 1, 0);
    InterpFromCoarseLevel(contra_zvel_mf, IntVect(0), Real(0), cOm, 0, 0, 1, geom[levc], geom[lev],
                          noop_bc, 0, noop_bc, 0, rr, &face_cons_linear_interp, domain_bc_records, BoundaryFieldIds::z_vel_bc);
    InterpFromCoarseLevel(rhou_grid, IntVect(0), Real(0), cRu, 0, 0, 1, geom[levc], geom[lev],
                          noop_bc, 0, noop_bc, 0, rr, &face_cons_linear_interp, domain_bc_records, BoundaryFieldIds::x_vel_bc);
    InterpFromCoarseLevel(rhov_grid, IntVect(0), Real(0), cRv, 0, 0, 1, geom[levc], geom[lev],
                          noop_bc, 0, noop_bc, 0, rr, &face_cons_linear_interp, domain_bc_records, BoundaryFieldIds::y_vel_bc);

    apply_column_mapfac(contra_zvel_mf, *mapfac[lev][MapFactorField::m_x], *mapfac[lev][MapFactorField::m_y],
                           geom[lev].periodicity(), false);
    return true;
}

void ATMSIM::set_seam_zghost_projection (int lev, double t_fill_now, MultiFab& xmom, MultiFab& ymom,
                                    MultiFab& contra_zvel_mf, Vector<int>& strip_box_idx)
{
    BL_PROFILE("ATMSIM::set_seam_zghost_projection()");
    MultiFab rhou_grid, rhov_grid;
    const bool rho_is_conserved = solveConfig.density_pinned[lev] ||
        (solveConfig.compressibility_mode[lev] == CompressionMode::BasePressureWeighted);
    if (!seam_zface_coarse_data(lev, t_fill_now, rho_is_conserved,
                              contra_zvel_mf, rhou_grid, rhov_grid, strip_box_idx)) {
        return;
    }
    AMREX_ALWAYS_ASSERT(xmom.nGrowVect()[2] >= 1 && ymom.nGrowVect()[2] >= 1);
    transfer_slabs_into(xmom, rhou_grid, strip_box_idx);
    transfer_slabs_into(ymom, rhov_grid, strip_box_idx);
}

void ATMSIM::set_seam_zface_omega (int lev, MultiFab& omega, const MultiFab& contra_zvel_mf,
                              const Vector<int>& strip_box_idx)
{
    BL_PROFILE("ATMSIM::set_seam_zface_omega()");
    if (strip_box_idx.empty() || (solveConfig.compressibility_mode[lev] == CompressionMode::DensityEvolving)) { return; }
    const auto& patches = iface_zface_layout(lev).patches;
    for (MFIter mfi(contra_zvel_mf); mfi.isValid(); ++mfi) {
        const int n = strip_box_idx[mfi.index()];
        auto it = patches.find(n);
        if (it == patches.end()) { continue; }
        const Array4<Real      > o_a = omega.array(n);
        const Array4<Real const> t_a = contra_zvel_mf.const_array(mfi);
        const Box& slab = mfi.validbox();
        for (const Box& fb : it->second) {
            const Box bx = fb & slab;
            if (!bx.ok()) { continue; }
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            { o_a(i,j,k) = t_a(i,j,k); });
        }
    }
}

bool ATMSIM::seam_interp_mass_flux (int lev) const
{
    return solveConfig.compressibility_mode[lev] != CompressionMode::DensityEvolving &&
           (solveConfig.grid_kind == MeshType::VaryingSpacing || seam_flat_mapfac(lev));
}

bool ATMSIM::seam_flat_mapfac (int lev) const
{
    return solveConfig.compressibility_mode[lev] != CompressionMode::DensityEvolving &&
           solveConfig.grid_kind != MeshType::VaryingSpacing &&
           solveConfig.terrain_mode != TerrainKind::EB &&
           any_mapfac_not_unity(lev);
}

namespace atmsim_detail_LevelSeamFaces {
MultiFab
area_weighted_momentum (const MultiFab& m, const MultiFab& area, const MultiFab& mf)
{
    IntVect ng = amrex::min(m.nGrowVect(), area.nGrowVect());
    ng[0] = amrex::min(ng[0], mf.nGrowVect()[0]);
    ng[1] = amrex::min(ng[1], mf.nGrowVect()[1]);
    MultiFab w(m.boxArray(), m.DistributionMap(), 1, ng);
    for (MFIter mfi(w, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box bx = mfi.growntilebox(ng);
        const auto w_comp_view = w.array(mfi);
        const auto field_view_arr = m.const_array(mfi);
        const auto area_arr = area.const_array(mfi);
        const auto value_arr = mf.const_array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            w_comp_view(i,j,k) = field_view_arr(i,j,k) * area_arr(i,j,k) / value_arr(i,j,0);
        });
    }
    return w;
}

MultiFab
map_weighted_vflux (const MultiFab& w, const MultiFab& mx, const MultiFab& my)
{
    IntVect ng = w.nGrowVect();
    for (int d = 0; d < 2; ++d) {
        ng[d] = amrex::min(ng[d], mx.nGrowVect()[d], my.nGrowVect()[d]);
    }
    MultiFab f(w.boxArray(), w.DistributionMap(), 1, ng);
    for (MFIter mfi(f, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box bx = mfi.growntilebox(ng);
        const auto value_arr = f.array(mfi);
        const auto w_comp_view = w.const_array(mfi);
        const auto map_x_arr = mx.const_array(mfi);
        const auto map_y_arr = my.const_array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            value_arr(i,j,k) = w_comp_view(i,j,k) / (map_x_arr(i,j,0) * map_y_arr(i,j,0));
        });
    }
    return f;
}
}
using namespace atmsim_detail_LevelSeamFaces;

void ATMSIM::RegisterCoarseZMomentumSeam (int levc, const MultiFab& w_prev, const MultiFab& w_next,
                                     const Vector<double>& times)
{
    if (!seam_flat_mapfac(levc+1)) {
        ZFacePatchers[levc].RecordCoarseSnapshots({&w_prev,&w_next}, times);
        return;
    }
    const MultiFab& mx = *mapfac[levc][MapFactorField::m_x];
    const MultiFab& my = *mapfac[levc][MapFactorField::m_y];
    const MultiFab wo = map_weighted_vflux(w_prev, mx, my);
    const MultiFab wn = map_weighted_vflux(w_next, mx, my);
    ZFacePatchers[levc].RecordCoarseSnapshots({&wo,&wn}, times);
}

void ATMSIM::RegisterCoarseMomentumSeam (int levc, const MultiFab& xold, const MultiFab& x_next,
                                    const MultiFab& y_prev, const MultiFab& y_next,
                                    const Vector<double>& times)
{
    if (!seam_interp_mass_flux(levc+1)) {
        XFacePatchers[levc].RecordCoarseSnapshots({&xold,&x_next}, times);
        YFacePatchers[levc].RecordCoarseSnapshots({&y_prev,&y_next}, times);
        return;
    }
    const MultiFab& mf_u_yface = *mapfac[levc][MapFactorField::u_y];
    const MultiFab& mf_v_xface = *mapfac[levc][MapFactorField::v_x];
    const MultiFab xo = area_weighted_momentum(xold, *ax[levc], mf_u_yface);
    const MultiFab xn = area_weighted_momentum(x_next, *ax[levc], mf_u_yface);
    const MultiFab yo = area_weighted_momentum(y_prev, *ay[levc], mf_v_xface);
    const MultiFab yn = area_weighted_momentum(y_next, *ay[levc], mf_v_xface);
    XFacePatchers[levc].RecordCoarseSnapshots({&xo,&xn}, times);
    YFacePatchers[levc].RecordCoarseSnapshots({&yo,&yn}, times);
}

void ATMSIM::restrict_mass_flux_to_coarse (int crse_lev)
{
    const int lev = crse_lev + 1;
    const IntVect rr = refRatio(crse_lev);
    MultiFab* momentum_fine[2]       = {&mom_x_new[lev], &mom_y_new[lev]};
    MultiFab* momentum_coarse[2]       = {&mom_x_new[crse_lev], &mom_y_new[crse_lev]};
    const MultiFab* area_fine[2] = {ax[lev].get(), ay[lev].get()};
    const MultiFab* area_coarse[2] = {ax[crse_lev].get(), ay[crse_lev].get()};
    const MultiFab* mf_f[2]   = {mapfac[lev][MapFactorField::u_y].get(), mapfac[lev][MapFactorField::v_x].get()};
    const MultiFab* mf_c[2]   = {mapfac[crse_lev][MapFactorField::u_y].get(), mapfac[crse_lev][MapFactorField::v_x].get()};

    const Periodicity fine_periodicity = geom[lev].periodicity();
    const Periodicity coarse_domain_periodicity = geom[crse_lev].periodicity();
    const iMultiFab covered = amrex::makeFineMask(grids[crse_lev], dmap[crse_lev], IntVect(0,0,1),
                                                  grids[lev], rr, coarse_domain_periodicity, 0, 1);

    const bool fitted = (solveConfig.grid_kind == MeshType::VaryingSpacing);
    const auto inv_dx_coarse = geom[crse_lev].InvCellSizeArray();
    const int coarse_k_lo = geom[crse_lev].Domain().smallEnd(2);
    const int coarse_k_hi = geom[crse_lev].Domain().bigEnd(2);
    mom_x_new[crse_lev].FillBoundary(coarse_domain_periodicity);
    mom_y_new[crse_lev].FillBoundary(coarse_domain_periodicity);
    MultiFab omega_seam(mom_z_new[crse_lev].boxArray(), mom_z_new[crse_lev].DistributionMap(), 1, 0);
    if (fitted) {
        for (MFIter mfi(omega_seam, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const Box bx = mfi.tilebox();
            const auto cf_omega_arr = omega_seam.array(mfi);
            const auto surf_heat_arr = covered.const_array(mfi);
            const auto u_comp_view = mom_x_new[crse_lev].const_array(mfi);
            const auto v_comp_view = mom_y_new[crse_lev].const_array(mfi);
            const auto w_comp_view = mom_z_new[crse_lev].const_array(mfi);
            const auto z_node_heights  = z_phys_nd[crse_lev]->const_array(mfi);
            const auto map_factor_u  = mapfac[crse_lev][MapFactorField::u_x]->const_array(mfi);
            const auto mf_v  = mapfac[crse_lev][MapFactorField::v_y]->const_array(mfi);
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                const bool cf = (surf_heat_arr(i,j,k-1) != surf_heat_arr(i,j,k)) && k > coarse_k_lo && k <= coarse_k_hi;
                cf_omega_arr(i,j,k) = cf ? ContravariantVelFromW(i,j,k,w_comp_view(i,j,k),u_comp_view,v_comp_view,map_factor_u,mf_v,z_node_heights,inv_dx_coarse)
                                  : zero;
            });
        }
    }

    for (int d = 0; d < 2; ++d) {
        const MultiFab wf = area_weighted_momentum(*momentum_fine[d], *area_fine[d], *mf_f[d]);

        const BoxArray cba = amrex::coarsen(momentum_fine[d]->boxArray(), rr);
        const DistributionMapping& dm = momentum_fine[d]->DistributionMap();
        MultiFab wc(cba, dm, 1, 0);
        amrex::average_down_faces(wf, wc, rr);

        MultiFab ac(cba, dm, 1, 0);
        ac.ParallelCopy(*area_coarse[d], 0, 0, 1);
        BoxList bl2d = cba.boxList();
        for (auto& b : bl2d) { b.setRange(2, 0); }
        MultiFab mfc(BoxArray(std::move(bl2d)), dm, 1, 0);
        mfc.ParallelCopy(*mf_c[d], 0, 0, 1);

        for (MFIter mfi(wc, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const Box bx = mfi.tilebox();
            const auto w_comp_view = wc.array(mfi);
            const auto area_arr = ac.const_array(mfi);
            const auto value_arr = mfc.const_array(mfi);
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                w_comp_view(i,j,k) = w_comp_view(i,j,k) * value_arr(i,j,0) / area_arr(i,j,k);
            });
        }
        momentum_coarse[d]->ParallelCopy(wc, 0, 0, 1, IntVect(0), IntVect(0), geom[crse_lev].periodicity());
    }

    if (!fitted) {
        const MultiFab wf = map_weighted_vflux(mom_z_new[lev], *mapfac[lev][MapFactorField::m_x],
                                           *mapfac[lev][MapFactorField::m_y]);
        MultiFab wc(amrex::coarsen(mom_z_new[lev].boxArray(), rr), mom_z_new[lev].DistributionMap(), 1, 0);
        amrex::average_down_faces(wf, wc, rr);
        constexpr Real not_set = std::numeric_limits<Real>::max();
        MultiFab wcc(mom_z_new[crse_lev].boxArray(), mom_z_new[crse_lev].DistributionMap(), 1, 0);
        wcc.setVal(not_set);
        wcc.ParallelCopy(wc, 0, 0, 1, IntVect(0), IntVect(0), coarse_domain_periodicity);
        for (MFIter mfi(mom_z_new[crse_lev], TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const Box bx = mfi.tilebox();
            const auto w_comp_view = mom_z_new[crse_lev].array(mfi);
            const auto value_arr = wcc.const_array(mfi);
            const auto mx    = mapfac[crse_lev][MapFactorField::m_x]->const_array(mfi);
            const auto my    = mapfac[crse_lev][MapFactorField::m_y]->const_array(mfi);
            const Real flag = not_set;
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                if (value_arr(i,j,k) != flag) { w_comp_view(i,j,k) = value_arr(i,j,k) * mx(i,j,0) * my(i,j,0); }
            });
        }
        return;
    }

    mom_x_new[lev].FillBoundary(fine_periodicity);
    mom_y_new[lev].FillBoundary(fine_periodicity);
    mom_x_new[crse_lev].FillBoundary(coarse_domain_periodicity);
    mom_y_new[crse_lev].FillBoundary(coarse_domain_periodicity);

    iMultiFab fine_interior_mask(grids[lev], dmap[lev], 1, IntVect(0,0,1));
    fine_interior_mask.setVal(0);
    fine_interior_mask.setVal(1, 0);
    fine_interior_mask.FillBoundary(fine_periodicity);
    const int fine_k_lo = geom[lev].Domain().smallEnd(2);
    const int fine_k_hi = geom[lev].Domain().bigEnd(2);
    const auto inv_dx_fine = geom[lev].InvCellSizeArray();
    MultiFab ff(mom_z_new[lev].boxArray(), mom_z_new[lev].DistributionMap(), 1, 0);
    for (MFIter mfi(ff, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box bx = mfi.tilebox();
        const auto value_arr = ff.array(mfi);
        const auto field_view_arr = fine_interior_mask.const_array(mfi);
        const auto u_comp_view = mom_x_new[lev].const_array(mfi);
        const auto v_comp_view = mom_y_new[lev].const_array(mfi);
        const auto w_comp_view = mom_z_new[lev].const_array(mfi);
        const auto z_node_heights  = z_phys_nd[lev]->const_array(mfi);
        const auto map_factor_u  = mapfac[lev][MapFactorField::u_x]->const_array(mfi);
        const auto mf_v  = mapfac[lev][MapFactorField::v_y]->const_array(mfi);
        const auto mx    = mapfac[lev][MapFactorField::m_x]->const_array(mfi);
        const auto my    = mapfac[lev][MapFactorField::m_y]->const_array(mfi);
        const auto area_arr = az[lev]->const_array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (k == fine_k_lo || k == fine_k_hi + 1 || field_view_arr(i,j,k-1) == 0 || field_view_arr(i,j,k) == 0) {
                value_arr(i,j,k) = zero;
            } else {
                const Real om = ContravariantVelFromW(i,j,k,w_comp_view(i,j,k),u_comp_view,v_comp_view,map_factor_u,mf_v,z_node_heights,inv_dx_fine);
                value_arr(i,j,k) = area_arr(i,j,k) * om / (mx(i,j,0) * my(i,j,0));
            }
        });
    }

    const BoxArray coarsened_w_boxes = amrex::coarsen(ff.boxArray(), rr);
    MultiFab fc(coarsened_w_boxes, ff.DistributionMap(), 1, 0);
    amrex::average_down_faces(ff, fc, rr);
    MultiFab fcc(mom_z_new[crse_lev].boxArray(), mom_z_new[crse_lev].DistributionMap(), 1, 0);
    fcc.setVal(zero);
    fcc.ParallelCopy(fc, 0, 0, 1, IntVect(0), IntVect(0), coarse_domain_periodicity);

    for (MFIter mfi(mom_z_new[crse_lev], TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box bx = mfi.tilebox();
        const auto w_comp_view = mom_z_new[crse_lev].array(mfi);
        const auto value_arr = fcc.const_array(mfi);
        const auto cf_omega_arr = omega_seam.const_array(mfi);
        const auto surf_heat_arr = covered.const_array(mfi);
        const auto u_comp_view = mom_x_new[crse_lev].const_array(mfi);
        const auto v_comp_view = mom_y_new[crse_lev].const_array(mfi);
        const auto z_node_heights  = z_phys_nd[crse_lev]->const_array(mfi);
        const auto map_factor_u  = mapfac[crse_lev][MapFactorField::u_x]->const_array(mfi);
        const auto mf_v  = mapfac[crse_lev][MapFactorField::v_y]->const_array(mfi);
        const auto mx    = mapfac[crse_lev][MapFactorField::m_x]->const_array(mfi);
        const auto my    = mapfac[crse_lev][MapFactorField::m_y]->const_array(mfi);
        const auto area_arr = az[crse_lev]->const_array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (surf_heat_arr(i,j,k-1) == 1 && surf_heat_arr(i,j,k) == 1) {
                const Real om = value_arr(i,j,k) * mx(i,j,0) * my(i,j,0) / area_arr(i,j,k);
                w_comp_view(i,j,k) = OmegaToWind(i,j,k,om,u_comp_view,v_comp_view,map_factor_u,mf_v,z_node_heights,inv_dx_coarse);
            } else if (surf_heat_arr(i,j,k-1) != surf_heat_arr(i,j,k) && k > coarse_k_lo && k <= coarse_k_hi) {
                w_comp_view(i,j,k) = OmegaToWind(i,j,k,cf_omega_arr(i,j,k),u_comp_view,v_comp_view,map_factor_u,mf_v,z_node_heights,inv_dx_coarse);
            }
        });
    }
}


bool ATMSIM::seam_anelastic_flux_match (int lev) const
{
    return seam_flux_history_enabled() && lev > 0 && lev <= finest_level &&
           solveConfig.compressibility_mode[lev] != CompressionMode::DensityEvolving && solveConfig.compressibility_mode[lev-1] != CompressionMode::DensityEvolving &&
           solveConfig.terrain_mode != TerrainKind::EB &&
           solveConfig.terrain_mode != TerrainKind::DeformingMesh;
}

void ATMSIM::seam_anelastic_record (int levc, int nrk)
{
    if (!seam_anelastic_flux_match(levc+1)) { return; }
    if (static_cast<int>(m_coarse_fine_stage_flux.size()) <= levc) { m_coarse_fine_stage_flux.resize(levc+1); }
    const Real b = StageBlendWeight(nrk, levc, solveConfig);
    const MultiFab* avg[2] = {&mean_xmom[levc], &mean_ymom[levc]};
    for (int d = 0; d < 2; ++d) {
        MultiFab& R = m_coarse_fine_stage_flux[levc][d];
        if (R.boxArray() != avg[d]->boxArray() || R.DistributionMap() != avg[d]->DistributionMap()) {
            R.define(avg[d]->boxArray(), avg[d]->DistributionMap(), 1, 0);
        }
        if (nrk == 0) { R.setVal(zero); }
        MultiFab::Saxpy(R, b, *avg[d], 0, 0, 1, 0);
    }

    if (static_cast<int>(m_coarse_fine_vert_flux.size()) <= levc) { m_coarse_fine_vert_flux.resize(levc+1); }
    MultiFab& Rz = m_coarse_fine_vert_flux[levc];
    if (Rz.boxArray() != mean_zmom[levc].boxArray() || Rz.DistributionMap() != mean_zmom[levc].DistributionMap()) {
        Rz.define(mean_zmom[levc].boxArray(), mean_zmom[levc].DistributionMap(), 1, 0);
    }
    if (nrk == 0) { Rz.setVal(zero); }
    for (MFIter mfi(Rz, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box bx = mfi.tilebox();
        const auto rho_const_view = Rz.array(mfi);
        const auto value_arr = mean_zmom[levc].const_array(mfi);
        const auto area_arr = az[levc]->const_array(mfi);
        const auto mx = mapfac[levc][MapFactorField::m_x]->const_array(mfi);
        const auto my = mapfac[levc][MapFactorField::m_y]->const_array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            rho_const_view(i,j,k) += b * value_arr(i,j,k) * mx(i,j,0) * my(i,j,0) / area_arr(i,j,k);
        });
    }
}

bool ATMSIM::seam_anelastic_stage1 (int lev) const
{
    return lev < static_cast<int>(m_coarse_fine_first_stage.size()) && m_coarse_fine_first_stage[lev] != 0 &&
           seam_anelastic_flux_match(lev) && seam_interp_mass_flux(lev) &&
           lev-1 < static_cast<int>(m_coarse_fine_vert_flux.size()) && m_coarse_fine_vert_flux[lev-1].ok();
}

void ATMSIM::seam_anelastic_stage_registration (int lev, int nrk)
{
    if (!seam_anelastic_flux_match(lev)) { return; }
    const int levc = lev - 1;
    if (static_cast<int>(m_coarse_fine_stage_flux.size()) <= levc ||
        m_coarse_fine_stage_flux[levc][0].boxArray() != mean_xmom[levc].boxArray() ||
        XFacePatchers[levc].coarse_times().size() != 2) {
        Abort("seam_anelastic_stage_registration: the coarse level has not recorded its step");
    }

    if (static_cast<int>(m_coarse_fine_first_stage.size()) <= lev) { m_coarse_fine_first_stage.resize(lev+1, 0); }
    m_coarse_fine_first_stage[lev] = (nrk == 0) ? 1 : 0;

    const Real k = (solveConfig.stepping_scheme[lev] == IntegratorKind::MidPoint) ? one : Real(2);
    const bool as_mass_flux = seam_interp_mass_flux(lev);
    const MultiFab* momentum_old[2] = {&mom_x_old[levc], &mom_y_old[levc]};
    const MultiFab* momentum_new[2] = {&mom_x_new[levc], &mom_y_new[levc]};
    const MultiFab* area[2] = {ax[levc].get(), ay[levc].get()};
    const MultiFab* mf[2]   = {mapfac[levc][MapFactorField::u_y].get(), mapfac[levc][MapFactorField::v_x].get()};
    AtmSimGhostFiller* fill_patcher[2] = {&XFacePatchers[levc], &YFacePatchers[levc]};

    for (int d = 0; d < 2; ++d) {
        if (!as_mass_flux && nrk != 0) {
            fill_patcher[d]->RecordCoarseSnapshots({momentum_old[d], momentum_new[d]}, fill_patcher[d]->coarse_times());
            continue;
        }
        MultiFab wo = area_weighted_momentum(*momentum_old[d], *area[d], *mf[d]);
        MultiFab wn = area_weighted_momentum(*momentum_new[d], *area[d], *mf[d]);
        if (nrk == 0) {
            const IntVect ng = wo.nGrowVect();
            MultiFab shift(wo.boxArray(), wo.DistributionMap(), 1, ng);
            shift.setVal(zero);
            const MultiFab& R = m_coarse_fine_stage_flux[levc][d];
            for (MFIter mfi(shift, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                const Box bx = mfi.tilebox();
                const auto s_arr  = shift.array(mfi);
                const auto rho_const_view  = R.const_array(mfi);
                const auto w_old_arr = wo.const_array(mfi);
                const auto w_new_arr = wn.const_array(mfi);
                const auto area_arr  = area[d]->const_array(mfi);
                const auto value_arr  = mf[d]->const_array(mfi);
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int kk) noexcept
                {
                    const Real D = k * (rho_const_view(i,j,kk) - half_value * (w_old_arr(i,j,kk) + w_new_arr(i,j,kk)));
                    s_arr(i,j,kk) = as_mass_flux ? D : D * value_arr(i,j,0) / area_arr(i,j,kk);
                });
            }
            shift.FillBoundary(geom[levc].periodicity());
            if (!as_mass_flux) {
                MultiFab::Copy(wo, *momentum_old[d], 0, 0, 1, ng);
                MultiFab::Copy(wn, *momentum_new[d], 0, 0, 1, ng);
            }
            MultiFab::Add(wo, shift, 0, 0, 1, ng);
            MultiFab::Add(wn, shift, 0, 0, 1, ng);
        }
        fill_patcher[d]->RecordCoarseSnapshots({&wo,&wn}, fill_patcher[d]->coarse_times());
    }

    if (solveConfig.grid_kind != MeshType::VaryingSpacing) {
        const MultiFab& w_prev = mom_z_old[levc];
        const MultiFab& w_next = mom_z_new[levc];
        if (nrk != 0) {
            RegisterCoarseZMomentumSeam(levc, w_prev, w_next, ZFacePatchers[levc].coarse_times());
        } else {
            const IntVect ng = w_prev.nGrowVect();
            MultiFab zo(w_prev.boxArray(), w_prev.DistributionMap(), 1, ng);
            MultiFab zn(w_prev.boxArray(), w_prev.DistributionMap(), 1, ng);
            MultiFab shift(w_prev.boxArray(), w_prev.DistributionMap(), 1, ng);
            shift.setVal(zero);
            const MultiFab& Rz = m_coarse_fine_vert_flux[levc];
            for (MFIter mfi(shift, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                const Box bx = mfi.tilebox();
                const auto s_arr  = shift.array(mfi);
                const auto rho_const_view  = Rz.const_array(mfi);
                const auto w_old_arr = w_prev.const_array(mfi);
                const auto w_new_arr = w_next.const_array(mfi);
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int kk) noexcept
                {
                    s_arr(i,j,kk) = k * (rho_const_view(i,j,kk) - half_value * (w_old_arr(i,j,kk) + w_new_arr(i,j,kk)));
                });
            }
            shift.FillBoundary(geom[levc].periodicity());
            MultiFab::Copy(zo, w_prev, 0, 0, 1, ng);
            MultiFab::Copy(zn, w_next, 0, 0, 1, ng);
            MultiFab::Add(zo, shift, 0, 0, 1, ng);
            MultiFab::Add(zn, shift, 0, 0, 1, ng);
            RegisterCoarseZMomentumSeam(levc, zo, zn, ZFacePatchers[levc].coarse_times());
        }
    }
}

namespace atmsim_detail_LevelSeamFaces {
void
fill_seam_momentum (AtmSimGhostFiller& fill_patcher, MultiFab& mom, const MultiFab& area, const MultiFab& mapfac,
                  bool as_mass_flux, double t_fill_now, const Vector<BCRec>& bcs)
{
    PhysBCFunctNoOp noop_bc;
    if (!as_mass_flux) {
        fill_patcher.ApplySetRegion(mom, t_fill_now, noop_bc, bcs);
        return;
    }
    constexpr Real not_set = std::numeric_limits<Real>::max();
    MultiFab flux(mom.boxArray(), mom.DistributionMap(), 1, 0);
    flux.setVal(not_set);
    fill_patcher.ApplySetRegion(flux, t_fill_now, noop_bc, bcs);
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(flux, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box bx = mfi.tilebox();
        const auto f = flux.const_array(mfi);
        const auto a = area.const_array(mfi);
        const auto mf = mapfac.const_array(mfi);
        const auto m = mom.array(mfi);
        const Real flag = not_set;
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (f(i,j,k) != flag) { m(i,j,k) = f(i,j,k) * mf(i,j,0) / a(i,j,k); }
        });
    }
}
}
using namespace atmsim_detail_LevelSeamFaces;

void ATMSIM::FillSetHorizontalMomentaSeam (int lev, double t_fill_now, MultiFab& xmom, MultiFab& ymom)
{
    const bool as_mass_flux = seam_interp_mass_flux(lev);
    fill_seam_momentum(XFacePatchers[lev-1], xmom, *ax[lev], *mapfac[lev][MapFactorField::u_y], as_mass_flux, t_fill_now,
                     domain_bc_records);
    fill_seam_momentum(YFacePatchers[lev-1], ymom, *ay[lev], *mapfac[lev][MapFactorField::v_x], as_mass_flux, t_fill_now,
                     domain_bc_records);
}

void ATMSIM::FillSetZMomentumSeam (int lev, double t_fill_now, MultiFab& zmom)
{
    PhysBCFunctNoOp noop_bc;
    if (!seam_flat_mapfac(lev)) {
        ZFacePatchers[lev-1].ApplySetRegion(zmom, t_fill_now, noop_bc, domain_bc_records);
        return;
    }
    constexpr Real not_set = std::numeric_limits<Real>::max();
    MultiFab flux(zmom.boxArray(), zmom.DistributionMap(), 1, 0);
    flux.setVal(not_set);
    ZFacePatchers[lev-1].ApplySetRegion(flux, t_fill_now, noop_bc, domain_bc_records);
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(flux, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box bx = mfi.tilebox();
        const auto f  = flux.const_array(mfi);
        const auto mx = mapfac[lev][MapFactorField::m_x]->const_array(mfi);
        const auto my = mapfac[lev][MapFactorField::m_y]->const_array(mfi);
        const auto m  = zmom.array(mfi);
        const Real flag = not_set;
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (f(i,j,k) != flag) { m(i,j,k) = f(i,j,k) * mx(i,j,0) * my(i,j,0); }
        });
    }
}

void ATMSIM::FillSetMomentaSeam (int lev, double t_fill_now, MultiFab& xmom, MultiFab& ymom, MultiFab& zmom)
{
    BL_PROFILE("ATMSIM::FillSetMomentaSeam()");
    set_cf_fill_flag(lev, true);
    if (!iface_momentum_enabled(lev)) {
        FillSetHorizontalMomentaSeam(lev, t_fill_now, xmom, ymom);
    }
    FillSetZMomentumSeam(lev, t_fill_now, zmom);
    set_cf_fill_flag(lev, false);

    if (solveConfig.grid_kind != MeshType::VaryingSpacing) { return; }
    if (solveConfig.compressibility_mode[lev] == CompressionMode::DensityEvolving &&
        refRatio(lev-1)[2] != 1) { return; }

    MultiFab contra_zvel_mf, rhou_grid, rhov_grid;
    Vector<int> strip_box_idx;
    if (!seam_zface_coarse_data(lev, t_fill_now, true, contra_zvel_mf, rhou_grid, rhov_grid, strip_box_idx)) { return; }

    const auto& patches = iface_zface_layout(lev).patches;
    const BoxArray& fba = grids[lev];
    auto dxInv = geom[lev].InvCellSizeArray();
    for (MFIter mfi(contra_zvel_mf); mfi.isValid(); ++mfi) {
        const int n = strip_box_idx[mfi.index()];
        auto it = patches.find(n);
        if (it == patches.end()) { continue; }
        const Box& slab = mfi.validbox();

        const int kf   = slab.smallEnd(2);
        const int outer_k = (kf == fba[n].smallEnd(2)) ? kf - 1 : kf;
        Box u_slab_box = rhou_grid[mfi].box(); u_slab_box.setRange(2, kf-1, 2);
        Box v_slab_box = rhov_grid[mfi].box(); v_slab_box.setRange(2, kf-1, 2);
        FArrayBox rho_u_scratch_fab(u_slab_box, 1, The_Async_Arena());
        FArrayBox rho_v_scratch_fab(v_slab_box, 1, The_Async_Arena());
        const Array4<Real      > rho_u_scratch_dst = rho_u_scratch_fab.array();
        const Array4<Real      > rho_v_scratch_dst = rho_v_scratch_fab.array();
        const Array4<Real const> xmom_arr = xmom.const_array(n);
        const Array4<Real const> ymom_arr = ymom.const_array(n);
        const Array4<Real const> rho_u_ghost_arr = rhou_grid.const_array(mfi);
        const Array4<Real const> rho_v_ghost_arr = rhov_grid.const_array(mfi);
        ParallelFor(u_slab_box, v_slab_box,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            rho_u_scratch_dst(i,j,k) = (k == outer_k) ? rho_u_ghost_arr(i,j,k) : xmom_arr(i,j,k);
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            rho_v_scratch_dst(i,j,k) = (k == outer_k) ? rho_v_ghost_arr(i,j,k) : ymom_arr(i,j,k);
        });

        const Array4<Real      > w_a  = zmom.array(n);
        const Array4<Real const> rho_u_scratch_arr = rho_u_scratch_fab.const_array();
        const Array4<Real const> rho_v_scratch_arr = rho_v_scratch_fab.const_array();
        const Array4<Real const> t_a  = contra_zvel_mf.const_array(mfi);
        const Array4<Real const> z_node_heights = z_phys_nd[lev]->const_array(n);
        const Array4<Real const> map_factor_u = mapfac[lev][MapFactorField::u_x]->const_array(n);
        const Array4<Real const> mf_v = mapfac[lev][MapFactorField::v_y]->const_array(n);
        for (const Box& fb : it->second) {
            const Box bx = fb & slab;
            if (!bx.ok()) { continue; }
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                w_a(i,j,k) = OmegaToWind(i,j,k,t_a(i,j,k),rho_u_scratch_arr,rho_v_scratch_arr,map_factor_u,mf_v,z_node_heights,dxInv);
            });
        }
    }
}

void
ATMSIM::set_cf_fill_flag (int lev, bool on)
{
    if (lev < 1) { return; }
    const bool immersed_somewhere = (solveConfig.terrain_mode   == TerrainKind::BodyForcing ||
                           solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing);
    const bool have_blanking = immersed_somewhere && blank_mf_list[lev];
    const bool log_profile_fill  = on && solveConfig.coarse_loglaw_fill && (!immersed_somewhere || have_blanking);
    const MultiFab* wall_blank = (log_profile_fill && have_blanking) ? blank_mf_list[lev].get() : nullptr;
    for (AtmSimGhostFiller* fp : {&XFacePatchers[lev-1], &YFacePatchers[lev-1], &ZFacePatchers[lev-1]}) {
        fp->ConfigureWallModel(log_profile_fill, solveConfig.coarse_loglaw_roughness, wall_blank);
    }
}
