#include <AtmSim_FillPatcher.H>
#include <ATMSIM_HorizontalTiles.H>
#include <AMReX_Arena.H>
#include <AMReX_InterpFaceReg_3D_C.H>

#include <cmath>

using namespace amrex;

namespace {

struct CoarseCoverage
{
    Array4<int const> cov;
    bool skip;

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    bool face_is_covered (int ic, int jc, int kc, int idim) const noexcept
    {
        if (!skip) { return false; }
        const int il = ic - ((idim == 0) ? 1 : 0);
        const int jl = jc - ((idim == 1) ? 1 : 0);
        const int kl = kc - ((idim == 2) ? 1 : 0);
        if (!cov.contains(ic,jc,kc) || !cov.contains(il,jl,kl)) { return false; }
        return (cov(ic,jc,kc) != 0) && (cov(il,jl,kl) != 0);
    }
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void interp_face_region (int i, int j, int k, IntVect const& rr, Array4<Real> const& fine,
                         Array4<Real const> const& crse, CoarseCoverage const& coverage,
                         Box const& domface, int idim) noexcept
{
    const int ic = amrex::coarsen(i,rr[0]);
    const int jc = amrex::coarsen(j,rr[1]);
    const int kc = amrex::coarsen(k,rr[2]);
    fine(i,j,k,0) = crse(ic,jc,kc,0);

    const int fidx[3] = {i, j, k};
    const int cidx[3] = {ic, jc, kc};
    for (int t = 0; t < AMREX_SPACEDIM; ++t) {
        if (t == idim || rr[t] <= 1) { continue; }
        if (cidx[t] == domface.smallEnd(t) || cidx[t] == domface.bigEnd(t)) { continue; }
        const int dt[3] = {(t == 0) ? 1 : 0, (t == 1) ? 1 : 0, (t == 2) ? 1 : 0};
        const int ip = ic+dt[0], jp = jc+dt[1], kp = kc+dt[2];
        const int im = ic-dt[0], jm = jc-dt[1], km = kc-dt[2];
        if (coverage.face_is_covered(ip, jp, kp, idim) ||
            coverage.face_is_covered(im, jm, km, idim)) { continue; }

        const Real cp = crse(ip,jp,kp,0);
        const Real c0 = crse(ic,jc,kc,0);
        const Real cm = crse(im,jm,km,0);
        Real sf = Real(1.0);
        const Real dc = Real(0.5) * (cp - cm);
        const Real df = Real(2.0) * (cp - c0);
        const Real db = Real(2.0) * (c0 - cm);
        Real sl = (df*db >= Real(0.0)) ? amrex::min(std::abs(df),std::abs(db)) : Real(0.);
        sl = std::copysign(Real(1.),dc)*amrex::min(sl,std::abs(dc));
        if (dc != Real(0.0)) {
            sf = amrex::min(sf, sl / dc);
        }
        const Real off = (static_cast<Real>(fidx[t] - cidx[t]*rr[t]) + Real(0.5)) / Real(rr[t]) - Real(0.5);
        fine(i,j,k,0) += off * dc * sf;
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool face_is_blanked (Array4<Real const> const& tb, int i, int j, int k, int di, int dj, int dk) noexcept
{
    return (tb(i,j,k) >= Real(1.0)) || (tb(i-di,j-dj,k-dk) >= Real(1.0));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real blanked_column_height (Array4<Real const> const& tb, int i, int j, int klo, int khi, Real zlo, Real dz) noexcept
{
    Real h = Real(0.0);
    for (int k = klo; k <= khi; ++k) {
        const Real b = tb(i,j,k);
        if (b >= Real(1.0)) { h += Real(1.0); }
        else { h += amrex::max(b, Real(0.0)); break; }
    }
    return zlo + dz * (static_cast<Real>(klo) + h);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real wall_model_weight (Real zs, Real zb, Real dz, Real z0) noexcept
{
    const Real za = amrex::max(amrex::max(zs, zb) - zs, Real(0.0));
    const Real zt = amrex::max(zb + dz - zs, Real(0.0));
    if (!(zt > za)) { return Real(0.0); }
    const Real It = (z0 + zt) * std::log(Real(1.0) + zt / z0) - zt;
    const Real Ia = (z0 + za) * std::log(Real(1.0) + za / z0) - za;
    return It - Ia;
}

}


AtmSimGhostFiller::AtmSimGhostFiller (BoxArray const& fba, DistributionMapping const& fdm,
                                Geometry const& fgeom,
                                BoxArray const& cba, DistributionMapping const& cdm,
                                Geometry const& cgeom,
                                int nghost, int ghost_set_width,
                                int ncomp, InterpBase* interp)
    : m_fba(fba),
      m_cba(cba),
      m_fdm(fdm),
      m_cdm(cdm),
      m_fgeom(fgeom),
      m_cgeom(cgeom)
{
    AMREX_ALWAYS_ASSERT(fba.ixType() == cba.ixType());

    m_coarse_times.resize(2);

    Define(fba, fdm, fgeom, cba, cdm, cgeom,nghost, ghost_set_width, ncomp, interp);
}


void AtmSimGhostFiller::Define (BoxArray const& fba, DistributionMapping const& fdm,
                             Geometry const& fgeom,
                             BoxArray const& cba, DistributionMapping const& cdm,
                             Geometry const& cgeom,
                             int nghost, int ghost_set_width,
                             int ncomp, InterpBase* interp)
{
    AMREX_ALWAYS_ASSERT(nghost <= 0);
    AMREX_ALWAYS_ASSERT(ghost_set_width <= 0);
    AMREX_ALWAYS_ASSERT(nghost <= ghost_set_width);

    m_fba = fba; m_cba = cba;
    m_fdm = fdm; m_cdm = cdm;
    m_fgeom  = fgeom;  m_cgeom = cgeom;
    m_nghost = nghost; m_ghost_set_width = ghost_set_width;
    m_ncomp  = ncomp;  m_interp = interp;

    if (m_coarse_data_old) m_coarse_data_old.reset();
    if (m_coarse_data_new) m_coarse_data_new.reset();
    if (m_seam_mask) m_seam_mask.reset();
    if (m_coarse_covered) m_coarse_covered.reset();

    IndexType m_staggering = fba.ixType();

    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        m_ratio[idim] = m_fgeom.Domain().length(idim) / m_cgeom.Domain().length(idim);
    }

    BoxList cbl;
    cbl.set(m_staggering);
    cbl.reserve(fba.size());
    for (int i(0); i < fba.size(); ++i) {
        Box coarse_cover_box(interp->CoarseBox(fba[i], m_ratio));
        cbl.push_back(coarse_cover_box);
    }

    BoxArray coarse_patch_ba(std::move(cbl));

    m_coarse_data_old = std::make_unique<MultiFab> (coarse_patch_ba, fdm, m_ncomp, 0);
    m_coarse_data_new = std::make_unique<MultiFab> (coarse_patch_ba, fdm, m_ncomp, 0);

    {
        const BoxArray coarse_cell_ba = amrex::convert(coarse_patch_ba, IntVect(0));
        m_coarse_covered = std::make_unique<iMultiFab> (coarse_cell_ba, fdm, 1, 1);
        m_coarse_covered->setVal(0);
        BoxArray covered_ba = amrex::convert(fba, IntVect(0));
        covered_ba.coarsen(m_ratio);
        const std::vector<IntVect> pshifts = m_cgeom.periodicity().shiftIntVect();
        for (MFIter mfi(*m_coarse_covered); mfi.isValid(); ++mfi) {
            const Box& gbx = mfi.fabbox();
            const Array4<int>& cv = m_coarse_covered->array(mfi);
            for (const auto& sh : pshifts) {
                for (const auto& is : covered_ba.intersections(gbx + sh)) {
                    const Box b = is.second - sh;
                    ParallelFor(b, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept { cv(i,j,k) = 1; });
                }
            }
        }
    }

    m_seam_mask = std::make_unique<iMultiFab> (fba, fdm, 1, 0);

    m_seam_mask->setVal(m_set_region_value);
    BuildMask(fba,ghost_set_width,m_relax_region_value);
    BuildMask(fba,nghost,0);
}

void AtmSimGhostFiller::BuildMask (BoxArray const& fba,
                                int nghost,
                                int fill_mask_value)
{
    Box fine_padded_box = grow(fba.minimalBox(), IntVect(1,1,1));

    BoxArray fine_periodic_ba;
    Box fdomain = m_fgeom.Domain();
    if (m_fgeom.isAnyPeriodic())
    {
        Box domain_cell_centered(fdomain); domain_cell_centered.enclosedCells();
        BoxList fine_box_list = fba.boxList();
        BoxList periodic_image_boxes;
        for (auto& b : fine_box_list) {
            Box bcc(b); bcc.enclosedCells();

            int shift[AMREX_SPACEDIM][3];
            int nshift[AMREX_SPACEDIM];
            for (int dim = 0; dim < AMREX_SPACEDIM; dim++) {
                int ns = 0;
                shift[dim][ns++] = 0;
                if (m_fgeom.isPeriodic(dim)) {
                    int n = domain_cell_centered.length(dim);
                    if (bcc.smallEnd(dim) == domain_cell_centered.smallEnd(dim)) { shift[dim][ns++] =  n; }
                    if (bcc.bigEnd(dim)   == domain_cell_centered.bigEnd(dim)  ) { shift[dim][ns++] = -n; }
                }
                nshift[dim] = ns;
            }

            for (int kk(0); kk < nshift[2]; ++kk) {
            for (int jj(0); jj < nshift[1]; ++jj) {
            for (int ii(0); ii < nshift[0]; ++ii) {
                if (ii == 0 && jj == 0 && kk == 0) { continue; }
                Box bb(b);
                bb.shift(IntVect(shift[0][ii],shift[1][jj],shift[2][kk]));
                bb &= fine_padded_box;
                if (bb.ok()) { periodic_image_boxes.push_back(bb); }
            }}}
        }

        for (auto& b : periodic_image_boxes) {
            fine_box_list.push_back(b);
        }
        fine_periodic_ba.define(std::move(fine_box_list));

    } else {
        fine_periodic_ba = fba;
    }

    BoxList complement_box_list; BoxArray complement_ba;

    fine_periodic_ba.complementIn(complement_box_list,fine_padded_box);

    AMREX_ALWAYS_ASSERT(complement_box_list.size() > 0);

    IntVect grow_offset_vec(-nghost,-nghost,-nghost);

    Box domain_clip_box = convert(m_fgeom.Domain(), fba.ixType());
    domain_clip_box.setRange(0, fine_padded_box.smallEnd(0), fine_padded_box.length(0));
    domain_clip_box.setRange(1, fine_padded_box.smallEnd(1), fine_padded_box.length(1));
    const bool clamp_z_to_domain = (nghost != 0) && !m_fgeom.isPeriodic(2);

    if (nghost == 0) {
        if (fba.ixType()[0] == IndexType::NODE) {
            grow_offset_vec = IntVect(1,0,0);
        } else if (fba.ixType()[1] == IndexType::NODE) {
            grow_offset_vec = IntVect(0,1,0);
        } else if (fba.ixType()[2] == IndexType::NODE) {
            grow_offset_vec = IntVect(0,0,1);
        }
    }

    BoxList grown_box_list(fba.ixType());
    for (Box bx : complement_box_list) {
        if (clamp_z_to_domain) {
            bx &= domain_clip_box;
            if (!bx.ok()) { continue; }
        }
        bx.grow(grow_offset_vec);
        bx &= fine_padded_box;
        grown_box_list.push_back(bx);
    }
    complement_box_list = std::move(grown_box_list);


    complement_ba.define(std::move(complement_box_list));
    complement_ba.complementIn(complement_box_list, fine_padded_box);

    for (MFIter mfi(*m_seam_mask); mfi.isValid(); ++mfi) {
        const Box& vbx = mfi.validbox();
        const Array4<int>& mask_arr = m_seam_mask->array(mfi);

        for (auto const& b : complement_box_list) {
            Box complement_tile_box = vbx & b;
            ParallelFor(complement_tile_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                mask_arr(i,j,k) = fill_mask_value;
            });
        }
    }
}


void AtmSimGhostFiller::RecordCoarseSnapshots (Vector<MultiFab const*> const& crse_data,
                                         Vector<double> const& coarse_time_stamps)
{
    AMREX_ALWAYS_ASSERT(crse_data.size() == 2);
    AMREX_ALWAYS_ASSERT(coarse_time_stamps[1] >= coarse_time_stamps[0]);

    IntVect src_ng = crse_data[0]->nGrowVect();
    IntVect dest_nghost = m_coarse_data_old->nGrowVect();

    m_coarse_data_old->ParallelCopy(*(crse_data[0]), 0, 0, m_ncomp,
                                    src_ng, dest_nghost, m_cgeom.periodicity());
    m_coarse_data_new->ParallelCopy(*(crse_data[1]), 0, 0, m_ncomp,
                                    src_ng, dest_nghost, m_cgeom.periodicity());

    m_coarse_times[0] = coarse_time_stamps[0];
    m_coarse_times[1] = coarse_time_stamps[1];

    m_parent_timestep = coarse_time_stamps[1] - coarse_time_stamps[0];
}

void AtmSimGhostFiller::InterpFace (MultiFab& fine,
                                 MultiFab const& crse,
                                 int fill_mask_value)
{
    IntVect ratio = m_ratio;


    Box per_grown_domain = m_cgeom.Domain();
    for (int dim = 0; dim < AMREX_SPACEDIM; dim++) {
        if (m_cgeom.isPeriodic(dim)) {
            per_grown_domain.grow(dim,1);
        }
    }

    IndexType const ixt = fine.ixType();
    const int ldir = (ixt.nodeCentered(0)) ? 0 : ((ixt.nodeCentered(1)) ? 1 : 2);
    const int rn   = ratio[ldir];
    const bool skip = m_ignore_covered_slopes;

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(fine, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box bx = mfi.tilebox();
        Array4<Real> const&       fine_arr = fine.array(mfi);
        Array4<Real const> const& crse_arr = crse.const_array(mfi);
        Array4<int const> const&  mask_arr = m_seam_mask->const_array(mfi);
        const CoarseCoverage coverage{m_coarse_covered->const_array(mfi), skip};
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (mask_arr(i,j,k) == fill_mask_value) {
                const int n = (ldir == 0) ? i : ((ldir == 1) ? j : k);
                if (n-coarsen(n,rn)*rn == 0) {
                    interp_face_region(i,j,k,ratio,fine_arr,crse_arr,coverage,per_grown_domain,ldir);
                }
            }
        });
    }

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(fine, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box bx = mfi.tilebox();
        Array4<Real> const&       fine_arr = fine.array(mfi);
        Array4<int const> const&  mask_arr = m_seam_mask->const_array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (mask_arr(i,j,k) == fill_mask_value) {
                const int n  = (ldir == 0) ? i : ((ldir == 1) ? j : k);
                const int nn = coarsen(n,rn);
                if (n-nn*rn != 0) {
                    Real const w = static_cast<Real>(n-nn*rn) * (Real(1.0)/Real(rn));
                    const int di = (ldir == 0), dj = (ldir == 1), dk = (ldir == 2);
                    const int dlo = nn*rn - n, dhi = (nn+1)*rn - n;
                    fine_arr(i,j,k,0) = (Real(1.0)-w) * fine_arr(i+di*dlo,j+dj*dlo,k+dk*dlo,0)
                                      +           w  * fine_arr(i+di*dhi,j+dj*dhi,k+dk*dhi,0);
                }
            }
        });
    }

    if (!m_wall.on || ldir == 2) { return; }

    const Real dzf = m_fgeom.CellSize(2);
    const Real zlo = m_fgeom.ProbLo(2);
    const Real z0  = m_wall.z0;

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(fine, TileXYOnly()); mfi.isValid(); ++mfi)
    {
        Box const& fbx = mfi.validbox();
        Array4<Real> const&       fine_arr = fine.array(mfi);
        Array4<int const> const&  mask_arr = m_seam_mask->const_array(mfi);

        if (fbx.smallEnd(2) == m_fgeom.Domain().smallEnd(2))
        {
            const int di = (ldir == 0), dj = (ldir == 1);
            const int rz = ratio[2];
            const int klo = fbx.smallEnd(2), khi = fbx.bigEnd(2);
            const bool have_blanking = (m_wall.solid_mask != nullptr);
            if (have_blanking) {
                AMREX_ALWAYS_ASSERT(m_wall.solid_mask->DistributionMap() == fine.DistributionMap() &&
                                    m_wall.solid_mask->boxArray().size() == fine.boxArray().size());
            }
            Array4<Real const> const tb = have_blanking ? m_wall.solid_mask->const_array(mfi) : Array4<Real const>{};
            Box tile_column_box = mfi.tilebox(); tile_column_box.setRange(2, klo);
            ParallelFor(tile_column_box, [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept
            {
                const Real zs = have_blanking ? Real(0.5) * (blanked_column_height(tb,i,j,klo,khi,zlo,dzf) +
                                                       blanked_column_height(tb,i-di,j-dj,klo,khi,zlo,dzf))
                                        : zlo + dzf * static_cast<Real>(klo);
                int kf = klo;
                if (have_blanking) {
                    while (kf <= khi && face_is_blanked(tb,i,j,kf,di,dj,0)) { ++kf; }
                }
                const int kc0 = coarsen(kf, rz) * rz;
                if (kc0 < klo || kc0 + rz - 1 > khi) { return; }
                for (int kk = kc0; kk < kc0+rz; ++kk) {
                    if (mask_arr(i,j,kk) != fill_mask_value) { return; }
                }
                Real F = Real(0.0), W = Real(0.0);
                for (int kk = kc0; kk < kc0+rz; ++kk) {
                    F += fine_arr(i,j,kk,0);
                    if (have_blanking && face_is_blanked(tb,i,j,kk,di,dj,0)) { continue; }
                    const Real zb = zlo + dzf * static_cast<Real>(kk);
                    W += wall_model_weight(zs, zb, dzf, z0);
                }
                if (W <= Real(0.0)) { return; }
                for (int kk = kc0; kk < kc0+rz; ++kk) {
                    if (have_blanking && face_is_blanked(tb,i,j,kk,di,dj,0)) { fine_arr(i,j,kk,0) = Real(0.0); continue; }
                    const Real zb = zlo + dzf * static_cast<Real>(kk);
                    fine_arr(i,j,kk,0) = F * wall_model_weight(zs, zb, dzf, z0) / W;
                }
            });
        }
    }
}

void AtmSimGhostFiller::CellCenteredInterp (MultiFab& fine,
                                 MultiFab const& crse,
                                 Vector<BCRec> const& bcr,
                                 int fill_mask_value)
{
    int ncomp = m_ncomp;
    IntVect ratio = m_ratio;
    IndexType m_staggering = fine.boxArray().ixType();
    Box const& cdomain = convert(m_cgeom.Domain(), m_staggering);

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(fine, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        Box const& fbx = mfi.tilebox();

        Array4<Real> const&       fine_arr = fine.array(mfi);
        Array4<Real const> const& crse_arr = crse.const_array(mfi);
        Array4<int const> const&  mask_arr = m_seam_mask->const_array(mfi);

        bool run_on_gpu = Gpu::inLaunchRegion();
        amrex::ignore_unused(run_on_gpu);

        amrex::ignore_unused(m_fgeom);

        const Box& crse_region = m_interp->CoarseBox(fbx,ratio);
        Box cslope_bx(crse_region);
        for (int dim = 0; dim < AMREX_SPACEDIM; dim++) {
            if (ratio[dim] > 1) {
                cslope_bx.grow(dim,-1);
            }
        }

        FArrayBox ccfab(cslope_bx, ncomp*AMREX_SPACEDIM, The_Async_Arena());
        Array4<Real> const& tmp = ccfab.array();
        Array4<Real const> const& ctmp = ccfab.const_array();

#ifdef AMREX_USE_GPU
        AsyncArray<BCRec> async_bcr(bcr.data(), (run_on_gpu) ? ncomp : 0);
        BCRec const* bcrp = (run_on_gpu) ? async_bcr.data() : bcr.data();
#else
        BCRec const* bcrp = bcr.data();
#endif

        AMREX_HOST_DEVICE_PARALLEL_FOR_4D_FLAG(RunOn::Gpu, cslope_bx, ncomp, i, j, k, n,
        {
            mf_cell_cons_lin_interp_mcslope(i,j,k,n, tmp, crse_arr, 0, ncomp,
                                            cdomain, ratio, bcrp);
        });

        AMREX_HOST_DEVICE_PARALLEL_FOR_4D_FLAG(RunOn::Gpu, fbx, ncomp, i, j, k, n,
        {
            if (mask_arr(i,j,k) == fill_mask_value) mf_cell_cons_lin_interp(i,j,k,n, fine_arr, 0, ctmp,
                                                                     crse_arr, 0, ncomp, ratio);
        });
    }
}
