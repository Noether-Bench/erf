#include <AtmSim_PlanarBoundary.H>

#include <algorithm>
#include <utility>

using namespace amrex;

void
SurfaceProjector::define (const BoxArray& ba3d,
                        const BoxArray& ba2d,
                        const DistributionMapping& dm,
                        int surface_plane_index,
                        bool at_low_face,
                        int normal_axis)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ba2d.size() == ba3d.size(),
        "SurfaceProjector::define: the planar BoxArray must hold one box per 3D box");

    m_plane_count = static_cast<int>(ba2d.size());
    m_src_box_ids.clear();
    m_work_pool.clear();
    m_edge_slices.clear();

    BoxList surface_box_list(IndexType::TheCellType());
    Vector<int> pmap;
    for (int ib = 0; ib < m_plane_count; ++ib) {
        const bool reaches_surface = at_low_face
            ? (ba3d[ib].smallEnd(normal_axis) == surface_plane_index)
            : (ba3d[ib].bigEnd(normal_axis) == surface_plane_index);
        if (reaches_surface) {
            surface_box_list.push_back(enclosedCells(ba2d[ib]));
            pmap.push_back(dm[ib]);
            m_src_box_ids.push_back(ib);
        }
    }
    m_boundary_boxarray = BoxArray(std::move(surface_box_list));
    m_boundary_distmap = DistributionMapping(std::move(pmap));

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_boundary_boxarray.isDisjoint(),
        "SurfaceProjector::define: the boxes touching the surface overlap in the plane, so a "
        "planar field would have more than one computed copy per column");
}

void
SurfaceProjector::fill (MultiFab& mf, const Periodicity& period)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(static_cast<int>(mf.size()) == m_plane_count,
        "SurfaceProjector::fill: the MultiFab is not on the planar BoxArray given to define");

    const int surf_count = static_cast<int>(m_src_box_ids.size());

    if (surf_count == m_plane_count) {
        mf.FillBoundary(period);
        return;
    }

    if (surf_count == 0) { return; }

    const int ncomp = mf.nComp();
    MultiFab& buf = buffer(mf);
    collect_surface(mf, buf, 0, 0, ncomp);

    buf.OverrideSync(period);

    mf.ParallelCopy(buf, 0, 0, ncomp, IntVect(0), mf.nGrowVect(), period);
}

void
SurfaceProjector::fix_outside_domain (MultiFab& mf, const Geometry& geom)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(static_cast<int>(mf.size()) == m_plane_count,
        "SurfaceProjector::fix_outside_domain: the MultiFab is not on the planar "
        "BoxArray given to define");

    if (!mf.ixType().cellCentered() || m_src_box_ids.empty()) { return; }

    EdgeBands& strips = edge_bands(mf, geom);
    if (strips.ba.empty()) { return; }

    const int ncomp = mf.nComp();
    MultiFab* work_ptr = nullptr;
    for (auto& b : strips.bufs) {
        if (b->nComp() == ncomp) { work_ptr = b.get(); break; }
    }
    if (work_ptr == nullptr) {
        strips.bufs.push_back(std::make_unique<MultiFab>(strips.ba, strips.dm, ncomp, 0));
        work_ptr = strips.bufs.back().get();
    }
    MultiFab& buf = *work_ptr;

    for (MFIter mfi(buf); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        const int owner = strips.owner[mfi.index()];
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(mf.DistributionMap()[owner] == ParallelDescriptor::MyProc(),
            "SurfaceProjector::fix_outside_domain: an edge strip is not on the rank of its owner");
        const auto src = mf.const_array(owner);
        const auto dst = buf.array(mfi);
        const int si = strips.shift[mfi.index()][0];
        const int sj = strips.shift[mfi.index()][1];
        ParallelFor(bx, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            dst(i,j,k,n) = src(i+si,j+sj,k,n);
        });
    }

    mf.ParallelCopy(buf, 0, 0, ncomp, IntVect(0), mf.nGrowVect(), geom.periodicity());
}

SurfaceProjector::EdgeBands&
SurfaceProjector::edge_bands (const MultiFab& mf, const Geometry& geom)
{
    const IntVect ng = mf.nGrowVect();
    const BoxArray& pba = mf.boxArray();
    const DistributionMapping& pdm = mf.DistributionMap();
    for (auto& s : m_edge_slices) {
        if (s.ngrow == ng && s.plane_ba == pba && s.plane_dm == pdm) { return s; }
    }

    const Box& dom = geom.Domain();
    BoxList bl;
    Vector<int> pmap;
    Vector<int> owner;
    Vector<IntVect> shift;

    for (int ib : m_src_box_ids) {
        const Box vbx = pba[ib];
        Box grown = vbx;
        for (int d = 0; d < 2; ++d) {
            if (geom.isPeriodic(d) || ng[d] == 0) { continue; }
            if (vbx.smallEnd(d) == dom.smallEnd(d)) { grown.growLo(d, ng[d]); }
            if (vbx.bigEnd(d)   == dom.bigEnd(d))   { grown.growHi(d, ng[d]); }
        }
        if (grown == vbx) { continue; }
        for (const Box& b : boxDiff(grown, vbx)) {
            bl.push_back(b);
            pmap.push_back(pdm[ib]);
            owner.push_back(ib);
            shift.emplace_back(0);
        }
    }

    Vector<Box> taken(bl.begin(), bl.end());
    for (int ib : m_src_box_ids) {
        const Box vbx = pba[ib];
        Box ghost = vbx;
        Box inside = vbx;
        for (int d = 0; d < 2; ++d) {
            ghost.grow(d, ng[d]);
            inside.grow(d, ng[d]);
            if (!geom.isPeriodic(d)) {
                inside.setSmall(d, std::max(inside.smallEnd(d), dom.smallEnd(d)));
                inside.setBig  (d, std::min(inside.bigEnd(d),   dom.bigEnd(d)));
            }
        }
        if (inside == ghost) { continue; }

        for (const Box& beyond : boxDiff(ghost, inside)) {
            Vector<std::pair<Box,IntVect>> pieces{{beyond, IntVect(0)}};
            for (int d = 0; d < 2; ++d) {
                if (!geom.isPeriodic(d)) { continue; }
                const int len = dom.length(d);
                Vector<std::pair<Box,IntVect>> split;
                for (const auto& [b, sh] : pieces) {
                    Box lo = b; lo.setBig(d, std::min(b.bigEnd(d), dom.smallEnd(d)-1));
                    Box mid = b; mid.setSmall(d, std::max(b.smallEnd(d), dom.smallEnd(d)));
                                 mid.setBig  (d, std::min(b.bigEnd(d),   dom.bigEnd(d)));
                    Box hi = b; hi.setSmall(d, std::max(b.smallEnd(d), dom.bigEnd(d)+1));
                    IntVect shift_lo = sh; shift_lo[d] -= len;
                    IntVect shift_hi = sh; shift_hi[d] += len;
                    if (lo.ok())  { split.emplace_back(amrex::shift(lo, d,  len), shift_lo); }
                    if (mid.ok()) { split.emplace_back(mid, sh); }
                    if (hi.ok())  { split.emplace_back(amrex::shift(hi, d, -len), shift_hi); }
                }
                pieces = std::move(split);
            }

            for (const auto& [b, sh] : pieces) {
                BoxList rest(b);
                for (const Box& t : taken) {
                    if (!t.intersects(b)) { continue; }
                    BoxList next;
                    for (const Box& r : rest) {
                        if (r.intersects(t)) { next.join(boxDiff(r, t)); }
                        else                 { next.push_back(r); }
                    }
                    rest = std::move(next);
                    if (rest.isEmpty()) { break; }
                }
                for (const Box& r : rest) {
                    bl.push_back(r);
                    pmap.push_back(pdm[ib]);
                    owner.push_back(ib);
                    shift.push_back(sh);
                    taken.push_back(r);
                }
            }
        }
    }

    EdgeBands s;
    s.plane_ba = pba;
    s.plane_dm = pdm;
    s.ngrow = ng;
    if (!bl.isEmpty()) {
        s.ba = BoxArray(std::move(bl));
        s.dm = DistributionMapping(std::move(pmap));
        s.owner = std::move(owner);
        s.shift = std::move(shift);
    }
    m_edge_slices.push_back(std::move(s));
    return m_edge_slices.back();
}

void
SurfaceProjector::collect_surface (const MultiFab& mf, MultiFab& dst,
                                int scomp, int dcomp, int ncomp) const
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(static_cast<int>(mf.size()) == m_plane_count,
        "SurfaceProjector::collect_surface: the MultiFab is not on the planar BoxArray given to define");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(dst.size() == static_cast<Long>(m_src_box_ids.size()),
        "SurfaceProjector::collect_surface: the destination is not on the surface boxes");

    for (MFIter mfi(dst); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        const int src = m_src_box_ids[mfi.index()];
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(bx == mf.boxArray()[src] &&
                                         mf.DistributionMap()[src] == ParallelDescriptor::MyProc(),
            "SurfaceProjector::collect_surface: surface box does not match its planar box");
        dst[mfi].copy<RunOn::Device>(mf[src], bx, scomp, bx, dcomp, ncomp);
    }
}

std::unique_ptr<MultiFab>
clone_ground_plane (const MultiFab& src, int klo)
{
    const IndexType ixtype = src.ixType();
    const BoxArray& ba = src.boxArray();
    const int ncomp = src.nComp();

    BoxList bl(ixtype);
    for (int ib = 0; ib < static_cast<int>(ba.size()); ++ib) {
        Box b = enclosedCells(ba[ib]);
        b.setRange(2, klo);
        bl.push_back(convert(b, ixtype));
    }
    auto plane = std::make_unique<MultiFab>(BoxArray(std::move(bl)), src.DistributionMap(), ncomp, 0);

    for (MFIter mfi(*plane); mfi.isValid(); ++mfi) {
        const Box& pbx = mfi.validbox();
        const int dk = enclosedCells(ba[mfi.index()]).smallEnd(2) - klo;
        (*plane)[mfi].copy<RunOn::Device>(src[mfi], amrex::shift(pbx, 2, dk), 0, pbx, 0, ncomp);
    }

    plane->ParallelCopy(src, 0, 0, ncomp);

    return plane;
}

void
accumulate_column_sum (MultiFab& mf, int comp, int ncomp)
{
    if (mf.boxArray().isDisjoint()) { return; }

    BoxArray ba_column(mf.boxArray().boxList());
    ba_column.removeOverlap();
    MultiFab sums(ba_column, DistributionMapping(ba_column), ncomp, 0);
    sums.setVal(0.0);

    sums.ParallelAdd(mf, comp, 0, ncomp);
    mf.ParallelCopy(sums, 0, comp, ncomp);
}

MultiFab&
SurfaceProjector::buffer (const MultiFab& mf)
{
    const IndexType ixtype = mf.ixType();
    const int ncomp = mf.nComp();

    for (auto& b : m_work_pool) {
        if (b.ixtype == ixtype && b.ncomp == ncomp &&
            std::find(b.sources.begin(), b.sources.end(), &mf) != b.sources.end()) {
            return *b.mf;
        }
    }

    BoxList surface_box_list(ixtype);
    Vector<int> pmap;
    for (int src : m_src_box_ids) {
        surface_box_list.push_back(mf.boxArray()[src]);
        pmap.push_back(mf.DistributionMap()[src]);
    }
    BoxArray ba(std::move(surface_box_list));
    DistributionMapping dm(std::move(pmap));

    for (auto& b : m_work_pool) {
        if (b.ixtype == ixtype && b.ncomp == ncomp && b.ba == ba && b.dm == dm) {
            b.sources.push_back(&mf);
            return *b.mf;
        }
    }
    m_work_pool.push_back(Buffer{ixtype, ncomp, ba, dm, {&mf},
                               std::make_unique<MultiFab>(ba, dm, ncomp, 0)});
    return *m_work_pool.back().mf;
}
