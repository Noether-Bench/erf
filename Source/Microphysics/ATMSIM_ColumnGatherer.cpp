#include <algorithm>
#include <utility>

#include "ATMSIM_ColumnGatherer.H"

using namespace amrex;

void
ColumnGatherer::define (const BoxArray& ba, const Box& domain)
{
    m_is_full_column_layout = true;
    for (int i = 0; i < ba.size(); ++i) {
        if (ba[i].smallEnd(2) != domain.smallEnd(2) || ba[i].bigEnd(2) != domain.bigEnd(2)) {
            m_is_full_column_layout = false;
            break;
        }
    }

    BoxList fl;
    for (int i = 0; i < ba.size(); ++i) {
        Box f(ba[i]); f.setRange(2,0);
        fl.push_back(f);
    }
    const BoxArray fba(std::move(fl));

    m_is_gather_required = false;
    for (int i = 0; i < fba.size() && !m_is_gather_required; ++i) {
        m_is_gather_required = (fba.intersections(fba[i]).size() > 1);
    }

    m_column_boxes = BoxArray();
    m_column_dmap = DistributionMapping();
    if (!m_is_gather_required) { return; }

    BoxList col;
    for (int i = 0; i < fba.size(); ++i) {
        const Box& F = fba[i];
        const auto overlaps = fba.intersections(F);

        Vector<int> xs, ys;
        for (const auto& [j, bx] : overlaps) {
            xs.push_back(bx.smallEnd(0)); xs.push_back(bx.bigEnd(0)+1);
            ys.push_back(bx.smallEnd(1)); ys.push_back(bx.bigEnd(1)+1);
        }
        std::sort(xs.begin(), xs.end()); xs.erase(std::unique(xs.begin(), xs.end()), xs.end());
        std::sort(ys.begin(), ys.end()); ys.erase(std::unique(ys.begin(), ys.end()), ys.end());

        for (int a = 0; a+1 < xs.size(); ++a) {
            for (int b = 0; b+1 < ys.size(); ++b) {
                const Box p(IntVect(xs[a], ys[b], 0), IntVect(xs[a+1]-1, ys[b+1]-1, 0));

                Vector<std::pair<int,int>> z_segments;
                bool owner = true;
                for (const auto& [j, bx] : overlaps) {
                    if (fba[j].contains(p)) {
                        if (j < i) { owner = false; break; }
                        z_segments.emplace_back(ba[j].smallEnd(2), ba[j].bigEnd(2));
                    }
                }
                if (!owner) { continue; }

                std::sort(z_segments.begin(), z_segments.end());
                int lo = z_segments[0].first, hi = z_segments[0].second;
                for (int n = 1; n <= z_segments.size(); ++n) {
                    if (n < z_segments.size() && z_segments[n].first == hi+1) {
                        hi = z_segments[n].second;
                        continue;
                    }
                    col.push_back(Box(IntVect(p.smallEnd(0), p.smallEnd(1), lo),
                                      IntVect(p.bigEnd(0),   p.bigEnd(1),   hi)));
                    if (n < z_segments.size()) { lo = z_segments[n].first; hi = z_segments[n].second; }
                }
            }
        }
    }

    col.simplify();
    IntVect chunk(1, 1, domain.length(2));
    for (int i = 0; i < ba.size(); ++i) {
        chunk[0] = std::max(chunk[0], ba[i].length(0));
        chunk[1] = std::max(chunk[1], ba[i].length(1));
    }
    col.maxSize(chunk);

    m_column_boxes = BoxArray(std::move(col));
    AMREX_ALWAYS_ASSERT(m_column_boxes.numPts() == ba.numPts());
    m_column_dmap = DistributionMapping(m_column_boxes);
}

ColumnGatherer::SharedFabHandle
ColumnGatherer::gather_single_field (const MultiFab& src) const
{
    auto dst = std::make_shared<MultiFab>(convert(m_column_boxes, src.ixType()), m_column_dmap,
                                          src.nComp(), src.nGrowVect(),
                                          MFInfo().SetArena(src.arena()));
    dst->setVal(0.0);
    dst->ParallelCopy(src, 0, 0, src.nComp(), IntVect(0), src.nGrowVect());
    return dst;
}

std::unique_ptr<MultiFab>
ColumnGatherer::gather_node_centered (const MultiFab* src) const
{
    if (!src) { return nullptr; }
    auto dst = std::make_unique<MultiFab>(convert(m_column_boxes, src->ixType()), m_column_dmap,
                                          src->nComp(), src->nGrowVect(),
                                          MFInfo().SetArena(src->arena()));
    dst->setVal(0.0);
    dst->ParallelCopy(*src, 0, 0, src->nComp(), IntVect(0), src->nGrowVect());
    return dst;
}

std::unique_ptr<iMultiFab>
ColumnGatherer::gather_int_field (const iMultiFab* src) const
{
    if (!src) { return nullptr; }
    BoxList bl = m_column_boxes.boxList();
    for (auto& b : bl) { b.setRange(2,0); }
    auto dst = std::make_unique<iMultiFab>(BoxArray(std::move(bl)), m_column_dmap,
                                           src->nComp(), src->nGrowVect());
    dst->setVal(0);
    dst->ParallelCopy(*src, 0, 0, src->nComp(), IntVect(0), src->nGrowVect());
    return dst;
}
