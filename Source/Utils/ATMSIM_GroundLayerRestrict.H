#ifndef ATMSIM_GROUND_LAYER_RESTRICT_H_
#define ATMSIM_GROUND_LAYER_RESTRICT_H_

#include <AMReX_MultiFab.H>

class GroundLayerRestrict
{
public:
    GroundLayerRestrict (const amrex::BoxArray& a_fine_grid, const amrex::DistributionMapping& a_fine_dist,
                       const amrex::IntVect& a_rr, int a_fine_k, int a_coarse_k)
        : m_fba(a_fine_grid), m_fdm(a_fine_dist), m_rr(a_rr), m_fine_k(a_fine_k)
    {
        amrex::BoxList bl;
        amrex::Vector<int> pmap;
        for (int ib = 0; ib < a_fine_grid.size(); ++ib) {
            if (a_fine_grid[ib].smallEnd(2) != a_fine_k) { continue; }
            amrex::Box s = amrex::coarsen(a_fine_grid[ib], a_rr);
            s.setRange(2, a_coarse_k);
            bl.push_back(s);
            m_fine_box_ids.push_back(ib);
            pmap.push_back(a_fine_dist[ib]);
        }
        if (!bl.isEmpty()) {
            m_tmp.define(amrex::BoxArray(std::move(bl)), amrex::DistributionMapping(std::move(pmap)), 1, 0);
        }
    }

    void apply (const amrex::MultiFab& a_fine_mf, amrex::MultiFab& a_coarse_mf, const amrex::Real a_ratio_out,
                const int a_fine_comp = 0, const int a_coarse_comp = 0)
    {
        AMREX_ASSERT(a_fine_mf.boxArray() == m_fba && a_fine_mf.DistributionMap() == m_fdm);
        if (m_fine_box_ids.empty()) { return; }
        const amrex::IntVect rr = m_rr;
        const int kf = m_fine_k;
        for (amrex::MFIter mfi(m_tmp); mfi.isValid(); ++mfi) {
            const auto f = a_fine_mf.const_array(m_fine_box_ids[mfi.index()], a_fine_comp);
            const auto c = m_tmp.array(mfi);
            amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int ic, int jc, int kc) noexcept
            {
                amrex::Real sum = 0.0;
                for (int j = jc*rr[1]; j < (jc+1)*rr[1]; ++j) {
                    for (int i = ic*rr[0]; i < (ic+1)*rr[0]; ++i) {
                        sum += f(i,j,kf);
                    }
                }
                c(ic,jc,kc) = sum * a_ratio_out;
            });
        }
        a_coarse_mf.ParallelCopy(m_tmp, 0, a_coarse_comp, 1);
    }

private:
    amrex::BoxArray m_fba;
    amrex::DistributionMapping m_fdm;
    amrex::IntVect m_rr;
    int m_fine_k;
    amrex::Vector<int> m_fine_box_ids;
    amrex::MultiFab m_tmp;
};

inline void
bottomFillFromCoarse (amrex::MultiFab& a_fine_mf, const amrex::MultiFab& a_coarse_mf, const amrex::IntVect& a_rr,
                      const int a_fine_k, const int a_coarse_k, const amrex::Real a_ratio_out,
                      const int a_fine_comp = 0, const int a_coarse_comp = 0)
{
    const amrex::BoxArray& fba = a_fine_mf.boxArray();
    amrex::BoxList bl;
    amrex::Vector<int> fine_box, pmap;
    for (int ib = 0; ib < fba.size(); ++ib) {
        if (fba[ib].smallEnd(2) != a_fine_k) { continue; }
        amrex::Box s = amrex::coarsen(fba[ib], a_rr);
        s.setRange(2, a_coarse_k);
        bl.push_back(s);
        fine_box.push_back(ib);
        pmap.push_back(a_fine_mf.DistributionMap()[ib]);
    }
    if (bl.isEmpty()) { return; }
    amrex::MultiFab tmp(amrex::BoxArray(std::move(bl)), amrex::DistributionMapping(std::move(pmap)), 1, 0);
    tmp.setVal(0.0);
    tmp.ParallelCopy(a_coarse_mf, a_coarse_comp, 0, 1);
    const amrex::IntVect rr = a_rr;
    for (amrex::MFIter mfi(tmp); mfi.isValid(); ++mfi) {
        const int ib = fine_box[mfi.index()];
        const auto c = tmp.const_array(mfi);
        const auto f = a_fine_mf.array(ib, a_fine_comp);
        amrex::Box gbx = fba[ib];
        gbx.setRange(2, a_fine_k);
        amrex::ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const int ic = (i >= 0) ? i / rr[0] : -((-i - 1) / rr[0]) - 1;
            const int jc = (j >= 0) ? j / rr[1] : -((-j - 1) / rr[1]) - 1;
            f(i,j,k) = a_ratio_out * c(ic,jc,a_coarse_k);
        });
    }
}

#endif
