#include <set>

#include <AMReX_BoxList.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_MFIter.H>
#include <AMReX_Periodicity.H>

#include "AtmSim_ColumnBands.H"

using namespace amrex;

Vector<int>
z_band_lower_bounds (const BoxArray& ba)
{
    std::set<int> klo;
    for (int ib = 0; ib < static_cast<int>(ba.size()); ++ib) {
        klo.insert(ba[ib].smallEnd(2));
    }
    return Vector<int>(klo.begin(), klo.end());
}

void
fill_sub_band_cells (MultiFab& mf, int icomp, int ncomp, int band_k_lo,
                 const IntVect& lateral_halo_width, const Geometry& geom)
{
    AMREX_ALWAYS_ASSERT(lateral_halo_width[2] == 0);
    AMREX_ALWAYS_ASSERT(mf.nGrowVect().allGE(lateral_halo_width + IntVect(0,0,1)));

    const BoxArray& ba = mf.boxArray();
    const DistributionMapping& dm = mf.DistributionMap();

    BoxList slabs;
    Vector<int> ranks;
    Vector<int> owner;
    for (int ib = 0; ib < static_cast<int>(ba.size()); ++ib) {
        if (ba[ib].smallEnd(2) == band_k_lo) {
            Box slab = amrex::grow(ba[ib], lateral_halo_width);
            slab.setRange(2, band_k_lo-1);
            slabs.push_back(slab);
            ranks.push_back(dm[ib]);
            owner.push_back(ib);
        }
    }
    if (slabs.isEmpty()) { return; }

    MultiFab below(BoxArray(std::move(slabs)), DistributionMapping(std::move(ranks)), ncomp, 0);

    for (MFIter mfi(below); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        below[mfi].copy<RunOn::Device>(mf[owner[mfi.index()]], bx, icomp, bx, 0, ncomp);
    }

    const Box& domain = geom.Domain();
    const Periodicity horiz_periodicity(IntVect(geom.isPeriodic(0) ? domain.length(0) : 0,
                                             geom.isPeriodic(1) ? domain.length(1) : 0,
                                             0));
    below.ParallelCopy(mf, icomp, 0, ncomp, lateral_halo_width, IntVect(0), horiz_periodicity);
    below.ParallelCopy(mf, icomp, 0, ncomp, IntVect(0), IntVect(0), horiz_periodicity);

    for (MFIter mfi(below); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        mf[owner[mfi.index()]].copy<RunOn::Device>(below[mfi], bx, 0, bx, icomp, ncomp);
    }
}
