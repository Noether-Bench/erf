#ifndef ATMSIM_COARSE_FINE_Z_INTERFACES_H_
#define ATMSIM_COARSE_FINE_Z_INTERFACES_H_

#include <AMReX_Box.H>
#include <AMReX_BoxArray.H>
#include <AMReX_BoxList.H>

inline amrex::BoxList
CoarseFineZInterfaceBoxes (const amrex::BoxArray& ba, const amrex::Box& bx, const amrex::Box& domain)
{
    amrex::BoxList faces(amrex::IndexType(amrex::IntVect(0,0,1)));
    for (int side = 0; side < 2; ++side) {
        const int kc = (side == 0) ? bx.smallEnd(2) - 1 : bx.bigEnd(2) + 1;
        const int kf = (side == 0) ? bx.smallEnd(2)     : bx.bigEnd(2) + 1;
        if (kc < domain.smallEnd(2) || kc > domain.bigEnd(2)) { continue; }
        amrex::Box outside(bx);
        outside.setRange(2, kc);
        for (amrex::Box f : ba.complementIn(outside)) {
            f.surroundingNodes(2);
            f.setRange(2, kf);
            faces.push_back(f);
        }
    }
    return faces;
}

#endif
