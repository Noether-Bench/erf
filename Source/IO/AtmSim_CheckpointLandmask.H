#ifndef ATMSIM_CHECKPOINT_LANDMASK_H_
#define ATMSIM_CHECKPOINT_LANDMASK_H_

#include <AMReX_iMultiFab.H>
#include <AMReX_GpuLaunch.H>

namespace atmsim_checkpoint_landmask {

inline void reinstate_coarse_obstacle_mask (amrex::iMultiFab& mask)
{
    for (amrex::MFIter mfi(mask); mfi.isValid(); ++mfi) {
        const auto arr = mask.array(mfi);
        amrex::ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            if (arr(i,j,k) == 2) { arr(i,j,k) = 1; }
        });
    }
}

}

#endif
