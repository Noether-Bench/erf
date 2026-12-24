#ifndef ATMSIM_TILE_NO_Z_H_
#define ATMSIM_TILE_NO_Z_H_

#include <AMReX.H>


AMREX_FORCE_INLINE
amrex::IntVect TileXYOnly ()
{
    if (amrex::TilingIfNotGPU()) {
        return amrex::IntVect{amrex::FabArrayBase::mfiter_tile_size[0],
                              amrex::FabArrayBase::mfiter_tile_size[1],
                              1024000};
    }
    else {
        return amrex::IntVect::TheZeroVector();
    }
}

#endif
