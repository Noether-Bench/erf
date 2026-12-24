#include "ATMSIM_GroundLayerSlab.H"
#include "AtmSim_ProbCommon.H"

#include <AMReX_FArrayBox.H>
#include <AMReX_MFIter.H>

using namespace amrex;

BoxArray
lowest_node_layer (const BoxArray& ba, const Geometry& geom)
{
    const int klo = geom.Domain().smallEnd(2);
    BoxList bl = ba.boxList();
    bl.convert(IndexType::TheNodeType());
    for (auto& b : bl) {
        b.setRange(2, klo);
    }
    return BoxArray(std::move(bl));
}

void
fill_surface_slab_values (MultiFab& zs, const Geometry& geom, ProblemSetup& prob, double time)
{
    const int klo = geom.Domain().smallEnd(2);
    const Box bx(surroundingNodes(geom.Domain()));
    FArrayBox terrain_height_fab(makeSlab(bx, 2, klo), 1);
    prob.set_terrain_height(geom, terrain_height_fab, time);
    for (MFIter mfi(zs); mfi.isValid(); ++mfi) {
        const Box isect = terrain_height_fab.box() & zs[mfi].box();
        if (!isect.isEmpty()) {
            zs[mfi].template copy<RunOn::Device>(terrain_height_fab, isect, 0, isect, 0, 1);
        }
    }
}
