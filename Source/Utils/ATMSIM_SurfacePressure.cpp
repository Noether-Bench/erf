#include "ATMSIM_SurfacePressure.H"

#include <AMReX_Gpu.H>
#include <AMReX_MFIter.H>

#include "AtmSim_Constants.H"
#include "AtmSim_IndexMap.H"
#include "ATMSIM_SkinTemperature.H"
#include "ATMSIM_TerrainGeometry.H"

using namespace amrex;

void
fill_ground_pressure (MultiFab& dst, int dcomp,
                       const MultiFab& cons,
                       const MultiFab* z_node_heights,
                       const MultiFab* z_surface_node,
                       bool moisture_flag, Real dz, int klo)
{
    AMREX_ALWAYS_ASSERT(dcomp >= 0 && dcomp < dst.nComp());
    AMREX_ALWAYS_ASSERT(cons.nComp() > RhoPotTemp_comp);
    AMREX_ALWAYS_ASSERT(!moisture_flag || cons.nComp() > RhoMoist1_comp);
    AMREX_ALWAYS_ASSERT(!z_node_heights || z_surface_node);
    AMREX_ALWAYS_ASSERT(cons.size() == dst.size() && cons.DistributionMap() == dst.DistributionMap());
    AMREX_ALWAYS_ASSERT(!z_node_heights || (z_node_heights->size()     == dst.size() && z_node_heights->DistributionMap()     == dst.DistributionMap()));
    AMREX_ALWAYS_ASSERT(!z_node_heights || (z_surface_node->size() == dst.size() && z_surface_node->DistributionMap() == dst.DistributionMap()));
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(dst, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        AMREX_ASSERT(cons.box(mfi.index()).contains(IntVect(AMREX_D_DECL(bx.smallEnd(0), bx.smallEnd(1), klo))) &&
                     cons.box(mfi.index()).contains(IntVect(AMREX_D_DECL(bx.bigEnd(0),   bx.bigEnd(1),   klo))));
        const auto& d        = dst.array(mfi);
        const auto& cell_state_arr = cons.const_array(mfi);
        const auto& z_field_view    = (z_node_heights) ? z_node_heights->const_array(mfi)     : Array4<const Real>{};
        const auto& zsfc_view = (z_node_heights) ? z_surface_node->const_array(mfi) : Array4<const Real>{};
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const Real rho = cell_state_arr(i,j,klo,ConsDensity_comp);
            const Real qv  = (moisture_flag) ? cell_state_arr(i,j,klo,RhoMoist1_comp)/rho : zero;
            const Real height_agl_center = (z_field_view) ? Compute_AGL_AtCellCenter(i,j,klo,zsfc_view,z_field_view)
                                          : half_value*dz;
            d(i, j, k, dcomp) = atmsim_surface_temperature::estimate_surface_pressure(
                rho, cell_state_arr(i,j,klo,RhoPotTemp_comp), qv, height_agl_center);
        });
    }
}
