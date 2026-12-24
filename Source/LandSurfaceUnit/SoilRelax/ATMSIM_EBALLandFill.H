#ifndef ATMSIM_EBAL_LAND_FILL_H_
#define ATMSIM_EBAL_LAND_FILL_H_

#include <AMReX_BCRec.H>
#include <AMReX_FillPatchUtil.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Interpolater.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Reduce.H>
#include <AMReX_Vector.H>
#include <AMReX_iMultiFab.H>

#include "ATMSIM_EBALLandMask.H"


inline void
ebal_extend_halo (amrex::MultiFab& mf, const amrex::Geometry& geom)
{
    using amrex::Real;
    mf.FillBoundary(geom.periodicity());
    const bool clamp_index_x = !geom.isPeriodic(0);
    const bool clamp_index_y = !geom.isPeriodic(1);
    const auto dlo = amrex::lbound(geom.Domain());
    const auto dhi = amrex::ubound(geom.Domain());
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (amrex::MFIter mfi(mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box& gbx = mfi.growntilebox();
        const amrex::Array4<Real>& a = mf.array(mfi);
        amrex::ParallelFor(gbx, mf.nComp(), [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            const int ic = clamp_index_x ? amrex::max(dlo.x, amrex::min(dhi.x, i)) : i;
            const int jc = clamp_index_y ? amrex::max(dlo.y, amrex::min(dhi.y, j)) : j;
            if (ic != i || jc != j) { a(i,j,k,n) = a(ic,jc,k,n); }
        });
    }
}

inline amrex::Long
ebal_fill_from_coarse_over_land (amrex::MultiFab& fine, const amrex::MultiFab& crse,
                                const amrex::iMultiFab& crse_mask, const amrex::iMultiFab* fine_mask,
                                const amrex::Geometry& cgeom, const amrex::Geometry& fgeom,
                                const amrex::IntVect& ratio, const amrex::Vector<amrex::BCRec>& bcs)
{
    using amrex::Real;
    const int nc = fine.nComp();
    AMREX_ALWAYS_ASSERT(crse.nComp() == nc && bcs.size() == nc);
    ebal_assert_surface_mask_layout(&crse_mask, crse, "ebal_fill_from_coarse_over_land (coarse)");
    ebal_assert_surface_mask_layout(fine_mask, fine, "ebal_fill_from_coarse_over_land (fine)");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(crse_mask.nGrow(0) >= 1 && crse_mask.nGrow(1) >= 1 &&
                                     crse.nGrow(0) >= 1 && crse.nGrow(1) >= 1,
        "ebal_fill_from_coarse_over_land: the coarse field and mask need one ghost column");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(fine_mask == nullptr || fine_mask->nGrowVect().allGE(fine.nGrowVect()),
        "ebal_fill_from_coarse_over_land: the fine mask has fewer ghost columns than the field");

    amrex::InterpFromCoarseLevel(fine, fine.nGrowVect(), amrex::IntVect(0,0,0),
                                 crse, 0, 0, nc, cgeom, fgeom, ratio, &amrex::cell_cons_interp, bcs, 0);

    const int near_water_comp = 2 * nc;
    const int isolated_water_comp = 2 * nc + 1;
    amrex::MultiFab src(crse.boxArray(), crse.DistributionMap(), 2 * nc + 2, crse.nGrowVect());
    src.setBndry(Real(0.0));
    const bool wrap_along_x = cgeom.isPeriodic(0);
    const bool wrap_along_y = cgeom.isPeriodic(1);
    const auto dlo = amrex::lbound(cgeom.Domain());
    const auto dhi = amrex::ubound(cgeom.Domain());
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (amrex::MFIter mfi(src, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.tilebox();
        const auto s = src.array(mfi);
        const auto c = crse.const_array(mfi);
        const EBALLandMaskView cm = ebal_surface_mask_view(&crse_mask, mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            int water_neighbor_count = 0;
            int land_neighbor_count = 0;
            for (int jj = j - 1; jj <= j + 1; ++jj) {
                for (int ii = i - 1; ii <= i + 1; ++ii) {
                    const bool inside = (wrap_along_x || (ii >= dlo.x && ii <= dhi.x)) &&
                                        (wrap_along_y || (jj >= dlo.y && jj <= dhi.y));
                    if (!inside) { continue; }
                    if (cm.water(ii, jj)) { ++water_neighbor_count; }
                    else if (ii != i || jj != j) { ++land_neighbor_count; }
                }
            }
            s(i, j, k, near_water_comp) = (water_neighbor_count > 0) ? Real(1.0) : Real(0.0);
            s(i, j, k, isolated_water_comp) = (cm.water(i, j) && land_neighbor_count == 0) ? Real(1.0) : Real(0.0);
        });
        amrex::ParallelFor(bx, nc, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            const Real own = c(i, j, k, n);
            s(i, j, k, nc + n) = own;
            if (!cm.water(i, j)) { s(i, j, k, n) = own; return; }
            Real sum = Real(0.0);
            int land_neighbor_count = 0;
            for (int jj = j - 1; jj <= j + 1; ++jj) {
                for (int ii = i - 1; ii <= i + 1; ++ii) {
                    const bool inside = (wrap_along_x || (ii >= dlo.x && ii <= dhi.x)) &&
                                        (wrap_along_y || (jj >= dlo.y && jj <= dhi.y));
                    if (!inside || cm.water(ii, jj)) { continue; }
                    sum += c(ii, jj, k, n);
                    ++land_neighbor_count;
                }
            }
            const Real divisor = (land_neighbor_count > 0) ? static_cast<Real>(land_neighbor_count) : Real(1.0);
            s(i, j, k, n) = (land_neighbor_count > 0) ? sum / divisor : own;
        });
    }
    ebal_extend_halo(src, cgeom);

    amrex::MultiFab tmp(fine.boxArray(), fine.DistributionMap(), 2 * nc + 2, fine.nGrowVect());
    tmp.setVal(Real(0.0));
    const amrex::Vector<amrex::BCRec> source_bc_list(2 * nc + 2, bcs[0]);
    amrex::InterpFromCoarseLevel(tmp, tmp.nGrowVect(), amrex::IntVect(0,0,0),
                                 src, 0, 0, 2 * nc + 2, cgeom, fgeom, ratio, &amrex::pc_interp, source_bc_list, 0);

    amrex::ReduceOps<amrex::ReduceOpSum> reduce_op;
    amrex::ReduceData<amrex::Long> reduce_data(reduce_op);
    using ReduceTuple = typename decltype(reduce_data)::Type;
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (amrex::MFIter mfi(fine, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const auto f = fine.array(mfi);
        const auto t = tmp.const_array(mfi);
        const EBALLandMaskView fm = ebal_surface_mask_view(fine_mask, mfi);
        amrex::ParallelFor(mfi.growntilebox(), nc, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            if (t(i, j, k, near_water_comp) > Real(0.5)) {
                f(i, j, k, n) = fm.water(i, j) ? t(i, j, k, nc + n) : t(i, j, k, n);
            }
        });
        reduce_op.eval(mfi.tilebox(), reduce_data,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept -> ReduceTuple
        {
            return { (!fm.water(i, j) && t(i, j, k, isolated_water_comp) > Real(0.5)) ? amrex::Long(1) : amrex::Long(0) };
        });
    }
    return amrex::get<0>(reduce_data.value(reduce_op));
}

#endif
