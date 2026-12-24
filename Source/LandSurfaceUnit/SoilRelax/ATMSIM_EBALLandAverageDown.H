#ifndef ATMSIM_EBAL_LAND_AVERAGE_DOWN_H_
#define ATMSIM_EBAL_LAND_AVERAGE_DOWN_H_

#include <AMReX_BoxArray.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Vector.H>
#include <AMReX_iMultiFab.H>

#include "ATMSIM_EBALLandMask.H"

inline void
ebal_average_down_land (const amrex::Vector<const amrex::MultiFab*>& fine,
                       const amrex::Vector<amrex::MultiFab*>& crse,
                       const amrex::iMultiFab& fine_mask, const amrex::iMultiFab& crse_mask,
                       const amrex::IntVect& ratio)
{
    using amrex::Real;
    AMREX_ALWAYS_ASSERT(fine.size() == crse.size() && ratio[2] == 1);

    amrex::Vector<int> used;
    amrex::Vector<int> first;
    int nc = 0;
    for (int f = 0; f < fine.size(); ++f) {
        if (fine[f] != nullptr && crse[f] != nullptr) {
            AMREX_ALWAYS_ASSERT(fine[f]->nComp() == crse[f]->nComp());
            ebal_assert_surface_mask_layout(&fine_mask, *fine[f], "ebal_average_down_land (fine)");
            ebal_assert_surface_mask_layout(&crse_mask, *crse[f], "ebal_average_down_land (coarse)");
            used.push_back(f);
            first.push_back(nc);
            nc += fine[f]->nComp();
        }
    }
    if (used.empty()) { return; }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(fine_mask.boxArray().coarsenable(ratio),
        "ebal_average_down_land: the fine grids are not aligned with the refinement ratio");

    const int rx = ratio[0];
    const int ry = ratio[1];

    amrex::BoxArray cba = fine_mask.boxArray();
    cba.coarsen(ratio);
    amrex::MultiFab cfine(cba, fine_mask.DistributionMap(), nc + 1, 0);
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (amrex::MFIter mfi(cfine, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.tilebox();
        const auto c = cfine.array(mfi);
        const EBALLandMaskView fm = ebal_surface_mask_view(&fine_mask, mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            int landing_count = 0;
            for (int jj = ry * j; jj < ry * (j + 1); ++jj) {
                for (int ii = rx * i; ii < rx * (i + 1); ++ii) {
                    if (!fm.water(ii, jj)) { ++landing_count; }
                }
            }
            c(i, j, k, nc) = static_cast<Real>(landing_count);
        });
        for (int u = 0; u < used.size(); ++u) {
            const auto f = fine[used[u]]->const_array(mfi);
            const int nf = fine[used[u]]->nComp();
            const int c0 = first[u];
            amrex::ParallelFor(bx, nf, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
            {
                const Real landing_count = c(i, j, k, nc);
                const Real divisor = (landing_count > Real(0.5)) ? landing_count : Real(1.0);
                Real sum = Real(0.0);
                for (int jj = ry * j; jj < ry * (j + 1); ++jj) {
                    for (int ii = rx * i; ii < rx * (i + 1); ++ii) {
                        if (!fm.water(ii, jj)) { sum += f(ii, jj, k, n); }
                    }
                }
                c(i, j, k, c0 + n) = sum / divisor;
            });
        }
    }

    const amrex::MultiFab& coarse_first = *crse[used[0]];
    amrex::MultiFab cover(coarse_first.boxArray(), coarse_first.DistributionMap(), nc + 1, 0);
    cover.setVal(Real(0.0));
    cover.ParallelCopy(cfine, 0, 0, nc + 1);
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (amrex::MFIter mfi(cover, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.tilebox();
        const auto v = cover.const_array(mfi);
        const EBALLandMaskView cm = ebal_surface_mask_view(&crse_mask, mfi);
        for (int u = 0; u < used.size(); ++u) {
            const auto c = crse[used[u]]->array(mfi);
            const int nf = crse[used[u]]->nComp();
            const int c0 = first[u];
            amrex::ParallelFor(bx, nf, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
            {
                if (cm.water(i, j) || v(i, j, k, nc) < Real(0.5)) { return; }
                c(i, j, k, n) = v(i, j, k, c0 + n);
            });
        }
    }
}

inline void
ebal_average_down_land (const amrex::MultiFab& fine, amrex::MultiFab& crse,
                       const amrex::iMultiFab& fine_mask, const amrex::iMultiFab& crse_mask,
                       const amrex::IntVect& ratio)
{
    ebal_average_down_land(amrex::Vector<const amrex::MultiFab*>{&fine},
                          amrex::Vector<amrex::MultiFab*>{&crse}, fine_mask, crse_mask, ratio);
}

#endif
