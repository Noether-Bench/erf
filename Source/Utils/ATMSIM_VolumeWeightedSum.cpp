#include <iomanip>

#include "ATMSIM.H"
#include "ATMSIM_HorizontalTiles.H"
#include "AtmSim_PlanarBoundary.H"

using namespace amrex;

Real
ATMSIM::densWeightedSumMF (int lev,
                  const MultiFab& summand_mf, int comp,
                  const MultiFab& dJ, const MultiFab& map_factor_x_mf, const MultiFab& map_factor_y_mf,
                  bool uncovered_cells_only,
                  bool local)
{
    BL_PROFILE("ATMSIM::densWeightedSumMF()");

    Real sum = zero;
    MultiFab tmp(summand_mf.boxArray(), summand_mf.DistributionMap(), 1, 0);

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(tmp, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx   = mfi.tilebox();
        const auto  target_arr = tmp.array(mfi);
        const auto  src_cell_view = summand_mf.array(mfi);
        const auto& mapfac_x_arr = map_factor_x_mf.const_array(mfi);
        const auto& mapfac_y_arr = map_factor_y_mf.const_array(mfi);

        if (SolverSettings::terrain_mode != TerrainKind::EB) {
            if (SolverSettings::grid_kind == MeshType::UniformSpacing) {
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    target_arr(i,j,k,0) = src_cell_view(i,j,k,comp) / (mapfac_x_arr(i,j,0)*mapfac_y_arr(i,j,0));
                });
            } else {
                const auto&  jacobian_arr = dJ.const_array(mfi);
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    target_arr(i,j,k,0) = src_cell_view(i,j,k,comp) * jacobian_arr(i,j,k) / (mapfac_x_arr(i,j,0)*mapfac_y_arr(i,j,0));
                });
            }
        } else {
            const auto&  jacobian_arr = dJ.const_array(mfi);
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                target_arr(i,j,k,0) = src_cell_view(i,j,k,comp) * jacobian_arr(i,j,k);
            });
        }

    }

    if (lev < finest_level && uncovered_cells_only) {
        if (!fine_mask[lev+1] ||
            fine_mask[lev+1]->boxArray()        != tmp.boxArray() ||
            fine_mask[lev+1]->DistributionMap() != tmp.DistributionMap())
        {
            fine_mask[lev+1] = std::make_unique<MultiFab>(tmp.boxArray(), tmp.DistributionMap(), 1, 0);
            fill_cover_mask(lev+1, *fine_mask[lev+1]);
        }
        MultiFab::Multiply(tmp, *fine_mask[lev+1].get(), 0, 0, 1, 0);
    }

    sum = tmp.sum(0,local);

    auto const& dx = geom[lev].CellSizeArray();

    sum *= dx[0]*dx[1]*dx[2];

    return sum;
}

void
ATMSIM::densWeightedColSum (int lev, const MultiFab& summand_mf, int comp,
                      MultiFab& mf_column_total, const MultiFab& dJ)
{
    BL_PROFILE("ATMSIM::volWgtSumColumnMF()");

    mf_column_total.setVal(0.);

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(summand_mf, TileXYOnly()); mfi.isValid(); ++mfi) {
        const Box& bx   = mfi.tilebox();
        const auto  target_arr = mf_column_total.array(mfi);
        const auto  src_cell_view = summand_mf.array(mfi);
        if (SolverSettings::grid_kind == MeshType::UniformSpacing) {
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                amrex::HostDevice::Atomic::Add(&target_arr(i,j,0),src_cell_view(i,j,k,comp));
            });
        } else {
            const auto& jacobian_arr = dJ.const_array(mfi);
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                amrex::HostDevice::Atomic::Add(&target_arr(i,j,0),src_cell_view(i,j,k,comp)*jacobian_arr(i,j,k));
            });
        }
    }

    accumulate_column_sum(mf_column_total, 0, 1);

    auto const& dx = geom[lev].CellSizeArray();

    mf_column_total.mult(dx[2]);
}

void
ATMSIM::fill_cover_mask (int level, MultiFab& covered_mask_mf)
{
    AMREX_ASSERT(level > 0);

    BoxArray cba            = grids[level-1];
    DistributionMapping cdm = dmap[level-1];

    BoxArray fba            = grids[level];

    iMultiFab covered_mask_int_mf = makeFineMask(cba, cdm, fba, ref_ratio[level-1], 1, 0);

    const auto  fma =  covered_mask_mf.arrays();
    const auto covered_int_arrs = covered_mask_int_mf.arrays();
    ParallelFor(covered_mask_mf, [=] AMREX_GPU_DEVICE(int bno, int i, int j, int k) noexcept
    {
       fma[bno](i,j,k) = covered_int_arrs[bno](i,j,k);
    });
}
