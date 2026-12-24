#include <limits>

#include <AMReX.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MFIter.H>
#include <AMReX_Reduce.H>

#include "ATMSIM_EBALLandMask.H"
#include "ATMSIM_EBALSkinInit.H"

using namespace amrex;

EBALSkinInitReport
ebal_init_skin_from_file (MultiFab& t_sfc_mf, const MultiFab& skin_read_src,
                         const iMultiFab* land_flag_map, const Real temp_lo, const Real temp_hi)
{
    if (t_sfc_mf.boxArray() != skin_read_src.boxArray() ||
        t_sfc_mf.DistributionMap() != skin_read_src.DistributionMap()) {
        Abort("ebal_init_skin_from_file: the file's skin_surf temperature is not on the grids of "
              "the balance's skin_surf temperature");
    }
    ebal_assert_surface_mask_layout(land_flag_map, t_sfc_mf, "ebal_init_skin_from_file");

    ReduceOps<ReduceOpSum, ReduceOpSum, ReduceOpMin, ReduceOpMax> reduce_op;
    ReduceData<Long, Long, Real, Real> reduce_data(reduce_op);
    using ReduceTuple = typename decltype(reduce_data)::Type;
    const Real huge = std::numeric_limits<Real>::max();

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(t_sfc_mf, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        const Array4<Real>& skin_surf = t_sfc_mf.array(mfi);
        const Array4<const Real>& file = skin_read_src.const_array(mfi);
        const EBALLandMaskView mask = ebal_surface_mask_view(land_flag_map, mfi);
        reduce_op.eval(bx, reduce_data,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept -> ReduceTuple
        {
            if (mask.water(i, j)) { return {Long(0), Long(0), huge, -huge}; }
            const Real t = file(i, j, k);
            if (!ebal_skin_init_usable(t, temp_lo, temp_hi)) { return {Long(0), Long(1), huge, -huge}; }
            skin_surf(i, j, k) = t;
            return {Long(1), Long(0), t, t};
        });
    }

    const ReduceTuple result = reduce_data.value(reduce_op);
    EBALSkinInitReport report;
    report.set_count = amrex::get<0>(result);
    report.refused_count = amrex::get<1>(result);
    report.temp_min = amrex::get<2>(result);
    report.t_exit_top = amrex::get<3>(result);
    return report;
}
