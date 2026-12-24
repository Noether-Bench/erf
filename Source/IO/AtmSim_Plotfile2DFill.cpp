#include "AtmSim_Plotfile2DFill.H"

#include <AMReX_Gpu.H>
#include <AMReX_Math.H>

#include "AtmSim_Constants.H"
#include "WriteStepOutputs/ATMSIM_SurfaceFluxReport.H"

using namespace amrex;

namespace plotfile_slab
{

namespace
{

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool
is_usable_land_value (Real value) noexcept
{
    return amrex::Math::isfinite(value) && value > Real(-9990.0) &&
           value < Real(0.5) * landsurf_missing;
}

}

void
set_component_value (MultiFab& dst, int dst_comp, Real value)
{
    dst.setVal(value, dst_comp, 1, 0);
}

void
copy_component_from_level (MultiFab& dst,
                            int dst_comp,
                            const MultiFab& src,
                            int source_k,
                            int src_comp)
{
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(dst, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        const auto& target_arr = dst.array(mfi);
        const auto& src_cell_view = src.const_array(mfi);

        ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            target_arr(i, j, k, dst_comp) = src_cell_view(i, j, source_k, src_comp);
        });
    }
}

void
copy_component_or_value (MultiFab& dst,
                                     int dst_comp,
                                     const MultiFab* src,
                                     int source_k,
                                     Real no_data_value,
                                     int src_comp)
{
    if (src) {
        copy_component_from_level(dst, dst_comp, *src, source_k, src_comp);
    } else {
        set_component_value(dst, dst_comp, no_data_value);
    }
}

void
copy_land_surface_or_missing (MultiFab& dst,
                                                    int dst_comp,
                                                    const MultiFab* src,
                                                    int source_k,
                                                    Real no_data_value)
{
    if (!src) {
        set_component_value(dst, dst_comp, no_data_value);
        return;
    }

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(dst, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        const auto& target_arr = dst.array(mfi);
        const auto& src_cell_view = src->const_array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const Real value = src_cell_view(i, j, source_k, 0);
            target_arr(i, j, k, dst_comp) = is_usable_land_value(value)
                ? value : no_data_value;
        });
    }
}

void
copy_sensible_flux_or_missing (MultiFab& dst,
                                                int dst_comp,
                                                const MultiFab* src,
                                                int source_k,
                                                Real no_data_value)
{
    if (!src) {
        set_component_value(dst, dst_comp, no_data_value);
        return;
    }

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(dst, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        const auto& target_arr = dst.array(mfi);
        const auto& src_cell_view = src->const_array(mfi);

        ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            target_arr(i, j, k, dst_comp) =
                flux_unit_conversion::theta_flux_to_sensible_wm2(
                    src_cell_view(i, j, source_k, 0));
        });
    }
}

void
copy_latent_flux_or_missing (MultiFab& dst,
                                              int dst_comp,
                                              const MultiFab* src,
                                              int source_k,
                                              Real no_data_value)
{
    if (!src) {
        set_component_value(dst, dst_comp, no_data_value);
        return;
    }

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(dst, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        const auto& target_arr = dst.array(mfi);
        const auto& src_cell_view = src->const_array(mfi);

        ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            target_arr(i, j, k, dst_comp) =
                flux_unit_conversion::moist_flux_to_latent_wm2(
                    src_cell_view(i, j, source_k, 0));
        });
    }
}

}
