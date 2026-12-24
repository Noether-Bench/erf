#include <ATMSIM_EBALTurbulentFlux.H>
#include <AtmSim_Plotfile2DFill.H>
#include <AtmSim_Constants.H>

#include <AMReX_Gpu.H>

using namespace amrex;

namespace atmsim_detail_EBALTurbulentFlux {

void
overwrite_valid_land_model_cells (MultiFab& dst,
                                    const MultiFab& src,
                                    Real scale,
                                    const MultiFab* add)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        src.boxArray() == dst.boxArray() &&
        src.DistributionMap() == dst.DistributionMap() &&
        (add == nullptr || (add->boxArray() == dst.boxArray() &&
                            add->DistributionMap() == dst.DistributionMap())),
        "SEB land-surface fill: the land-surface fields and the SEB field are laid out differently");
    const bool has_addend = (add != nullptr);
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(dst, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        const auto target_arr = dst.array(mfi);
        const auto src_cell_view = src.const_array(mfi);
        const auto addend_arr = has_addend ? add->const_array(mfi) : Array4<const Real>{};
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const Real value = src_cell_view(i, j, k);
            const Real extra = has_addend ? addend_arr(i, j, k) : Real(0.0);
            if (is_valid_land_value(value) && is_valid_land_value(extra)) {
                target_arr(i, j, k) = scale * value + extra;
            }
        });
    }
}

}
using namespace atmsim_detail_EBALTurbulentFlux;

void
fill_ebal_field_from_land (MultiFab& ebal_field,
                                  const MultiFab* field,
                                  Real fallback,
                                  Real scale,
                                  const MultiFab* extra_field)
{
    ebal_field.setVal(fallback);
    if (field != nullptr) {
        overwrite_valid_land_model_cells(ebal_field, *field, scale, extra_field);
    }
}

EBALFluxOrigin
fill_ebal_turbulent_flux (MultiFab& ebal_flux,
                         EBALTurbulentFlux kind,
                         const MultiFab* land_model_field,
                         const MultiFab* surf_layer_flux,
                         int surface_level_index,
                         EbalTurbulentFluxSource source,
                         Real fallback)
{
    ebal_flux.setVal(fallback);
    const EBALFluxOrigin below = select_ebal_flux_origin(false, source,
                                                       surf_layer_flux != nullptr);
    if (below == EBALFluxOrigin::SurfaceBoundary) {
        if (kind == EBALTurbulentFlux::TempFlux) {
            plotfile_slab::copy_sensible_flux_or_missing(
                ebal_flux, 0, surf_layer_flux, surface_level_index, fallback);
        } else {
            plotfile_slab::copy_latent_flux_or_missing(
                ebal_flux, 0, surf_layer_flux, surface_level_index, fallback);
        }
    }
    if (land_model_field != nullptr) {
        overwrite_valid_land_model_cells(ebal_flux, *land_model_field, Real(1.0), nullptr);
    }
    return select_ebal_flux_origin(land_model_field != nullptr, source,
                                  surf_layer_flux != nullptr);
}
