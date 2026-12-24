#include "WriteStepOutputs/ATMSIM_MslPressure.H"

#include <AMReX_Gpu.H>
#include <AMReX_MFIter.H>

#include "AtmSim_IndexMap.H"
#include "ATMSIM_TerrainGeometry.H"

using namespace amrex;

namespace msl_pressure_diagnostics
{

void fill_msl_pressure (MultiFab& destination,
                              int target_comp,
                              const MultiFab& state_field,
                              const MultiFab& nodal_altitude,
                              int vap_comp_slot,
                              int klo)
{
    AMREX_ALWAYS_ASSERT(target_comp >= 0);
    AMREX_ALWAYS_ASSERT(target_comp < destination.nComp());
    AMREX_ALWAYS_ASSERT(state_field.nComp() > ConsDensity_comp);
    AMREX_ALWAYS_ASSERT(state_field.nComp() > RhoPotTemp_comp);
    AMREX_ALWAYS_ASSERT(vap_comp_slot < 0 || vap_comp_slot < state_field.nComp());

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(destination, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        const auto target_view = destination.array(mfi);
        const auto cons_view = state_field.const_array(mfi);
        const auto height_arr = nodal_altitude.const_array(mfi);

        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const Real dry_air_rho = cons_view(i, j, klo, ConsDensity_comp);
            const Real dry_theta_density =
                cons_view(i, j, klo, RhoPotTemp_comp);
            const Real mixing_ratio_from_rh = vap_comp_slot < 0
                ? zero
                : cons_view(i, j, klo, vap_comp_slot) / dry_air_rho;
            const Real lowest_altitude =
                Evaluate_Height_AtCellCenter(i, j, klo, height_arr);
            const Real ground_altitude = Compute_Height_OnFace(i, j, klo, height_arr);

            target_view(i, j, k, target_comp) =
                compute_from_atmsim_lowest_level_state(
                    dry_air_rho, dry_theta_density,
                    mixing_ratio_from_rh, lowest_altitude, ground_altitude);
        });
    }
}

}
