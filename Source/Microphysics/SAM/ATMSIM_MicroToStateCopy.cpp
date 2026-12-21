#include "ATMSIM_MicroModel.H"
#include "AtmSim_IndexMap.H"
#include "ATMSIM_HorizontalTiles.H"

using namespace amrex;

void
SAM::Transfer_Micro_to_State (MultiFab& cons)
{
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(cons,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const auto& bx_tile = mfi.tilebox();

        auto cons_states_view = cons.array(mfi);

        auto rho_fab_view    = mic_field_ptrs[MicSlot::rho]->array(mfi);
        auto pot_temp_arr  = mic_field_ptrs[MicSlot::pottemp]->array(mfi);

        auto vapor_arr     = mic_field_ptrs[MicSlot::qv]->array(mfi);
        auto cond_water_view     = mic_field_ptrs[MicSlot::qcl]->array(mfi);
        auto ice_mixratio_arr     = mic_field_ptrs[MicSlot::qci]->array(mfi);

        auto rain_mass_arr     = mic_field_ptrs[MicSlot::qpr]->array(mfi);
        auto snow_mass_arr     = mic_field_ptrs[MicSlot::qps]->array(mfi);
        auto graup_mass_arr     = mic_field_ptrs[MicSlot::qpg]->array(mfi);

        ParallelFor( bx_tile, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            SAMPrimVars primitive_values_arr{};
            primitive_values_arr.rho = rho_fab_view(i,j,k);
            primitive_values_arr.pottemp = pot_temp_arr(i,j,k);
            primitive_values_arr.qv = vapor_arr(i,j,k);
            primitive_values_arr.qcl = cond_water_view(i,j,k);
            primitive_values_arr.qci = ice_mixratio_arr(i,j,k);
            primitive_values_arr.qpr = rain_mass_arr(i,j,k);
            primitive_values_arr.qps = snow_mass_arr(i,j,k);
            primitive_values_arr.qpg = graup_mass_arr(i,j,k);
            sam_pack_cell(primitive_values_arr, cons_states_view, i, j, k);
        });
    }

    cons.FillBoundary(m_geom.periodicity());
}


