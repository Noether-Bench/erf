#include "ATMSIM_SaturationAdjust.H"

using namespace amrex;

void SaturationAdjust::Transfer_Micro_to_State (MultiFab& cons)
{
    for (MFIter mfi(cons,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const auto& tbx = mfi.tilebox();

        auto cons_states_view = cons.array(mfi);

        auto rho_fab_view    = mic_field_ptrs[MicVar_SaturationAdjust::rho]->array(mfi);
        auto pot_temp_arr  = mic_field_ptrs[MicVar_SaturationAdjust::pottemp]->array(mfi);
        auto vapor_arr     = mic_field_ptrs[MicVar_SaturationAdjust::qv]->array(mfi);
        auto cond_water_view     = mic_field_ptrs[MicVar_SaturationAdjust::qc]->array(mfi);

        ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            cons_states_view(i,j,k,RhoPotTemp_comp) = rho_fab_view(i,j,k)*pot_temp_arr(i,j,k);
            cons_states_view(i,j,k,RhoMoist1_comp)    = rho_fab_view(i,j,k)*vapor_arr(i,j,k);
            cons_states_view(i,j,k,RhoMoist2_comp)    = rho_fab_view(i,j,k)*cond_water_view(i,j,k);
        });
    }

    cons.FillBoundary(m_geom.periodicity());
}

