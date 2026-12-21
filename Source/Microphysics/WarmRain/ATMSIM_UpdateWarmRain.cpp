#include "ATMSIM_WarmRain.H"
#include "AtmSim_IndexMap.H"
#include "ATMSIM_HorizontalTiles.H"

using namespace amrex;

void WarmRain::Transfer_Micro_to_State (MultiFab& cons)
{
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(cons,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const auto& bx_tile = mfi.tilebox();

        auto cons_states_view = cons.array(mfi);

        auto rho_fab_view    = mic_field_ptrs[MicField_WarmRain::rho]->array(mfi);
        auto pot_temp_arr  = mic_field_ptrs[MicField_WarmRain::pottemp]->array(mfi);
        auto vapor_arr     = mic_field_ptrs[MicField_WarmRain::qv]->array(mfi);
        auto cond_water_view     = mic_field_ptrs[MicField_WarmRain::qcl]->array(mfi);
        auto qprec_view     = mic_field_ptrs[MicField_WarmRain::qp]->array(mfi);

        ParallelFor( bx_tile, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            cons_states_view(i,j,k,RhoPotTemp_comp) = rho_fab_view(i,j,k)*pot_temp_arr(i,j,k);
            cons_states_view(i,j,k,RhoMoist1_comp)    = rho_fab_view(i,j,k)*vapor_arr(i,j,k);
            cons_states_view(i,j,k,RhoMoist2_comp)    = rho_fab_view(i,j,k)*cond_water_view(i,j,k);
            cons_states_view(i,j,k,RhoMoist3_comp)    = rho_fab_view(i,j,k)*qprec_view(i,j,k);
        });
    }

    cons.FillBoundary(m_geom.periodicity());
}

