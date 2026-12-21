#include "ATMSIM_TwoMomentScheme.H"
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_MultiFabUtil.H>

using namespace amrex;
#include <stdbool.h>

void
TwoMomentMoist::Transfer_Micro_to_State (MultiFab& cons)
{
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(cons,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const auto& bx_tile = mfi.tilebox();

        auto cons_states_view = cons.array(mfi);

        auto rho_fab_view   = mic_field_ptrs[MicVar_TwoMoment::rho]->array(mfi);
        auto pot_temp_arr = mic_field_ptrs[MicVar_TwoMoment::pottemp]->array(mfi);

        auto vapor_arr    = mic_field_ptrs[MicVar_TwoMoment::qv]->array(mfi);
        auto cond_water_view    = mic_field_ptrs[MicVar_TwoMoment::qcl]->array(mfi);
        auto ice_mixratio_arr    = mic_field_ptrs[MicVar_TwoMoment::qci]->array(mfi);

        auto rain_mass_arr    = mic_field_ptrs[MicVar_TwoMoment::qpr]->array(mfi);
        auto snow_mass_arr    = mic_field_ptrs[MicVar_TwoMoment::qps]->array(mfi);
        auto graup_mass_arr    = mic_field_ptrs[MicVar_TwoMoment::qpg]->array(mfi);

        auto cloud_num_arr     = mic_field_ptrs[MicVar_TwoMoment::nc]->array(mfi);
        auto ice_num_arr     = mic_field_ptrs[MicVar_TwoMoment::ni]->array(mfi);
        auto rain_num_arr     = mic_field_ptrs[MicVar_TwoMoment::nr]->array(mfi);
        auto snow_num_arr     = mic_field_ptrs[MicVar_TwoMoment::ns]->array(mfi);
        auto graup_num_arr     = mic_field_ptrs[MicVar_TwoMoment::ng]->array(mfi);

        ParallelFor( bx_tile, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            cons_states_view(i,j,k,RhoPotTemp_comp) = rho_fab_view(i,j,k)*pot_temp_arr(i,j,k);

            cons_states_view(i,j,k,RhoMoist1_comp)    = rho_fab_view(i,j,k)*std::max(Real(0),vapor_arr(i,j,k));
            cons_states_view(i,j,k,RhoMoist2_comp)    = rho_fab_view(i,j,k)*std::max(Real(0),cond_water_view(i,j,k));
            cons_states_view(i,j,k,RhoMoist3_comp)    = rho_fab_view(i,j,k)*std::max(Real(0),ice_mixratio_arr(i,j,k));

            cons_states_view(i,j,k,RhoMoist4_comp)    = rho_fab_view(i,j,k)*std::max(Real(0),rain_mass_arr(i,j,k));
            cons_states_view(i,j,k,RhoMoist5_comp)    = rho_fab_view(i,j,k)*std::max(Real(0),snow_mass_arr(i,j,k));
            cons_states_view(i,j,k,RhoMoist6_comp)    = rho_fab_view(i,j,k)*std::max(Real(0),graup_mass_arr(i,j,k));

            cons_states_view(i,j,k,RhoMoist7_comp)    = rho_fab_view(i,j,k)*std::max(Real(0),cloud_num_arr(i,j,k));
            cons_states_view(i,j,k,RhoMoist8_comp)    = rho_fab_view(i,j,k)*std::max(Real(0),ice_num_arr(i,j,k));
            cons_states_view(i,j,k,RhoMoist9_comp)    = rho_fab_view(i,j,k)*std::max(Real(0),rain_num_arr(i,j,k));
            cons_states_view(i,j,k,RhoMoist10_comp)   = rho_fab_view(i,j,k)*std::max(Real(0),snow_num_arr(i,j,k));
            cons_states_view(i,j,k,RhoMoist11_comp)   = rho_fab_view(i,j,k)*std::max(Real(0),graup_num_arr(i,j,k));
        });
    }

    cons.FillBoundary(m_geom.periodicity());
}
