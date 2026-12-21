#include <AMReX_GpuContainers.H>
#include "ATMSIM_TwoMomentScheme.H"
#include "AtmSim_IndexMap.H"
#include "ATMSIM_STATE_LAW.H"
#include "ATMSIM_HorizontalTiles.H"

using namespace amrex;

void
TwoMomentMoist::Init (const MultiFab& state_working,
                const BoxArray&  ,
                const Geometry& geom,
                const Real& advance_timestep,
                std::unique_ptr<MultiFab>& z_phys_nd,
                std::unique_ptr<MultiFab>& jacobian_cc)
{
    [[maybe_unused]] amrex::Real dt     = advance_timestep;
    m_geom = geom;

    m_height_nodes = z_phys_nd.get();
    m_jac_det_cc   = jacobian_cc.get();

    m_column_layout.define(state_working.boxArray(), geom.Domain());

    MicFieldMap.resize(m_moist_field_count);
    MicFieldMap = {MicVar_TwoMoment::rain_precip_sum, MicVar_TwoMoment::snow_precip_sum,
                 MicVar_TwoMoment::graupel_precip_sum, MicVar_TwoMoment::total_precip_sum};


    Arena* Chosen_Arena = The_Arena();

    for (auto ivar = 0; ivar < MicVar_TwoMoment::VarCount; ++ivar) {
        mic_field_ptrs[ivar] = std::make_shared<MultiFab>(state_working.boxArray(), state_working.DistributionMap(),
                                                        1, state_working.nGrowVect(),
                                                        MFInfo().SetArena(Chosen_Arena));
        mic_field_ptrs[ivar]->setVal(0.);
    }

    m_settling_flux.define(state_working.boxArray(), state_working.DistributionMap(),
                 {RhoMoist2_comp, RhoMoist3_comp, RhoMoist4_comp, RhoMoist5_comp, RhoMoist6_comp,
                  RhoMoist7_comp, RhoMoist8_comp, RhoMoist9_comp, RhoMoist10_comp, RhoMoist11_comp});

}


void
TwoMomentMoist::Import_State_to_Micro (const MultiFab& state_working)
{
    Import_State_to_Micro(state_working, nullptr);
}

void
TwoMomentMoist::Import_State_to_Micro (const MultiFab& state_working,
                               const MultiFab* background_state)
{
    check_base_state_present(background_state);
    const bool anelastic_p0_flag =
        m_anelastic_pressure_mode;

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(state_working,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const auto& bx_tile = mfi.growntilebox();

        auto states_view = state_working.array(mfi);

        auto vapor_array    = mic_field_ptrs[MicVar_TwoMoment::qv]->array(mfi);
        auto cloud_liq_array    = mic_field_ptrs[MicVar_TwoMoment::qcl]->array(mfi);
        auto ice_mixratio_array    = mic_field_ptrs[MicVar_TwoMoment::qci]->array(mfi);
        auto cloud_condensate_array    = mic_field_ptrs[MicVar_TwoMoment::qn]->array(mfi);
        auto total_water_array    = mic_field_ptrs[MicVar_TwoMoment::qt]->array(mfi);

        auto rain_precip_array   = mic_field_ptrs[MicVar_TwoMoment::qpr]->array(mfi);
        auto snow_precip_array   = mic_field_ptrs[MicVar_TwoMoment::qps]->array(mfi);
        auto graupel_precip_array   = mic_field_ptrs[MicVar_TwoMoment::qpg]->array(mfi);
        auto qprec_array    = mic_field_ptrs[MicVar_TwoMoment::qp]->array(mfi);

        auto cloud_numconc_array    = mic_field_ptrs[MicVar_TwoMoment::nc]->array(mfi);
        auto ice_numconc_array    = mic_field_ptrs[MicVar_TwoMoment::ni]->array(mfi);
        auto rain_numconc_array    = mic_field_ptrs[MicVar_TwoMoment::nr]->array(mfi);
        auto snow_numconc_array    = mic_field_ptrs[MicVar_TwoMoment::ns]->array(mfi);
        auto graupel_numconc_array    = mic_field_ptrs[MicVar_TwoMoment::ng]->array(mfi);

        auto density_array   = mic_field_ptrs[MicVar_TwoMoment::rho]->array(mfi);
        auto pot_temp_array = mic_field_ptrs[MicVar_TwoMoment::pottemp]->array(mfi);
        auto abs_temp_array  = mic_field_ptrs[MicVar_TwoMoment::tabs]->array(mfi);
        auto ref_pressure_view  = mic_field_ptrs[MicVar_TwoMoment::pres]->array(mfi);
        const auto ref_state_array = background_state ? background_state->const_array(mfi) : Array4<Real const>{};
        const Real rdOverCp = m_rdOverCp;

        ParallelFor( bx_tile, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            two_moment_copy_state_to_micro_cell(
                states_view, ref_state_array, density_array, pot_temp_array, vapor_array,
                cloud_liq_array, ice_mixratio_array, cloud_condensate_array, total_water_array, rain_precip_array, snow_precip_array,
                graupel_precip_array, qprec_array, abs_temp_array, ref_pressure_view, rdOverCp,
                anelastic_p0_flag, i, j, k);

            const Real rho = density_array(i,j,k);

            cloud_numconc_array(i,j,k)   = std::max(Real(0),states_view(i,j,k,RhoMoist7_comp) / rho);
            ice_numconc_array(i,j,k)   = std::max(Real(0),states_view(i,j,k,RhoMoist8_comp) / rho);
            rain_numconc_array(i,j,k)   = std::max(Real(0),states_view(i,j,k,RhoMoist9_comp) / rho);
            snow_numconc_array(i,j,k)   = std::max(Real(0),states_view(i,j,k,RhoMoist10_comp) / rho);
            graupel_numconc_array(i,j,k)   = std::max(Real(0),states_view(i,j,k,RhoMoist11_comp) / rho);
        });
    }
}

void
TwoMomentMoist::Refresh_Micro_Vars (MultiFab& state_working,
                             const MultiFab* background_state)
{
    Import_State_to_Micro(state_working, background_state);
}
