#include <AMReX_GpuContainers.H>
#include "ATMSIM_WarmRain.H"
#include "AtmSim_IndexMap.H"
#include "ATMSIM_STATE_LAW.H"
#include "ATMSIM_HorizontalTiles.H"

using namespace amrex;


void WarmRain::Init (const MultiFab& state_working,
                    const BoxArray&  ,
                    const Geometry& geom,
                    const Real& advance_timestep,
                    std::unique_ptr<MultiFab>& z_phys_nd,
                    std::unique_ptr<MultiFab>& jacobian_cc)
{
    dt = advance_timestep;
    m_geom = geom;

    m_height_nodes = z_phys_nd.get();
    m_jac_det_cc   = jacobian_cc.get();

    MicFieldMap.resize(m_moist_field_count);
    MicFieldMap = {MicField_WarmRain::rain_precip_sum};

    for (auto ivar = 0; ivar < MicField_WarmRain::VarCount; ++ivar) {
        mic_field_ptrs[ivar] = std::make_shared<MultiFab>(state_working.boxArray(), state_working.DistributionMap(),
                                                        1, state_working.nGrowVect());
        mic_field_ptrs[ivar]->setVal(0.);
    }

    m_settling_flux.define(state_working.boxArray(), state_working.DistributionMap(), {RhoMoist3_comp});

    for ( MFIter mfi(state_working, TileXYOnly()); mfi.isValid(); ++mfi) {
        const auto& bx_tile = mfi.tilebox();

        const auto& lo = lbound(bx_tile);
        const auto& hi = ubound(bx_tile);

        nlev = bx_tile.length(2);
        zlo  = lo.z;
        zhi  = hi.z;
    }
}


void WarmRain::Import_State_to_Micro (const MultiFab& state_working)
{
    Import_State_to_Micro(state_working, nullptr);
}

void WarmRain::Import_State_to_Micro (const MultiFab& state_working,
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

        auto total_water_array    = mic_field_ptrs[MicField_WarmRain::qt]->array(mfi);
        auto vapor_array    = mic_field_ptrs[MicField_WarmRain::qv]->array(mfi);
        auto cloud_liq_array    = mic_field_ptrs[MicField_WarmRain::qcl]->array(mfi);

        auto qprec_array    = mic_field_ptrs[MicField_WarmRain::qp]->array(mfi);

        auto density_array   = mic_field_ptrs[MicField_WarmRain::rho]->array(mfi);
        auto pot_temp_array = mic_field_ptrs[MicField_WarmRain::pottemp]->array(mfi);
        auto abs_temp_array  = mic_field_ptrs[MicField_WarmRain::tabs]->array(mfi);
        auto ref_pressure_view  = mic_field_ptrs[MicField_WarmRain::pres]->array(mfi);
        const auto ref_state_array = background_state ? background_state->const_array(mfi) : Array4<Real const>{};
        const Real rdOverCp = m_rdOverCp;

        ParallelFor( bx_tile, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            warm_rain_copy_state_to_micro_cell(
                states_view, ref_state_array, density_array, pot_temp_array, vapor_array,
                cloud_liq_array, qprec_array, total_water_array, abs_temp_array, ref_pressure_view, rdOverCp,
                anelastic_p0_flag, i, j, k);
        });
    }
}

void WarmRain::Refresh_Micro_Vars (MultiFab& state_working,
                                 const MultiFab* background_state)
{
    Import_State_to_Micro(state_working, background_state);
}
