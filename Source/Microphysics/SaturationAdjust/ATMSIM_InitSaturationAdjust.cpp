#include "ATMSIM_SaturationAdjust.H"

using namespace amrex;


void SaturationAdjust::Init (const MultiFab& state_working,
                   const BoxArray&  ,
                   const Geometry& geom,
                   const Real& advance_timestep,
                   std::unique_ptr<MultiFab>&  ,
                   std::unique_ptr<MultiFab>&  )
{
    dt = advance_timestep;
    m_geom = geom;

    for (auto ivar = 0; ivar < MicVar_SaturationAdjust::VarCount; ++ivar) {
        mic_field_ptrs[ivar] = std::make_shared<MultiFab>(state_working.boxArray(), state_working.DistributionMap(),
                                                        1, state_working.nGrowVect());
        mic_field_ptrs[ivar]->setVal(0.);
    }
}

void SaturationAdjust::Import_State_to_Micro (const MultiFab& state_working)
{
    Refresh_Micro_Vars(const_cast<MultiFab&>(state_working), nullptr);
}

void SaturationAdjust::Refresh_Micro_Vars (MultiFab& state_working,
                                const MultiFab* background_state)
{
    check_base_state_present(background_state);
    const bool anelastic_p0_flag =
        m_anelastic_pressure_mode;
    const Real rdOverCp = m_rdOverCp;
    for (MFIter mfi(state_working); mfi.isValid(); ++mfi) {
        const auto& tbx = mfi.tilebox();

        auto states_view = state_working.array(mfi);

        auto vapor_array    = mic_field_ptrs[MicVar_SaturationAdjust::qv]->array(mfi);
        auto cloud_liq_array    = mic_field_ptrs[MicVar_SaturationAdjust::qc]->array(mfi);

        auto density_array   = mic_field_ptrs[MicVar_SaturationAdjust::rho]->array(mfi);
        auto pot_temp_array = mic_field_ptrs[MicVar_SaturationAdjust::pottemp]->array(mfi);
        auto abs_temp_array  = mic_field_ptrs[MicVar_SaturationAdjust::tabs]->array(mfi);
        auto ref_pressure_view  = mic_field_ptrs[MicVar_SaturationAdjust::pres]->array(mfi);
        const auto ref_state_array = background_state ? background_state->const_array(mfi) : Array4<Real const>{};

        ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            const Real rho      = states_view(i,j,k,ConsDensity_comp);
            const Real massTheta = states_view(i,j,k,RhoPotTemp_comp);
            const Real qv       = states_view(i,j,k,RhoMoist1_comp) / rho;
            const Real qc       = states_view(i,j,k,RhoMoist2_comp) / rho;
            const Real pottemp    = massTheta / rho;

            density_array(i,j,k)   = rho;
            pot_temp_array(i,j,k) = pottemp;
            vapor_array(i,j,k)    = qv;
            cloud_liq_array(i,j,k)    = qc;
            if (anelastic_p0_flag) {
                const Real p0 = ref_state_array(i,j,k,ReferenceProfile::pbase_comp);
                abs_temp_array(i,j,k) = getTempFromPressureTheta(p0, pottemp, rdOverCp);
                ref_pressure_view(i,j,k) = p0 * Real(0.01);
            } else {
                abs_temp_array(i,j,k)  = getTempFromRhoRhoTheta(rho, massTheta, qv);
                ref_pressure_view(i,j,k)  = getPressureFromRhoTheta(massTheta, qv) * Real(0.01);
            }
        });
    }
}
