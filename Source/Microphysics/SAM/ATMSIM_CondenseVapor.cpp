#include "ATMSIM_MicroModel.H"
#include "AtmSim_MicrophysicsConstants.H"
#include "AtmSim_IndexMap.H"
#include "ATMSIM_SAMUtils.H"
#include "ATMSIM_HorizontalTiles.H"
#include "ATMSIM_STATE_LAW.H"

using namespace amrex;

void
SAM::Advance (const amrex::Real& advance_timestep,
              const SolverSettings& sc)
{
    dt = advance_timestep;
    m_settling_flux.reset(advance_timestep);

    this->CondenseVapor(sc);
    this->IceSettle(sc);
    this->Hydrometeor_Update(sc);
    this->Sediment_Update(sc);
}

void
SAM::CondenseVapor (const SolverSettings& sc)
{
    if (!m_allow_cond) { return; }

    constexpr Real an = one/(t_cloud_hi-t_cloud_lo);
    constexpr Real bn = t_cloud_lo*an;

    Real cond_latent_factor = m_cond_factor;
    Real sub_latent_factor  = m_sublim_coef;
    Real fusion_latent_factor  = m_fusion_coef;
    Real rdOverCp    = m_rdOverCp;

    const SaturationFormula saturation_formula = sc.saturation_scheme;

    int moist_mode_id = 1;
    if (sam_ice_disabled(sc.moist_physics_kind)) {
        moist_mode_id = 2;
    }

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(*(mic_field_ptrs[MicSlot::tabs]), TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto  total_water_array = mic_field_ptrs[MicSlot::qt]->array(mfi);
        auto  cloud_condensate_array = mic_field_ptrs[MicSlot::qn]->array(mfi);
        auto  vapor_array = mic_field_ptrs[MicSlot::qv]->array(mfi);
        auto cloud_liquid_mixratio_array = mic_field_ptrs[MicSlot::qcl]->array(mfi);
        auto cloud_ice_mixratio_array = mic_field_ptrs[MicSlot::qci]->array(mfi);

        auto  abs_temp_array = mic_field_ptrs[MicSlot::tabs]->array(mfi);
        auto pot_temp_array = mic_field_ptrs[MicSlot::pottemp]->array(mfi);
        auto  ref_pressure_view = mic_field_ptrs[MicSlot::pres]->array(mfi);

        auto tbx = mfi.tilebox();

        ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            Real omn;
            Real saturation_mix;
            Real q_sat_water;
            Real sat_ice_mixratio;

            Real vapor_mix_change, liq_change, ice_mix_change;


            const SAMPhaseTransfer phase_partition =
                sam_phase_transfer(moist_mode_id,
                                          abs_temp_array(i,j,k),
                                          cloud_condensate_array(i,j,k),
                                          cloud_liquid_mixratio_array(i,j,k),
                                          cloud_ice_mixratio_array(i,j,k),
                                          cond_latent_factor, fusion_latent_factor,
                                          an, bn);
            omn = phase_partition.omn;
            liq_change = phase_partition.liq_change;
            ice_mix_change = phase_partition.ice_mix_change;
            cloud_liquid_mixratio_array(i,j,k) = phase_partition.qcl;
            cloud_ice_mixratio_array(i,j,k) = phase_partition.qci;
            abs_temp_array(i,j,k) = phase_partition.tabs;
            pot_temp_array(i,j,k) = sam_theta_from_mbar(abs_temp_array(i,j,k),
                                                                             ref_pressure_view(i,j,k), rdOverCp);

            atmsim_satq_water(abs_temp_array(i,j,k), ref_pressure_view(i,j,k), q_sat_water, saturation_formula);
            atmsim_satq_ice(abs_temp_array(i,j,k), ref_pressure_view(i,j,k), sat_ice_mixratio, saturation_formula);
            saturation_mix = sam_mixed_sat(omn, q_sat_water, sat_ice_mixratio);

            if (total_water_array(i,j,k) > saturation_mix) {

                abs_temp_array(i,j,k) = SolveSatTemp(i, j, k   , moist_mode_id   ,
                                                  cond_latent_factor  , fusion_latent_factor   , sub_latent_factor ,
                                                  an        , bn        ,
                                                  abs_temp_array, ref_pressure_view,
                                                  vapor_array  , cloud_liquid_mixratio_array  , cloud_ice_mixratio_array,
                                                  cloud_condensate_array  , total_water_array, saturation_formula);

                pot_temp_array(i,j,k) = sam_theta_from_mbar(abs_temp_array(i,j,k),
                                                                                 ref_pressure_view(i,j,k), rdOverCp);

            } else {
                vapor_mix_change = cloud_liquid_mixratio_array(i,j,k) + cloud_ice_mixratio_array(i,j,k);
                liq_change = cloud_liquid_mixratio_array(i,j,k);
                ice_mix_change = cloud_ice_mixratio_array(i,j,k);

                 vapor_array(i,j,k) += vapor_mix_change;
                cloud_liquid_mixratio_array(i,j,k)  = zero;
                cloud_ice_mixratio_array(i,j,k)  = zero;
                 cloud_condensate_array(i,j,k)  = zero;
                 total_water_array(i,j,k)  = vapor_array(i,j,k);

                abs_temp_array(i,j,k) -= cond_latent_factor * liq_change + sub_latent_factor * ice_mix_change;

                pot_temp_array(i,j,k) = sam_theta_from_mbar(abs_temp_array(i,j,k),
                                                                                 ref_pressure_view(i,j,k), rdOverCp);

                atmsim_satq_water(abs_temp_array(i,j,k), ref_pressure_view(i,j,k), q_sat_water, saturation_formula);
                atmsim_satq_ice(abs_temp_array(i,j,k), ref_pressure_view(i,j,k), sat_ice_mixratio, saturation_formula);
                saturation_mix = sam_mixed_sat(omn, q_sat_water, sat_ice_mixratio);
                if (total_water_array(i,j,k) > saturation_mix) {

                    abs_temp_array(i,j,k) = SolveSatTemp(i, j, k   , moist_mode_id   ,
                                                      cond_latent_factor  , fusion_latent_factor   , sub_latent_factor ,
                                                      an        , bn        ,
                                                      abs_temp_array, ref_pressure_view,
                                                      vapor_array  , cloud_liquid_mixratio_array  , cloud_ice_mixratio_array,
                                                      cloud_condensate_array  , total_water_array, saturation_formula);

                    pot_temp_array(i,j,k) = sam_theta_from_mbar(abs_temp_array(i,j,k),
                                                                                     ref_pressure_view(i,j,k), rdOverCp);

                }
            }
        });
    }
}
