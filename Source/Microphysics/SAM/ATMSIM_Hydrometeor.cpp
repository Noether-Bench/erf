#include "ATMSIM_MicroModel.H"
#include "AtmSim_MicrophysicsConstants.H"
#include "ATMSIM_STATE_LAW.H"
#include "ATMSIM_SAMUtils.H"

using namespace amrex;

void
SAM::Hydrometeor_Update (const SolverSettings& sc)
{
    if (sam_precip_disabled(sc.moist_physics_kind)) return;

    Real expo_rain1 = (three + vel_exp_rain) / Real(4.0);
    Real expo_rain2 = (Real(5.0) + vel_exp_rain) / Real(8.0);
    Real expo_snow1 = (three + vel_exp_snow) / Real(4.0);
    Real expo_snow2 = (Real(5.0) + vel_exp_snow) / Real(8.0);
    Real expo_grau1 = (three + vel_exp_graupel) / Real(4.0);
    Real expo_grau2 = (Real(5.0) + vel_exp_graupel) / Real(8.0);

    auto rain_cloud_acc_t  = kernel_cr.table();
    auto snow_cloud_acc_t  = kernel_cs.table();
    auto snow_ice_acc_t  = kernel_is.table();
    auto grau_cloud_acc_t  = kernel_cg.table();
    auto grau_ice_acc_t  = kernel_ig.table();
    auto ice_factor_t = ice_scale.table();
    auto rain_evap1_t  = vent_r_sqrt.table();
    auto rain_evap2_t  = vent_r_pow.table();
    auto snow_evap1_t  = vent_s_sqrt.table();
    auto snow_evap2_t  = vent_s_pow.table();
    auto grau_evap1_t  = vent_g_sqrt.table();
    auto grau_evap2_t  = vent_g_pow.table();

    Real cond_latent_factor = m_cond_factor;
    Real sub_latent_factor  = m_sublim_coef;
    Real fusion_latent_factor  = m_fusion_coef;
    Real rdOverCp    = m_rdOverCp;

    Real eps = std::numeric_limits<Real>::epsilon();

    Real dtn = dt;

    int moist_mode_id = 1;
    if (sc.moist_physics_kind == MoistureScheme::BULK_NoIce) {
        moist_mode_id = 2;
    }

    const SAMPrecipSettings precip_settings{
        moist_mode_id,
        true,
        dtn,
        rdOverCp,
        cond_latent_factor,
        fusion_latent_factor,
        sub_latent_factor,
        eps,
        expo_rain1,
        expo_snow1,
        expo_grau1,
        expo_rain2,
        expo_snow2,
        expo_grau2,
        sc.saturation_scheme};
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(*(mic_field_ptrs[MicSlot::tabs]),TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto density_array   = mic_field_ptrs[MicSlot::rho]->array(mfi);
        auto pot_temp_array = mic_field_ptrs[MicSlot::pottemp]->array(mfi);
        auto abs_temp_array  = mic_field_ptrs[MicSlot::tabs]->array(mfi);
        auto ref_pressure_view  = mic_field_ptrs[MicSlot::pres]->array(mfi);

        auto vapor_array    = mic_field_ptrs[MicSlot::qv]->array(mfi);
        auto cloud_liquid_mixratio_array   = mic_field_ptrs[MicSlot::qcl]->array(mfi);
        auto cloud_ice_mixratio_array   = mic_field_ptrs[MicSlot::qci]->array(mfi);
        auto cloud_condensate_array    = mic_field_ptrs[MicSlot::qn]->array(mfi);
        auto total_water_array    = mic_field_ptrs[MicSlot::qt]->array(mfi);

        auto rain_precip_array   = mic_field_ptrs[MicSlot::qpr]->array(mfi);
        auto snow_precip_array   = mic_field_ptrs[MicSlot::qps]->array(mfi);
        auto graupel_precip_array   = mic_field_ptrs[MicSlot::qpg]->array(mfi);
        auto qprec_array    = mic_field_ptrs[MicSlot::qp]->array(mfi);

        auto tbx = mfi.tilebox();

        ParallelFor(tbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            SAMPrimVars state{};
            state.rho = density_array(i,j,k);
            state.pottemp = pot_temp_array(i,j,k);
            state.tabs = abs_temp_array(i,j,k);
            state.pressure_mbar = ref_pressure_view(i,j,k);
            state.qv = vapor_array(i,j,k);
            state.qcl = cloud_liquid_mixratio_array(i,j,k);
            state.qci = cloud_ice_mixratio_array(i,j,k);
            state.qn = cloud_condensate_array(i,j,k);
            state.qt = total_water_array(i,j,k);
            state.qpr = rain_precip_array(i,j,k);
            state.qps = snow_precip_array(i,j,k);
            state.qpg = graupel_precip_array(i,j,k);
            state.qp = qprec_array(i,j,k);

            const SAMLevelCoeffs coeffs{
                rain_cloud_acc_t(k),
                snow_ice_acc_t(k),
                snow_cloud_acc_t(k),
                ice_factor_t(k),
                snow_evap1_t(k),
                snow_evap2_t(k),
                grau_ice_acc_t(k),
                grau_cloud_acc_t(k),
                grau_evap1_t(k),
                grau_evap2_t(k),
                rain_evap1_t(k),
                rain_evap2_t(k)};

            state = sam_precip_advance_cell(state, coeffs, precip_settings);

            pot_temp_array(i,j,k) = state.pottemp;
            abs_temp_array(i,j,k) = state.tabs;
            vapor_array(i,j,k) = state.qv;
            cloud_liquid_mixratio_array(i,j,k) = state.qcl;
            cloud_ice_mixratio_array(i,j,k) = state.qci;
            cloud_condensate_array(i,j,k) = state.qn;
            total_water_array(i,j,k) = state.qt;
            rain_precip_array(i,j,k) = state.qpr;
            snow_precip_array(i,j,k) = state.qps;
            graupel_precip_array(i,j,k) = state.qpg;
            qprec_array(i,j,k) = state.qp;
        });
    }
}
