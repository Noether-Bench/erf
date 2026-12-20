#ifndef ATMSIM_MICROMODEL_H
#define ATMSIM_MICROMODEL_H

#include <string>
#include <vector>
#include <memory>

#include <AMReX_FArrayBox.H>
#include <AMReX_Geometry.H>
#include <AMReX_TableData.H>
#include <AMReX_MultiFabUtil.H>

#include "AtmSim_Constants.H"
#include "AtmSim_MicrophysicsConstants.H"
#include "ATMSIM_SaturationUtils.H"
#include "AtmSim_IndexMap.H"
#include "AtmSim_StateData.H"
#include "ATMSIM_NoMoistModel.H"
#include "ATMSIM_SAMUtils.H"
#include "ATMSIM_SurfaceRainfall.H"

namespace MicSlot {
   enum {
      rho=0,
      pottemp,
      tabs,
      pres,
      qt,
      qn,
      qv,
      qcl,
      qci,
      qp,
      qpr,
      qps,
      qpg,
      rain_precip_sum,
      snow_precip_sum,
      graupel_precip_sum,
      total_precip_sum,
      VarCount
  };
}

class SAM : public NoMoistModel {

    using SharedFabHandle = std::shared_ptr<amrex::MultiFab>;

public:
    SAM () {}

    virtual ~SAM ();

    void CondenseVapor (const SolverSettings& sc);

    void IceSettle (const SolverSettings& sc);

    void Hydrometeor_Update (const SolverSettings& sc);

    void Sediment_Update (const SolverSettings& sc);

    void
    Define (SolverSettings& sc) override;

    void
    Init (const amrex::MultiFab& state_working,
          const amrex::BoxArray& grids,
          const amrex::Geometry& geom,
          const amrex::Real& advance_timestep,
          std::unique_ptr<amrex::MultiFab>& z_phys_nd,
          std::unique_ptr<amrex::MultiFab>& jacobian_cc) override;

    void
    Import_State_to_Micro (const amrex::MultiFab& state_working) override;

    void
    Import_State_to_Micro (const amrex::MultiFab& state_working,
                         const amrex::MultiFab* background_state);

    void
    Refresh_Micro_Vars (amrex::MultiFab& state_working,
                       const amrex::MultiFab* background_state) override;

    void
    Transfer_Micro_to_State (amrex::MultiFab& state_working) override;

    void
    Refresh_Micro_Vars (amrex::MultiFab& state_working) override
    {
        this->Import_State_to_Micro(state_working);
        this->Fill_Rate_Tables(m_anelastic_pressure_mode);
    }

    void
    Refresh_Cons_Fields (amrex::MultiFab& state_working,
                       const amrex::MultiFab&  ) override
    {
        this->Transfer_Micro_to_State(state_working);
    }

    void
    Advance (const amrex::Real& advance_timestep,
             const SolverSettings& sc) override;

    const SettlingFlux* Settling_Flux () const override { return &m_settling_flux; }

    amrex::MultiFab*
    MoistVar_Ptr (const int& fieldIndex) override
    {
        AMREX_ALWAYS_ASSERT(fieldIndex < m_moist_field_count);
        return mic_field_ptrs[MicFieldMap[fieldIndex]].get();
    }

    const amrex::MultiFab*
    MoistVar_Ptr (const int& fieldIndex) const
    {
        AMREX_ALWAYS_ASSERT(fieldIndex < m_moist_field_count);
        return mic_field_ptrs[MicFieldMap[fieldIndex]].get();
    }

    void
    Fill_Rate_Tables (bool anelastic_p0_flag = false);

    SAMLevelCoeffs
    FetchLevelCoeffs (int k) const;

    int
    MoistVar_Size () override { return SAM::m_moist_field_count; }

    int
    StateVar_Moist_Size () override { return SAM::n_wet_slots; }

    int
    StateVar_Moist_NumConc_Size () override { return SAM::n_moist_numconc_comps; }

    void
    MoistVar_Restart_Vars (const SolverSettings&  ,
                         std::vector<int>& a_field_indices,
                         std::vector<std::string>& a_names) const override
    {
        a_field_indices.clear();
        a_names.clear();

        a_field_indices.push_back(0); a_names.push_back("RainAccum");
        a_field_indices.push_back(1); a_names.push_back("SnowAccum");
        a_field_indices.push_back(2); a_names.push_back("GraupAccum");
        a_field_indices.push_back(3); a_names.push_back("PrecipAccum");
    }

    SfcPrecipAccumFields
    Get_SurfPrecipTallyPtrs (const int&) const override
    {
        if (m_moisture_scheme == MoistureScheme::BULK_NoPrecip_NoIce) {
            return {};
        }

        SfcPrecipAccumFields sources;
        sources.rainfall_src = {mic_field_ptrs[MicSlot::rain_precip_sum].get(), bulk_dens_rain / amrex::Real(1000.0)};

        if (m_moisture_scheme == MoistureScheme::SAM) {
            sources.snowfall_src    = {mic_field_ptrs[MicSlot::snow_precip_sum].get(), bulk_dens_snow / amrex::Real(1000.0)};
            sources.soft_ice = {mic_field_ptrs[MicSlot::graupel_precip_sum].get(), bulk_dens_graupel / amrex::Real(1000.0)};
        }

        return sources;
    }

    AMREX_GPU_HOST_DEVICE
    AMREX_FORCE_INLINE
    static amrex::Real
    SolveSatTemp (int& i, int& j, int& k,
                   const int& moist_mode_id,
                   const amrex::Real& cond_latent_factor,
                   const amrex::Real& fusion_latent_factor,
                   const amrex::Real&  ,
                   const amrex::Real& an,
                   const amrex::Real& bn,
                   const amrex::Array4<amrex::Real>& abs_temp_array,
                   const amrex::Array4<amrex::Real>& ref_pressure_view,
                   const amrex::Array4<amrex::Real>& vapor_array,
                   const amrex::Array4<amrex::Real>& cloud_liq_array,
                   const amrex::Array4<amrex::Real>& ice_mixratio_array,
                   const amrex::Array4<amrex::Real>& cloud_condensate_array,
                   const amrex::Array4<amrex::Real>& total_water_array,
                   const SaturationFormula saturation_formula = SaturationFormula::PolyFitVapor)
    {
#ifdef AMREX_USE_FLOAT
        constexpr amrex::Real tol = amrex::Real(1.e-4);
#else
        constexpr amrex::Real tol = amrex::Real(1.e-8);
#endif
        constexpr int max_iter = 20;

        amrex::Real omn, dliq_frac;
        amrex::Real satvap_mixed, dsat_mix;
        amrex::Real q_sat_water, dsat_liq;
        amrex::Real sat_ice_mixratio, dsat_ice;
        amrex::Real qn, qif, dice_dtemp;

        int niter    = 0;
        amrex::Real F, dResidualDt;


        amrex::Real tabs = abs_temp_array(i,j,k);
        amrex::Real pres = ref_pressure_view(i,j,k);

        SatMixRatioDeriv water_sat = atmsim_satq_water_slope(tabs, pres, saturation_formula);
        SatMixRatioDeriv ice_sat = atmsim_satq_ice_slope(tabs, pres, saturation_formula);
        q_sat_water = water_sat.mix_ratio;  dsat_liq = water_sat.dmix_dt;
        sat_ice_mixratio = ice_sat.mix_ratio;  dsat_ice = ice_sat.dmix_dt;
        omn   = sam_liquid_fraction(moist_mode_id, tabs, an, bn);
        satvap_mixed = sam_mixed_sat(omn, q_sat_water, sat_ice_mixratio);

        dliq_frac = zero;
        if ( (moist_mode_id == 1) &&
             (tabs < t_cloud_hi) && (tabs > t_cloud_lo) ) {
            dliq_frac = an;
        }
        dsat_mix = sam_mixed_dsat_dtemp(omn, dliq_frac, q_sat_water, sat_ice_mixratio, dsat_liq, dsat_ice);

        qn   = (total_water_array(i,j,k) - satvap_mixed);
        qif  = qn * (one - omn);
        dice_dtemp = sam_mixed_dice_dtemp(omn, dliq_frac, qn, dsat_mix);

        F = sam_temp_residual(tabs, abs_temp_array(i,j,k),
                                cond_latent_factor, vapor_array(i,j,k), satvap_mixed,
                                fusion_latent_factor , ice_mixratio_array(i,j,k), qif  );
        while (std::abs(F) > tol && niter < max_iter) {
            dResidualDt  = sam_temp_residual_slope(cond_latent_factor, fusion_latent_factor, dsat_mix, dice_dtemp);

            tabs -= F/dResidualDt;

            water_sat = atmsim_satq_water_slope(tabs, pres, saturation_formula);
            ice_sat = atmsim_satq_ice_slope(tabs, pres, saturation_formula);
            q_sat_water = water_sat.mix_ratio;  dsat_liq = water_sat.dmix_dt;
            sat_ice_mixratio = ice_sat.mix_ratio;  dsat_ice = ice_sat.dmix_dt;
            omn   = sam_liquid_fraction(moist_mode_id, tabs, an, bn);
            satvap_mixed = sam_mixed_sat(omn, q_sat_water, sat_ice_mixratio);

            dliq_frac = zero;
            if ( (moist_mode_id == 1) &&
                 (tabs < t_cloud_hi) && (tabs > t_cloud_lo) ) {
                dliq_frac = an;
            }
            dsat_mix = sam_mixed_dsat_dtemp(omn, dliq_frac, q_sat_water, sat_ice_mixratio, dsat_liq, dsat_ice);

            qn   = (total_water_array(i,j,k) - satvap_mixed);
            qif  = qn * (one - omn);
            dice_dtemp = sam_mixed_dice_dtemp(omn, dliq_frac, qn, dsat_mix);

            F = sam_temp_residual(tabs, abs_temp_array(i,j,k),
                                    cond_latent_factor, vapor_array(i,j,k), satvap_mixed,
                                    fusion_latent_factor , ice_mixratio_array(i,j,k), qif  );

            ++niter;
        }

        bool sol_ok_flag = (std::abs(F) <= tol);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(sol_ok_flag, "SAM mixed phase saturation flux_scale failed to converge.");

        vapor_array(i,j,k) = satvap_mixed;
        cloud_liq_array(i,j,k) = qn * omn;
        ice_mixratio_array(i,j,k) = qn * (one - omn);
        cloud_condensate_array(i,j,k) = qn;
        total_water_array(i,j,k) = vapor_array(i,j,k) + cloud_condensate_array(i,j,k);

        return tabs;
    }

private:
    int m_moist_field_count = 4;

    int n_wet_slots = 6;

    int n_moist_numconc_comps = 0;

    static constexpr amrex::Real CFL_CEILING = sam_sed_cfl_limit;

    amrex::Vector<int> MicFieldMap;

    amrex::Geometry m_geom;

    amrex::Real dt;

    int nlev, zlo, zhi;

    int m_avg_plane;

    amrex::Real m_cond_factor;
    amrex::Real m_fusion_coef;
    amrex::Real m_sublim_coef;
    amrex::Real m_rdOverCp{dry_r_over_spheat};
    bool m_allow_cond;
    MoistureScheme m_moisture_scheme = MoistureScheme::None;

    amrex::MultiFab* m_height_nodes;
    amrex::MultiFab* m_jac_det_cc;

    amrex::Array<SharedFabHandle, MicSlot::VarCount> mic_field_ptrs;

    SettlingFlux m_settling_flux;

    amrex::TableData<amrex::Real, 1> kernel_cr;
    amrex::TableData<amrex::Real, 1> kernel_is;
    amrex::TableData<amrex::Real, 1> kernel_cs;
    amrex::TableData<amrex::Real, 1> ice_scale;
    amrex::TableData<amrex::Real, 1> vent_s_sqrt;
    amrex::TableData<amrex::Real, 1> vent_s_pow;
    amrex::TableData<amrex::Real, 1> kernel_ig;
    amrex::TableData<amrex::Real, 1> kernel_cg;
    amrex::TableData<amrex::Real, 1> vent_g_sqrt;
    amrex::TableData<amrex::Real, 1> vent_g_pow;
    amrex::TableData<amrex::Real, 1> vent_r_sqrt;
    amrex::TableData<amrex::Real, 1> vent_r_pow;

    amrex::TableData<amrex::Real, 1> column_density;
    amrex::TableData<amrex::Real, 1> column_pressure;
    amrex::TableData<amrex::Real, 1> column_temp;
    amrex::TableData<amrex::Real, 1> column_total_water;
    amrex::TableData<amrex::Real, 1> column_vapor;
    amrex::TableData<amrex::Real, 1> column_condensate;
};
#endif
