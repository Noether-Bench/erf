#ifndef ATMSIM_SATURATION_ADJUST_H
#define ATMSIM_SATURATION_ADJUST_H


#include <string>
#include <vector>
#include <memory>
#include <limits>

#include <AMReX_FArrayBox.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_GpuContainers.H>

#include "ATMSIM_STATE_LAW.H"
#include "AtmSim_NumConst.H"
#include "AtmSim_MicrophysicsConstants.H"
#include "ATMSIM_SaturationUtils.H"
#include "AtmSim_IndexMap.H"
#include "AtmSim_StateData.H"
#include "ATMSIM_NoMoistModel.H"
#include "ATMSIM_HorizontalTiles.H"

namespace MicVar_SaturationAdjust {
   enum {
    rho=0,
    pottemp,
    tabs,
    pres,
    qv,
    qc,
      VarCount
  };
}

class SaturationAdjust : public NoMoistModel {

    using SharedFabHandle = std::shared_ptr<amrex::MultiFab>;

public:
    SaturationAdjust () {}

    virtual ~SaturationAdjust () = default;

    void AdvanceSaturationAdjust (const SolverSettings& solveConfig);

    void
    Define (SolverSettings& sc) override
    {
        m_cond_factor = latent_cond / sc.c_p;
        m_rdOverCp    = sc.rdOverCp;
        m_allow_cond  = (!sc.pbl_blocks_condensation(m_level));
        set_anelastic_p0_mode(sc);
    }

    void
    Init (const amrex::MultiFab& state_working,
          const amrex::BoxArray&  ,
          const amrex::Geometry& geom,
          const amrex::Real& advance_timestep,
          std::unique_ptr<amrex::MultiFab>&  ,
          std::unique_ptr<amrex::MultiFab>&  ) override;

    void
    Import_State_to_Micro (const amrex::MultiFab& state_working) override;

    void
    Refresh_Micro_Vars (amrex::MultiFab& state_working,
                       const amrex::MultiFab* background_state) override;

    void
    Transfer_Micro_to_State (amrex::MultiFab& state_working) override;

    void
    Refresh_Micro_Vars (amrex::MultiFab& state_working) override
    {
        if (!m_allow_cond) { return; }
        this->Import_State_to_Micro(state_working);
    }

    void
    Refresh_Cons_Fields (amrex::MultiFab& state_working,
                       const amrex::MultiFab&  ) override
    {
        if (!m_allow_cond) { return; }
        this->Transfer_Micro_to_State(state_working);
    }

    void
    Advance (const amrex::Real& advance_timestep,
             const SolverSettings& solveConfig) override
    {
        dt = advance_timestep;

        this->AdvanceSaturationAdjust(solveConfig);
    }

    amrex::MultiFab*
    MoistVar_Ptr (const int& fieldIndex) override
    {
        AMREX_ALWAYS_ASSERT(fieldIndex < m_moist_field_count);
        return nullptr;
    }

    int
    MoistVar_Size () override { return SaturationAdjust::m_moist_field_count; }

    int
    StateVar_Moist_Size () override { return SaturationAdjust::n_wet_slots; }

    int
    StateVar_Moist_NumConc_Size () override { return SaturationAdjust::n_moist_numconc_comps; }

    void
    MoistVar_Restart_Vars (const SolverSettings&  ,
                         std::vector<int>& a_field_indices,
                         std::vector<std::string>& a_names) const override
    {
        a_field_indices.clear();
        a_names.clear();
    }

    AMREX_GPU_HOST_DEVICE
    AMREX_FORCE_INLINE
    static amrex::Real
    NewtonSolveSaturationTemperature (const amrex::Real cond_latent_factor,
                               const amrex::Real temperature_old,
                               const amrex::Real pressure_mbar,
                               const amrex::Real vap_prev_val,
                               amrex::Real& saturation_mix,
                               const SaturationFormula saturation_formula = SaturationFormula::PolyFitVapor)
    {
#ifdef AMREX_USE_FLOAT
        constexpr amrex::Real tol = amrex::Real(1.e-4);
#else
        constexpr amrex::Real tol = amrex::Real(1.e-8);
#endif
        constexpr int max_iter = 20;

        int  niter = 0;
        amrex::Real F, dResidualDt;
        amrex::Real tabs = temperature_old;

        SatMixRatioDeriv sat = atmsim_satq_water_slope(tabs, pressure_mbar, saturation_formula);
        saturation_mix = sat.mix_ratio;

        F = -tabs + temperature_old + cond_latent_factor*(vap_prev_val - saturation_mix);

        while (std::abs(F) > tol && niter < max_iter) {
            dResidualDt  = -one - cond_latent_factor*sat.dmix_dt;

            tabs -= F/dResidualDt;

            sat = atmsim_satq_water_slope(tabs, pressure_mbar, saturation_formula);
            saturation_mix = sat.mix_ratio;

            F = -tabs + temperature_old + cond_latent_factor*(vap_prev_val - saturation_mix);

            ++niter;
        }

        bool sol_ok_flag = (std::abs(F) <= tol);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(sol_ok_flag, "SaturationAdjust single phase saturation flux_scale failed to converge.");

        return tabs;
    }

    AMREX_GPU_HOST_DEVICE
    AMREX_FORCE_INLINE
    static amrex::Real
    SaturationMoistureSlack (const amrex::Real total_water)
    {
        return amrex::Real(100.0) * std::numeric_limits<amrex::Real>::epsilon()
             * amrex::max(amrex::Real(1.0), std::abs(total_water));
    }

    AMREX_GPU_HOST_DEVICE
    AMREX_FORCE_INLINE
    static void
    AdjustSaturationCell (const amrex::Real cond_latent_factor,
                      const amrex::Real rdOverCp,
                      amrex::Real& tabs,
                      const amrex::Real pressure_mbar,
                      amrex::Real& pottemp,
                      amrex::Real& qv,
                      amrex::Real& qc,
                      const SaturationFormula saturation_formula = SaturationFormula::PolyFitVapor)
    {
        if (qc < zero) {
            tabs -= cond_latent_factor * qc;
            qv += qc;
            qc = zero;
        }

        amrex::Real saturation_mix;
        atmsim_satq_water(tabs, pressure_mbar, saturation_mix, saturation_formula);

        if ((qv + qc) > saturation_mix) {
#if defined(AMREX_DEBUG)
            const amrex::Real vapor_prior = qv;
            const amrex::Real cloud_prior = qc;
#endif

            tabs = NewtonSolveSaturationTemperature(cond_latent_factor, tabs, pressure_mbar, qv, saturation_mix, saturation_formula);

            const amrex::Real vapor_mix_change = qv - saturation_mix;
            qv = saturation_mix;
            qc += vapor_mix_change;

#if defined(AMREX_DEBUG)
            amrex::Real sat_mix_after;
            atmsim_satq_water(tabs, pressure_mbar, sat_mix_after, saturation_formula);
            const amrex::Real moist_slack = SaturationMoistureSlack(vapor_prior + cloud_prior);
            AMREX_ASSERT(std::abs(qv-sat_mix_after) <= moist_slack);
            AMREX_ASSERT(std::abs(qv+qc-vapor_prior-cloud_prior) <= moist_slack);
#endif

            pottemp = getThetaFromTempPressure(tabs, amrex::Real(100.0)*pressure_mbar, rdOverCp);
        } else {
            const amrex::Real liq_change = qc;

            qv += qc;
            qc = zero;

            tabs -= cond_latent_factor * liq_change;
            pottemp = getThetaFromTempPressure(tabs, amrex::Real(100.0)*pressure_mbar, rdOverCp);

            atmsim_satq_water(tabs, pressure_mbar, saturation_mix, saturation_formula);
            if (qv > saturation_mix) {
#if defined(AMREX_DEBUG)
                const amrex::Real vapor_prior = qv;
                const amrex::Real cloud_prior = qc;
                const amrex::Real temp_last_iter = tabs;
#endif

                tabs = NewtonSolveSaturationTemperature(cond_latent_factor, tabs, pressure_mbar, qv, saturation_mix, saturation_formula);

                const amrex::Real vapor_mix_change = qv - saturation_mix;
                qv = saturation_mix;
                qc += vapor_mix_change;

#if defined(AMREX_DEBUG)
                amrex::Real sat_mix_after;
                atmsim_satq_water(tabs, pressure_mbar, sat_mix_after, saturation_formula);
                const amrex::Real moist_slack = SaturationMoistureSlack(vapor_prior + cloud_prior);
                AMREX_ASSERT(qv < vapor_prior);
                AMREX_ASSERT(qc > cloud_prior);
                AMREX_ASSERT(tabs > temp_last_iter);
                AMREX_ASSERT(std::abs(qv-sat_mix_after) <= moist_slack);
                AMREX_ASSERT(std::abs(qv+qc-vapor_prior-cloud_prior) <= moist_slack);
#endif

                pottemp = getThetaFromTempPressure(tabs, amrex::Real(100.0)*pressure_mbar, rdOverCp);
            }
        }
    }

private:
    int m_moist_field_count = 0;

    int n_wet_slots = 2;

    int n_moist_numconc_comps = 0;

    amrex::Geometry m_geom;

    amrex::Real dt;

    amrex::Real m_cond_factor;
    amrex::Real m_rdOverCp;
    bool m_allow_cond;

    amrex::Array<SharedFabHandle, MicVar_SaturationAdjust::VarCount> mic_field_ptrs;
};
#endif
