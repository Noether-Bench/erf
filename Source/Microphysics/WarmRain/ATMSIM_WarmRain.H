#ifndef ATMSIM_WarmRain_H
#define ATMSIM_WarmRain_H

#include <string>
#include <vector>
#include <memory>

#include <AMReX_FArrayBox.H>
#include <AMReX_Geometry.H>
#include <AMReX_TableData.H>
#include <AMReX_MultiFabUtil.H>

#include "AtmSim_Constants.H"
#include "AtmSim_MicrophysicsConstants.H"
#include "ATMSIM_WarmRainUtils.H"
#include "AtmSim_MicrophysicsUtils.H"
#include "AtmSim_IndexMap.H"
#include "AtmSim_StateData.H"
#include "ATMSIM_NoMoistModel.H"
#include "ATMSIM_SurfaceRainfall.H"

namespace MicField_WarmRain {
   enum {
      rho=0,
      pottemp,
      tabs,
      pres,
      qt,
      qv,
      qcl,
      qp,
      rain_precip_sum,
      VarCount
   };
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void warm_rain_copy_state_to_micro_cell (
    const amrex::Array4<const amrex::Real>& states,
    const amrex::Array4<const amrex::Real>& base,
    const amrex::Array4<amrex::Real>& rho,
    const amrex::Array4<amrex::Real>& pottemp,
    const amrex::Array4<amrex::Real>& qv,
    const amrex::Array4<amrex::Real>& qc,
    const amrex::Array4<amrex::Real>& qp,
    const amrex::Array4<amrex::Real>& qt,
    const amrex::Array4<amrex::Real>& tabs,
    const amrex::Array4<amrex::Real>& pres,
    const amrex::Real rdOverCp,
    const bool anelastic_p0_flag,
    const int i, const int j, const int k) noexcept
{
    const amrex::Real cell_density = states(i,j,k,ConsDensity_comp);
    const amrex::Real dens_potential = states(i,j,k,RhoPotTemp_comp);
    const amrex::Real vapor_mixratio = states(i,j,k,RhoMoist1_comp) / cell_density;

    rho(i,j,k) = cell_density;
    pottemp(i,j,k) = dens_potential / cell_density;
    qv(i,j,k) = vapor_mixratio;
    qc(i,j,k) = states(i,j,k,RhoMoist2_comp) / cell_density;
    qp(i,j,k) = states(i,j,k,RhoMoist3_comp) / cell_density;
    qt(i,j,k) = qv(i,j,k) + qc(i,j,k);

    const amrex::Real p0 = anelastic_p0_flag
        ? base(i,j,k,ReferenceProfile::pbase_comp) : amrex::Real(0.0);
    const PressureTempState air_state = state_from_rho_theta(
        cell_density, dens_potential, vapor_mixratio, rdOverCp,
        anelastic_p0_flag, p0);
    tabs(i,j,k) = air_state.temperature;
    pres(i,j,k) = amrex::Real(0.01) * air_state.pressure_pascal;
}

class WarmRain : public NoMoistModel {

    using SharedFabHandle = std::shared_ptr<amrex::MultiFab>;

public:
    WarmRain () {}

    virtual ~WarmRain () = default;

    void AdvanceWarmRain (const SolverSettings &solveConfig);

    void
    Define (SolverSettings& sc) override
    {
        m_moisture_scheme = sc.moist_physics_kind;
        m_cond_factor = L_v / sc.c_p;
        m_rdOverCp    = sc.rdOverCp;
        m_allow_cond  = (!sc.pbl_blocks_condensation(m_level));
        set_anelastic_p0_mode(sc);
    }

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
    }

    void
    Refresh_Cons_Fields (amrex::MultiFab& state_working,
                       const amrex::MultiFab&  ) override
    {
        this->Transfer_Micro_to_State(state_working);
    }

    void
    Advance (const amrex::Real& advance_timestep,
             const SolverSettings& solveConfig) override
    {
        dt = advance_timestep;
        m_settling_flux.reset(advance_timestep);

        this->AdvanceWarmRain(solveConfig);
    }

    const SettlingFlux* Settling_Flux () const override { return &m_settling_flux; }

    amrex::MultiFab*
    MoistVar_Ptr (const int& fieldIndex) override
    {
        AMREX_ALWAYS_ASSERT(fieldIndex < m_moist_field_count);
        return mic_field_ptrs[MicFieldMap[fieldIndex]].get();
    }

    int
    MoistVar_Size () override { return WarmRain::m_moist_field_count; }

    int
    StateVar_Moist_Size () override { return WarmRain::n_wet_slots; }

    int
    StateVar_Moist_NumConc_Size () override { return WarmRain::n_moist_numconc_comps; }

    void
    MoistVar_Restart_Vars (const SolverSettings&  ,
                         std::vector<int>& a_field_indices,
                         std::vector<std::string>& a_names) const override
    {
        a_field_indices.clear();
        a_names.clear();

        a_field_indices.push_back(0); a_names.push_back("RainAccum");
    }

    SfcPrecipAccumFields
    Get_SurfPrecipTallyPtrs (const int&) const override
    {
        if (m_moisture_scheme == MoistureScheme::WarmCloud) {
            return {};
        }

        SfcPrecipAccumFields sources;
        sources.rainfall_src = {mic_field_ptrs[MicField_WarmRain::rain_precip_sum].get(), bulk_dens_rain / amrex::Real(1000.0)};
        return sources;
    }

private:
    int m_moist_field_count = 1;

    int n_wet_slots = 3;

    int n_moist_numconc_comps = 0;

    static constexpr amrex::Real CFL_CEILING = warm_rain_cfl_limit;

    amrex::Vector<int> MicFieldMap;

    amrex::Geometry m_geom;

    amrex::Real dt;

    int nlev, zlo, zhi;

    amrex::Real m_cond_factor;
    amrex::Real m_rdOverCp{dry_r_over_spheat};
    bool m_allow_cond;
    MoistureScheme m_moisture_scheme = MoistureScheme::None;

    amrex::MultiFab* m_height_nodes;
    amrex::MultiFab* m_jac_det_cc;

    amrex::Array<SharedFabHandle, MicField_WarmRain::VarCount> mic_field_ptrs;

    SettlingFlux m_settling_flux;
};
#endif
