#ifndef ATMSIM_TwoMoment_H
#define ATMSIM_TwoMoment_H

#include <string>
#include <vector>
#include <memory>

#include <AMReX_FArrayBox.H>
#include <AMReX_Geometry.H>
#include <AMReX_TableData.H>
#include <AMReX_MultiFabUtil.H>

#include "AtmSim_Constants.H"
#include "AtmSim_MicrophysicsConstants.H"
#include "AtmSim_MicrophysicsUtils.H"
#include "AtmSim_IndexMap.H"
#include "AtmSim_StateData.H"
#include "ATMSIM_NoMoistModel.H"
#include "ATMSIM_SurfaceRainfall.H"
#include "ATMSIM_ColumnGatherer.H"
#include <AtmSim_TwoMomentMicro_Fortran_Iface.H>

namespace MicVar_TwoMoment {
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
      nc,
      nr,
      ni,
      ns,
      ng,
      rain_precip_sum,
      snow_precip_sum,
      graupel_precip_sum,
      total_precip_sum,
      omega,
      VarCount
   };
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void two_moment_copy_state_to_micro_cell (
    const amrex::Array4<const amrex::Real>& states,
    const amrex::Array4<const amrex::Real>& base,
    const amrex::Array4<amrex::Real>& rho,
    const amrex::Array4<amrex::Real>& pottemp,
    const amrex::Array4<amrex::Real>& qv,
    const amrex::Array4<amrex::Real>& qc,
    const amrex::Array4<amrex::Real>& qi,
    const amrex::Array4<amrex::Real>& qn,
    const amrex::Array4<amrex::Real>& qt,
    const amrex::Array4<amrex::Real>& qpr,
    const amrex::Array4<amrex::Real>& qps,
    const amrex::Array4<amrex::Real>& qpg,
    const amrex::Array4<amrex::Real>& qp,
    const amrex::Array4<amrex::Real>& tabs,
    const amrex::Array4<amrex::Real>& pres,
    const amrex::Real rdOverCp,
    const bool anelastic_p0_flag,
    const int i, const int j, const int k) noexcept
{
    const amrex::Real cell_density = states(i,j,k,ConsDensity_comp);
    const amrex::Real dens_potential = states(i,j,k,RhoPotTemp_comp);
    rho(i,j,k) = cell_density;
    pottemp(i,j,k) = dens_potential / cell_density;
    qv(i,j,k) = amrex::max(amrex::Real(0.0), states(i,j,k,RhoMoist1_comp) / cell_density);
    qc(i,j,k) = amrex::max(amrex::Real(0.0), states(i,j,k,RhoMoist2_comp) / cell_density);
    qi(i,j,k) = amrex::max(amrex::Real(0.0), states(i,j,k,RhoMoist3_comp) / cell_density);
    qn(i,j,k) = qc(i,j,k) + qi(i,j,k);
    qt(i,j,k) = qv(i,j,k) + qn(i,j,k);
    qpr(i,j,k) = amrex::max(amrex::Real(0.0), states(i,j,k,RhoMoist4_comp) / cell_density);
    qps(i,j,k) = amrex::max(amrex::Real(0.0), states(i,j,k,RhoMoist5_comp) / cell_density);
    qpg(i,j,k) = amrex::max(amrex::Real(0.0), states(i,j,k,RhoMoist6_comp) / cell_density);
    qp(i,j,k) = qpr(i,j,k) + qps(i,j,k) + qpg(i,j,k);

    const amrex::Real p0 = anelastic_p0_flag
        ? base(i,j,k,ReferenceProfile::pbase_comp) : amrex::Real(0.0);
    const PressureTempState air_state = state_from_rho_theta(
        cell_density, dens_potential, qv(i,j,k), rdOverCp,
        anelastic_p0_flag, p0);
    tabs(i,j,k) = air_state.temperature;
    pres(i,j,k) = air_state.pressure_pascal;
}

namespace SedimentSpecies {
   enum {
      qc = 0,
      qi,
      qr,
      qs,
      qg,
      nc,
      ni,
      nr,
      ns,
      ng,
      NumComps
   };
}

class TwoMomentMoist : public NoMoistModel {

    using SharedFabHandle = std::shared_ptr<amrex::MultiFab>;

public:
    TwoMomentMoist () {}

    virtual ~TwoMomentMoist () = default;

    void
    Define (SolverSettings& sc) override
    {
        m_moisture_scheme = sc.moist_physics_kind;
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
    Set_min_spacing (const amrex::Real min_vert_spacing) override
    {
        m_min_layer_thickness = min_vert_spacing;
    }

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
             const SolverSettings& sc) override;

    amrex::MultiFab*
    MoistVar_Ptr (const int& fieldIndex) override
    {
        AMREX_ALWAYS_ASSERT(fieldIndex < m_moist_field_count);
        return mic_field_ptrs[MicFieldMap[fieldIndex]].get();
    }

    int
    MoistVar_Size () override { return TwoMomentMoist::m_moist_field_count; }

    int
    StateVar_Moist_Size () override { return TwoMomentMoist::n_wet_slots; }

    int
    StateVar_Moist_NumConc_Size () override { return TwoMomentMoist::n_moist_numconc_comps; }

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

    const SettlingFlux* Settling_Flux () const override { return &m_settling_flux; }

    SfcPrecipAccumFields
    Get_SurfPrecipTallyPtrs (const int&) const override
    {
        SfcPrecipAccumFields sources;
        sources.total = {mic_field_ptrs[MicVar_TwoMoment::total_precip_sum].get(), bulk_dens_rain / amrex::Real(1000.0)};
        sources.rainfall_src  = {mic_field_ptrs[MicVar_TwoMoment::rain_precip_sum].get(), bulk_dens_rain / amrex::Real(1000.0)};

        if (m_moisture_scheme == MoistureScheme::TwoMomentMoist) {
            sources.snowfall_src    = {mic_field_ptrs[MicVar_TwoMoment::snow_precip_sum].get(), bulk_dens_rain / amrex::Real(1000.0)};
            sources.soft_ice = {mic_field_ptrs[MicVar_TwoMoment::graupel_precip_sum].get(), bulk_dens_rain / amrex::Real(1000.0)};
        }

        return sources;
    }

    void
    ListPlotVarNames (amrex::Vector<std::string>& a_name_list) const override;

    void
    FillPlotVar (const std::string& a_name,
                amrex::MultiFab& a_mf) const override;

    void
    FillPlotVar (const std::string& a_name,
                amrex::MultiFab& a_mf,
                const int  ) const override
    {
        FillPlotVar(a_name, a_mf);
    }

    void
    StepColumns (const amrex::Real& advance_timestep,
                    const SolverSettings& sc);

private:
    int m_moist_field_count = 4;

    int n_wet_slots = 11;

    int n_moist_numconc_comps = 5;

    amrex::Vector<int> MicFieldMap;

    amrex::Geometry m_geom;

    amrex::Real m_rdOverCp{dry_r_over_spheat};
    bool m_allow_cond;
    MoistureScheme m_moisture_scheme = MoistureScheme::None;

    amrex::Real m_min_layer_thickness{0.0};

    amrex::MultiFab* m_height_nodes;
    amrex::MultiFab* m_jac_det_cc;

    amrex::Array<SharedFabHandle, MicVar_TwoMoment::VarCount> mic_field_ptrs;

    ColumnGatherer m_column_layout;

    SettlingFlux m_settling_flux;
};
#endif
