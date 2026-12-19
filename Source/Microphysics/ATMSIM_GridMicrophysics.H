
#ifndef ATMSIM_GRIDMICROPHYSICS_H
#define ATMSIM_GRIDMICROPHYSICS_H

#include "ATMSIM_NoMoistModel.H"
#include "ATMSIM_MicroModel.H"
#include "ATMSIM_WarmRain.H"
#include "ATMSIM_TwoMomentScheme.H"
#include "ATMSIM_SingleMoment6.H"
#include "ATMSIM_SixClassScheme.H"
#include "ATMSIM_SaturationAdjust.H"
#include "ATMSIM_MoistVaporOnly.H"
#include "ATMSIM_SBMMoistureModel.H"
#include "ATMSIM_Microphysics.H"

class GridMicrophysics : public Microphysics {

public:

    GridMicrophysics () { }

    ~GridMicrophysics () = default;

    GridMicrophysics (const int& nlev,
                          const MoistureScheme& a_moisture_kind  )
    {
        AMREX_ASSERT( Microphysics::moistureModelClass(a_moisture_kind) == MicroFrameType::GridBased );
        m_moist_engine.resize(nlev);
        if (a_moisture_kind == MoistureScheme::SAM ||
            a_moisture_kind == MoistureScheme::BULK_NoIce ||
            a_moisture_kind == MoistureScheme::BULK_NoPrecip_NoIce) {
            installModel<SAM>();
        } else if (a_moisture_kind == MoistureScheme::WarmRain ||
                   a_moisture_kind == MoistureScheme::WarmCloud) {
            installModel<WarmRain>();
        } else if (a_moisture_kind == MoistureScheme::TwoMomentMoist ||
                   a_moisture_kind == MoistureScheme::TwoMomentNoIce) {
            installModel<TwoMomentMoist>();
        } else if (a_moisture_kind == MoistureScheme::SNGLMOM6) {
            installModel<SNGLMOM6>();
        } else if (a_moisture_kind == MoistureScheme::DBLMOM6) {
            installModel<DBLMOM6>();
        } else if (a_moisture_kind == MoistureScheme::SaturationAdjust) {
            installModel<SaturationAdjust>();
        } else if (a_moisture_kind == MoistureScheme::MoistVaporOnly) {
            installModel<MoistVaporOnly>();
        } else if (a_moisture_kind == MoistureScheme::SBM) {
            installModel<SBMMoistureModel>();
        } else if (a_moisture_kind == MoistureScheme::None) {
            installModel<NoMoistModel>();
        } else {
            amrex::Abort("GridMicrophysics: Dont know this moist_physics_kind!") ;
        }
    }

    void Define (const int& lev,
                 SolverSettings& sc  ) override
    {
        m_moist_engine[lev]->SetActiveLevel(lev);
        m_moist_engine[lev]->Define(sc);
    }

    void Init (const int& lev,
               const amrex::MultiFab& state_working,
               const amrex::BoxArray& grids,
               const amrex::Geometry& geom,
               const amrex::Real& advance_timestep,
               std::unique_ptr<amrex::MultiFab>& z_phys_nd,
               std::unique_ptr<amrex::MultiFab>& jacobian_cc     ) override
    {
        m_moist_engine[lev]->Init(state_working, grids, geom, advance_timestep,
                                 z_phys_nd, jacobian_cc);
    }

    virtual void FinishSetup (const int&,
                             amrex::MultiFab&,
                             const amrex::Vector<std::unique_ptr<amrex::MultiFab>>& ) override { }

    void Advance (const int& lev,
                  const amrex::Real& advance_timestep,
                  const int&,
                  const amrex::Real&,
                  const SolverSettings &solveConfig,
                  amrex::Vector<amrex::Vector<amrex::MultiFab>>&,
                  const amrex::Vector<std::unique_ptr<amrex::MultiFab>>&,
                  const amrex::GpuArray<ATMSIM_BC, AMREX_SPACEDIM*2>& ) override
    {
        m_moist_engine[lev]->Advance(advance_timestep, solveConfig);
    }

    void Sync_Micro_Fields_Lev (const int& lev,
                                amrex::MultiFab& state_working,
                                const amrex::MultiFab* background_state = nullptr) override
    {
        m_moist_engine[lev]->Refresh_Micro_Vars(state_working, background_state);
    }

    void Sync_Grid_State_Lev (const int& lev,
                                amrex::MultiFab& state_working,
                                const amrex::MultiFab& z_phys_nd  ) override
    {
        m_moist_engine[lev]->Refresh_Cons_Fields(state_working, z_phys_nd);
    }

    amrex::MultiFab* Get_MoistField_Ptr (const int& lev,
                                     const int& fieldIndex  ) override
    {
        return m_moist_engine[lev]->MoistVar_Ptr(fieldIndex);
    }

    int Get_MoistField_Size (const int&  ) override
    {
        return m_moist_engine[0]->MoistVar_Size();
    }

    int Get_Field_Moist_Size () override
    {
        return m_moist_engine[0]->StateVar_Moist_Size();
    }

    int Get_Field_Moist_NumConc_Size () override
    {
        return m_moist_engine[0]->StateVar_Moist_NumConc_Size();
    }

    int Get_Field_NonMoist_Size () override
    {
        return m_moist_engine[0]->StateVar_NonMoist_Size();
    }

    void Get_MoistField_Restart_Vars (const int a_lev,
                                  const SolverSettings& a_solver_config,
                                  std::vector<int>& a_field_indices,
                                  std::vector<std::string>& a_names   ) const override
    {
        m_moist_engine[a_lev]->MoistVar_Restart_Vars(a_solver_config, a_field_indices, a_names);
    }

    virtual void ListPlotVarNames (amrex::Vector<std::string>& a_name_list) const override
    {
        m_moist_engine[0]->ListPlotVarNames(a_name_list);
    }

    virtual void FillPlotVar (const std::string& a_name,
                             amrex::MultiFab& a_mf,
                             const int a_lev) const override
    {
        m_moist_engine[a_lev]->FillPlotVar(a_name, a_mf);
    }

    virtual void Set_min_spacing (const int a_lev,
                            const amrex::Real min_vert_spacing) const override
    {
        m_moist_engine[a_lev]->Set_min_spacing(min_vert_spacing);
    }

    virtual void Set_Cell_Mask (const int a_lev,
                            amrex::iMultiFab* land_flag) const override
    {
        m_moist_engine[a_lev]->Set_Cell_Mask(land_flag);
    }

    SfcPrecipAccumFields
    Get_SurfPrecipTallyPtrs (const int& lev) const override
    {
        return m_moist_engine[lev]->Get_SurfPrecipTallyPtrs(lev);
    }

    const SettlingFlux* Get_Settling_Flux (const int& lev) const override
    {
        return m_moist_engine[lev]->Settling_Flux();
    }

    void Set_Settling_Inflow (const int& lev, const amrex::MultiFab* inflow) override
    {
        m_moist_engine[lev]->Set_Settling_Inflow(inflow);
    }

protected:

    template<class MoistModelImpl>
    void installModel ()
    {
        for (int lev(0); lev<m_moist_engine.size(); ++lev) {
            m_moist_engine[lev] = std::make_unique<MoistModelImpl>();
        }
    }

private:
    amrex::Vector<std::unique_ptr<NoMoistModel>> m_moist_engine;
};
#endif
