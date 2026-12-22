
#ifndef ATMSIM_PARTICLEMICROPHYSICS_H
#define ATMSIM_PARTICLEMICROPHYSICS_H


#include <utility>
#include <string>

#include "ATMSIM_NoMoistParticles.H"
#include "ATMSIM_DropletMoist.H"
#include "ATMSIM_Microphysics.H"

class ATMSIMPC;

class ParticleMicrophysics : public Microphysics {

public:

    ParticleMicrophysics () { }

    ~ParticleMicrophysics () = default;

    ParticleMicrophysics (const int&  ,
                            const MoistureScheme& a_moisture_kind   )
    {
        AMREX_ASSERT( Microphysics::moistureModelClass(a_moisture_kind) == MicroFrameType::Lagrangian );
        if (a_moisture_kind == MoistureScheme::LagrangianDroplets) {
            installModel<DropletMoist>();
            amrex::Print() << "Super-Droplets humidity_in model!\n";
        } else {
            amrex::Abort("Unknown Lagrangian humidity_in model!") ;
        }
    }

    void Define (const int& lev,
                 SolverSettings& sc  ) override
    {
        if (lev > 0) return;
        m_moist_engine->Define(sc);
    }

    void Init (const int& lev,
               const amrex::MultiFab& state_working,
               const amrex::BoxArray& grids,
               const amrex::Geometry& geom,
               const amrex::Real& advance_timestep,
               std::unique_ptr<amrex::MultiFab>& z_phys_nd,
               std::unique_ptr<amrex::MultiFab>& jacobian_cc  ) override
    {
        if (lev == 0) {
            m_moist_engine->Init(state_working, grids, geom, advance_timestep,
                                z_phys_nd, jacobian_cc);
        } else {
            m_moist_engine->PrepareMoistLevel(lev, state_working);
        }
    }

    void FinishSetup (const int& lev,
                     amrex::MultiFab& state_working,
                     const amrex::Vector<std::unique_ptr<amrex::MultiFab>>& z_phys_nd  ) override
    {
        m_moist_engine->SetActiveLevel(lev);
        m_moist_engine->FinishSetup( lev, state_working, z_phys_nd );
    }

    void Advance (const int& lev,
                  const amrex::Real& advance_timestep,
                  const int& iter,
                  const amrex::Real& time,
                  const SolverSettings&  ,
                  amrex::Vector<amrex::Vector<amrex::MultiFab>>& a_state_by_level,
                  const amrex::Vector<std::unique_ptr<amrex::MultiFab>>& a_z ,
                  const amrex::GpuArray<ATMSIM_BC, AMREX_SPACEDIM*2>& a_domain_bc_kinds ) override
    {
        m_moist_engine->SetActiveLevel(lev);
        m_moist_engine->Advance(advance_timestep, iter, time, a_state_by_level, a_z, a_domain_bc_kinds);
    }

    void Sync_Micro_Fields_Lev (const int& lev,
                                amrex::MultiFab& state_working,
                                const amrex::MultiFab* background_state = nullptr) override
    {
        m_moist_engine->SetActiveLevel(lev);
        m_moist_engine->Refresh_Micro_Vars(state_working, background_state);
    }

    void Sync_Grid_State_Lev (const int& lev,
                                amrex::MultiFab& state_working,
                                const amrex::MultiFab& z_phys_nd  ) override
    {
        m_moist_engine->SetActiveLevel(lev);
        m_moist_engine->Refresh_Cons_Fields(state_working, z_phys_nd);
    }

    void CoarsenMicroFields (const int finest_level) override
    {
        m_moist_engine->CoarsenMicroFields(finest_level);
    }

    void ClearLevel (const int lev) override
    {
        m_moist_engine->ClearLevel(lev);
    }

    void WriteStepOutputs (const int& step,
                      const amrex::Real& time,
                      const amrex::Vector<std::unique_ptr<amrex::MultiFab>>& z_phys_nd,
                      const int file_name_digits  ) override
    {
        m_moist_engine->WriteStepOutputs(step, time, z_phys_nd, file_name_digits);
    }

    void Sync_Diagnostic_Field_Lev (const int& lev, amrex::MultiFab& cons,
                                      const amrex::MultiFab& z) override
    {
        m_moist_engine->SetActiveLevel(lev);
        m_moist_engine->Refresh_Diagnostic_Fields(cons, z);
    }

    amrex::MultiFab* Get_MoistField_Ptr (const int& lev,
                                     const int& fieldIndex  ) override
    {
        m_moist_engine->SetActiveLevel(lev);
        return m_moist_engine->MoistVar_Ptr(fieldIndex);
    }

    int Get_MoistField_Size (const int&    ) override
    {
        return m_moist_engine->MoistVar_Size();
    }

    int Get_Field_Moist_Size () override
    {
        return m_moist_engine->StateVar_Moist_Size();
    }

    int Get_Field_Moist_NumConc_Size () override
    {
        return m_moist_engine->StateVar_Moist_NumConc_Size();
    }

    int Get_Field_NonMoist_Size () override
    {
        return m_moist_engine->StateVar_NonMoist_Size();
    }

    bool Field_Is_Diagnostic (int q) const override
    {
        return m_moist_engine->Field_Is_Diagnostic(q);
    }

    SfcPrecipAccumFields
    Get_SurfPrecipTallyPtrs (const int& lev) const override
    {
        return m_moist_engine->Get_SurfPrecipTallyPtrs(lev);
    }

    inline void seedParticles ( const int a_lev,
                                std::unique_ptr<amrex::MultiFab>& z_phys_nd   )
    {
        m_moist_engine->InitParticles(a_lev, z_phys_nd);
    }

    inline void reloadParticles ( amrex::ParGDBBase* a_gdb, const std::string& a_restart_path)
    {
        m_moist_engine->ReloadParticles(a_gdb, a_restart_path);
    }

    inline ATMSIMPC* getParticleStore () const
    {
        return m_moist_engine->getParticleStore();
    }

    inline const std::string& getName () const
    {
        return m_moist_engine->getName();
    }

    void Get_MoistField_Restart_Vars ( const int  ,
                                   const SolverSettings& a_solver_config,
                                   std::vector<int>& a_field_indices,
                                   std::vector<std::string>& a_names   ) const override
    {
        m_moist_engine->MoistVar_Restart_Vars( a_solver_config, a_field_indices, a_names );
    }

    virtual void ListPlotVarNames (amrex::Vector<std::string>& a_name_list) const override
    {
        m_moist_engine->ListPlotVarNames(a_name_list);
    }

    virtual void FillPlotVar (const std::string& a_name,
                             amrex::MultiFab& a_mf,
                             const int a_lev) const override
    {
        m_moist_engine->SetActiveLevel(a_lev);
        m_moist_engine->FillPlotVar(a_name, a_mf, a_lev);
    }

    inline int diagnosticsPeriod () const
    {
        return m_moist_engine->diagnosticsPeriod();
    }

    virtual void Set_min_spacing (const int  ,
                            const amrex::Real min_vert_spacing) const override
    {
        m_moist_engine->Set_min_spacing(min_vert_spacing);
    }

    virtual void Set_Cell_Mask (const int  ,
                            amrex::iMultiFab* land_flag) const override
    {
        m_moist_engine->Set_Cell_Mask(land_flag);
    }

protected:

    template<class MoistModelImpl>
    void installModel ()
    {
        m_moist_engine = std::make_unique<MoistModelImpl>();
    }

    std::unique_ptr<NoMoistParticles> m_moist_engine;
};

#endif
