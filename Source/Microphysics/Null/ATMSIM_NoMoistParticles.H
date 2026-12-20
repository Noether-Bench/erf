
#ifndef ATMSIM_NOMOISTPARTICLES_H
#define ATMSIM_NOMOISTPARTICLES_H


#include <AMReX_AmrParGDB.H>
#include "AtmSim_IndexMap.H"
#include "ATMSIM_NoMoistModel.H"

class ATMSIMPC;

class NoMoistParticles : public NoMoistModel {

public:

    NoMoistParticles () {}

    virtual ~NoMoistParticles () = default;

    virtual
    void InitParticles ( const int, std::unique_ptr<amrex::MultiFab>& ) { }

    virtual
    void ReloadParticles ( amrex::ParGDBBase*, const std::string& ) { }

    virtual ATMSIMPC* getParticleStore ()
    {
        return nullptr;
    }

    virtual const std::string& getName () const
    {
        return m_name;
    }

    virtual void FinishSetup (const int&,
                             amrex::MultiFab&,
                             const amrex::Vector<std::unique_ptr<amrex::MultiFab>>&  ) {}

    virtual void CoarsenMicroFields (const int  ) {}

    virtual void ClearLevel (const int  ) {}

    virtual void WriteStepOutputs (const int&,
                              const amrex::Real&,
                              const amrex::Vector<std::unique_ptr<amrex::MultiFab>>&,
                              const int  ) {}

    virtual bool Field_Is_Diagnostic (int  ) const { return false; }

    virtual void Refresh_Diagnostic_Fields (amrex::MultiFab&, const amrex::MultiFab&) {}

    void Advance ( const amrex::Real&, const SolverSettings& ) override
    {
        amrex::Abort("Do not use this advance() for Lagrangian microphysics.");
    }

    void SetActiveLevel (const int&) override {}
    void PrepareMoistLevel (const int, const amrex::MultiFab&) override {}
    int diagnosticsPeriod () const override { return 0; }

    virtual void
    Advance (const amrex::Real&,
             const int&,
             const amrex::Real&,
             amrex::Vector<amrex::Vector<amrex::MultiFab>>&,
             const amrex::Vector<std::unique_ptr<amrex::MultiFab>>&,
             const amrex::GpuArray<ATMSIM_BC, AMREX_SPACEDIM*2>& ) { }

protected:

private:
    const std::string m_name = "null";
};

#endif
