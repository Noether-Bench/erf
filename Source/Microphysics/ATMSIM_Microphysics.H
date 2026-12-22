
#ifndef ATMSIM_MICROPHYSICS_H
#define ATMSIM_MICROPHYSICS_H

#include <vector>
#include <string>
#include <AMReX_MultiFab.H>
#include <AMReX_iMultiFab.H>
#include "AtmSim_StateData.H"
#include "AtmSim_IndexMap.H"
#include "ATMSIM_SurfaceRainfall.H"
#include "ATMSIM_SettlingFlux.H"

class Microphysics {

public:

    Microphysics () { }

    virtual void Define (const int&, SolverSettings&) = 0;

    virtual void Init (const int&,
                       const amrex::MultiFab&,
                       const amrex::BoxArray&,
                       const amrex::Geometry&,
                       const amrex::Real&,
                       std::unique_ptr<amrex::MultiFab>&,
                       std::unique_ptr<amrex::MultiFab>&) = 0;

    virtual void FinishSetup (const int&,
                             amrex::MultiFab&,
                             const amrex::Vector<std::unique_ptr<amrex::MultiFab>>& ) = 0;

    virtual void ClearLevel (const int  ) { }

    virtual ~Microphysics () = default;

    virtual void Advance (const int&,
                          const amrex::Real&,
                          const int&,
                          const amrex::Real&,
                          const SolverSettings&,
                          amrex::Vector<amrex::Vector<amrex::MultiFab>>&,
                          const amrex::Vector<std::unique_ptr<amrex::MultiFab>>&,
                          const amrex::GpuArray<ATMSIM_BC, AMREX_SPACEDIM*2>& ) = 0;

    virtual void Sync_Micro_Fields_Lev (const int&, amrex::MultiFab&,
                                        const amrex::MultiFab* background_state = nullptr) = 0;

    virtual void Sync_Grid_State_Lev (const int&, amrex::MultiFab&, const amrex::MultiFab&) = 0;

    virtual void Sync_Diagnostic_Field_Lev (const int&, amrex::MultiFab&, const amrex::MultiFab&) {}

    virtual void CoarsenMicroFields (const int  ) { }

    virtual void WriteStepOutputs (const int&  ,
                              const amrex::Real&  ,
                              const amrex::Vector<std::unique_ptr<amrex::MultiFab>>&  ,
                              const int  ) { }

    virtual SfcPrecipAccumFields
    Get_SurfPrecipTallyPtrs (const int&) const
    {
        return {};
    }

    virtual const SettlingFlux* Get_Settling_Flux (const int&  ) const { return nullptr; }

    virtual void Set_Settling_Inflow (const int&  , const amrex::MultiFab*  ) { }

    virtual amrex::MultiFab* Get_MoistField_Ptr (const int&, const int&) = 0;

    virtual int Get_MoistField_Size (const int&) = 0;

    virtual int Get_Field_Moist_Size () = 0;

    virtual int Get_Field_Moist_NumConc_Size () = 0;

    virtual int Get_Field_NonMoist_Size () = 0;

    virtual bool Field_Is_Diagnostic (int  ) const { return false; }

    inline int Get_Total_Comp_Count ()
    {
        return Get_Field_Moist_Size() + Get_Field_NonMoist_Size();
    }

    virtual void Get_MoistField_Restart_Vars (int,
                                          const SolverSettings&,
                                          std::vector<int>&,
                                          std::vector<std::string>& ) const = 0;

    virtual void ListPlotVarNames (amrex::Vector<std::string>& a_name_list) const = 0;

    virtual void FillPlotVar (const std::string& a_name,
                             amrex::MultiFab& a_mf,
                             const int a_lev) const = 0;

    virtual void Set_min_spacing (const int lev,
                            const amrex::Real min_vert_spacing) const = 0;

    virtual void Set_Cell_Mask (const int lev,
                            amrex::iMultiFab* land_flag) const = 0;

    static MicroFrameType moistureModelClass (const MoistureScheme a_moist_model_kind)
    {
        if (    (a_moist_model_kind == MoistureScheme::SAM)
             || (a_moist_model_kind == MoistureScheme::BULK_NoIce)
             || (a_moist_model_kind == MoistureScheme::BULK_NoPrecip_NoIce)
             || (a_moist_model_kind == MoistureScheme::TwoMomentMoist)
             || (a_moist_model_kind == MoistureScheme::TwoMomentNoIce)
             || (a_moist_model_kind == MoistureScheme::SNGLMOM6)
             || (a_moist_model_kind == MoistureScheme::DBLMOM6)
             || (a_moist_model_kind == MoistureScheme::WarmRain)
             || (a_moist_model_kind == MoistureScheme::WarmCloud)
             || (a_moist_model_kind == MoistureScheme::SaturationAdjust)
             || (a_moist_model_kind == MoistureScheme::MoistVaporOnly)
             || (a_moist_model_kind == MoistureScheme::SBM)
             || (a_moist_model_kind == MoistureScheme::None) ) {
            return MicroFrameType::GridBased;
        } else if ( (a_moist_model_kind == MoistureScheme::LagrangianDroplets) ) {
            return MicroFrameType::Lagrangian;
        } else {
            amrex::Abort("Dont know this moist_physics_kind!") ;
            return MicroFrameType::Unassigned;
        }
    }
private:

};
#endif
