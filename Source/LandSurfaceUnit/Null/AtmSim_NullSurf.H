#ifndef ATMSIM_NOLANDSURF_H
#define ATMSIM_NOLANDSURF_H

#include "AMReX_BCRec.H"
#include "AMReX_MultiFabUtil.H"
#include "AMReX_Geometry.H"
#include "AtmSim_StateData.H"
#include "ATMSIM_SurfaceRainfall.H"
#include "ATMSIM_MesoNestHierarchy.H"

enum class LandTransferMode {
    UntouchedInput,
    PreparedState
};

class NoLandSurf {

 public:
    NoLandSurf () {}

    virtual ~NoLandSurf () = default;

    virtual
    void
    Define (SolverSettings&  ) { }

    virtual
    void Init (const int&  ,
               const amrex::MultiFab&  ,
               const amrex::Geometry&  ,
               const amrex::Geometry&  ,
               amrex::Vector<amrex::BCRec>&  ,
               amrex::IntVect&  ,
               const amrex::Real&  ,
               amrex::Vector<amrex::Vector<std::string>>&  ) { }

    virtual void Init (const int& lev,
                       const amrex::MultiFab& state_working,
                       const amrex::MultiFab&  ,
                       const amrex::MultiFab&  ,
                       const amrex::Geometry& geom,
                       const amrex::Geometry& geom0,
                       amrex::Vector<amrex::BCRec>& domain_bc_records,
                       amrex::IntVect& refRatio, const amrex::Real& advance_timestep,
                       std::unique_ptr<amrex::MultiFab>&  ,
                       amrex::Vector<amrex::Vector<std::string>>& init_data_paths)
    {
        Init(lev, state_working, geom, geom0,
             domain_bc_records, refRatio, advance_timestep,
             init_data_paths);
    }

    virtual
    void
    Advance (const double&  ) { }

    virtual void Advance (const amrex::Real&, const amrex::Real&, const amrex::Real&) { }

    virtual
    void
    Advance_Coupled (const int&  ,
                        amrex::MultiFab&  ,
                        amrex::MultiFab&  ,
                        amrex::MultiFab&  ,
                        amrex::MultiFab*  ,
                        amrex::MultiFab*  ,
                        const SfcPrecipAccumFields&  ,
                        const amrex::Real&  ,
                        const amrex::Real&  ,
                        const int&  ,
                        const bool  ,
                        amrex::MultiFab*  ) { }

    virtual
    void
    Write_Land_Plotfile (const int&  ) { }

    virtual
    void
    Refresh_Micro_Vars (amrex::MultiFab&  ) { }
    virtual void Update_Land_Vars (amrex::MultiFab&, amrex::MultiFab&, amrex::MultiFab&) { }
    virtual void Import_Cons_To_Surface (const amrex::MultiFab&, const amrex::MultiFab&, const amrex::MultiFab&) { }
    virtual void Export_Surface_To_Cons (amrex::MultiFab&) { }

    virtual
    void
    Refresh_Cons_Fields (amrex::MultiFab&  ) { }
    virtual void load_precip_input (const amrex::MultiFab*) { }
    virtual void load_terrain_inputs (const amrex::Vector<std::unique_ptr<amrex::MultiFab>>&,
                                     const amrex::Vector<std::unique_ptr<amrex::iMultiFab>>&) { }
    virtual int Lsm_ModelKind () { return 0; }
    virtual void SaveSnapshot (const int&, const std::string&) const { }
    virtual void RestoreSnapshot (const int&, const std::string&) { }

    virtual
    void
    Import_State_to_Micro (const amrex::MultiFab&  ) { }

    virtual
    void
    Transfer_Micro_to_State (amrex::MultiFab&  ) { }

    virtual
    amrex::MultiFab*
    Land_Data_Ptr (const int&   ) { return nullptr; }

    virtual
    amrex::MultiFab*
    Land_Flux_Ptr (const int&   ) { return nullptr; }

    virtual
    amrex::Geometry
    Land_Geom ( ) { return m_land_geom; }

    virtual
    int
    Land_Data_Size () { return NoLandSurf::m_land_size; }

    virtual
    int
    Land_Flux_Size () { return NoLandSurf::m_land_size; }

    virtual
    std::string
    Land_DataName (const int&  ) { return dataname; }

    virtual
    std::string
    Land_FluxName (const int&  ) { return flux_field_name; }

    virtual
    int
    Land_DataIndex (const std::string&  ) { return (-1); }

    virtual
    int
    Land_FluxIndex (const std::string&  ) { return (-1); }

    virtual
    std::unordered_map<std::string, std::string>&
    Land_MESOInputNames () { return mesoinput_map; }

    virtual
    void
    Land_Set_Base_Data_Ptr (const int&  ,
                           amrex::MultiFab*  )
    {}

    virtual
    void
    Land_Set_Base_Flux_Ptr (const int&  ,
                           amrex::MultiFab*  )
    {}

    virtual
    void
    Land_Set_Donor_Data_Ptr (const int&  ,
                             amrex::MultiFab*  )
    {}

    virtual
    void
    Land_Set_Donor_Flux_Ptr (const int&  ,
                             amrex::MultiFab*  )
    {}

    virtual
    int
    Land_Unmapped_Size () { return 0; }

    virtual
    amrex::MultiFab*
    Land_Unmapped_Ptr (const int&  ) { return nullptr; }

    virtual
    void
    Land_Set_Donor_Unmapped_Ptr (const int&  ,
                                  amrex::MultiFab*  )
    {}

    virtual
    int
    Land_Surface_State_Size () { return 0; }

    virtual
    amrex::MultiFab*
    Land_Surface_State_Ptr (const int&  ) { return nullptr; }

    virtual
    void
    Land_Set_Donor_Surface_State_Ptr (const int&  ,
                                      amrex::MultiFab*  )
    {}

    virtual
    bool
    Land_Has_Atmos_State () { return true; }

    virtual
    void
    Land_Set_Donor_Has_Atmos_State (bool  ) {}

    virtual
    amrex::Geometry
    Land_Atmos_Geom () { return m_land_geom; }

    virtual
    void
    Land_Interpolate_From_Donor (const amrex::Geometry&  ,
                                 const amrex::Geometry&  ,
                                 const amrex::IntVect&  ,
                                 LandTransferMode  )
    {}

    virtual
    void
    Land_Regrid_Level (const int&  ,
                      const amrex::MultiFab&  ,
                      const amrex::MultiFab&  ,
                      const amrex::MultiFab&  ,
                      const amrex::Geometry&  ,
                      const amrex::Geometry&  ,
                      amrex::Vector<amrex::BCRec>&  ,
                      amrex::IntVect&  ,
                      const amrex::Real&  ,
                      std::unique_ptr<amrex::MultiFab>&  ,
                      amrex::Vector<amrex::Vector<std::string>>&  ,
                      const amrex::Geometry&  ,
                      const amrex::Geometry&  ,
                      const amrex::IntVect&  ,
                      const bool  )
    {}

    virtual
    bool
    Get_State_Updated () { return false; }

    [[nodiscard]] virtual
    bool
    uses_private_ground_driver () const { return false; }

    virtual
    int
    Get_Land_Step () const { return 0; }

    virtual
    void
    Set_Land_Step (int  ) { }

    virtual
    void
    Write_Land_Restart (const std::string&  ) const { }

    virtual
    void
    Read_Land_Restart (const std::string&  ) { }

    virtual
    void
    Read_Land_Restart (const std::string& dir, const amrex::Vector<int>&  )
    {
        Read_Land_Restart(dir);
    }

    virtual
    std::vector<atmsim_meso_nest::LandRestartEntry>
    Get_Land_Restart_Records () const { return {}; }

    virtual
    void
    Set_MESO_Nest_Hierarchy (const atmsim_meso_nest::MesoNestHierarchy*  ) { }

 private:
    int m_land_size = 0;
    amrex::Geometry m_land_geom;
    std::string dataname = " ";
    std::string flux_field_name = " ";

    std::unordered_map<std::string,std::string> mesoinput_map;
};
#endif
