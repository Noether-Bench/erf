#ifndef ATMSIM_NULLCITYCANOPY_H
#define ATMSIM_NULLCITYCANOPY_H

#include <memory>
#include <string>

#include <AMReX_Geometry.H>
#include <AMReX_MultiFabUtil.H>

#include <AtmSim_StateData.H>

class NullCityCanopy {

public:

    NullCityCanopy () = default;

    virtual ~NullCityCanopy () = default;

    virtual void Define (SolverSettings&  ) { }

    virtual void Init (const amrex::MultiFab&  ,
                       const amrex::MultiFab&  ,
                       const amrex::MultiFab&  ,
                       const amrex::Geometry&  ,
                       const amrex::Real&  ,
                       const amrex::MultiFab&  ,
                       const amrex::iMultiFab&  ,
                       const amrex::MultiFab&  ) { }

    virtual void Advance (const amrex::Real&  ,
                          const amrex::Real&  ,
                          const amrex::Real&  ,
                          const amrex::Geometry&  ,
                          const amrex::MultiFab*  ,
                          amrex::MultiFab&  ,
                          const amrex::Real&  ) { }

    virtual void Update_CityCanopy_Vars (amrex::MultiFab&  ,
                                    amrex::MultiFab&  ,
                                    amrex::MultiFab&  ) { }

    virtual void Refresh_Cons_Fields (amrex::MultiFab&  ) { }

    virtual amrex::MultiFab* CityCanopy_Field_Ptr (const int&  ) { return nullptr; }

    virtual amrex::MultiFab* CityCanopy_Surface_Flux_Ptr (const int&  ) { return nullptr; }

    virtual amrex::Geometry CityCanopy_Geom () { return m_city_canopy_geom; }

    virtual int CityCanopy_Field_Count () { return m_field_count; }

    virtual std::string CityCanopy_FieldName (const int&  ) { return varname; }

    virtual int CityCanopy_FieldIndex (const std::string&  ) { return -1; }

    virtual void set_surface_flux_inputs (const amrex::Real&  ) { }

    virtual void load_terrain_inputs (
        const amrex::Vector<std::unique_ptr<amrex::MultiFab>>&  ,
        const amrex::Vector<std::unique_ptr<amrex::iMultiFab>>&  ,
        const amrex::Vector<std::unique_ptr<amrex::iMultiFab>>&  ,
        const amrex::Vector<std::unique_ptr<amrex::MultiFab>>&  ,
        amrex::MultiFab*  , amrex::MultiFab*  ) { }

    virtual void SaveSnapshot (const int&  , const std::string&  ) const { }

    virtual void RestoreSnapshot (const int&  , const std::string&  ) { }

private:
    int m_field_count = 1;
    amrex::Geometry m_city_canopy_geom;
    std::string varname = " ";
};

#endif
