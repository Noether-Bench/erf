#ifndef ATMSIM_SOIL_RELAX_LAND_FIELDS_H_
#define ATMSIM_SOIL_RELAX_LAND_FIELDS_H_

#include <string>

#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>

#include <AtmSim_LandSurface.H>
#include <ATMSIM_EBALTurbulentFlux.H>

namespace soil_relax_land {

inline const amrex::MultiFab* field (LandModelHost& lsm, int lev, const char* sampled_var_name)
{
    std::string varname(sampled_var_name);
    const int landsurf_field_idx = lsm.Get_FieldIndex(lev, varname);
    return (landsurf_field_idx >= 0) ? lsm.Get_Field_Ptr(lev, landsurf_field_idx) : nullptr;
}

inline bool has_land_field (LandModelHost& lsm, int lev, const char* sampled_var_name)
{
    return field(lsm, lev, sampled_var_name) != nullptr;
}

inline void copy_or_default (
    amrex::MultiFab* ebal_mf,
    LandModelHost& lsm,
    int lev,
    const char* sampled_var_name,
    amrex::Real default_fill,
    amrex::Real scale = 1.0,
    const char* extra_field_name = nullptr)
{
    if (ebal_mf == nullptr) {
        return;
    }
    const amrex::MultiFab* f = field(lsm, lev, sampled_var_name);
    const amrex::MultiFab* extra_field = (extra_field_name != nullptr)
                                     ? field(lsm, lev, extra_field_name) : nullptr;
    fill_ebal_field_from_land(*ebal_mf, f, default_fill, scale, extra_field);
}

constexpr const char* albedo_field_name = "shortwave_refl";

}

#endif
