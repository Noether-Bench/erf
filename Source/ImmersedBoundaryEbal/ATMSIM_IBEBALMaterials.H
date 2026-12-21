#ifndef ATMSIM_IBEBAL_MATERIALS_H
#define ATMSIM_IBEBAL_MATERIALS_H

#include <AMReX_REAL.H>
#include <AMReX_Vector.H>
#include <string>

struct IbEbalMaterial
{
    int         material_key      = 0;
    amrex::Real shortwave_refl      = 0.3;
    amrex::Real emit_factor  = 0.9;
    amrex::Real conduct_coef     = 1.0;
    amrex::Real vol_heat_cap      = 1.6e6;
    amrex::Real slab_depth   = 0.3;
    char        name[64]    = "uniform";
};

amrex::Vector<IbEbalMaterial> read_ibebal_materials (const std::string& file);

#endif
