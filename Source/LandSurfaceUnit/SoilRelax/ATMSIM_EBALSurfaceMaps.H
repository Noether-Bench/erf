#ifndef ATMSIM_EBAL_SURFACE_MAPS_H_
#define ATMSIM_EBAL_SURFACE_MAPS_H_

#include <AMReX_INT.H>
#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>


struct EBALSurfaceMaps
{
    const amrex::MultiFab* shortwave_refl = nullptr;
    const amrex::MultiFab* emit_factor = nullptr;
};

void ebal_apply_surface_map (amrex::MultiFab& field, const amrex::MultiFab& map, const char* what);

struct EBALSurfaceMapRange
{
    amrex::Long map_col_total = 0;
    amrex::Real value_min = 0;
    amrex::Real val_range_max = 0;
};

[[nodiscard]] EBALSurfaceMapRange ebal_surface_map_range (const amrex::MultiFab& map);

#endif
