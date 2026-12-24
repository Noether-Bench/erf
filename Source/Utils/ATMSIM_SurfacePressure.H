#ifndef ATMSIM_SURFACE_PRESSURE_H_
#define ATMSIM_SURFACE_PRESSURE_H_

#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>


void fill_ground_pressure (amrex::MultiFab& dst, int dcomp,
                            const amrex::MultiFab& cons,
                            const amrex::MultiFab* z_node_heights,
                            const amrex::MultiFab* z_surface_node,
                            bool moisture_flag, amrex::Real dz, int klo);

#endif
