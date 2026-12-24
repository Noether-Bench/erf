#ifndef ATMSIM_TERRAINSURFACESLAB_H_
#define ATMSIM_TERRAINSURFACESLAB_H_

#include <AMReX_BoxArray.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>

class ProblemSetup;


amrex::BoxArray lowest_node_layer (const amrex::BoxArray& ba, const amrex::Geometry& geom);

void fill_surface_slab_values (amrex::MultiFab& zs, const amrex::Geometry& geom,
                                ProblemSetup& prob, double time);

#endif
