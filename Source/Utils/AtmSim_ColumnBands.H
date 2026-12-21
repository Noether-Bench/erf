#ifndef ATMSIM_COLUMNBANDS_H_
#define ATMSIM_COLUMNBANDS_H_

#include <AMReX_BoxArray.H>
#include <AMReX_Geometry.H>
#include <AMReX_IntVect.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Vector.H>


amrex::Vector<int> z_band_lower_bounds (const amrex::BoxArray& ba);

void fill_sub_band_cells (amrex::MultiFab& mf, int icomp, int ncomp, int band_k_lo,
                      const amrex::IntVect& lateral_halo_width, const amrex::Geometry& geom);

#endif
