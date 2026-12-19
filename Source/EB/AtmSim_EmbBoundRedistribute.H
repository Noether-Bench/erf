#ifndef ATMSIM_EBRedistribute_H_
#define ATMSIM_EBRedistribute_H_

#include <AMReX.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Geometry.H>
#include <AMReX_BCRec.H>
#include <AMReX_MFIter.H>
#include <ATMSIM_EMBBOUND.H>

template <typename CutFactoryType>
void spread_excess_term (int ncomp,
                        const amrex::Geometry& geom,
                        amrex::MultiFab& result,
                        amrex::MultiFab& result_scratch,
                        amrex::MultiFab const& state,
                        CutFactoryType const& ebfact,
                        amrex::BCRec const* bc,
                        double dt,
                        int const igrid = -1);

#endif
