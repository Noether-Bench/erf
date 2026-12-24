#ifndef ATMSIM_SHOC_PREPROCESS_H_
#define ATMSIM_SHOC_PREPROCESS_H_

#include "AtmSim_ClosureColumnData.H"

#include <AMReX_MFIter.H>

class ShocColumnFiller
{
public:
    static void load_column_inputs (ShocColumnFields& col,
                              const amrex::MFIter& mfi,
                              const amrex::MultiFab& cons,
                              const amrex::MultiFab& xvel,
                              const amrex::MultiFab& yvel,
                              const amrex::MultiFab& zvel,
                              const amrex::MultiFab* heat_flux_zface,
                              const amrex::MultiFab* vap_flux3,
                              const amrex::MultiFab* stress13_mf,
                              const amrex::MultiFab* stress23_mf,
                              const amrex::MultiFab& z_phys_nd,
                              const amrex::Geometry& geom,
                              const MoistureSlots& humid_indices);
};

#endif
