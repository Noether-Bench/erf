#ifndef ATMSIM_SNAPSHOT2DFILL_H_
#define ATMSIM_SNAPSHOT2DFILL_H_

#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>


namespace plotfile_slab
{

void set_component_value (amrex::MultiFab& dst,
                                int dst_comp,
                                amrex::Real value);

void copy_component_from_level (amrex::MultiFab& dst,
                                 int dst_comp,
                                 const amrex::MultiFab& src,
                                 int source_k,
                                 int src_comp = 0);

void copy_component_or_value (amrex::MultiFab& dst,
                                          int dst_comp,
                                          const amrex::MultiFab* src,
                                          int source_k,
                                          amrex::Real no_data_value,
                                          int src_comp = 0);

void copy_land_surface_or_missing (amrex::MultiFab& dst,
                                                         int dst_comp,
                                                         const amrex::MultiFab* src,
                                                         int source_k,
                                                         amrex::Real no_data_value);

void copy_sensible_flux_or_missing (amrex::MultiFab& dst,
                                                     int dst_comp,
                                                     const amrex::MultiFab* src,
                                                     int source_k,
                                                     amrex::Real no_data_value);

void copy_latent_flux_or_missing (amrex::MultiFab& dst,
                                                   int dst_comp,
                                                   const amrex::MultiFab* src,
                                                   int source_k,
                                                   amrex::Real no_data_value);

}

#endif
