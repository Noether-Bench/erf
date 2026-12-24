#ifndef ATMSIM_PERTURBATION_WIND_H_
#define ATMSIM_PERTURBATION_WIND_H_

#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AtmSim_NumConst.H>

struct WindSampleResult {
    amrex::Real u = zero;
    amrex::Real v = zero;
    bool complete = false;
};

WindSampleResult sample_plane_wind (
    const amrex::Box& region, int k, bool w_staggered,
    const amrex::Geometry& geom, const amrex::MultiFab& state,
    const amrex::MultiFab& xvel, const amrex::MultiFab& yvel);

WindSampleResult sample_height_wind (
    const amrex::Box& region, amrex::Real altitude_above_ground,
    const amrex::Geometry& geom, const amrex::MultiFab& state,
    const amrex::MultiFab& xvel, const amrex::MultiFab& yvel,
    const amrex::MultiFab* z_cc_field, const amrex::MultiFab* z_node_heights);

#endif
