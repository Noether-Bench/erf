#ifndef ATMSIM_BOUNDARY_ADVECTION_H_
#define ATMSIM_BOUNDARY_ADVECTION_H_

#include "AMReX.H"
#include "AMReX_MultiFab.H"
#include "AMReX_BCRec.H"
#include "AMReX_YAFluxRegister.H"

#include "AtmSim_StateData.H"
#include "AtmSim_IndexMap.H"
#include "AtmSim_SurfaceFluxLayer.H"

void BoundaryAdvectionSrcForRho (const amrex::Box& bx,
                           const amrex::Array4<amrex::Real>& src,
                           const amrex::Array4<const amrex::Real>& x_momentum_arr,
                           const amrex::Array4<const amrex::Real>& y_momentum_arr,
                           const amrex::Array4<const amrex::Real>& omega,
                           const amrex::Array4<      amrex::Real>& mean_xmom,
                           const amrex::Array4<      amrex::Real>& mean_ymom,
                           const amrex::Array4<      amrex::Real>& mean_zmom,
                           const amrex::Array4<const int>& mask_arr,
                           const amrex::Array4<const amrex::EBCellFlag>& cell_flags_arr,
                           const amrex::Array4<const amrex::Real>& x_metric_arr,
                           const amrex::Array4<const amrex::Real>& y_metric_arr,
                           const amrex::Array4<const amrex::Real>& z_metric_arr,
                           const amrex::Array4<const amrex::Real>& face_cent_x_arr,
                           const amrex::Array4<const amrex::Real>& face_cent_y_arr,
                           const amrex::Array4<const amrex::Real>& face_cent_z_arr,
                           const amrex::Array4<const amrex::Real>& detJ,
                           const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
                           const amrex::Array4<const amrex::Real>& mf_scale_x,
                           const amrex::Array4<const amrex::Real>& mf_scale_y,
                           const amrex::Array4<const amrex::Real>& mf_u_yface,
                           const amrex::Array4<const amrex::Real>& mf_v_xface,
                           const amrex::GpuArray<const amrex::Array4<amrex::Real>, AMREX_SPACEDIM>& face_flux_arr,
                           const bool hold_density,
                           bool already_on_centroids);

void BoundaryAdvectionSrcForScalars (const amrex::Box& bx,
                               const int icomp, const int ncomp,
                               const amrex::Array4<const amrex::Real>& mean_xmom,
                               const amrex::Array4<const amrex::Real>& mean_ymom,
                               const amrex::Array4<const amrex::Real>& mean_zmom,
                               const amrex::Array4<const amrex::Real>& cell_primitives,
                               const amrex::Array4<amrex::Real>& src,
                               const amrex::Array4<const int>& mask_arr,
                               const amrex::Array4<const amrex::EBCellFlag>& cell_flags_arr,
                               const amrex::Array4<const amrex::Real>& x_metric_arr,
                               const amrex::Array4<const amrex::Real>& y_metric_arr,
                               const amrex::Array4<const amrex::Real>& z_metric_arr,
                               const amrex::Array4<const amrex::Real>& face_cent_x_arr,
                               const amrex::Array4<const amrex::Real>& face_cent_y_arr,
                               const amrex::Array4<const amrex::Real>& face_cent_z_arr,
                               const amrex::Array4<const amrex::Real>& vf_arr,
                               const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
                               const amrex::Array4<const amrex::Real>& mf_scale_x,
                               const amrex::Array4<const amrex::Real>& mf_scale_y,
                               const AdvectionMethod horiz_transport_kind, const AdvectionMethod vert_transport_kind,
                               const amrex::Real horiz_upwind_frac, const amrex::Real vert_upwind_frac,
                               const amrex::GpuArray<const amrex::Array4<amrex::Real>, AMREX_SPACEDIM>& face_flux_arr,
                               const amrex::Box& domain,
                               const amrex::BCRec* bc_host_ptr,
                               bool already_on_centroids);

#endif
