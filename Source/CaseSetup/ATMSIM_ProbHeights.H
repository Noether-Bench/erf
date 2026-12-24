#ifndef ATMSIM_PROB_HEIGHTS_H_
#define ATMSIM_PROB_HEIGHTS_H_


#include <AMReX_Array4.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

namespace atmsim_prob_heights {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
xface_height (int i, int j, int k, amrex::Array4<amrex::Real const> const& z_node_heights) noexcept
{
    return amrex::Real(0.25) * ( z_node_heights(i,j  ,k) + z_node_heights(i,j  ,k+1)
                               + z_node_heights(i,j+1,k) + z_node_heights(i,j+1,k+1) );
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
yface_height (int i, int j, int k, amrex::Array4<amrex::Real const> const& z_node_heights) noexcept
{
    return amrex::Real(0.25) * ( z_node_heights(i  ,j,k) + z_node_heights(i  ,j,k+1)
                               + z_node_heights(i+1,j,k) + z_node_heights(i+1,j,k+1) );
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
zface_height (int i, int j, int k, amrex::Array4<amrex::Real const> const& z_node_heights) noexcept
{
    return amrex::Real(0.25) * ( z_node_heights(i,j  ,k) + z_node_heights(i+1,j  ,k)
                               + z_node_heights(i,j+1,k) + z_node_heights(i+1,j+1,k) );
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
surface_height_cc (int i, int j, amrex::Array4<amrex::Real const> const& z_surface_node) noexcept
{
    return amrex::Real(0.25) * ( z_surface_node(i,j  ,0) + z_surface_node(i+1,j  ,0)
                               + z_surface_node(i,j+1,0) + z_surface_node(i+1,j+1,0) );
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
surface_height_xface (int i, int j, amrex::Array4<amrex::Real const> const& z_surface_node) noexcept
{
    return amrex::Real(0.5) * ( z_surface_node(i,j,0) + z_surface_node(i,j+1,0) );
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
surface_height_yface (int i, int j, amrex::Array4<amrex::Real const> const& z_surface_node) noexcept
{
    return amrex::Real(0.5) * ( z_surface_node(i,j,0) + z_surface_node(i+1,j,0) );
}

}

#endif
