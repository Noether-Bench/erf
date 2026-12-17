#ifndef ATMSIM_LENGTH_SCALE_CELL_SIZE_H_
#define ATMSIM_LENGTH_SCALE_CELL_SIZE_H_

#include <AMReX_Array.H>
#include <AMReX_Box.H>
#include <AMReX_Geometry.H>
#include <AMReX_REAL.H>

inline amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>
CellSpacingArray (const amrex::Geometry& geom)
{
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx = geom.CellSizeArray();
    const amrex::Box& domain = geom.Domain();
    const int nx = domain.length(0);
    const int ny = domain.length(1);
    if (ny == 1 && nx > 1) {
        dx[1] = dx[0];
    } else if (nx == 1 && ny > 1) {
        dx[0] = dx[1];
    }
    return dx;
}

inline amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>
GridInvSpacing (const amrex::Geometry& geom)
{
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dxinv = geom.InvCellSizeArray();
    const amrex::Box& domain = geom.Domain();
    const int nx = domain.length(0);
    const int ny = domain.length(1);
    if (ny == 1 && nx > 1) {
        dxinv[1] = dxinv[0];
    } else if (nx == 1 && ny > 1) {
        dxinv[0] = dxinv[1];
    }
    return dxinv;
}

#endif
