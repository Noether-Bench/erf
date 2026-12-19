#ifndef ATMSIM_TIMESTEP_UTILS_H_
#define ATMSIM_TIMESTEP_UTILS_H_

#include <AtmSim_Constants.H>
#include <ATMSIM_TerrainGeometry.H>
#include <AMReX.H>
#include <AMReX_REAL.H>
#include <AMReX_Array.H>
#include <AMReX_Array4.H>
#include <AMReX_Algorithm.H>
#include <AMReX_Math.H>
#include <cmath>

struct CellRateGrid
{
    amrex::Array4<const amrex::Real> z_node_heights;
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dxinv;
    int nxc;
    int nyc;
};

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
Acoustic_Cell_Rate (const int i, const int j, const int k,
                            const amrex::Real c,
                            const amrex::Real u,
                            const amrex::Real v,
                            const amrex::Real w,
                            const amrex::Real mf_x,
                            const amrex::Real mf_y,
                            const CellRateGrid& grid,
                            const bool l_terrain_active,
                            const bool l_implicit_inner_step)
{
    amrex::Real h_xi  = zero;
    amrex::Real h_eta = zero;
    amrex::Real idz   = grid.dxinv[2];

    const amrex::Real idx = mf_x * grid.dxinv[0];
    const amrex::Real idy = mf_y * grid.dxinv[1];

    if (l_terrain_active) {
        h_xi  =   Evaluate_Metric_xi_AtCellCenter(i,j,k,grid.dxinv,grid.z_node_heights);
        h_eta =  Evaluate_Metric_eta_AtCellCenter(i,j,k,grid.dxinv,grid.z_node_heights);
        idz  /= Evaluate_Metric_zeta_AtCellCenter(i,j,k,grid.dxinv,grid.z_node_heights);
    }

    const amrex::Real abs_x_vel = amrex::Math::abs(u);
    const amrex::Real abs_y_vel = amrex::Math::abs(v);
    const amrex::Real abs_z_vel = amrex::Math::abs(w);

    amrex::Real inv_dt = -sentinel_large_value;

    if (l_implicit_inner_step) {
        const amrex::Real x_acoustic_rate = third * c * idx;
        const amrex::Real y_acoustic_rate = third * c * idy;
        if ((grid.nxc > 1) && (grid.nyc == 1)) {
            inv_dt = abs_x_vel*idx + x_acoustic_rate
                   + abs_z_vel*idz;
        } else if ((grid.nyc > 1) && (grid.nxc == 1)) {
            inv_dt = abs_y_vel*idy + y_acoustic_rate
                   + abs_z_vel*idz;
        } else {
            inv_dt = abs_x_vel*idx + x_acoustic_rate
                   + abs_y_vel*idy + y_acoustic_rate
                   + abs_z_vel*idz;
        }

    } else {
        const amrex::Real x_acoustic_rate = c * amrex::Math::abs(mf_x * (grid.dxinv[0] + idz * h_xi ));
        const amrex::Real y_acoustic_rate = c * amrex::Math::abs(mf_y * (grid.dxinv[1] + idz * h_eta));
        const amrex::Real z_acoustic_rate = c * amrex::Math::abs(idz);
        if (grid.nxc > 1 && grid.nyc > 1) {
            inv_dt = abs_x_vel*idx + x_acoustic_rate
                   + abs_y_vel*idy + y_acoustic_rate
                   + abs_z_vel*idz      + z_acoustic_rate;
        } else if (grid.nxc > 1) {
            inv_dt = abs_x_vel*idx + x_acoustic_rate
                   + abs_z_vel*idz      + z_acoustic_rate;
        } else if (grid.nyc > 1) {
            inv_dt = abs_y_vel*idy + y_acoustic_rate
                   + abs_z_vel*idz      + z_acoustic_rate;
        } else {
            inv_dt = abs_z_vel*idz + z_acoustic_rate;
        }
    }

    return inv_dt;
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
Advect_Cell_Rate (const int i, const int j, const int k,
                         const amrex::Real u,
                         const amrex::Real v,
                         const amrex::Real w,
                         const amrex::Real mf_x,
                         const amrex::Real mf_y,
                         const CellRateGrid& grid,
                         const bool l_terrain_active)
{
    amrex::Real idz = grid.dxinv[2];
    if (l_terrain_active) {
        idz /= Evaluate_Metric_zeta_AtCellCenter(i,j,k,grid.dxinv,grid.z_node_heights);
    }

    const amrex::Real idx = (grid.nxc > 1) ? mf_x*grid.dxinv[0] : zero;
    const amrex::Real idy = (grid.nyc > 1) ? mf_y*grid.dxinv[1] : zero;

    return ( amrex::Math::abs(u)*idx
           + amrex::Math::abs(v)*idy
           + amrex::Math::abs(w)*idz );
}

#endif
