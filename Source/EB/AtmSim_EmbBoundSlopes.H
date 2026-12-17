#ifndef ATMSIM_EBSLOPES_H_
#define ATMSIM_EBSLOPES_H_

#include <AMReX_EBCellFlag.H>
#include <AMReX_EB_Slopes_K.H>
#include <AtmSim_IndexMap.H>

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
amrex::GpuArray<amrex::Real,AMREX_SPACEDIM>
atmsim_compute_slopes_eb_Dirichlet (
                    amrex::Real dx, amrex::Real dy, amrex::Real dz,
                    int i, int j, int k,
                    amrex::RealVect const& bndry_centroid_eb,
                    amrex::Real const boundary_value,
                    amrex::Array4<amrex::Real const> const& state,
                    amrex::Array4<amrex::Real const> const& ccent,
                    amrex::Array4<amrex::EBCellFlag const> const& flag)
{
    amrex::EBSlopeNormalEquation normal_eq;

#ifdef AMREX_USE_GPU
#pragma unroll 1
#endif
    for (int kk = -1; kk <= 1; ++kk) {
#ifdef AMREX_USE_GPU
#pragma unroll 1
#endif
    for (int jj = -1; jj <= 1; ++jj) {
#ifdef AMREX_USE_GPU
#pragma unroll 1
#endif
    for (int ii = -1; ii <= 1; ++ii) {
        if (flag(i,j,k).isConnected(ii,jj,kk) && !(ii == 0 && jj == 0 && kk == 0)) {
            amrex::Real offset_x = (amrex::Real(ii) + ccent(i+ii,j+jj,k+kk,0) - bndry_centroid_eb[0]) * dx;
            amrex::Real offset_y = (amrex::Real(jj) + ccent(i+ii,j+jj,k+kk,1) - bndry_centroid_eb[1]) * dy;
            amrex::Real offset_z = (amrex::Real(kk) + ccent(i+ii,j+jj,k+kk,2) - bndry_centroid_eb[2]) * dz;
            amrex::Real du = state(i+ii,j+jj,k+kk) - boundary_value;
            normal_eq.add(offset_x, offset_y, offset_z, du);
        }
    }}}

    return normal_eq.solve();
}

template <int QueryVar, int DataVar>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
amrex::GpuArray<amrex::Real,AMREX_SPACEDIM>
atmsim_compute_slopes_eb_Dirichlet_staggered (
                    amrex::Real dx, amrex::Real dy, amrex::Real dz,
                    int i, int j, int k,
                    amrex::RealVect const& bndry_centroid_eb,
                    amrex::Real const boundary_value,
                    amrex::Array4<amrex::Real const> const& state,
                    amrex::Array4<amrex::Real const> const& ccent,
                    amrex::Array4<amrex::EBCellFlag const> const& flag)
{
    static_assert(QueryVar == Vars::xvel || QueryVar == Vars::yvel ||
                  QueryVar == Vars::zvel);
    static_assert(DataVar == Vars::xvel || DataVar == Vars::yvel ||
                  DataVar == Vars::zvel);

    constexpr int x_off_lo = (QueryVar == Vars::xvel) ? -2 : -1;
    constexpr int y_off_lo = (QueryVar == Vars::yvel) ? -2 : -1;
    constexpr int z_off_lo = (QueryVar == Vars::zvel) ? -2 : -1;
    constexpr int x_off_hi = (DataVar  == Vars::xvel) ?  2 :  1;
    constexpr int y_off_hi = (DataVar  == Vars::yvel) ?  2 :  1;
    constexpr int z_off_hi = (DataVar  == Vars::zvel) ?  2 :  1;

    amrex::RealVect bias{zero,zero,zero};
    bias[QueryVar-1] = half_value;
    bias[DataVar-1] = -half_value;

    amrex::EBSlopeNormalEquation normal_eq;

#ifdef AMREX_USE_GPU
#pragma unroll 1
#endif
    for (int kk = z_off_lo; kk <= z_off_hi; ++kk) {
#ifdef AMREX_USE_GPU
#pragma unroll 1
#endif
    for (int jj = y_off_lo; jj <= y_off_hi; ++jj) {
#ifdef AMREX_USE_GPU
#pragma unroll 1
#endif
    for (int ii = x_off_lo; ii <= x_off_hi; ++ii) {
        if (!flag(i+ii,j+jj,k+kk).isCovered()) {
            amrex::Real offset_x = (amrex::Real(ii) + ccent(i+ii,j+jj,k+kk,0) + bias[0] - bndry_centroid_eb[0]) * dx;
            amrex::Real offset_y = (amrex::Real(jj) + ccent(i+ii,j+jj,k+kk,1) + bias[1] - bndry_centroid_eb[1]) * dy;
            amrex::Real offset_z = (amrex::Real(kk) + ccent(i+ii,j+jj,k+kk,2) + bias[2] - bndry_centroid_eb[2]) * dz;
            amrex::Real du = state(i+ii,j+jj,k+kk) - boundary_value;
            normal_eq.add(offset_x, offset_y, offset_z, du);
        }
    }}}

    return normal_eq.solve();
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
amrex::GpuArray<amrex::Real,AMREX_SPACEDIM>
atmsim_calc_slopes_eb_staggered (int query_var_index,
                    int data_var_index,
                    amrex::Real dx, amrex::Real dy, amrex::Real dz,
                    int i, int j, int k,
                    amrex::Array4<amrex::Real const> const& state,
                    amrex::Array4<amrex::Real const> const& ccent,
                    amrex::Array4<amrex::EBCellFlag const> const& flag)
{
    AMREX_ASSERT((query_var_index == Vars::xvel || query_var_index == Vars::yvel || query_var_index == Vars::zvel) && data_var_index == Vars::cons);


    int x_off_lo = -1;
    int y_off_lo = -1;
    int z_off_lo = -1;
    int x_off_hi = 1;
    int y_off_hi = 1;
    int z_off_hi = 1;

    if (query_var_index == Vars::xvel) {
        x_off_lo = -2;
    } else if (query_var_index == Vars::yvel) {
        y_off_lo = -2;
    } else if (query_var_index == Vars::zvel) {
        z_off_lo = -2;
    }

    if (data_var_index == Vars::xvel) {
        x_off_hi = 2;
    } else if (data_var_index == Vars::yvel) {
        y_off_hi = 2;
    } else if (data_var_index == Vars::zvel) {
        z_off_hi = 2;
    }

    amrex::RealVect bias{zero,zero,zero};
    bias[query_var_index-1] = half_value;

    amrex::EBSlopeNormalEquation normal_eq;

#ifdef AMREX_USE_GPU
#pragma unroll 1
#endif
    for (int kk = z_off_lo; kk <= z_off_hi; ++kk) {
#ifdef AMREX_USE_GPU
#pragma unroll 1
#endif
    for (int jj = y_off_lo; jj <= y_off_hi; ++jj) {
#ifdef AMREX_USE_GPU
#pragma unroll 1
#endif
    for (int ii = x_off_lo; ii <= x_off_hi; ++ii) {
        if (!flag(i+ii,j+jj,k+kk).isCovered()) {
            amrex::Real offset_x = (amrex::Real(ii) + ccent(i+ii,j+jj,k+kk,0)
                                    + bias[0] - ccent(i,j,k,0)) * dx;
            amrex::Real offset_y = (amrex::Real(jj) + ccent(i+ii,j+jj,k+kk,1)
                                    + bias[1] - ccent(i,j,k,1)) * dy;
            amrex::Real offset_z = (amrex::Real(kk) + ccent(i+ii,j+jj,k+kk,2)
                                    + bias[2] - ccent(i,j,k,2)) * dz;
            amrex::Real du = state(i+ii,j+jj,k+kk) - state(i,j,k);
            normal_eq.add(offset_x, offset_y, offset_z, du);
        }
    }}}

    return normal_eq.solve();
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
amrex::GpuArray<amrex::Real,AMREX_SPACEDIM>
atmsim_calc_slopes_eb_staggered_upwind (int query_var_index,
                    [[maybe_unused]] int data_var_index,
                    amrex::Real dx, amrex::Real dy, amrex::Real dz,
                    int i, int j, int k,
                    const amrex::Array4<const amrex::Real>& cc_vel_view,
                    amrex::Array4<amrex::Real const> const& state,
                    amrex::Array4<amrex::Real const> const& ccent,
                    amrex::Array4<amrex::EBCellFlag const> const& flag)
{
    AMREX_ASSERT((query_var_index == Vars::xvel || query_var_index == Vars::yvel || query_var_index == Vars::zvel) && data_var_index == Vars::cons);


    int x_off_lo = -1;
    int y_off_lo = -1;
    int z_off_lo = -1;
    int x_off_hi = 1;
    int y_off_hi = 1;
    int z_off_hi = 1;

    if (query_var_index == Vars::xvel && cc_vel_view(i,j,k)>zero) {
        x_off_lo = -2;
        x_off_hi = 0;
    }
    if (query_var_index == Vars::yvel && cc_vel_view(i,j,k)>zero) {
        y_off_lo = -2;
        y_off_hi = 0;
    }
    if (query_var_index == Vars::zvel && cc_vel_view(i,j,k)>zero) {
        z_off_lo = -2;
        z_off_hi = 0;
    }

    amrex::RealVect bias{zero,zero,zero};
    bias[query_var_index-1] = half_value;

    amrex::EBSlopeNormalEquation normal_eq;

#ifdef AMREX_USE_GPU
#pragma unroll 1
#endif
    for (int kk = z_off_lo; kk <= z_off_hi; ++kk) {
#ifdef AMREX_USE_GPU
#pragma unroll 1
#endif
    for (int jj = y_off_lo; jj <= y_off_hi; ++jj) {
#ifdef AMREX_USE_GPU
#pragma unroll 1
#endif
    for (int ii = x_off_lo; ii <= x_off_hi; ++ii) {
        if (flag(i+ii,j+jj,k+kk).isCovered() || (ii == 0 && jj == 0 && kk == 0)) { continue; }
        amrex::Real offset_x = (amrex::Real(ii) + ccent(i+ii,j+jj,k+kk,0)
                                + bias[0] - ccent(i,j,k,0)) * dx;
        amrex::Real offset_y = (amrex::Real(jj) + ccent(i+ii,j+jj,k+kk,1)
                                + bias[1] - ccent(i,j,k,1)) * dy;
        amrex::Real offset_z = (amrex::Real(kk) + ccent(i+ii,j+jj,k+kk,2)
                                + bias[2] - ccent(i,j,k,2)) * dz;
        amrex::Real du = state(i+ii,j+jj,k+kk) - state(i,j,k);
        normal_eq.add(offset_x, offset_y, offset_z, du);
    }}}

    return normal_eq.solve();
}

#endif
