#ifndef ATMSIM_EWP_H
#define ATMSIM_EWP_H

#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>

#include "ATMSIM_WindFarmBase.H"

class EWP : public WindFarmBase {

public:

    virtual ~EWP () = default;

    EWP (){}

    void advance (const amrex::Geometry& geom,
                  const double& advance_timestep,
                  amrex::MultiFab& state_working,
                  amrex::MultiFab& mf_ewp_sources,
                  amrex::MultiFab& x_vel_old,
                  amrex::MultiFab& y_vel_old,
                  amrex::MultiFab& vert_vel_old,
                  const amrex::MultiFab& mf_turbine_count,
                  const amrex::MultiFab& mf_sample_mask,
                  const amrex::MultiFab* z_phys_nd,
                  const amrex::MultiFab* z_phys_center,
                  const double& time) override;

    void update (const double& advance_timestep,
                 amrex::MultiFab& state_working,
                 amrex::MultiFab& x_vel_old,
                 amrex::MultiFab& y_vel_old,
                 const amrex::MultiFab& mf_ewp_sources);

    void fill_cell_sources (const amrex::Geometry& geom,
                                    const amrex::MultiFab& state_working,
                                    amrex::MultiFab& mf_sources,
                                    const amrex::MultiFab& x_vel_old,
                                    const amrex::MultiFab& y_vel_old,
                                    const amrex::MultiFab& vert_vel_old,
                                    const amrex::MultiFab& mf_turbine_count,
                                    const amrex::MultiFab* z_phys_nd);

    void tally_turbine_power (const amrex::MultiFab& state_working,
                               const amrex::MultiFab& x_vel_old,
                               const amrex::MultiFab& y_vel_old,
                                const amrex::MultiFab& vert_vel_old,
                               const amrex::MultiFab& mf_sample_mask,
                               const amrex::MultiFab& mf_turbine_count,
                               const double& time);

protected:
    amrex::Vector<amrex::Real> x_loc_arr, y_loc_arr;
    amrex::Real hub_altitude, disk_radius, static_thrust_coef, rated_power;
    amrex::Vector<amrex::Real> wind_speed_mf, thrust_curve, power;
};

#endif

