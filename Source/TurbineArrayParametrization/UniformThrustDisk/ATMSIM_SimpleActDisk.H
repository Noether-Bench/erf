#ifndef ATMSIM_UNIFORMDISK_H
#define ATMSIM_UNIFORMDISK_H

#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include "ATMSIM_WindFarmBase.H"

class UniformDisk : public WindFarmBase {

public:

    UniformDisk () {}

    virtual ~UniformDisk () = default;

    void advance (const amrex::Geometry& geom,
                  const double& advance_timestep,
                  amrex::MultiFab& state_working,
                  amrex::MultiFab& mf_windfarm_vars,
                  amrex::MultiFab& x_vel_old,
                  amrex::MultiFab& y_vel_old,
                  amrex::MultiFab& vert_vel_old,
                  const amrex::MultiFab& mf_turbine_count,
                  const amrex::MultiFab& mf_sample_mask,
                  const amrex::MultiFab* z_phys_nd,
                  const amrex::MultiFab* z_phys_center,
                  const double& time) override;

    void sample_disk_inflow (const amrex::MultiFab& state_working,
                                      const amrex::MultiFab& x_vel_old,
                                      const amrex::MultiFab& y_vel_old,
                                      const amrex::MultiFab& mf_sample_mask);

    void fill_cell_sources (const amrex::Geometry& geom,
                                    const amrex::MultiFab& state_working,
                                    const amrex::MultiFab& mf_disk_mask,
                                    amrex::MultiFab& mf_uniform_forces);

    void update (const double& advance_timestep,
                 amrex::MultiFab& state_working,
                 amrex::MultiFab& x_vel_old,
                 amrex::MultiFab& y_vel_old,
                 const amrex::MultiFab& mf_sources);

    void tally_turbine_power (const double& time);

protected:
    amrex::Vector<amrex::Real> x_loc_arr, y_loc_arr;
    amrex::Real turbine_disk_angle;
    amrex::Real hub_altitude, disk_radius, static_thrust_coef, rated_power;
    amrex::Vector<amrex::Real> wind_speed_mf, thrust_curve, power;
    amrex::Vector<amrex::Real> disk_speed_sum, disk_angle_sum, cells_per_disk;
};

#endif

