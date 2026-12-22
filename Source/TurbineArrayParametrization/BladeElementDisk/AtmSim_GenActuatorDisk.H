#ifndef ATMSIM_BLADEELEMDISK_H
#define ATMSIM_BLADEELEMDISK_H

#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include "ATMSIM_WindFarmBase.H"

class BladeElemDisk : public WindFarmBase {

public:

    BladeElemDisk () {}

    virtual ~BladeElemDisk () = default;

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
                                    amrex::MultiFab& mf_blade_forces,
                                    const amrex::MultiFab* z_phys_center);

    void update (const double& advance_timestep,
                 amrex::MultiFab& state_working,
                 amrex::MultiFab& x_vel_old,
                 amrex::MultiFab& y_vel_old,
                 amrex::MultiFab& vert_vel_old,
                 const amrex::MultiFab& mf_sources);

    void tally_turbine_power (const double& time);

protected:
    amrex::Vector<amrex::Real> x_loc_arr, y_loc_arr;
    amrex::Real turbine_disk_angle;
    amrex::Real hub_altitude, disk_radius, static_thrust_coef, rated_power;
    amrex::Vector<amrex::Real> wind_speed_mf, thrust_curve, power;
    amrex::Vector<amrex::Real> disk_speed_sum, disk_angle_sum, cells_per_disk;
    amrex::Vector<amrex::Real> section_radii, blade_twist, blade_chord;
    amrex::Vector<amrex::Vector<amrex::Real>> section_incidence, blade_airfoil_lift, blade_airfoil_drag;
    amrex::Vector<amrex::Real> velocity, C_P, C_T, rpm_table, pitch_table;
};

#endif

