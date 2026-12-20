#ifndef ATMSIM_TURBINE_ARRAY_H
#define ATMSIM_TURBINE_ARRAY_H

#include <AtmSim_StateData.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>

#include "ATMSIM_WindFarmBase.H"
#include "AtmSim_WindFarmTkeDrag.H"
#include "ATMSIM_TURBINES.H"
#include "ATMSIM_SimpleActDisk.H"
#include "AtmSim_GenActuatorDisk.H"

class TurbineArray : public WindFarmBase {

public:

    TurbineArray (){}

    virtual ~TurbineArray () = default;

    TurbineArray (int nlev,
              const WindParkKind& a_array_type)
    {
        m_turbine_models.resize(nlev);
        if (a_array_type == WindParkKind::DiskAreaTke) {
            installModel<DiskAreaTke>();
            amrex::Print() << "DiskAreaTke wind_farm_obj model!\n";
        }
        else if (a_array_type == WindParkKind::EWP) {
            installModel<EWP>();
            amrex::Print() << "EWP wind_farm_obj model!\n";
        }
        else if (a_array_type == WindParkKind::UniformDisk) {
            installModel<UniformDisk>();
            amrex::Print() << "Simplified actuator disk wind_farm_obj model!\n";
        }
        else if (a_array_type == WindParkKind::BladeElemDisk) {
            installModel<BladeElemDisk>();
            amrex::Print() << "Generalized actuator disk wind_farm_obj model!\n";
        }
         else {
            amrex::Abort("TurbineArray: Dont know this turbine_array_type!") ;
        }
    }

    void load_array_tables (std::string turbine_array_loc_table,
                      std::string turbine_array_spec_table,
                      bool x_y, bool geodetic_coords,
                      const amrex::Real turbine_array_x_shift = zero,
                      const amrex::Real turbine_array_y_shift = zero);

    void init_array_latlon (const std::string turbine_array_loc_table,
                                const amrex::Real turbine_array_x_shift,
                                const amrex::Real turbine_array_y_shift);

    void init_array_xy (const std::string turbine_array_loc_table);

    void load_location_table (const std::string turbine_array_loc_table,
                                        bool x_y, bool geodetic_coords,
                                        const amrex::Real turbine_array_x_shift = zero,
                                        const amrex::Real turbine_array_y_shift = zero);

    void load_spec_table (const std::string turbine_array_spec_table);

    void load_rotor_blade_table (const std::string turbine_array_blade_table);

    void load_airfoil_tables (const std::string turbine_array_airfoil_tables,
                                       const std::string turbine_array_blade_table);

    void load_rotor_spec_table_extra (const std::string turbine_array_extra_table);

    void fill_turbine_count_mf (const amrex::Geometry& geom,
                              amrex::MultiFab& mf_turbine_count,
                              std::unique_ptr<amrex::MultiFab>& z_phys_nd,
                              bool reset_z_positions);

    void fill_sample_mask_mf (const amrex::Geometry& geom,
                              amrex::MultiFab& mf_sample_mask,
                              const amrex::Real& sampling_distance_by_diameter,
                              const amrex::Real& turbine_disk_angle,
                              std::unique_ptr<amrex::MultiFab>& z_phys_center);

    void fill_sample_mask_meso_mf (const amrex::Geometry& geom,
                                          amrex::MultiFab& mf_sample_mask,
                                          const amrex::MultiFab& mf_turbine_count,
                                          std::unique_ptr<amrex::MultiFab>& z_phys_center,
                                          const std::unique_ptr<amrex::MultiFab>& z_surface_node);

    void dump_turbine_positions_vtk ();

    void dump_actuator_disks_vtk (const amrex::Geometry& geom,
                                   const amrex::Real& sampling_distance_by_diameter);

    void advance (const amrex::Geometry& a_geom,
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
                  const double& time) override
    {
        m_turbine_models[0]->advance(a_geom, advance_timestep, state_working, mf_windfarm_vars,
                                     x_vel_old, y_vel_old, vert_vel_old, mf_turbine_count, mf_sample_mask,
                                     z_phys_nd, z_phys_center, time);
    }

    void set_turbine_params (const amrex::Real& a_disk_radius, const amrex::Real& a_hub_altitude,
                        const amrex::Real& a_standstill_thrust, const amrex::Vector<amrex::Real>& a_speed_grid,
                        const amrex::Vector<amrex::Real>& a_thrust_curve,
                        const amrex::Vector<amrex::Real>& a_power_curve) override
    {
        m_turbine_models[0]->set_turbine_params(a_disk_radius, a_hub_altitude, a_standstill_thrust,
                  a_speed_grid, a_thrust_curve, a_power_curve);
    }

    void set_turbine_positions (const amrex::Vector<amrex::Real>& a_x_positions,
                       const amrex::Vector<amrex::Real>& a_y_positions) override
    {
        m_turbine_models[0]->set_turbine_positions(a_x_positions, a_y_positions);
    }

    void set_turbine_z_positions (const amrex::Vector<amrex::Real>& a_z_positions) override
    {
        m_turbine_models[0]->set_turbine_z_positions(a_z_positions);
    }

    void set_disk_yaw_angle (const amrex::Real& a_disk_yaw_angle) override
    {
        m_turbine_models[0]->set_disk_yaw_angle(a_disk_yaw_angle);
    }

    void set_blade_geometry (const amrex::Vector<amrex::Real>& a_section_radii,
                         const amrex::Vector<amrex::Real>& a_section_twist,
                         const amrex::Vector<amrex::Real>& a_section_chord) override
    {
        m_turbine_models[0]->set_blade_geometry(a_section_radii, a_section_twist, a_section_chord);
    }

    void set_blade_airfoil_data (const amrex::Vector<amrex::Vector<amrex::Real>>& a_section_incidence,
                                 const amrex::Vector<amrex::Vector<amrex::Real>>& a_section_lift_coefs,
                                 const amrex::Vector<amrex::Vector<amrex::Real>>& a_section_drag_coefs) override
    {
        m_turbine_models[0]->set_blade_airfoil_data(a_section_incidence, a_section_lift_coefs, a_section_drag_coefs);
    }

    void set_turbine_curves (const amrex::Vector<amrex::Real>& a_wind_speeds,
                              const amrex::Vector<amrex::Real>& a_power_coef_vals,
                              const amrex::Vector<amrex::Real>& a_thrust_coef_vals,
                              const amrex::Vector<amrex::Real>& a_spin_rpm,
                              const amrex::Vector<amrex::Real>& a_pitch_setting) override
    {
        m_turbine_models[0]->set_turbine_curves(a_wind_speeds, a_power_coef_vals, a_thrust_coef_vals, a_spin_rpm, a_pitch_setting);
    }

protected:

    amrex::Vector<amrex::Real> x_loc_arr, y_loc_arr, turb_z;
    amrex::Real my_disk_yaw_angle;
    amrex::Real hub_altitude, disk_radius, static_thrust_coef, rated_power;
    amrex::Vector<amrex::Real> wind_speed_mf, thrust_curve, power;
    amrex::Vector<amrex::Real> section_radii, blade_twist, blade_chord;
    amrex::Vector<amrex::Vector<amrex::Real>> section_incidence, blade_airfoil_lift, blade_airfoil_drag;
    int n_radial_stations;
    amrex::Vector<amrex::Real> velocity, C_P, C_T, rpm_table, pitch_table;

    template<class NewTurbineModel>
    void installModel ()
    {
        for (int lev(0); lev<m_turbine_models.size(); ++lev) {
            m_turbine_models[lev] = std::make_unique<NewTurbineModel>();
        }
    }

private:
    amrex::Vector<std::unique_ptr<WindFarmBase>> m_turbine_models;
};

#endif

