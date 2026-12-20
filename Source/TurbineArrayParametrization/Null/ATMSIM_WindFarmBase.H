#ifndef ATMSIM_WINDFARMBASE_H
#define ATMSIM_WINDFARMBASE_H

#include <AtmSim_StateData.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Gpu.H>

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real face_height_above_ground (const amrex::Array4<const amrex::Real>& zp,
                                               int i, int j, int kf, int klo, amrex::Real dz) noexcept
{
    if (zp) {
        auto z_face_mf = [&] (int k) {
            return amrex::Real(0.25) * (zp(i,j,k) + zp(i+1,j,k) + zp(i,j+1,k) + zp(i+1,j+1,k));
        };
        return z_face_mf(kf) - z_face_mf(klo);
    }
    return (kf - klo) * dz;
}

class WindFarmBase {

public:

    WindFarmBase () {}

    virtual ~WindFarmBase () = default;

    virtual void advance (const amrex::Geometry& a_geom,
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
                          const double& time) = 0;

    virtual void set_turbine_params (const amrex::Real&  disk_radius, const amrex::Real& hub_altitude,
                                const amrex::Real& static_thrust_coef, const amrex::Vector<amrex::Real>& wind_speed_mf,
                                const amrex::Vector<amrex::Real>& thrust_curve,
                                const amrex::Vector<amrex::Real>& power)
    {
        m_rotor_radius = disk_radius;
        m_hub_elevation = hub_altitude;
        m_static_thrust_coef = static_thrust_coef;
        m_speed_grid = wind_speed_mf;
        m_thrust_curve = thrust_curve;
        m_power_curve = power;
    }

    virtual void set_turbine_positions (const amrex::Vector<amrex::Real>& x_loc_arr,
                               const amrex::Vector<amrex::Real>& y_loc_arr)
    {
        m_turb_x = x_loc_arr;
        m_turb_y = y_loc_arr;
    }

    virtual void set_turbine_z_positions (const amrex::Vector<amrex::Real>& turb_z)
    {
        m_turb_z = turb_z;
    }

    virtual void set_disk_yaw_angle (const amrex::Real& turbine_disk_angle)
    {
        m_disk_angle = turbine_disk_angle;
    }

    virtual void set_blade_geometry (const amrex::Vector<amrex::Real>& section_radii,
                                 const amrex::Vector<amrex::Real>& blade_twist,
                                 const amrex::Vector<amrex::Real>& blade_chord)
    {
        m_blade_rad_loc = section_radii;
        m_blade_twist = blade_twist;
        m_blade_chord = blade_chord;
    }

    virtual void set_blade_airfoil_data (const amrex::Vector<amrex::Vector<amrex::Real>>& section_incidence,
                                         const amrex::Vector<amrex::Vector<amrex::Real>>& blade_airfoil_lift,
                                         const amrex::Vector<amrex::Vector<amrex::Real>>& blade_airfoil_drag)
    {
        m_blade_airfoil_attack = section_incidence;
        m_blade_airfoil_lift = blade_airfoil_lift;
        m_blade_airfoil_drag = blade_airfoil_drag;
    }

    virtual void set_turbine_curves (const amrex::Vector<amrex::Real>& velocity,
                                      const amrex::Vector<amrex::Real>& C_P,
                                      const amrex::Vector<amrex::Real>& C_T,
                                      const amrex::Vector<amrex::Real>& rpm_table,
                                      const amrex::Vector<amrex::Real>& pitch_table)
    {
        m_speed_table = velocity;
        m_power_coef = C_P;
        m_thrust_coef = C_T;
        m_rpm_table = rpm_table;
        m_pitch_table = pitch_table;
    }

    void fetch_turbine_params (amrex::Real& disk_radius, amrex::Real& hub_altitude,
                        amrex::Real& static_thrust_coef, amrex::Vector<amrex::Real>& wind_speed_mf,
                        amrex::Vector<amrex::Real>& thrust_curve, amrex::Vector<amrex::Real>& power)
    {
        disk_radius = m_rotor_radius;
        hub_altitude = m_hub_elevation;
        static_thrust_coef = m_static_thrust_coef;
        wind_speed_mf = m_speed_grid;
        thrust_curve = m_thrust_curve;
        power = m_power_curve;
    }

    void fetch_disk_xy (amrex::Vector<amrex::Real>& x_loc_arr,
                       amrex::Vector<amrex::Real>& y_loc_arr)
    {
        x_loc_arr = m_turb_x;
        y_loc_arr = m_turb_y;
    }

    void fetch_disk_angle (amrex::Real& turbine_disk_angle)
    {
        turbine_disk_angle = m_disk_angle;
    }

    void fetch_blade_profile (amrex::Vector<amrex::Real>& section_radii,
                         amrex::Vector<amrex::Real>& blade_twist,
                         amrex::Vector<amrex::Real>& blade_chord)
    {
        section_radii = m_blade_rad_loc;
        blade_twist = m_blade_twist;
        blade_chord = m_blade_chord;
    }

    void fetch_airfoil_tables (amrex::Vector<amrex::Vector<amrex::Real>>& section_incidence,
                                 amrex::Vector<amrex::Vector<amrex::Real>>& blade_airfoil_lift,
                                 amrex::Vector<amrex::Vector<amrex::Real>>& blade_airfoil_drag)
    {
        section_incidence = m_blade_airfoil_attack;
        blade_airfoil_lift = m_blade_airfoil_lift;
        blade_airfoil_drag = m_blade_airfoil_drag;
    }

    void fetch_rotor_tables (amrex::Vector<amrex::Real>& velocity,
                              amrex::Vector<amrex::Real>& C_P,
                              amrex::Vector<amrex::Real>& C_T,
                              amrex::Vector<amrex::Real>& rpm_table,
                              amrex::Vector<amrex::Real>& pitch_table)
    {
        velocity = m_speed_table;
        C_P = m_power_coef;
        C_T = m_thrust_coef;
        rpm_table = m_rpm_table;
        pitch_table = m_pitch_table;
    }

static AMREX_GPU_DEVICE
bool cell_in_disk (amrex::Real x1, amrex::Real x2, amrex::Real y1, amrex::Real y2,
                     amrex::Real x0, amrex::Real y0, amrex::Real nx, amrex::Real ny,
                     amrex::Real dev_hub_height, amrex::Real dev_disk_radius,
                     amrex::Real z)
{


    amrex::Real x_cross1 = x0 - (y1-y0)*ny/(nx+amrex::Real(1e-10));
    amrex::Real x_cross2 = x0 - (y2-y0)*ny/(nx+amrex::Real(1e-10));

    amrex::Real y_cross1 = y0 - (x1-x0)*nx/(ny+amrex::Real(1e-10));
    amrex::Real y_cross2 = y0 - (x2-x0)*nx/(ny+amrex::Real(1e-10));

    if( x_cross1 >=x1 and x_cross1 <=x2 ) {
        if(std::pow((x_cross1-x0)*(x_cross1-x0) + (y1-y0)*(y1-y0) + (z-dev_hub_height)*(z-dev_hub_height),half_value) < dev_disk_radius ) {
            return true;
        }
    }
    if( x_cross2 >=x1 and x_cross2 <=x2 ) {
        if(std::pow((x_cross2-x0)*(x_cross2-x0) + (y2-y0)*(y2-y0) + (z-dev_hub_height)*(z-dev_hub_height),half_value) < dev_disk_radius ) {
            return true;
        }
    }
    if (y_cross1 >=y1 and y_cross1 <=y2) {
        if(std::pow((x1-x0)*(x1-x0) + (y_cross1-y0)*(y_cross1-y0) + (z-dev_hub_height)*(z-dev_hub_height),half_value) < dev_disk_radius ) {
            return true;
        }
    }
    if (y_cross2 >=y1 and y_cross2 <=y2) {
        if(std::pow((x2-x0)*(x2-x0) + (y_cross2-y0)*(y_cross2-y0) + (z-dev_hub_height)*(z-dev_hub_height),half_value) < dev_disk_radius ) {
            return true;
        }
    }

    return false;
}

protected:

    amrex::Vector<amrex::Real> m_turb_x, m_turb_y, m_turb_z;
    amrex::Real m_disk_angle;
    amrex::Real m_hub_elevation, m_rotor_radius, m_static_thrust_coef, m_rated_power;
    amrex::Vector<amrex::Real> m_speed_grid, m_thrust_curve, m_power_curve;
    amrex::Vector<amrex::Real> m_blade_rad_loc, m_blade_twist, m_blade_chord;
    amrex::Vector<amrex::Vector<amrex::Real>> m_blade_airfoil_attack, m_blade_airfoil_lift, m_blade_airfoil_drag;
    amrex::Vector<amrex::Real> m_speed_table, m_power_coef, m_thrust_coef, m_rpm_table, m_pitch_table;
};


#endif

