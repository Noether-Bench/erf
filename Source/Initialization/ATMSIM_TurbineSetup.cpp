#include <ATMSIM.H>

using namespace amrex;



void
ATMSIM::setup_wind_turbines (int lev)
{
    if(solveConfig.turbine_array_loc_type == TurbineArrayLocType::geodetic_coords) {
        wind_farm_obj->load_array_tables(solveConfig.turbine_array_loc_table,
                              solveConfig.turbine_array_spec_table,
                              false, true,
                              solveConfig.turbine_array_x_shift,
                              solveConfig.turbine_array_y_shift);
    } else if(solveConfig.turbine_array_loc_type == TurbineArrayLocType::x_y) {
        wind_farm_obj->load_array_tables(solveConfig.turbine_array_loc_table,
                             solveConfig.turbine_array_spec_table,
                             true, false);
    }

    place_windfarm_markers(lev);

    wind_farm_obj->dump_turbine_positions_vtk();

    if(solveConfig.turbine_array_type == WindParkKind::UniformDisk or
       solveConfig.turbine_array_type == WindParkKind::BladeElemDisk) {
        wind_farm_obj->dump_actuator_disks_vtk(geom[lev],
                                           solveConfig.sampling_distance_by_diameter);
    }

    if(solveConfig.turbine_array_type == WindParkKind::BladeElemDisk) {
        wind_farm_obj->load_rotor_blade_table(solveConfig.turbine_array_blade_table);
        wind_farm_obj->load_airfoil_tables(solveConfig.turbine_array_airfoil_tables,
                                               solveConfig.turbine_array_blade_table);
        wind_farm_obj->load_rotor_spec_table_extra(solveConfig.turbine_array_extra_table);
    }
}

void
ATMSIM::place_windfarm_markers (int lev)
{
    wind_farm_obj->fill_turbine_count_mf(geom[lev], WindTurbineField[lev], z_phys_nd[lev], lev == 0);

    if(solveConfig.turbine_array_type == WindParkKind::DiskAreaTke or
       solveConfig.turbine_array_type == WindParkKind::EWP) {
        wind_farm_obj->fill_sample_mask_meso_mf(geom[lev],
                                                       CellMarkers[lev],
                                                       WindTurbineField[lev],
                                                       z_phys_nd[lev],
                                                       z_surface_node[lev]);
    }

    if(solveConfig.turbine_array_type == WindParkKind::UniformDisk or
       solveConfig.turbine_array_type == WindParkKind::BladeElemDisk) {
        wind_farm_obj->fill_sample_mask_mf(geom[lev], CellMarkers[lev],
                                      solveConfig.sampling_distance_by_diameter,
                                      solveConfig.turbine_disk_angle,
                                      z_phys_center[lev]);
    }

    windfarm_vars[lev].setVal(0.0);
}

void
ATMSIM::step_windfarm_model (const Geometry& a_geom,
                       const double& advance_timestep,
                       MultiFab& state_working,
                       MultiFab& x_vel_old,
                       MultiFab& y_vel_old,
                       MultiFab& vert_vel_old,
                       MultiFab& mf_windfarm_vars,
                       const MultiFab& mf_turbine_count,
                       const MultiFab& mf_sample_mask,
                       const MultiFab* z_phys_nd,
                       const MultiFab* z_phys_center,
                       const double& time)
{
        wind_farm_obj->advance(a_geom, advance_timestep, state_working, mf_windfarm_vars,
                          x_vel_old, y_vel_old, vert_vel_old, mf_turbine_count, mf_sample_mask,
                          z_phys_nd, z_phys_center, time);
}
