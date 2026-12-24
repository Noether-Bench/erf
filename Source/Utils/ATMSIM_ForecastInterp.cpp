#ifndef ATMSIM_WEATHERDATAINTERPOLATION_H_
#define ATMSIM_WEATHERDATAINTERPOLATION_H_

#include <filesystem>
#include <stdexcept>
#include "ATMSIM.H"
#include "ATMSIM_LoadRawIcFile.H"
#include "ATMSIM_Interpolation_Bilinear.H"
#include "AtmSim_CustomBinaryFiles.H"

using namespace amrex;
namespace fs = std::filesystem;

enum class GridCentering { CC, NC };

void WriteFieldPlotfile (const MultiFab& mf,
                   const Geometry& field_geometry,
                   const std::string plotfilename,
                   GridCentering grid_centering)
{

    Vector<std::string> varnames = {
    "rho", "ucomp_fab", "vcomp_fab", "w_comp_mf", "pottemp", "qv", "qc", "qr", "geo_latitude", "geo_longitude"
    };

    const double time = 0.0;


    if(grid_centering == GridCentering::NC) {
        BoxArray cba = mf.boxArray();
        cba = amrex::convert(mf.boxArray(), IntVect::TheCellVector());

        MultiFab cell_avg_mf(cba, mf.DistributionMap(),
               mf.nComp(), 0);

        amrex::average_node_to_cellcenter(cell_avg_mf, 0, mf, 0, mf.nComp());

        WriteSingleLevelPlotfile(
            plotfilename,
            cell_avg_mf,
            varnames,
            field_geometry,
            time,
            0
        );
    } else {
        WriteSingleLevelPlotfile(
            plotfilename,
            mf,
            varnames,
            field_geometry,
            time,
            0
        );
    }
}

void
ATMSIM::LoadForecastStateFields (const int lev,
                                 const std::string& filename,
                                 const std::unique_ptr<MultiFab>& a_nodal_z_coords,
                                 Vector<Vector<MultiFab>>& forecast_buffer)
{
    LoadFromRawBinary(lev, filename, a_nodal_z_coords,
                             forecast_buffer[lev][Vars::cons], forecast_buffer[lev][Vars::xvel],
                             forecast_buffer[lev][Vars::yvel], forecast_buffer[lev][Vars::zvel],
                             forecast_buffer[lev][4]);
}

void
ATMSIM::LoadFromRawBinary (const int lev,
                               const std::string& filename,
                               const std::unique_ptr<MultiFab>& a_nodal_z_coords,
                               MultiFab& atmsim_mf_cons,
                               MultiFab& atmsim_mf_xvel,
                               MultiFab& atmsim_mf_yvel,
                               MultiFab& atmsim_mf_zvel,
                               MultiFab& atmsim_mf_latlon)
{

    Vector<Real> lat_host, lon_host, x_coord_host, y_coord_host, z_coord_host;
    Vector<Real> rho_center, u_wind_host, v_wind_host, w_wind_host, theta_vec_h, vap_profile_h, cloud_liq_host, rain_host;

    LoadRawIcFile(filename, lat_host, lon_host,
                       x_coord_host, y_coord_host, z_coord_host, rho_center,
                       u_wind_host, v_wind_host, w_wind_host,
                       theta_vec_h, vap_profile_h, cloud_liq_host, rain_host);

    Real zmax = *std::max_element(z_coord_host.begin(), z_coord_host.end());

    const auto prob_lo_atmsim  = geom[lev].ProbLoArray();
    const auto prob_hi_atmsim  = geom[lev].ProbHiArray();
    const auto dx_atmsim       = geom[lev].CellSizeArray();

    if (prob_hi_atmsim[2] >= zmax) {
        Abort("ERROR: the maximum z of the domain (" + std::to_string(prob_hi_atmsim[2]) +
        ") should be less than the maximum z in the forecast data (" + std::to_string(zmax) +
        "). Change geometry.prob_hi[2] in the inputs to be less than " + std::to_string(zmax) + "."
        );
    }

    if(prob_lo_atmsim[0] < x_coord_host.front() + 4*dx_atmsim[0]){
        amrex::Abort("The xlo value of the domain has to be greater than " + std::to_string(x_coord_host.front() + 4*dx_atmsim[0]));
    }
    if(prob_hi_atmsim[0] > x_coord_host.back() - 4*dx_atmsim[0]){
        amrex::Abort("The xhi value of the domain has to be less than " + std::to_string(x_coord_host.back() - 4*dx_atmsim[0]));
    }
    if(prob_lo_atmsim[1] < y_coord_host.front() + 4*dx_atmsim[1]){
        amrex::Abort("The ylo value of the domain has to be greater than " + std::to_string(y_coord_host.front() + 4*dx_atmsim[1]));
    }
    if(prob_hi_atmsim[1] > y_coord_host.back() - 4*dx_atmsim[1]){
        amrex::Abort("The yhi value of the domain has to be less than " + std::to_string(y_coord_host.back() - 4*dx_atmsim[1]));
    }


    int nx = static_cast<int>(x_coord_host.size());
    int ny = static_cast<int>(y_coord_host.size());
    int nz = static_cast<int>(z_coord_host.size());

    amrex::Real x_step = (x_coord_host[nx-1]-x_coord_host[0])/(nx-1);
    amrex::Real y_step = (y_coord_host[ny-1]-y_coord_host[0])/(ny-1);

    amrex::Gpu::DeviceVector<Real> lat_list_d(nx*ny), lon_list_d(nx*ny), z_coord_d(nz);
    amrex::Gpu::DeviceVector<Real> x_coord_d(nx*ny*nz), y_coord_d(nx*ny*nz);
    amrex::Gpu::DeviceVector<Real> density_list_d(nx*ny*nz), xvel_list_d(nx*ny*nz), yvel_list_d(nx*ny*nz), zvel_list_d(nx*ny*nz),
                                   pot_temp_prof_d(nx*ny*nz), vapor_device(nx*ny*nz), cloud_water_d(nx*ny*nz), rain_water_d(nx*ny*nz);

    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, lat_host.begin(), lat_host.end(), lat_list_d.begin());
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, lon_host.begin(), lon_host.end(), lon_list_d.begin());

    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, x_coord_host.begin(), x_coord_host.end(), x_coord_d.begin());
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, y_coord_host.begin(), y_coord_host.end(), y_coord_d.begin());
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, z_coord_host.begin(), z_coord_host.end(), z_coord_d.begin());
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, rho_center.begin(), rho_center.end(), density_list_d.begin());
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, theta_vec_h.begin(), theta_vec_h.end(), pot_temp_prof_d.begin());
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, u_wind_host.begin(), u_wind_host.end(), xvel_list_d.begin());
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, v_wind_host.begin(), v_wind_host.end(), yvel_list_d.begin());
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, w_wind_host.begin(), w_wind_host.end(), zvel_list_d.begin());
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, vap_profile_h.begin(), vap_profile_h.end(), vapor_device.begin());
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, cloud_liq_host.begin(), cloud_liq_host.end(), cloud_water_d.begin());
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, rain_host.begin(), rain_host.end(), rain_water_d.begin());

    amrex::Gpu::streamSynchronize();

    Real* lat_list_d_ptr = lat_list_d.data();
    Real* lon_list_d_ptr = lon_list_d.data();
    Real* x_coord_d_ptr = x_coord_d.data();
    Real* y_coord_d_ptr = y_coord_d.data();
    Real* z_list_d_ptr = z_coord_d.data();
    Real* density_list_d_ptr   = density_list_d.data();
    Real* xvel_list_d_ptr  = xvel_list_d.data();
    Real* yvel_list_d_ptr  = yvel_list_d.data();
    Real* zvel_list_d_ptr  = zvel_list_d.data();
    Real* pot_temp_list_d_ptr = pot_temp_prof_d.data();
    Real* vapor_d_ptr = vapor_device.data();
    Real* cloud_water_d_ptr = cloud_water_d.data();
    Real* rain_water_d_ptr = rain_water_d.data();

    atmsim_mf_cons.setVal(0.0);
    atmsim_mf_xvel.setVal(0.0);
    atmsim_mf_yvel.setVal(0.0);
    atmsim_mf_zvel.setVal(0.0);
    atmsim_mf_latlon.setVal(0.0);

    if (a_nodal_z_coords) {
        AMREX_ALWAYS_ASSERT(amrex::BoxArray(a_nodal_z_coords->boxArray()).convert(amrex::IndexType::TheCellType())
                            == atmsim_mf_cons.boxArray());

        AMREX_ALWAYS_ASSERT(a_nodal_z_coords->DistributionMap() ==
                            atmsim_mf_cons.DistributionMap());
    }

    const int vap_comp_index = solveConfig.humid_indices.qv;
    const int cloud_water_comp = solveConfig.humid_indices.qc;
    const int rainwater_comp = solveConfig.humid_indices.qr;


     for (MFIter mfi(atmsim_mf_cons); mfi.isValid(); ++mfi) {
        const auto z_field_view    = (a_nodal_z_coords) ? a_nodal_z_coords->const_array(mfi) :
                                            Array4<const Real> {};
        const Array4<Real> &dst_cons_arr = atmsim_mf_cons.array(mfi);
        const Array4<Real> &dst_xvel_arr = atmsim_mf_xvel.array(mfi);
        const Array4<Real> &dst_yvel_arr = atmsim_mf_yvel.array(mfi);
        const Array4<Real> &dst_zvel_arr = atmsim_mf_zvel.array(mfi);
        const Array4<Real> &dst_latlon_arr = atmsim_mf_latlon.array(mfi);


        const Box& gbx = mfi.growntilebox();

        const Box &gtbx = mfi.tilebox(IntVect(1,0,0));
        const Box &y_nodal_grown_box = mfi.tilebox(IntVect(0,1,0));
        const Box &z_nodal_grown_box = mfi.tilebox(IntVect(0,0,1));
        const auto prob_lo  = geom[lev].ProbLoArray();
        const auto dx       = geom[lev].CellSizeArray();

        ParallelFor(gbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const Real x        = prob_lo[0] + (i + half_value) * dx[0];
            const Real y        = prob_lo[1] + (j + half_value) * dx[1];
            const Real z = (z_field_view) ?
                half_value * ( half_value * ( half_value * (z_field_view(i,j  ,k  ) + z_field_view(i+1,j  ,k  ))
                                    + half_value * (z_field_view(i,j+1,k  ) + z_field_view(i+1,j+1,k  )) )
                         + half_value * ( half_value * (z_field_view(i,j  ,k+1) + z_field_view(i+1,j  ,k+1))
                                    + half_value * (z_field_view(i,j+1,k+1) + z_field_view(i+1,j+1,k+1)) ) )
                : prob_lo[2] + (k + half_value) * dx[2];

            Real cell_air_density, cell_potential_temp, cell_vapor_mix, cell_cloud_mix, interp_rain_water, interp_latitude, interp_longitude;
            sample_grid_bilerp(x_coord_d_ptr, y_coord_d_ptr, z_list_d_ptr,
                                   x_step, y_step,
                                   nx, ny, nz,
                                   x, y, z,
                                   density_list_d_ptr, cell_air_density);

            sample_grid_bilerp(x_coord_d_ptr, y_coord_d_ptr, z_list_d_ptr,
                                   x_step, y_step,
                                   nx, ny, nz,
                                   x, y, z,
                                   pot_temp_list_d_ptr, cell_potential_temp);

            sample_grid_bilerp(x_coord_d_ptr, y_coord_d_ptr, z_list_d_ptr,
                                   x_step, y_step,
                                   nx, ny, nz,
                                   x, y, z,
                                   vapor_d_ptr, cell_vapor_mix);

            sample_grid_bilerp(x_coord_d_ptr, y_coord_d_ptr, z_list_d_ptr,
                                   x_step, y_step,
                                   nx, ny, nz,
                                   x, y, z,
                                   cloud_water_d_ptr, cell_cloud_mix);

            sample_grid_bilerp(x_coord_d_ptr, y_coord_d_ptr, z_list_d_ptr,
                                   x_step, y_step,
                                   nx, ny, nz,
                                   x, y, z,
                                   rain_water_d_ptr, interp_rain_water);

            sample_grid_bilerp(x_coord_d_ptr, y_coord_d_ptr, z_list_d_ptr,
                                   x_step, y_step,
                                   nx, ny, 1,
                                   x, y, zero,
                                   lat_list_d_ptr, interp_latitude);

            sample_grid_bilerp(x_coord_d_ptr, y_coord_d_ptr, z_list_d_ptr,
                                   x_step, y_step,
                                   nx, ny, 1,
                                   x, y, zero,
                                   lon_list_d_ptr, interp_longitude);

            dst_cons_arr(i,j,k,ConsDensity_comp)      = cell_air_density;
            dst_cons_arr(i,j,k,RhoPotTemp_comp) = cell_air_density * cell_potential_temp;
            if (vap_comp_index >= 0) { dst_cons_arr(i,j,k,vap_comp_index) = cell_air_density * cell_vapor_mix; }
            if (cloud_water_comp >= 0) { dst_cons_arr(i,j,k,cloud_water_comp) = cell_air_density * cell_cloud_mix; }
            if (rainwater_comp >= 0) { dst_cons_arr(i,j,k,rainwater_comp) = cell_air_density * interp_rain_water; }
            dst_latlon_arr(i,j,k,0) = interp_latitude;
            dst_latlon_arr(i,j,k,1) = interp_longitude;
        });

        ParallelFor(gtbx, y_nodal_grown_box, z_nodal_grown_box,
        [=] AMREX_GPU_DEVICE(int i, int j, int k) {
            Real x = prob_lo_atmsim[0] + i       * dx_atmsim[0];
            Real y = prob_lo_atmsim[1] + (j+half_value) * dx_atmsim[1];
            const Real z = (z_field_view) ?
                half_value * ( half_value * (z_field_view(i,j,k  ) + z_field_view(i,j+1,k  ))
                         + half_value * (z_field_view(i,j,k+1) + z_field_view(i,j+1,k+1)) )
                : prob_lo_atmsim[2] + (k+half_value) * dx_atmsim[2];

            Real interp_xvel;
            sample_grid_bilerp(x_coord_d_ptr, y_coord_d_ptr, z_list_d_ptr,
                                   x_step, y_step,
                                   nx, ny, nz,
                                   x, y, z,
                                   xvel_list_d_ptr, interp_xvel);

            dst_xvel_arr(i, j, k, 0) = interp_xvel;
        },
        [=] AMREX_GPU_DEVICE(int i, int j, int k) {
            Real x = prob_lo_atmsim[0] + (i+half_value) * dx_atmsim[0];
            Real y = prob_lo_atmsim[1] + j       * dx_atmsim[1];
            const Real z = (z_field_view) ?
                half_value * ( half_value * (z_field_view(i,j,k  ) + z_field_view(i+1,j,k  ))
                         + half_value * (z_field_view(i,j,k+1) + z_field_view(i+1,j,k+1)) )
                : prob_lo_atmsim[2] + (k+half_value) * dx_atmsim[2];

            Real interp_yvel;
            sample_grid_bilerp(x_coord_d_ptr, y_coord_d_ptr, z_list_d_ptr,
                                   x_step, y_step,
                                   nx, ny, nz,
                                   x, y, z,
                                   yvel_list_d_ptr, interp_yvel);

            dst_yvel_arr(i, j, k, 0) = interp_yvel;
        },
        [=] AMREX_GPU_DEVICE(int i, int j, int k) {
            Real x = prob_lo_atmsim[0] + (i+half_value) * dx_atmsim[0];
            Real y = prob_lo_atmsim[1] + (j+half_value) * dx_atmsim[1];
            const Real z = (z_field_view) ? fourth * ( z_field_view(i,j  ,k) + z_field_view(i+1,j  ,k)
                                              + z_field_view(i,j+1,k) + z_field_view(i+1,j+1,k) )
                                   : prob_lo_atmsim[2] + k * dx_atmsim[2];

            Real interp_zvel;
            sample_grid_bilerp(x_coord_d_ptr, y_coord_d_ptr, z_list_d_ptr,
                                   x_step, y_step,
                                   nx, ny, nz,
                                   x, y, z,
                                   zvel_list_d_ptr, interp_zvel);

            dst_zvel_arr(i, j, k, 0) = interp_zvel;
        });
    }

}

void
ATMSIM::InterpForcingFields (const int lev,
                               const double time,
                               amrex::Vector<std::unique_ptr<amrex::MultiFab>>& a_nodal_z_coords,
                               bool regrid_force_reload)
{

    static amrex::Vector<double> next_load_time;
    static amrex::Vector<double> last_load_time;

    const int nlevs = static_cast<int>(a_nodal_z_coords.size());

    Real snapshot_interval_sec = solveConfig.packed_input_interval_hrs*Real(3600.0);

    if (next_load_time.empty()) {
        next_load_time.resize(nlevs, -one);
        last_load_time.resize(nlevs, -one);
        Print() << "Initializing the time vector values here by " << lev << std::endl;
    }

    if (next_load_time[lev] < zero) {
        int time_slot_index = static_cast<int>(time / snapshot_interval_sec);
        next_load_time[lev] = time_slot_index * snapshot_interval_sec;
        last_load_time[lev] = next_load_time[lev];
    }

    if (time >= next_load_time[lev] or regrid_force_reload) {

        Print() << "Data reading happening at level " << lev << std::endl;

        std::string folder = solveConfig.packed_input_boundary_dir;

        const std::vector<std::string> snapshot_file_list =
            timed_binary_input::list_binary_files(folder, solveConfig.packed_input_interval_hrs,
                                            "sim.custom_binary.boundary_data_dir");

        std::string var_file_prefix, later_snapshot_path;

        int idx1 = static_cast<int>(time / snapshot_interval_sec);
        int later_snapshot_index = static_cast<int>(time / snapshot_interval_sec)+1;
        Print() << "Reading weather data " << time << " " << idx1 << " " << later_snapshot_index <<" " << snapshot_file_list.size() << std::endl;

        if (later_snapshot_index >= static_cast<int>(snapshot_file_list.size())) {
            throw std::runtime_error("Error: Not enough .bin files to cover time " + std::to_string(time));
        }

        var_file_prefix = snapshot_file_list[idx1];
        later_snapshot_path = snapshot_file_list[later_snapshot_index];

        LoadForecastStateFields(lev, var_file_prefix, a_nodal_z_coords[lev], forecast_buffer_1);
        LoadForecastStateFields(lev, later_snapshot_path, a_nodal_z_coords[lev], forecast_buffer_2);

        if(!regrid_force_reload){
            last_load_time[lev] = next_load_time[lev];
            next_load_time[lev] += snapshot_interval_sec;
            Print() << "Next forecast time getting updated here " << std::endl;
        }
    }

    double prev_load_time = last_load_time[lev];
    Real coupling_coef1 = static_cast<Real>(1.0 - (time - prev_load_time)/snapshot_interval_sec);
    Real supercool_coef = one - coupling_coef1;

    amrex::Print()<< "The values of coupling_coef1 and supercool_coef are " << coupling_coef1 << " "<< supercool_coef <<std::endl;

    if (coupling_coef1 < zero || coupling_coef1 > one ||
    supercool_coef < zero || supercool_coef > one)
    {
        std::stringstream ss;
        ss << "Interpolation weights for user_spec binary files are incorrect: "
        << "coupling_coef1 = " << coupling_coef1 << ", supercool_coef = " << supercool_coef;
       Abort(ss.str());
    }

    MultiFab& atmsim_mf_cons   = forecast_buffer_interp[lev][Vars::cons];
    MultiFab& atmsim_mf_xvel   = forecast_buffer_interp[lev][Vars::xvel];
    MultiFab& atmsim_mf_yvel   = forecast_buffer_interp[lev][Vars::yvel];
    MultiFab& atmsim_mf_latlon = forecast_buffer_interp[lev][4];

    MultiFab::LinComb(forecast_buffer_interp[lev][Vars::cons],
                      coupling_coef1, forecast_buffer_1[lev][Vars::cons], 0,
                      supercool_coef, forecast_buffer_2[lev][Vars::cons], 0,
                      0, atmsim_mf_cons.nComp(), forecast_buffer_interp[lev][Vars::cons].nGrow());
    MultiFab::LinComb(forecast_buffer_interp[lev][Vars::xvel],
                      coupling_coef1, forecast_buffer_1[lev][Vars::xvel], 0,
                      supercool_coef, forecast_buffer_2[lev][Vars::xvel], 0,
                      0, atmsim_mf_xvel.nComp(), forecast_buffer_interp[lev][Vars::xvel].nGrow());
    MultiFab::LinComb(forecast_buffer_interp[lev][Vars::yvel],
                      coupling_coef1, forecast_buffer_1[lev][Vars::yvel], 0,
                      supercool_coef, forecast_buffer_2[lev][Vars::yvel], 0,
                      0, atmsim_mf_yvel.nComp(), forecast_buffer_interp[lev][Vars::yvel].nGrow());
    MultiFab::LinComb(forecast_buffer_interp[lev][4],
                      coupling_coef1, forecast_buffer_1[lev][4], 0,
                      supercool_coef, forecast_buffer_2[lev][4], 0,
                      0, atmsim_mf_latlon.nComp(), forecast_buffer_interp[lev][4].nGrow());

}

#endif
