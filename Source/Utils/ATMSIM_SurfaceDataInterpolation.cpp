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

void
ATMSIM::LoadSurfaceStateFields (const int lev,
                                const std::string& filename,
                                Vector<MultiFab>& sfc_state_vec)
{
    std::ifstream infile(filename, std::ios::binary);
    if (!infile) {
        Abort("Error: Could not open the surface data file " + filename);
    }
    Vector<Real> x_coord_host, y_coord_host, z_coord_host;
    Vector<Real> sea_temp_h, sensible_flux_h, latent_flux_h, friction_vel_h, land_mask_h;

    int nx, ny, nz, data_count;
    float value;

    infile.read(reinterpret_cast<char*>(&nx), sizeof(int));
    infile.read(reinterpret_cast<char*>(&ny), sizeof(int));
    infile.read(reinterpret_cast<char*>(&nz), sizeof(int));
    infile.read(reinterpret_cast<char*>(&data_count), sizeof(int));

    if (!infile) {
        Abort("Error: Could not read nx, ny, nz and data_count from the surface data file " + filename);
    }

    if (nx < 1 || ny < 1 || nz < 1) {
        Abort("Error: the surface data file " + filename + " has nx = " + std::to_string(nx) +
              ", ny = " + std::to_string(ny) + ", nz = " + std::to_string(nz) +
              "; each must be at least 1");
    }
    if (data_count < 5) {
        Abort("Error: the surface data file " + filename + " has data_count = " + std::to_string(data_count) +
              "; at least 5 fields (SST, sensible heat flux, latent heat flux, friction velocity, land-sea mask) are needed");
    }

    amrex::Gpu::DeviceVector<Real> x_coord_d(nx*ny*nz), y_coord_d(nx*ny*nz), z_coord_d(nz);
    for(int i=0; i<nx; i++) {
        infile.read(reinterpret_cast<char*>(&value), sizeof(float));
        x_coord_host.emplace_back(value);
    }
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, x_coord_host.begin(), x_coord_host.end(), x_coord_d.begin());

    for(int j=0; j<ny; j++) {
        infile.read(reinterpret_cast<char*>(&value), sizeof(float));
        y_coord_host.emplace_back(value);
    }
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, y_coord_host.begin(), y_coord_host.end(), y_coord_d.begin());

    for(int k=0; k<nz; k++) {
        infile.read(reinterpret_cast<char*>(&value), sizeof(float));
        z_coord_host.emplace_back(value);
    }
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, z_coord_host.begin(), z_coord_host.end(), z_coord_d.begin());


    Vector<Real>* host_field_ptr = nullptr;
    Vector<Real> dummy_host_vec;

    Real* x_coord_d_ptr = x_coord_d.data();
    Real* y_coord_d_ptr = y_coord_d.data();

    Real x_step = (nx > 1) ? (x_coord_host[nx-1]-x_coord_host[0])/(nx-1) : Real(0);
    Real y_step = (ny > 1) ? (y_coord_host[ny-1]-y_coord_host[0])/(ny-1) : Real(0);

    for(int idx=0; idx<data_count; idx++){
        if(idx == 0){
            host_field_ptr = &sea_temp_h;
        } else if (idx==1) {
            host_field_ptr = &sensible_flux_h;
        } else if (idx==2) {
            host_field_ptr = &latent_flux_h;
        } else if (idx==3) {
            host_field_ptr = &friction_vel_h;
        } else if(idx==4) {
            host_field_ptr = &land_mask_h;
        } else {
            dummy_host_vec.clear();
            host_field_ptr = &dummy_host_vec;
        }
        for(int k=0; k<nz; k++) {
            for(int j=0; j<ny; j++) {
                for(int i=0; i<nx; i++) {
                    infile.read(reinterpret_cast<char*>(&value), sizeof(float));
                    host_field_ptr->emplace_back(value);
                }
            }
        }
    }

    if (!infile) {
        Abort("Error: the surface data file " + filename + " ended before all of its " +
              std::to_string(data_count) + " fields of " + std::to_string(nx) + " x " +
              std::to_string(ny) + " x " + std::to_string(nz) + " values were read");
    }

    infile.close();

    amrex::Gpu::DeviceVector<Real> land_mask_d(nx*ny*nz), sea_temp_d(nx*ny*nz);

    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, land_mask_h.begin(), land_mask_h.end(), land_mask_d.begin());
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, sea_temp_h.begin(), sea_temp_h.end(), sea_temp_d.begin());

    Real* land_mask_d_ptr = land_mask_d.data();
    Real* sea_temp_d_ptr   = sea_temp_d.data();

    const auto prob_lo  = geom[lev].ProbLoArray();
    const auto dx       = geom[lev].CellSizeArray();

    sfc_state_vec[lev].setVal(zero);

    for (amrex::MFIter mfi(sfc_state_vec[lev]); mfi.isValid(); ++mfi) {
        const Box gbx = mfi.growntilebox();
        const Array4<Real>& surface_arr = sfc_state_vec[lev].array(mfi);

        ParallelFor(gbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            if (k != 0) { return; }

            const Real x        = prob_lo[0] + (i + half_value) * dx[0];
            const Real y        = prob_lo[1] + (j + half_value) * dx[1];

            Real tmp_land_mask, tmp_sea_temp;

            bilinear_sample_2d(x_coord_d_ptr, y_coord_d_ptr,
                                      x_step, y_step,
                                      nx, ny,
                                      x, y,
                                      land_mask_d_ptr, tmp_land_mask);

            bilinear_sample_2d(x_coord_d_ptr, y_coord_d_ptr,
                                      x_step, y_step,
                                      nx, ny,
                                      x, y,
                                      sea_temp_d_ptr, tmp_sea_temp);

            surface_arr(i, j, 0, 0) = std::min(tmp_land_mask, amrex::Real(1.0));
            surface_arr(i, j, 0, 1) = tmp_sea_temp;
        });
    }

}

void
ATMSIM::InterpolateSurfaceForcing (const int lev,
                               const double time,
                               amrex::Vector<std::unique_ptr<amrex::MultiFab>>& a_nodal_z_coords,
                               bool regrid_force_reload)
{

    static amrex::Vector<double> next_load_time;
    static amrex::Vector<double> last_load_time;

    const int nlevs = a_nodal_z_coords.size();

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

        std::string folder = solveConfig.packed_input_surface_dir;

        const std::vector<std::string> snapshot_file_list =
            timed_binary_input::list_binary_files(folder, solveConfig.packed_input_interval_hrs,
                                            "sim.custom_binary.surface_data_dir");

        std::string var_file_prefix, later_snapshot_path;

        int idx1 = static_cast<int>(time / snapshot_interval_sec);
        int later_snapshot_index = static_cast<int>(time / snapshot_interval_sec)+1;
        Print() << "Reading surface data " << time << " " << idx1 << " " << later_snapshot_index <<" " << snapshot_file_list.size() << std::endl;

        if (later_snapshot_index >= static_cast<int>(snapshot_file_list.size())) {
            throw std::runtime_error("Error: Not enough .bin files to cover time " + std::to_string(time));
        }

        var_file_prefix = snapshot_file_list[idx1];
        later_snapshot_path = snapshot_file_list[later_snapshot_index];

        LoadSurfaceStateFields(lev, var_file_prefix, sfc_state_a);
        LoadSurfaceStateFields(lev, later_snapshot_path, sfc_state_b);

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

    MultiFab& blended_surface_mf   = sfc_state_mid[lev];

    MultiFab::LinComb(sfc_state_mid[lev],
                      coupling_coef1, sfc_state_a[lev], 0,
                      supercool_coef, sfc_state_b[lev], 0,
                      0, blended_surface_mf.nComp(), blended_surface_mf.nGrow());

}


void
ATMSIM::load_raw_surface_fields (int lev, bool require_mask_match)
{
    if (!solveConfig.packed_input_surface_forcing) { return; }
    if (lev >= static_cast<int>(sfc_state_mid.size()) || sfc_state_mid[lev].empty()) { return; }

    const MultiFab& surf = sfc_state_mid[lev];
    IntVect ngv = surf.nGrowVect(); ngv[2] = 0;

    if (sst_by_lev[lev].empty()) { sst_by_lev[lev].resize(1); }
    if (!sst_by_lev[lev][0]) {
        sst_by_lev[lev][0] = std::make_unique<MultiFab>(surf.boxArray(), surf.DistributionMap(), 1, ngv);
    }
    MultiFab::Copy(*sst_by_lev[lev][0], surf, 1, 0, 1, ngv);

    const bool run_sets_mask = (solveConfig.startup_mode == InitialSource::MESOInput ||
                           solveConfig.startup_mode == InitialSource::PreprocFiles);
    iMultiFab& land_flag = *land_flag_lev[lev][0];
    const IntVect ngm = amrex::min(ngv, land_flag.nGrowVect());

    ReduceOps<ReduceOpSum, ReduceOpSum, ReduceOpSum> reduce_op;
    ReduceData<int, int, int> reduce_data(reduce_op);
    using ReduceTuple = typename decltype(reduce_data)::Type;

    for (MFIter mfi(land_flag); mfi.isValid(); ++mfi)
    {
        const Box& gbx = mfi.growntilebox(ngm);
        const Box& vbx = mfi.validbox();
        const Array4<int       >& mask_arr = land_flag.array(mfi);
        const Array4<Real const>& surface_arr = surf.const_array(mfi);
        if (!run_sets_mask) {
            ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                mask_arr(i,j,k) = (surface_arr(i,j,k,0) > half_value) ? 1 : 0;
            });
        }
        reduce_op.eval(vbx, reduce_data,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) -> ReduceTuple
        {
            const bool file_cell_is_land = (surface_arr(i,j,k,0) > half_value);
            const bool run_cell_is_land  = (mask_arr(i,j,k) != 0);
            const Real sst = surface_arr(i,j,k,1);
            const bool sea_temp_unusable = !run_cell_is_land && !(sst >= Real(200.) && sst <= Real(350.));
            return { sea_temp_unusable ? 1 : 0, (run_cell_is_land && !file_cell_is_land) ? 1 : 0, (!run_cell_is_land && file_cell_is_land) ? 1 : 0 };
        });
    }
    auto counts = reduce_data.value();
    int n_sea_temp_unusable    = amrex::get<0>(counts);
    int n_run_land_file_water = amrex::get<1>(counts);
    int n_run_water_file_land = amrex::get<2>(counts);
    ParallelDescriptor::ReduceIntSum(n_sea_temp_unusable);
    ParallelDescriptor::ReduceIntSum(n_run_land_file_water);
    ParallelDescriptor::ReduceIntSum(n_run_water_file_land);

    if (n_sea_temp_unusable > 0) {
        Abort("sim.custom_binary.surface_forcing: " + std::to_string(n_sea_temp_unusable) + " cells of level " +
              std::to_string(lev) + " are water but have no SST between 200 K and 350 K in the surface "
              "files (in " + solveConfig.packed_input_surface_dir + ")");
    }

    if (run_sets_mask && require_mask_match && solveConfig.packed_input_mask_check != "off" &&
        n_run_land_file_water + n_run_water_file_land > 0)
    {
        const std::string msg = "sim.custom_binary.surface_forcing at level " + std::to_string(lev) +
            ": the land mask of the file that initializes the level and that of the surface files (in " +
            solveConfig.packed_input_surface_dir + ") disagree on " +
            std::to_string(n_run_land_file_water + n_run_water_file_land) + " cells: " + std::to_string(n_run_land_file_water) +
            " are land in the run and water in the surface files, " + std::to_string(n_run_water_file_land) +
            " water in the run and land in the surface files.  The run keeps its own mask, so the SST "
            "of the surface files is used only where the run has water.  Set "
            "sim.custom_binary.mask_check = warn (or off) to run anyway.";
        if (solveConfig.packed_input_mask_check == "abort") { Abort(msg); }
        Print() << "WARNING: " << msg << std::endl;
    }

    static bool warning_printed = false;
    if (!run_sets_mask && !warning_printed && ParmParse("sim").contains("on_land")) {
        Print() << "WARNING: sim.on_land is ignored: with sim.custom_binary.surface_forcing the land-sea mask "
                << "comes from the surface files" << std::endl;
        warning_printed = true;
    }
}

#endif
