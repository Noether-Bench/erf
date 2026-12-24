
#include <ATMSIM.H>
#include <AtmSim_Constants.H>
#include <ATMSIM_Utils.H>
#include <AtmSim_CustomBinaryFiles.H>

#include <tuple>

using namespace amrex;

void
ATMSIM::load_binary_initial_state (int lev, double time_from_origin)
{
    auto& state_vec_new = vars_next[lev];

    if (lev > 0) {
        refresh_ref_state_coarse(lev);
        (*bcfuncs_base[lev])(background_state[lev],0,background_state[lev].nComp(),background_state[lev].nGrowVect());
        FillCoarsePatch(lev, time_from_origin);
        return;
    }

    std::string fname;
    ParmParse pp_packed("sim.custom_binary");
    ParmParse pp("sim");
    int name_count = pp_packed.query("init_file", fname);
    for (const char* old_name : {"custom_binary_file", "hindcast_IC_filename"}) {
        if (!pp.contains(old_name)) { continue; }
        name_count++;
        pp.query(old_name, fname);
        Print() << "WARNING: sim." << old_name << " is deprecated; please replace it by "
                << "sim.custom_binary.init_file" << std::endl;
    }
    if (name_count > 1) {
        Abort("sim.custom_binary.init_file is given more than once, under its former names too");
    }
    if (fname.empty()) {
        Abort("sim.startup_mode = RawBinary needs sim.custom_binary.init_file, the file to read the initial state from");
    }
    Print() << "Initializing level " << lev << " from the user_spec binary file " << fname << std::endl;

    double t_init = 0.0;
    if (timed_binary_input::parse_hours_from_name(fname, t_init)) {
        const double interval = solveConfig.packed_input_interval_hrs;
        for (const auto& [on, folder, key] : {
                 std::tuple<bool, std::string, std::string>{solveConfig.packed_input_lateral_forcing,
                     solveConfig.packed_input_boundary_dir, "sim.custom_binary.boundary_data_dir"},
                 std::tuple<bool, std::string, std::string>{solveConfig.packed_input_surface_forcing,
                     solveConfig.packed_input_surface_dir, "sim.custom_binary.surface_data_dir"}})
        {
            if (!on) { continue; }
            const std::string first = timed_binary_input::list_binary_files(folder, interval, key).front();
            double first_time = 0.0;
            if (timed_binary_input::parse_hours_from_name(first, first_time) && std::abs(first_time - t_init) > 1.e-6) {
                Abort(key + ": its first file, " + first + ", is " + std::to_string(first_time - t_init) +
                      " hours from the initial state, " + fname + "; the forcing takes it as the data at the "
                      "start of the run");
            }
        }
    }

    const BoxArray&            ba = state_vec_new[Vars::cons].boxArray();
    const DistributionMapping& dm = state_vec_new[Vars::cons].DistributionMap();

    MultiFab geo_position(ba, dm, 2, state_vec_new[Vars::cons].nGrowVect());
    LoadFromRawBinary(lev, fname, z_phys_nd[lev],
                             state_vec_new[Vars::cons], state_vec_new[Vars::xvel], state_vec_new[Vars::yvel],
                             state_vec_new[Vars::zvel], geo_position);

    IntVect ngv = state_vec_new[Vars::cons].nGrowVect(); ngv[2] = 0;
    north_mf[lev]    = std::make_unique<MultiFab>(ba2d[lev], dm, 1, ngv);
    lon_fields[lev]    = std::make_unique<MultiFab>(ba2d[lev], dm, 1, ngv);
    sinLatMap_m[lev] = std::make_unique<MultiFab>(ba2d[lev], dm, 1, ngv);
    latCosine_m[lev] = std::make_unique<MultiFab>(ba2d[lev], dm, 1, ngv);
    for (MFIter mfi(*north_mf[lev], TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& gbx = mfi.growntilebox();
        const int  k0  = ba[mfi.index()].smallEnd(2);
        const Array4<Real const>& lat_lon_arr  = geo_position.const_array(mfi);
        const Array4<Real      >& latitude_arr = north_mf[lev]->array(mfi);
        const Array4<Real      >& longitude_arr = lon_fields[lev]->array(mfi);
        const Array4<Real      >& sin_lat_arr = sinLatMap_m[lev]->array(mfi);
        const Array4<Real      >& cos_lat_arr = latCosine_m[lev]->array(mfi);
        ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept
        {
            latitude_arr(i,j,0) = lat_lon_arr(i,j,k0,0);
            longitude_arr(i,j,0) = lat_lon_arr(i,j,k0,1);
            const Real lat_radians = lat_lon_arr(i,j,k0,0) * (PI/Real(180.));
            sin_lat_arr(i,j,0) = std::sin(lat_radians);
            cos_lat_arr(i,j,0) = std::cos(lat_radians);
        });
    }

    const int vap_comp_index = solveConfig.humid_indices.qv;

    MultiFab rho(state_vec_new[Vars::cons], make_alias, ConsDensity_comp, 1);

    MultiFab file_air_density(ba, dm, 1, 0);
    MultiFab::Copy(file_air_density, rho, 0, 0, 1, 0);

    MultiFab pottemp(ba, dm, 1, 0);
    MultiFab::Copy(pottemp, state_vec_new[Vars::cons], RhoPotTemp_comp, 0, 1, 0);
    MultiFab::Divide(pottemp, rho, 0, 0, 1, 0);

    MultiFab qv(ba, dm, 1, 0);
    MultiFab qt(ba, dm, 1, 0);
    qv.setVal(zero);
    qt.setVal(zero);
    if (vap_comp_index >= 0) {
        MultiFab::Copy(qv, state_vec_new[Vars::cons], vap_comp_index, 0, 1, 0);
        MultiFab::Divide(qv, rho, 0, 0, 1, 0);
        int n_moist_total_comps = micro->Get_Field_Moist_Size() - micro->Get_Field_Moist_NumConc_Size();
        make_total_water(state_vec_new[Vars::cons], qt, n_moist_total_comps);
    }

    const bool preserve_theta = true;
    adjust_columns_to_heights(rho, pottemp, qv, qt, z_phys_nd[lev].get(), geom[lev], preserve_theta);

    const int ncomp = state_vec_new[Vars::cons].nComp();
    for (MFIter mfi(state_vec_new[Vars::cons], TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        const Array4<Real      >& cell_state_arr = state_vec_new[Vars::cons].array(mfi);
        const Array4<Real const>& file_air_density_arr = file_air_density.const_array(mfi);
        ParallelFor(bx, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            if (n != ConsDensity_comp) {
                cell_state_arr(i,j,k,n) *= cell_state_arr(i,j,k,ConsDensity_comp) / file_air_density_arr(i,j,k);
            }
        });
    }

    MultiFab hydrostatic_density (background_state[lev], make_alias, ReferenceProfile::base_density_comp , 1);
    MultiFab th_hse_state(background_state[lev], make_alias, ReferenceProfile::base_theta_comp, 1);
    MultiFab vap_hse_base(background_state[lev], make_alias, ReferenceProfile::base_vapor_comp, 1);

    MultiFab::Copy(hydrostatic_density , rho  , 0, 0, 1, 0);
    MultiFab::Copy(th_hse_state, pottemp, 0, 0, 1, 0);
    MultiFab::Copy(vap_hse_base, qv   , 0, 0, 1, 0);

    adjust_columns_to_heights(hydrostatic_density, th_hse_state, vap_hse_base, vap_hse_base, z_phys_nd[lev].get(), geom[lev], preserve_theta);

    refresh_hse_pressure_exner(background_state[lev], solveConfig.rdOverCp);

    background_state[lev].FillBoundary(geom[lev].periodicity());
    (*bcfuncs_base[lev])(background_state[lev],0,background_state[lev].nComp(),background_state[lev].nGrowVect());
}
