
#include <ATMSIM_WindPark.H>
#include <filesystem>
#include <dirent.h>
#include <algorithm>
#include <cstdio>
#include <memory>

using namespace amrex;

namespace {
using VtkFileHandle = std::unique_ptr<FILE, int(*)(FILE*)>;
}

void
TurbineArray::load_array_tables (std::string turbine_array_loc_table,
                       std::string turbine_array_spec_table,
                       bool x_y, bool geodetic_coords,
                       const Real turbine_array_x_shift,
                       const Real turbine_array_y_shift)
{
    amrex::Print() << "Reading wind turbine locations table" << "\n";
    load_location_table(turbine_array_loc_table,
                                  x_y, geodetic_coords,
                                  turbine_array_x_shift, turbine_array_y_shift);

    amrex::Print() << "Reading wind turbine specifications table" << "\n";
    load_spec_table(turbine_array_spec_table);
}

void
TurbineArray::load_location_table (const std::string turbine_array_loc_table,
                                         bool x_y, bool geodetic_coords,
                                         const Real turbine_array_x_shift,
                                         const Real turbine_array_y_shift)
{
    if(x_y) {
        init_array_xy(turbine_array_loc_table);
    }
    else if(geodetic_coords) {
        init_array_latlon(turbine_array_loc_table, turbine_array_x_shift, turbine_array_y_shift);
    }
    else {
        amrex::Abort("Are you using windfarms? For wind_farm_obj simulations, the inputs need to have an"
                     " entry sim.turbine_array_loc_type which should be either geodetic_coords or x_y. \n");
    }

    set_turbine_positions(x_loc_arr, y_loc_arr);
}

void
TurbineArray::init_array_latlon (const std::string turbine_array_loc_table,
                                 const Real turbine_array_x_shift,
                                 const Real turbine_array_y_shift)
{
    x_loc_arr.clear();
    y_loc_arr.clear();

    std::ifstream file(turbine_array_loc_table);
    if (!file.is_open()) {
        amrex::Error("Wind turbines location table not found. Either the inputs is missing the"
                     " sim.turbine_array_loc_table entry or the file specified in the entry " + turbine_array_loc_table + " is missing.");
    }
    Vector<Real> lat, lon;
    Real first_num, second_num, third_num;

    while (file >> first_num >> second_num >> third_num) {

        if(std::fabs(first_num) > Real(90.0)) {
            amrex::Error("The value of geo_latitude for entry " + std::to_string(lat.size() + 1) +
                         " in " + turbine_array_loc_table + " should be within -90 and 90");
        }

        if(std::fabs(second_num) > Real(180.0)) {
            amrex::Error("The value of geo_longitude for entry " + std::to_string(lat.size() + 1) +
                         " in " + turbine_array_loc_table + " should be within -180 and 180");
        }
        lat.push_back(first_num);
        lon.push_back(second_num);
    }
    file.close();

    Real earth_radius = Real(6371.0e3);
    Real meters_per_lat_degree = earth_radius*two*M_PI/(two*Real(180.0));

    ParmParse pp("sim");
    std::string usgs_terrain_file;
    auto usgs_file_given = pp.queryAdd("terrain_file_name_USGS",usgs_terrain_file);
    Real ref_longitude, ref_latitude;

    if (usgs_file_given) {
        std::ifstream usgs_terrain_input(usgs_terrain_file);
        if (!usgs_terrain_input.is_open()) {
            amrex::Error("Could not open the file " + usgs_terrain_file + " specified by the inputs file entry"
                         " sim.terrain_file_name_USGS. Either correct the entry or remove it, in which"
                         " case the reference point is taken from the turbine locations.");
        }
        usgs_terrain_input >> ref_longitude >> ref_latitude;
        if (usgs_terrain_input.fail()) {
            amrex::Error("Could not read the reference geo_longitude and geo_latitude from the first line of "
                         + usgs_terrain_file + ", specified by the inputs file entry sim.terrain_file_name_USGS.");
        }
        usgs_terrain_input.close();
        ref_longitude = ref_longitude*M_PI/Real(180.0);
        ref_latitude = ref_latitude*M_PI/Real(180.0);
    } else {
        Real lat_lower = *std::min_element(lat.begin(), lat.end());
        Real lon_lower = *std::min_element(lon.begin(), lon.end());

        ref_longitude = lon_lower*M_PI/Real(180.0);
        ref_latitude = lat_lower*M_PI/Real(180.0);
    }


    for(int it=0;it<lat.size();it++){
        lat[it] = lat[it]*M_PI/Real(180.0);
        lon[it] = lon[it]*M_PI/Real(180.0);
        Real latitude_diff = (lat[it] - ref_latitude);
        Real longitude_diff = (lon[it] - ref_longitude);

        Real term1 = amrex::Math::powi<2>(sin(latitude_diff/two));
        Real term2 = cos(lat[it])*cos(ref_latitude)*amrex::Math::powi<2>(sin(longitude_diff/two));
        Real dist =  two*earth_radius*std::asin(std::sqrt(term1 + term2));
        Real turb_y_offset = latitude_diff * meters_per_lat_degree * Real(180.0)/M_PI ;

        if(dist<turb_y_offset){
            if(std::fabs(dist-turb_y_offset)<1e-8){
                dist=turb_y_offset;
            }
            else{
                Abort("The value of dist is less than turb_y_offset "+ std::to_string(dist) + " " + std::to_string(turb_y_offset));
            }
        }
        Real tmp = amrex::Math::powi<2>(dist) - amrex::Math::powi<2>(turb_y_offset);

        if(std::fabs(tmp)<1e-8){
            tmp = zero;
        }
        Real turb_x_offset = std::sqrt(tmp);


        if (!(longitude_diff >= zero)) {
            x_loc_arr.push_back(-turb_x_offset);
        } else {
            x_loc_arr.push_back(turb_x_offset);
        }
        y_loc_arr.push_back(turb_y_offset);
    }

    std::transform(x_loc_arr.begin(), x_loc_arr.end(), x_loc_arr.begin(),
                   [=](Real x){ return x + turbine_array_x_shift; });
    std::transform(y_loc_arr.begin(), y_loc_arr.end(), y_loc_arr.begin(),
                   [=](Real y){ return y + turbine_array_y_shift; });
}

void
TurbineArray::init_array_xy (const std::string turbine_array_loc_table)
{
    std::ifstream file(turbine_array_loc_table);
    if (!file.is_open()) {
        amrex::Error("Wind turbines location table not found. Either the inputs is missing the"
                     " sim.turbine_array_loc_table entry or the file specified in the entry " + turbine_array_loc_table + " is missing.");
    }
    Real first_num, second_num;

    x_loc_arr.clear();
    y_loc_arr.clear();

    while (file >> first_num >> second_num) {
        first_num = first_num + 1e-3;
        second_num = second_num + 1e-3;
        x_loc_arr.push_back(first_num);
        y_loc_arr.push_back(second_num);
    }
    file.close();
}


void
TurbineArray::load_spec_table (const std::string turbine_array_spec_table)
{

    std::ifstream turb_spec_input(turbine_array_spec_table);
    if (!turb_spec_input.is_open()) {
        Error("Wind farm specifications table not found. Either the inputs is missing the "
                      "sim.turbine_array_spec_table entry or the file specified in the entry - " + turbine_array_spec_table + " is missing.");
    }
    else {
        Print() << "Reading in wind farm specifications table: " << turbine_array_spec_table << "\n";
    }

    int nlines = 0;
    if (!(turb_spec_input >> nlines) || nlines < 2) {
        Abort("The first line of " + turbine_array_spec_table + " must be the number of power-curve "
              "entries, at least 2. Aborting.....");
    }
    wind_speed_mf.resize(nlines);
    thrust_curve.resize(nlines);
    power.resize(nlines);

    Real disk_diameter;
    if (!(turb_spec_input >> hub_altitude >> disk_diameter >> static_thrust_coef >> rated_power)) {
        Abort("Could not read the hub height, rotor diameter, standing thrust coefficient and "
              "nominal power from the second line of " + turbine_array_spec_table + ". Aborting.....");
    }
    disk_radius = disk_diameter*half_value;
    if(disk_radius > hub_altitude) {
        Abort("The blade length is more than the hub height. Check the second line in wind-turbine-1.tbl. Aborting.....");
    }
    if(static_thrust_coef > one) {
        Abort("The standing thrust coefficient is greater than one. Check the second line in wind-turbine-1.tbl. Aborting.....");
    }

    for(int iline=0;iline<nlines;iline++){
        if (!(turb_spec_input >> wind_speed_mf[iline] >> thrust_curve[iline] >> power[iline])) {
            Abort(turbine_array_spec_table + " has fewer than the " + std::to_string(nlines) +
                  " power-curve entries its first line gives. Aborting.....");
        }
        if(thrust_curve[iline] > one) {
            Abort("The thrust coefficient is greater than one. Check wind-turbine-1.tbl. Aborting.....");
        }
    }
    turb_spec_input.close();

    set_turbine_params(disk_radius, hub_altitude, static_thrust_coef,
                  wind_speed_mf, thrust_curve, power);

}

void
TurbineArray::load_rotor_blade_table (const std::string turbine_array_blade_table)
{
    section_radii.clear(); blade_twist.clear(); blade_chord.clear();

    std::ifstream filename(turbine_array_blade_table);
    std::string line;
    Real temp, file_col_a, table_value_a, table_value_b;
    if (!filename.is_open()) {
        Error("You are using a generalized actuator disk model based on blade element theory. This needs info of blades."
                      " An entry sim.turbine_array_blade_table is needed. Either the entry is missing or the file specified"
                      " in the entry - " + turbine_array_blade_table + " is missing.");
    }
    else {
        Print() << "Reading in wind farm blade table: " << turbine_array_blade_table << "\n";


        for (int i = 0; i < 6; ++i) {
            if (!std::getline(filename, line)) {
                Error("The blade table " + turbine_array_blade_table + " ends inside its 6-line header.");
            }
        }

        while(filename >> file_col_a >> temp >> temp >> temp >> table_value_a >> table_value_b >> temp) {
            section_radii.push_back(file_col_a);
            blade_twist.push_back(table_value_a);
            blade_chord.push_back(table_value_b);
        }
        set_blade_geometry(section_radii, blade_twist, blade_chord);
        n_radial_stations = section_radii.size();
    }
}

void
TurbineArray::load_rotor_spec_table_extra (const std::string turbine_array_extra_table)
{
    velocity.clear(); C_P.clear(); C_T.clear(); rpm_table.clear(); pitch_table.clear();

    std::ifstream file(turbine_array_extra_table);

    if (!(!file.is_open())) {
        printf("Reading in turbine_array_extra_table %s", turbine_array_extra_table.c_str());
    } else {
        Abort("Error: You are using generalized wind farms option. This requires an input file sim.turbine_array_extra_table."
              " Either this entry is missing in the inputs or the file specified -" + turbine_array_extra_table + " does"
              " not exist. Exiting...");
    }

    std::string header;
    std::getline(file, header);

    double V, Cp, Ct, rpm, pitch_setting, temp;

    while (file >> V) {
        char comma;
        file >> comma >> Cp >> comma >> Ct >> comma >> temp >> comma >> temp >> comma
             >> temp >> comma >> rpm >> comma >> pitch_setting >> comma >> temp;

        velocity.push_back(V);
        C_P.push_back(Cp);
        C_T.push_back(Ct);
        rpm_table.push_back(rpm);
        pitch_table.push_back(pitch_setting);
    }

    set_turbine_curves(velocity, C_P, C_T, rpm_table, pitch_table);
}


void
TurbineArray::load_airfoil_tables (const std::string turbine_array_airfoil_tables,
                                        const std::string turbine_array_blade_table)
{
    DIR* dir;
    struct dirent* entry;
    std::vector<std::string> files;

    if ((dir = opendir(turbine_array_airfoil_tables.c_str())) == nullptr) {
       Abort("You are using a generalized actuator disk model based on blade element theory. This needs info of airfoil"
             " cross sections over the span of the blade. There needs to be an entry sim.airfoil_tables which is the directory that"
             " contains the angle of attack, Cl, Cd data for each airfoil cross-section. Either the entry is missing or the directory specified"
             " in the entry - " + turbine_array_airfoil_tables + " is missing. Exiting...");
    }

    while ((entry = readdir(dir)) != nullptr) {
        if (std::string(entry->d_name) == "." || std::string(entry->d_name) == "..") {
            continue;
        }
        files.emplace_back(turbine_array_airfoil_tables + "/" + entry->d_name);
    }

    closedir(dir);

    if (files.empty()) {
        Abort("It seems the directory containing the info of airfoil cross sections of the blades - " + turbine_array_airfoil_tables +
              " is empty. Exiting...");
    }

    if(files.size() != static_cast<long double>(n_radial_stations)) {
        printf("There are %d airfoil sections in the last column of %s. But the number"
               " of files in %s is only %ld.\n", n_radial_stations, turbine_array_blade_table.c_str(),
                turbine_array_airfoil_tables.c_str(), files.size());
        Abort("The number of blade sections from " + turbine_array_blade_table + " should match the number of"
              " files in " + turbine_array_airfoil_tables + ". Exiting...");
    }

    std::sort(files.begin(), files.end());

    int count = 0;
    section_incidence.assign(n_radial_stations, {});
    blade_airfoil_lift.assign(n_radial_stations, {});
    blade_airfoil_drag.assign(n_radial_stations, {});
    for (const auto& airfoilTablePath : files) {
        std::ifstream filename(airfoilTablePath.c_str());

        if (!filename.is_open()) {
            Abort("Could not open the airfoil section file " + airfoilTablePath + " found in the directory " +
                  turbine_array_airfoil_tables + ". Exiting...");
        }

           std::cout << "Reading file: " << airfoilTablePath << std::endl;

        std::string line;
        for (int i = 0; i < 54; ++i) {
            if (std::getline(filename, line)) {
            }
        }

        Real file_col_a, table_value_a, table_value_b, temp;

        while(filename >> file_col_a >> table_value_a >> table_value_b >> temp) {
            section_incidence[count].push_back(file_col_a);
            blade_airfoil_lift[count].push_back(table_value_a);
            blade_airfoil_drag[count].push_back(table_value_b);
        }
        count++;
    }

    set_blade_airfoil_data(section_incidence, blade_airfoil_lift, blade_airfoil_drag);
}

void
TurbineArray::fill_turbine_count_mf (const Geometry& geom,
                               MultiFab& mf_turbine_count,
                               std::unique_ptr<MultiFab>& z_phys_nd,
                               bool reset_z_positions)
{
    if (reset_z_positions) { turb_z.assign(x_loc_arr.size(), zero); }
    Vector<int> turb_claim_flags;
    turb_claim_flags.resize(x_loc_arr.size(),0);

    amrex::Gpu::DeviceVector<Real> dev_turb_x(x_loc_arr.size());
    amrex::Gpu::DeviceVector<Real> dev_turb_y(y_loc_arr.size());
    amrex::Gpu::DeviceVector<Real> dev_turb_z(x_loc_arr.size());
    amrex::Gpu::DeviceVector<int> dev_turb_claim_flag(x_loc_arr.size());
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, x_loc_arr.begin(), x_loc_arr.end(), dev_turb_x.begin());
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, y_loc_arr.begin(), y_loc_arr.end(), dev_turb_y.begin());
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, turb_z.begin(), turb_z.end(), dev_turb_z.begin());
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, turb_claim_flags.begin(), turb_claim_flags.end(), dev_turb_claim_flag.begin());

    Real* dev_turb_x_ptr       = dev_turb_x.data();
    Real* dev_turb_y_ptr       = dev_turb_y.data();
    Real* dev_turb_z_ptr       = dev_turb_z.data();
    int* dev_turb_claim_flag_ptr = dev_turb_claim_flag.data();

    mf_turbine_count.setVal(0);

    int i_lower = geom.Domain().smallEnd(0); int i_upper = geom.Domain().bigEnd(0);
    int j_lower = geom.Domain().smallEnd(1); int j_upper = geom.Domain().bigEnd(1);
    auto dx = geom.CellSizeArray();
    if(dx[0]<= 1e-3 or dx[1]<=1e-3 or dx[2]<= 1e-3) {
        Abort("The value of grid spacing for wind farm parametrization cannot be less than 1e-3 m. "
              "It should be usually of order 1 m");
    }
    auto domain_origin = geom.ProbLoArray();
    auto DomainHighCoords = geom.ProbHiArray();
    int turb_total = x_loc_arr.size();

    bool has_terrain = z_phys_nd ? true: false;
    const bool locate_turb_z = has_terrain && reset_z_positions;

    const int k0 = geom.Domain().smallEnd(2);

    for ( MFIter mfi(mf_turbine_count,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx     = mfi.tilebox();
        auto  turbine_count_arr = mf_turbine_count.array(mfi);
        const Array4<const Real> z_node_arr = (has_terrain) ? z_phys_nd->const_array(mfi) : Array4<const Real>{};
        ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            int li = amrex::min(amrex::max(i, i_lower), i_upper);
            int lj = amrex::min(amrex::max(j, j_lower), j_upper);

            Real x1 = domain_origin[0] + li*dx[0];
            Real x2 = domain_origin[0] + (li+1)*dx[0];
            Real y1 = domain_origin[1] + lj*dx[1];
            Real y2 = domain_origin[1] + (lj+1)*dx[1];

            for(int it=0; it<turb_total; it++){
                if( dev_turb_x_ptr[it]+1e-3 > x1 and dev_turb_x_ptr[it]+1e-3 < x2 and
                    dev_turb_y_ptr[it]+1e-3 > y1 and dev_turb_y_ptr[it]+1e-3 < y2){
                    turbine_count_arr(i,j,k,0) = turbine_count_arr(i,j,k,0) + 1;
                    if (locate_turb_z and k == k0) {
                        int expected = 0;
                        int desired = 1;
                        if (Gpu::Atomic::CAS(&dev_turb_claim_flag_ptr[it], expected, desired) == expected) {
                            Gpu::Atomic::Add(&dev_turb_z_ptr[it], z_node_arr(i, j, k0));
                        }
                    }
                }
            }
        });
    }

    mf_turbine_count.FillBoundary(geom.periodicity());

    if (!reset_z_positions) { return; }

    Gpu::copy(Gpu::deviceToHost, dev_turb_z.begin(), dev_turb_z.end(), turb_z.begin());
    Gpu::copy(Gpu::deviceToHost, dev_turb_claim_flag.begin(), dev_turb_claim_flag.end(), turb_claim_flags.begin());

    amrex::ParallelAllReduce::Sum(turb_z.data(),
                                  turb_z.size(),
                                  amrex::ParallelContext::CommunicatorAll());

    amrex::ParallelAllReduce::Sum(turb_claim_flags.data(),
                                  turb_claim_flags.size(),
                                  amrex::ParallelContext::CommunicatorAll());

    set_turbine_z_positions(turb_z);

    for(int it=0;it<turb_total;it++) {
        if(has_terrain and
           x_loc_arr[it] > domain_origin[0] and
           x_loc_arr[it] < DomainHighCoords[0] and
           y_loc_arr[it] > domain_origin[1] and
           y_loc_arr[it] < DomainHighCoords[1]    ) {
            if(turb_claim_flags[it] != 1) {
                Abort("Wind turbine " + std::to_string(it) + "has been counted " + std::to_string(turb_claim_flags[it]) + " times" +
                      " It should have been counted only once. Aborting....");
            }
        }
    }

}

void
TurbineArray::fill_sample_mask_meso_mf (const Geometry& geom,
                                                MultiFab& mf_sample_mask,
                                                const MultiFab& mf_turbine_count,
                                                std::unique_ptr<MultiFab>& z_phys_nd,
                                                const std::unique_ptr<MultiFab>& z_surface_node)
{
    mf_sample_mask.setVal(-1.0);

    Real dev_hub_height = hub_altitude;

    amrex::Gpu::DeviceVector<Real> dev_turb_x(x_loc_arr.size());
    amrex::Gpu::DeviceVector<Real> dev_turb_y(y_loc_arr.size());
    amrex::Gpu::DeviceVector<Real> dev_turb_z(x_loc_arr.size());
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, x_loc_arr.begin(), x_loc_arr.end(), dev_turb_x.begin());
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, y_loc_arr.begin(), y_loc_arr.end(), dev_turb_y.begin());
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, turb_z.begin(), turb_z.end(), dev_turb_z.begin());

    int i_lower = geom.Domain().smallEnd(0); int i_upper = geom.Domain().bigEnd(0);
    int j_lower = geom.Domain().smallEnd(1); int j_upper = geom.Domain().bigEnd(1);
    int zbox_lo = geom.Domain().smallEnd(2); int zbox_hi = geom.Domain().bigEnd(2);

    const bool has_terrain = (z_phys_nd != nullptr);
    auto dx = geom.CellSizeArray();
    auto domain_origin = geom.ProbLoArray();

    for ( MFIter mfi(mf_sample_mask,TilingIfNotGPU()); mfi.isValid(); ++mfi) {

        const Box& gbx    = mfi.growntilebox(1);
        auto  disk_mark_arr = mf_sample_mask.array(mfi);
        auto  turbine_count_arr = mf_turbine_count.array(mfi);
        const Array4<const Real> z_node_arr = (has_terrain) ? z_phys_nd->const_array(mfi) : Array4<const Real>{};
        const Array4<const Real> surface_height_arr = (has_terrain) ? z_surface_node->const_array(mfi) : Array4<const Real>{};

        ParallelFor(gbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            if(turbine_count_arr(i,j,k,0) > 0) {
                int li = amrex::min(amrex::max(i, i_lower), i_upper);
                int lj = amrex::min(amrex::max(j, j_lower), j_upper);
                int lk = amrex::min(amrex::max(k, zbox_lo), zbox_hi);

                Real z1 = (has_terrain) ? z_node_arr(li,lj,lk  ) : domain_origin[2] +  lk   *dx[2];
                Real z2 = (has_terrain) ? z_node_arr(li,lj,lk+1) : domain_origin[2] + (lk+1)*dx[2];

                Real turb_hub_z = ((has_terrain) ? surface_height_arr(li,lj,0) : domain_origin[2] + zbox_lo*dx[2]) + dev_hub_height;
                if (turb_hub_z+1e-3 > z1 and turb_hub_z+1e-3 < z2) {
                    disk_mark_arr(i,j,k,0) = one;
                }
            }
        });
    }
}


void
TurbineArray::fill_sample_mask_mf (const Geometry& geom,
                               MultiFab& mf_sample_mask,
                               const Real& sampling_distance_by_diameter,
                               const Real& turbine_disk_angle,
                               std::unique_ptr<MultiFab>& z_phys_center)
{
    Gpu::DeviceVector<Real> dev_turb_x(x_loc_arr.size());
    Gpu::DeviceVector<Real> dev_turb_y(y_loc_arr.size());
    Gpu::DeviceVector<Real> dev_turb_z(turb_z.size());

    Gpu::copy(Gpu::hostToDevice, x_loc_arr.begin(), x_loc_arr.end(), dev_turb_x.begin());

    Gpu::copy(Gpu::hostToDevice, y_loc_arr.begin(), y_loc_arr.end(), dev_turb_y.begin());

    Gpu::copy(Gpu::hostToDevice, turb_z.begin(), turb_z.end(), dev_turb_z.begin());

    Real dev_disk_radius = disk_radius;
    Real dev_hub_height = hub_altitude;
    Real dev_probe_offset = sampling_distance_by_diameter * two * disk_radius;

    Real* dev_turb_x_ptr = dev_turb_x.data();
    Real* dev_turb_y_ptr = dev_turb_y.data();
    Real* dev_turb_z_ptr = dev_turb_z.data();

    mf_sample_mask.setVal(-1.0);

    const int i_lower = geom.Domain().smallEnd(0);
    const int i_upper = geom.Domain().bigEnd(0);
    const int j_lower = geom.Domain().smallEnd(1);
    const int j_upper = geom.Domain().bigEnd(1);
    const int zbox_lo = geom.Domain().smallEnd(2);
    const int zbox_hi = geom.Domain().bigEnd(2);

    auto dx = geom.CellSizeArray();
    auto domain_origin = geom.ProbLoArray();

    const int turb_total = static_cast<int>(x_loc_arr.size());

    Real pottemp = turbine_disk_angle * M_PI / Real(180.0) - half_value * M_PI;

    set_disk_yaw_angle(pottemp);
    my_disk_yaw_angle = pottemp;

    Real nx = -std::cos(pottemp);
    Real ny = -std::sin(pottemp);


    int host_overlap_state[3] = {0, -1, -1};

    Gpu::DeviceVector<int> dev_overlap_state(3);

    Gpu::copy(Gpu::hostToDevice, host_overlap_state, host_overlap_state + 3, dev_overlap_state.begin());

    int* dev_overlap_state_ptr = dev_overlap_state.data();


    for (MFIter mfi(mf_sample_mask, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& gbx = mfi.growntilebox(1);

        auto disk_mark_arr = mf_sample_mask.array(mfi);

        const Array4<const Real>& center_height_arr = z_phys_center->const_array(mfi);

        ParallelFor(
            gbx,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                int ii = amrex::min(amrex::max(i, i_lower), i_upper);
                int jj = amrex::min(amrex::max(j, j_lower), j_upper);
                int kk = amrex::min(amrex::max(k, zbox_lo), zbox_hi);


                Real x1 = domain_origin[0] + ii * dx[0];
                Real x2 = domain_origin[0] + (ii + 1) * dx[0];

                Real y1 = domain_origin[1] + jj * dx[1];
                Real y2 = domain_origin[1] + (jj + 1) * dx[1];


                Real z = center_height_arr(ii, jj, kk);

                int check_int = 0;
                int first_covering_turb = -1;

                for (int it = 0; it < turb_total; ++it)
                {
                    Real z0 = dev_turb_z_ptr[it];


                    Real x0 = dev_turb_x_ptr[it] + dev_probe_offset * nx;

                    Real y0 = dev_turb_y_ptr[it] + dev_probe_offset * ny;

                    bool cell_hit_flag =
                        cell_in_disk(
                            x1, x2, y1, y2,
                            x0, y0,
                            nx, ny,
                            dev_hub_height + z0,
                            dev_disk_radius,
                            z);

                    if (cell_hit_flag)
                    {
                        disk_mark_arr(i, j, k, 0) = it;
                    }


                    x0 = dev_turb_x_ptr[it];
                    y0 = dev_turb_y_ptr[it];

                    cell_hit_flag =
                        cell_in_disk(
                            x1, x2, y1, y2,
                            x0, y0,
                            nx, ny,
                            dev_hub_height + z0,
                            dev_disk_radius,
                            z);

                    if (cell_hit_flag)
                    {
                        disk_mark_arr(i, j, k, 1) = it;

                        if (check_int == 0)
                        {
                            first_covering_turb = it;
                        }

                        ++check_int;


                        if (check_int > 1)
                        {
                            amrex::Gpu::Atomic::Exch(&dev_overlap_state_ptr[0], 1);

                            amrex::Gpu::Atomic::Exch(&dev_overlap_state_ptr[1], first_covering_turb);

                            amrex::Gpu::Atomic::Exch(&dev_overlap_state_ptr[2], it);
                        }
                    }
                }
            });
    }


    Gpu::copy(Gpu::deviceToHost, dev_overlap_state.begin(), dev_overlap_state.end(), host_overlap_state);


    if (host_overlap_state[0] != 0)
    {
        amrex::Error(
            "Actuator disks with indices " + std::to_string(host_overlap_state[1]) +
            " and " + std::to_string(host_overlap_state[2]) + " are overlapping. "
            "Visualize actuator_disks.vtk and check the "
            "windturbine locations input file. Exiting..");
    }
}

void
TurbineArray::dump_turbine_positions_vtk ()
{
    if (ParallelDescriptor::IOProcessor()){
        VtkFileHandle turb_locations_vtk_out(fopen("turbine_locations.vtk","w"), &fclose);
        fprintf(turb_locations_vtk_out.get(), "%s\n","# vtk DataFile Version 3.0");
        fprintf(turb_locations_vtk_out.get(), "%s\n","Wind turbine locations");
        fprintf(turb_locations_vtk_out.get(), "%s\n","ASCII");
        fprintf(turb_locations_vtk_out.get(), "%s\n","DATASET POLYDATA");
        fprintf(turb_locations_vtk_out.get(), "%s %ld %s\n", "POINTS", x_loc_arr.size(), "float");
        for(int it=0; it<x_loc_arr.size(); it++){
            fprintf(turb_locations_vtk_out.get(), "%0.15g %0.15g %0.15g\n", x_loc_arr[it], y_loc_arr[it], hub_altitude);
        }
    }
}


void
TurbineArray::dump_actuator_disks_vtk (const Geometry& geom,
                                    const Real& sampling_distance_by_diameter)
{

    Real probe_offset = sampling_distance_by_diameter*two*disk_radius;

    if (ParallelDescriptor::IOProcessor()){
        VtkFileHandle all_disks_vtk_out(fopen("actuator_disks_all.vtk","w"), &fclose);
        fprintf(all_disks_vtk_out.get(), "%s\n","# vtk DataFile Version 3.0");
        fprintf(all_disks_vtk_out.get(), "%s\n","Actuator Disks");
        fprintf(all_disks_vtk_out.get(), "%s\n","ASCII");
        fprintf(all_disks_vtk_out.get(), "%s\n","DATASET POLYDATA");

        VtkFileHandle in_dom_disks_vtk_out(fopen("actuator_disks_in_dom.vtk","w"), &fclose);
        fprintf(in_dom_disks_vtk_out.get(), "%s\n","# vtk DataFile Version 3.0");
        fprintf(in_dom_disks_vtk_out.get(), "%s\n","Actuator Disks");
        fprintf(in_dom_disks_vtk_out.get(), "%s\n","ASCII");
        fprintf(in_dom_disks_vtk_out.get(), "%s\n","DATASET POLYDATA");

        VtkFileHandle in_dom_averaging_vtk_out(fopen("averaging_disks_in_dom.vtk","w"), &fclose);
        fprintf(in_dom_averaging_vtk_out.get(), "%s\n","# vtk DataFile Version 3.0");
        fprintf(in_dom_averaging_vtk_out.get(), "%s\n","Actuator Disks");
        fprintf(in_dom_averaging_vtk_out.get(), "%s\n","ASCII");
        fprintf(in_dom_averaging_vtk_out.get(), "%s\n","DATASET POLYDATA");


        int npts = 100;
        fprintf(all_disks_vtk_out.get(), "%s %ld %s\n", "POINTS", x_loc_arr.size()*npts, "float");
        auto domain_origin = geom.ProbLoArray();
        auto DomainHighCoords = geom.ProbHiArray();
        int turb_in_domain_count = 0;


        for(int it=0; it<x_loc_arr.size(); it++){
            Real x = x_loc_arr[it];
            Real y = y_loc_arr[it];
            if(x > domain_origin[0] and x < DomainHighCoords[0] and y > domain_origin[1] and y < DomainHighCoords[1]) {
                turb_in_domain_count++;
            }
        }
        fprintf(in_dom_disks_vtk_out.get(), "%s %ld %s\n", "POINTS", static_cast<long int>(turb_in_domain_count*npts), "float");
        fprintf(in_dom_averaging_vtk_out.get(), "%s %ld %s\n", "POINTS", static_cast<long int>(turb_in_domain_count*npts), "float");

        Real nx = std::cos(my_disk_yaw_angle+half_value*M_PI);
        Real ny = std::sin(my_disk_yaw_angle+half_value*M_PI);

        Real nx1 = -std::cos(my_disk_yaw_angle);
        Real ny1 = -std::sin(my_disk_yaw_angle);

        for(int it=0; it<x_loc_arr.size(); it++){
            for(int pt=0;pt<100;pt++){
                Real x, y, z, x_avg_pos, y_avg_pos;
                Real pottemp = two*M_PI/npts*pt;
                x = x_loc_arr[it] + disk_radius*cos(pottemp)*nx;
                y = y_loc_arr[it] + disk_radius*cos(pottemp)*ny;
                z = hub_altitude + turb_z[it] + disk_radius*sin(pottemp);

                x_avg_pos = x_loc_arr[it] + probe_offset*nx1 + disk_radius*cos(pottemp)*nx;
                y_avg_pos = y_loc_arr[it] + probe_offset*ny1 + disk_radius*cos(pottemp)*ny;

                fprintf(all_disks_vtk_out.get(), "%0.15g %0.15g %0.15g\n", x, y, z);
                if(x_loc_arr[it] > domain_origin[0] and x_loc_arr[it] < DomainHighCoords[0] and y_loc_arr[it] > domain_origin[1] and y_loc_arr[it] < DomainHighCoords[1]) {
                    fprintf(in_dom_disks_vtk_out.get(), "%0.15g %0.15g %0.15g\n", x, y, z);
                    fprintf(in_dom_averaging_vtk_out.get(), "%0.15g %0.15g %0.15g\n", x_avg_pos, y_avg_pos, z);
                }
            }
        }
        fprintf(all_disks_vtk_out.get(), "%s %ld %ld\n", "LINES", x_loc_arr.size()*(npts-1), static_cast<long int>(x_loc_arr.size()*(npts-1)*3));
        fprintf(in_dom_disks_vtk_out.get(), "%s %ld %ld\n", "LINES", static_cast<long int>(turb_in_domain_count*(npts-1)), static_cast<long int>(turb_in_domain_count*(npts-1)*3));
        fprintf(in_dom_averaging_vtk_out.get(), "%s %ld %ld\n", "LINES", static_cast<long int>(turb_in_domain_count*(npts-1)), static_cast<long int>(turb_in_domain_count*(npts-1)*3));
        for(int it=0; it<x_loc_arr.size(); it++){
            for(int pt=0;pt<99;pt++){
                fprintf(all_disks_vtk_out.get(), "%ld %ld %ld\n",
                                             static_cast<long int>(2),
                                             static_cast<long int>(it*npts+pt),
                                             static_cast<long int>(it*npts+pt+1));
            }
        }
         for(int it=0; it<turb_in_domain_count; it++){
            for(int pt=0;pt<99;pt++){
                fprintf(in_dom_disks_vtk_out.get(), "%ld %ld %ld\n",
                                             static_cast<long int>(2),
                                             static_cast<long int>(it*npts+pt),
                                             static_cast<long int>(it*npts+pt+1));
            }
        }

         for(int it=0; it<turb_in_domain_count; it++){
            for(int pt=0;pt<99;pt++){
                fprintf(in_dom_averaging_vtk_out.get(), "%ld %ld %ld\n",
                                             static_cast<long int>(2),
                                             static_cast<long int>(it*npts+pt),
                                             static_cast<long int>(it*npts+pt+1));
            }
        }
    }
}

