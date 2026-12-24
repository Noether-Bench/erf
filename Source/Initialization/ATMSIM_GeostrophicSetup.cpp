#include <ATMSIM.H>


using namespace amrex;

void ATMSIM::fill_geostrophic_levels (const std::string input_file,
                                 Vector<Real>& geo_wind_u,
                                 Gpu::DeviceVector<Real>& u_geos_dev,
                                 Vector<Real>& geo_wind_v,
                                 Gpu::DeviceVector<Real>& v_geos_dev,
                                 const Geometry& lgeom,
                                 const Vector<Real>& zlev_stag_vec)
{
    const int klo = 0;
    const int khi = lgeom.Domain().bigEnd()[AMREX_SPACEDIM-1];
    const amrex::Real dz = lgeom.CellSize()[AMREX_SPACEDIM-1];

    const bool has_stretched_levels = (zlev_stag_vec.size() > 0);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!has_stretched_levels || zlev_stag_vec.size() == khi+2,
        "fill_geostrophic_levels: the z levels must be those of the level being filled");
    const Real z_bottom = (has_stretched_levels) ? zlev_stag_vec[klo]   : lgeom.ProbLo(AMREX_SPACEDIM-1);
    const Real ztop_val = (has_stretched_levels) ? zlev_stag_vec[khi+1] : lgeom.ProbHi(AMREX_SPACEDIM-1);

    amrex::Print() << "Reading geostrophic wind profile from " << input_file << std::endl;
    std::ifstream geo_wind_stream(input_file);
    if(!geo_wind_stream.is_open()) {
        amrex::Error("Error opening the boundary_layer_geo_wind_table\n");
    }

    std::string line;
    Vector<Real> profile_z, geo_u_profile, geo_v_profile;
    Real z, Ug, Vg;
    int line_no = 0;
    amrex::Print() << "z  Ug  Vg" << std::endl;
    while(std::getline(geo_wind_stream, line)) {
        ++line_no;
        const auto first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos || line[first] == '#') { continue; }
        std::istringstream iss(line);
        std::string rest;
        if (!(iss >> z >> Ug >> Vg) || ((iss >> rest) && rest[0] != '#')) {
            amrex::Abort("fill_geostrophic_levels: line " + std::to_string(line_no) + " of " + input_file
                         + " (sim.boundary_layer_geo_wind_table) does not hold exactly three numbers z Ug Vg");
        }
        if (!profile_z.empty() && !(z > profile_z.back())) {
            amrex::Abort("fill_geostrophic_levels: the heights in " + input_file
                         + " (sim.boundary_layer_geo_wind_table) must increase; see line " + std::to_string(line_no));
        }
        amrex::Print() << z << " " << Ug << " " << Vg << std::endl;
        profile_z.push_back(z);
        geo_u_profile.push_back(Ug);
        geo_v_profile.push_back(Vg);
        if (z >= ztop_val) break;
    }

    const int NumInputLevels = profile_z.size();
    if (NumInputLevels == 0) {
        amrex::Abort("fill_geostrophic_levels: " + input_file + " (sim.boundary_layer_geo_wind_table) has no z Ug Vg rows");
    }
    if (profile_z[0] > z_bottom || profile_z[NumInputLevels-1] < ztop_val) {
        amrex::Abort("fill_geostrophic_levels: the rows of " + input_file + " (sim.boundary_layer_geo_wind_table) span "
                     + std::to_string(profile_z[0]) + " to " + std::to_string(profile_z[NumInputLevels-1])
                     + " m and must cover the domain, " + std::to_string(z_bottom) + " to " + std::to_string(ztop_val) + " m");
    }

    for (int k = 0; k <= khi; k++) {
        z = (has_stretched_levels) ? half_value * (zlev_stag_vec[k] + zlev_stag_vec[k+1])
                           : z_bottom + (k + half_value) * dz;
        geo_wind_u[k] = lerp_1d(profile_z.dataPtr(), geo_u_profile.dataPtr(), z, NumInputLevels);
        geo_wind_v[k] = lerp_1d(profile_z.dataPtr(), geo_v_profile.dataPtr(), z, NumInputLevels);
    }

    Gpu::copy(Gpu::hostToDevice, geo_wind_u.begin(), geo_wind_u.end(), u_geos_dev.begin());
    Gpu::copy(Gpu::hostToDevice, geo_wind_v.begin(), geo_wind_v.end(), v_geos_dev.begin());

    geo_wind_stream.close();
}
