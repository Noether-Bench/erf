#include <iomanip>
#include <limits>

#include "ATMSIM.H"
#include "ATMSIM_STATE_LAW.H"
#include <filesystem>
namespace fs = std::filesystem;

using namespace amrex;

std::string
ATMSIM::MakeVortexTrackFilename (int nstep) {
    const std::string dir = "Output_StormTracker";
    if (!fs::exists(dir)) {
        fs::create_directory(dir);
    }

    std::ostringstream oss;
    oss << dir << "/storm_track_" << std::setw(7) << std::setfill('0') << nstep << ".vtk";
    return oss.str();
}

std::string
ATMSIM::MakeVortexTrackFilename_Circle (int nstep) {
    const std::string dir = "Output_StormTracker/tracker_circle";
    if (!fs::exists(dir)) {
        fs::create_directories(dir);
    }

    std::ostringstream oss;
    oss << dir << "/storm_tracker_circle_" << std::setw(7) << std::setfill('0') << nstep << ".vtk";
    return oss.str();
}

std::string
ATMSIM::MakeVortexTrackFilename_xy (int nstep) {
    const std::string dir = "Output_StormTracker/xy";
    if (!fs::exists(dir)) {
        fs::create_directories(dir);
    }

    std::ostringstream oss;
    oss << dir << "/storm_track_xy_" << std::setw(7) << std::setfill('0') << nstep << ".vtk";
    return oss.str();
}

std::string
ATMSIM::MakeVortexTrackFilename_latlon (int nstep) {
    const std::string dir = "Output_StormTracker/geo_position";
    if (!fs::exists(dir)) {
        fs::create_directories(dir);
    }

    std::ostringstream oss;
    oss << dir << "/storm_track_latlon" << std::setw(7) << std::setfill('0') << nstep << ".txt";
    return oss.str();
}

std::string
ATMSIM::MakeVortexTrackFilename_maxvel (int nstep) {
    const std::string dir = "Output_StormTracker/maxvel";
    if (!fs::exists(dir)) {
        fs::create_directories(dir);
    }

    std::ostringstream oss;
    oss << dir << "/storm_maxvel_" << std::setw(7) << std::setfill('0') << nstep << ".txt";
    return oss.str();
}

std::string
ATMSIM::MakeVortexTrackFilename_minpressure (int nstep) {
    const std::string dir = "Output_StormTracker/minpressure";
    if (!fs::exists(dir)) {
        fs::create_directories(dir);
    }

    std::ostringstream oss;
    oss << dir << "/storm_minpressure_" << std::setw(7) << std::setfill('0') << nstep << ".txt";
    return oss.str();
}

std::string
ATMSIM::MakeVortexTrackFilename_surface_fluxes (int nstep) {
    const std::string dir = "Output_StormTracker/surface_flux_field";
    if (!fs::exists(dir)) {
        fs::create_directories(dir);
    }

    std::ostringstream oss;
    oss << dir << "/surface_fluxes_" << std::setw(7) << std::setfill('0') << nstep << ".txt";
    return oss.str();
}

void
ATMSIM::SaveVTKPolyline (const std::string& filename,
                       const Vector<std::array<Real, 2>>& xy_points)
{
    std::ofstream vtk_stream(filename);
    if (!vtk_stream.is_open()) {
        std::cerr << "Error: Cannot open file " << filename << std::endl;
        return;
    }

    const char* vtk_dtype = (sizeof(Real) == sizeof(double)) ? "double" : "float";

    int track_point_count = xy_points.size();
    if (track_point_count == 0) {
        vtk_stream << "# vtk DataFile Version three\n";
        vtk_stream << "Storm Track\n";
        vtk_stream << "ASCII\n";
        vtk_stream << "DATASET POLYDATA\n";
        vtk_stream << "POINTS " << track_point_count << " " << vtk_dtype << "\n";
        vtk_stream.close();
        return;
    }
    const int input_point_count = track_point_count;
    track_point_count = std::max(input_point_count, 2);

    vtk_stream << "# vtk DataFile Version three\n";
    vtk_stream << "Storm Track\n";
    vtk_stream << "ASCII\n";
    vtk_stream << "DATASET POLYDATA\n";

    vtk_stream << std::setprecision(std::numeric_limits<Real>::max_digits10);

    vtk_stream << "POINTS " << track_point_count << " " << vtk_dtype << "\n";
    for (int i = 0; i < track_point_count; ++i) {
        const auto& pt = xy_points[std::min(i, input_point_count - 1)];
        vtk_stream << pt[0] << " " << pt[1] << " " << 10000.0 << std::endl;
    }

    vtk_stream << "LINES 1 " << track_point_count + 1 << "\n";
    vtk_stream << track_point_count << " ";
    for (int i = 0; i < track_point_count; ++i) {
        vtk_stream << i << " ";
    }
    vtk_stream << "\n";

    vtk_stream.close();
}
