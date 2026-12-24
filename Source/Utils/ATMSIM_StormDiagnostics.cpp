#ifndef ATMSIM_STORM_DIAGNOSTICS_H_
#define ATMSIM_STORM_DIAGNOSTICS_H_

#include <AMReX.H>
#include "AtmSim_Constants.H"
#include <AMReX_MultiFab.H>
#include <AMReX_ParallelReduce.H>
#include <limits>

#include "AtmSim_StateData.H"
#include "ATMSIM.H"

#include <filesystem>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <map>
#include <charconv>
#include <cctype>
#include <utility>

using namespace amrex;

namespace fs = std::filesystem;


#ifndef M_PI
#define M_PI Real(3.14159265358979323846)
#endif

namespace {

struct CellKey
{
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static Long pack (const int i, const int j, const int nx, const Dim3& dlo) noexcept
    {
        return static_cast<Long>(j - dlo.y) * static_cast<Long>(nx)
             + static_cast<Long>(i - dlo.x);
    }

    static std::pair<int,int> unpack (const Long idx, const int nx, const Dim3& dlo) noexcept
    {
        if (idx == std::numeric_limits<Long>::max()) {
            return {-1, -1};
        }
        return {static_cast<int>(idx % static_cast<Long>(nx)) + dlo.x,
                static_cast<int>(idx / static_cast<Long>(nx)) + dlo.y};
    }
};

}


void
ATMSIM::LocateGlobalMinimum (const SolverSettings&  ,
                               const Geometry& lev_geom,
                               const Vector<MultiFab>& S_data,
                               Real* d_lowest_value_ptr,
                               int* d_lowest_i_ptr,
                               int* d_lowest_j_ptr,
                               Real& reduced_min_value,
                               int& reduced_min_i,
                               int& reduced_min_j,
                               Real& cyclone_eye_latitude,
                               Real& cyclone_eye_longitude)
{
    Real host_min_metric;
    int host_argmin_i, host_argmin_j;

    Gpu::copy(Gpu::deviceToHost, d_lowest_value_ptr, d_lowest_value_ptr + 1, &host_min_metric);
    Gpu::copy(Gpu::deviceToHost, d_lowest_i_ptr, d_lowest_i_ptr + 1, &host_argmin_i);
    Gpu::copy(Gpu::deviceToHost, d_lowest_j_ptr, d_lowest_j_ptr + 1, &host_argmin_j);
    Gpu::synchronize();

    Real rank_min_metric = host_min_metric;
    int rank_argmin_i = host_argmin_i;
    int rank_argmin_j = host_argmin_j;

    int rank = ParallelDescriptor::MyProc();

    reduced_min_value = rank_min_metric;
    ParallelDescriptor::ReduceRealMin(reduced_min_value);

    int min_holder_rank = (rank_min_metric == reduced_min_value) ? rank : ParallelDescriptor::NProcs();
    ParallelDescriptor::ReduceIntMin(min_holder_rank);
    AMREX_ALWAYS_ASSERT(min_holder_rank < ParallelDescriptor::NProcs());

    reduced_min_i = rank_argmin_i;
    reduced_min_j = rank_argmin_j;

    ParallelDescriptor::Bcast(&reduced_min_i, 1, min_holder_rank);
    ParallelDescriptor::Bcast(&reduced_min_j, 1, min_holder_rank);

    if (rank == 0) {
        Print() << "Global minimum distance to hurricane eye (k=0): "
                       << reduced_min_value << " at (i,j) = ("
                       << reduced_min_i << ", " << reduced_min_j << ")\n";
    }

    Gpu::DeviceScalar<Real> d_center_lat(zero), d_center_lon(zero);

    Real* d_center_lat_ptr = d_center_lat.dataPtr();
    Real* d_center_lon_ptr = d_center_lon.dataPtr();

    int levc = finest_level;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(north_mf[levc] && lon_fields[levc],
        "The hurricane eye tracker needs the geo_latitude and geo_longitude of each column");
    if (rank == min_holder_rank) {
        for (MFIter mfi(S_data[InteriorVarIds::cons]); mfi.isValid(); ++mfi) {
            const Box& box = mfi.validbox();
            FArrayBox& fab_latitude = (*(north_mf[levc]))[mfi];
            FArrayBox& fab_longitude = (*(lon_fields[levc]))[mfi];
            const Array4<Real>& latitude_arr = fab_latitude.array();
            const Array4<Real>& longitude_arr = fab_longitude.array();

            if (box.smallEnd()[2] == 0) {
                Box bx2d = makeSlab(box,2,0);
                ParallelFor(bx2d, [=] AMREX_GPU_DEVICE(int i, int j, int ) {
                    if (i == reduced_min_i && j == reduced_min_j) {
                        *d_center_lat_ptr = latitude_arr(i,j,0);
                        *d_center_lon_ptr = longitude_arr(i,j,0);
                    }
                });
            }
        }
    }

    cyclone_eye_latitude = d_center_lat.dataValue();
    cyclone_eye_longitude = d_center_lon.dataValue();

    Gpu::synchronize();

    ParallelDescriptor::Bcast(&cyclone_eye_latitude, 1, min_holder_rank);
    ParallelDescriptor::Bcast(&cyclone_eye_longitude, 1, min_holder_rank);

    const auto dx = lev_geom.CellSizeArray();
    const auto prob_lo = lev_geom.ProbLoArray();

    Real vortex_center_x =  prob_lo[0] + (reduced_min_i+half_value)*dx[0];
    Real vortex_center_y =  prob_lo[1] + (reduced_min_j+half_value)*dx[1];

    cyclone_eye_track_xy.push_back({vortex_center_x, vortex_center_y});
    cyclone_eye_track_latlon.push_back({cyclone_eye_longitude, cyclone_eye_latitude});
}

void
ATMSIM::CycloneTrackerCircle ()
{
    if (cyclone_eye_track_xy.empty()) return;

    const auto [anchor_x, anchor_y] = cyclone_eye_track_xy.back();

    const int n_points = 100;
    const Real radius = 100e3;

    cyclone_tracker_circle.clear();
    cyclone_tracker_circle.reserve(n_points);

    for (int i = 0; i < n_points; ++i) {
        Real pottemp = two * static_cast<Real>(M_PI) * static_cast<Real>(i) / static_cast<Real>(n_points);
        Real x = anchor_x + radius * std::cos(pottemp);
        Real y = anchor_y + radius * std::sin(pottemp);
        cyclone_tracker_circle.push_back({x, y});
    }
}

void
ATMSIM::CycloneEyeTrackerInitial (const SolverSettings& sc,
                                 const Geometry& lev_geom,
                                 const Vector<MultiFab>& S_data,
                                 int& cyclone_eye_i_glob,
                                 int& cyclone_eye_j_glob,
                                 Real& cyclone_eye_latitude,
                                 Real& cyclone_eye_longitude)
{
    int levc = finest_level;
    Gpu::DeviceScalar<Real> d_min_metric(1e10);
    Gpu::DeviceScalar<int> d_argmin_i(-1), d_argmin_j(-1);

    Real* d_lowest_value_ptr = d_min_metric.dataPtr();
    int* d_lowest_i_ptr = d_argmin_i.dataPtr();
    int* d_lowest_j_ptr = d_argmin_j.dataPtr();

    const Dim3 dlo = lbound(lev_geom.Domain());
    const int nx = lev_geom.Domain().length(0);

    Gpu::DeviceScalar<Long> d_packed_argmin(std::numeric_limits<Long>::max());
    Long* d_packed_argmin_ptr = d_packed_argmin.dataPtr();

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(north_mf[levc] && lon_fields[levc],
        "The hurricane eye tracker needs the geo_latitude and geo_longitude of each column");
    for (MFIter mfi(S_data[InteriorVarIds::cons]); mfi.isValid(); ++mfi) {
        const Box& box = mfi.validbox();
        FArrayBox& fab_latitude = (*(north_mf[levc]))[mfi];
        FArrayBox& fab_longitude = (*(lon_fields[levc]))[mfi];
        const Array4<Real>& latitude_arr = fab_latitude.array();
        const Array4<Real>& longitude_arr = fab_longitude.array();

        ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
            if (k==0) {

                Real lat_offset = latitude_arr(i,j,0) - cyclone_eye_latitude;
                Real lon_span = longitude_arr(i,j,0) - cyclone_eye_longitude;
                Real dist = std::sqrt(lat_offset*lat_offset + lon_span*lon_span);
                Gpu::Atomic::Min(&d_lowest_value_ptr[0], dist);
            }
        });
    }

    Gpu::synchronize();

    for (MFIter mfi(S_data[InteriorVarIds::cons]); mfi.isValid(); ++mfi) {
        const Box& box = mfi.validbox();
        FArrayBox& fab_latitude = (*(north_mf[levc]))[mfi];
        FArrayBox& fab_longitude = (*(lon_fields[levc]))[mfi];
        const Array4<Real>& latitude_arr = fab_latitude.array();
        const Array4<Real>& longitude_arr = fab_longitude.array();

        ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
            if (k==0) {

                Real lat_offset = latitude_arr(i,j,0) - cyclone_eye_latitude;
                Real lon_span = longitude_arr(i,j,0) - cyclone_eye_longitude;
                Real dist = std::sqrt(lat_offset*lat_offset + lon_span*lon_span);
                if (dist == d_lowest_value_ptr[0]) {
                    Gpu::Atomic::Min(d_packed_argmin_ptr, CellKey::pack(i,j,nx,dlo));
                }
            }
        });
    }

    Gpu::synchronize();

    {
        auto [host_argmin_i, host_argmin_j] = CellKey::unpack(d_packed_argmin.dataValue(), nx, dlo);
        Gpu::copy(Gpu::hostToDevice, &host_argmin_i, &host_argmin_i + 1, d_lowest_i_ptr);
        Gpu::copy(Gpu::hostToDevice, &host_argmin_j, &host_argmin_j + 1, d_lowest_j_ptr);
    }

    Real reduced_min_value;

    LocateGlobalMinimum(sc, lev_geom, S_data,
                             d_lowest_value_ptr, d_lowest_i_ptr, d_lowest_j_ptr,
                             reduced_min_value, cyclone_eye_i_glob, cyclone_eye_j_glob,
                             cyclone_eye_latitude, cyclone_eye_longitude);
}

void
ATMSIM::CycloneEyeTrackerNotInitial (const SolverSettings& sc,
                                    const Geometry& lev_geom,
                                    const MultiFab& mf_cc_velocity,
                                    const Vector<MultiFab>& S_data,
                                    int& cyclone_eye_i_glob,
                                    int& cyclone_eye_j_glob,
                                    Real& cyclone_eye_latitude,
                                    Real& cyclone_eye_longitude)
{

    if (cyclone_eye_track_xy.empty()) {
        Print() << "Error: cyclone_eye_track_xy is empty!\n";
        Abort("Attempted to access cyclone_eye_track_xy[0]");
    }

    Real last_center_x = cyclone_eye_track_xy.back()[0];
    Real last_center_y = cyclone_eye_track_xy.back()[1];

    if(ParallelDescriptor::IOProcessor()){
        std::cout << "The value of x y are " << last_center_x << " " << last_center_y << std::endl;
    }

    Gpu::DeviceScalar<Real> d_min_metric(1e10);
    Gpu::DeviceScalar<int> d_argmin_i(-1), d_argmin_j(-1);

    Real* d_lowest_value_ptr = d_min_metric.dataPtr();
    int* d_lowest_i_ptr = d_argmin_i.dataPtr();
    int* d_lowest_j_ptr = d_argmin_j.dataPtr();

    const int ncomp = AMREX_SPACEDIM;

    const auto dx = lev_geom.CellSizeArray();
    const auto prob_lo = lev_geom.ProbLoArray();

    const Dim3 dlo = lbound(lev_geom.Domain());
    const int nx = lev_geom.Domain().length(0);

    Gpu::DeviceScalar<Long> d_packed_argmin(std::numeric_limits<Long>::max());
    Long* d_packed_argmin_ptr = d_packed_argmin.dataPtr();

    for (MFIter mfi(mf_cc_velocity); mfi.isValid(); ++mfi) {
        const Box& box = mfi.validbox();
        const auto& cc_vel_view = mf_cc_velocity.const_array(mfi);

        ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            Real x = prob_lo[0] + (i+half_value)*dx[0];
            Real y = prob_lo[1] + (j+half_value)*dx[1];
            Real dist = std::sqrt((x-last_center_x)*(x-last_center_x) +
                                         (y-last_center_y)*(y-last_center_y));
            if(k==0 && dist < 100e3) {
                Real speed_magnitude = zero;
                for (int comp = 0; comp < ncomp; ++comp) {
                    Real vel = cc_vel_view(i, j, k, comp);
                    speed_magnitude += vel * vel;
                }
                speed_magnitude = std::sqrt(speed_magnitude);
                Gpu::Atomic::Min(&d_lowest_value_ptr[0], speed_magnitude);
            }
        });
    }

    Gpu::synchronize();

    for (MFIter mfi(mf_cc_velocity); mfi.isValid(); ++mfi) {
        const Box& box = mfi.validbox();
        const auto& cc_vel_view = mf_cc_velocity.const_array(mfi);

        ParallelFor(box,[=] AMREX_GPU_DEVICE(int i, int j, int k) {
            if (k != 0) { return; }
            Real x =  prob_lo[0] + (i+half_value)*dx[0];
            Real y =  prob_lo[1] + (j+half_value)*dx[1];
            Real dist = std::sqrt((x-last_center_x)*(x-last_center_x) + (y-last_center_y)*(y-last_center_y));
            if (dist >= 100e3) { return; }

            Real speed_magnitude = zero;
            for (int comp = 0; comp < ncomp; ++comp) {
                Real vel = cc_vel_view(i, j, k, comp);
                speed_magnitude += vel * vel;
            }
            speed_magnitude = std::sqrt(speed_magnitude);
            if (std::abs(speed_magnitude - d_lowest_value_ptr[0]) < 1e-6) {
                Gpu::Atomic::Min(d_packed_argmin_ptr, CellKey::pack(i,j,nx,dlo));
            }
        });
    }

    Gpu::synchronize();

    {
        auto [host_argmin_i, host_argmin_j] = CellKey::unpack(d_packed_argmin.dataValue(), nx, dlo);
        Gpu::copy(Gpu::hostToDevice, &host_argmin_i, &host_argmin_i + 1, d_lowest_i_ptr);
        Gpu::copy(Gpu::hostToDevice, &host_argmin_j, &host_argmin_j + 1, d_lowest_j_ptr);
    }

    Real reduced_min_value;

    LocateGlobalMinimum(sc, lev_geom, S_data,
                             d_lowest_value_ptr, d_lowest_i_ptr, d_lowest_j_ptr,
                             reduced_min_value, cyclone_eye_i_glob, cyclone_eye_j_glob,
                             cyclone_eye_latitude, cyclone_eye_longitude);
}

void
ATMSIM::ReadVortexTrackRestart ()
{
    cyclone_eye_track_xy.clear();
    cyclone_eye_track_latlon.clear();
    cyclone_maxvel_vs_time.clear();
    cyclone_minpressure_vs_time.clear();
    cyclone_surface_fluxes_vs_time.clear();

    if (m_loaded_ckpt_step < 0) { return; }
    const long resume_step = m_loaded_ckpt_step;

    const fs::path track_dir("Output_StormTracker");

    struct Category { const char* subdir; const char* ext; };
    const Category out_kinds[] = { {"geo_position", ".txt"}, {"maxvel", ".txt"}, {"minpressure", ".txt"},
                              {"surface_flux_field", ".txt"}, {"xy", ".vtk"} };

    auto step_of_file = [] (const fs::path& path, const char* ext) -> long
    {
        if (path.extension() != ext) { return -1; }
        const std::string stem = path.stem().string();
        std::size_t p = stem.size();
        while (p > 0 && std::isdigit(static_cast<unsigned char>(stem[p-1]))) { --p; }
        if (p == stem.size()) { return -1; }
        long step = -1;
        const auto [ptr, ec] = std::from_chars(stem.data() + p, stem.data() + stem.size(), step);
        return (ec == std::errc() && ptr == stem.data() + stem.size()) ? step : -1;
    };

    auto read_track_series = [] (const fs::path& file, Vector<std::array<Real,2>>& hist)
    {
        hist.clear();
        std::ifstream ifs(file);
        if (!ifs.is_open()) {
            Abort("Could not open " + file.string());
        }
        std::string line;
        std::getline(ifs, line);
        Real val1, val2;
        while (ifs >> val1 >> val2) {
            hist.push_back({val1, val2});
        }
        if (!ifs.eof()) {
            Abort("Could not parse a track entry in " + file.string());
        }
    };

    if (ParallelDescriptor::IOProcessor() && fs::is_directory(track_dir))
    {
        std::map<long,int> count;
        int n_category_dirs = 0;
        for (const auto& c : out_kinds) {
            const fs::path dir = track_dir / c.subdir;
            if (!fs::is_directory(dir)) { continue; }
            ++n_category_dirs;
            for (const auto& entry : fs::directory_iterator(dir)) {
                if (!entry.is_regular_file()) { continue; }
                const long step = step_of_file(entry.path(), c.ext);
                if (step >= 0 && step <= resume_step) { ++count[step]; }
            }
        }
        long step = -1;
        for (const auto& [st, n] : count) {
            if (n == n_category_dirs) { step = st; }
        }

        if (n_category_dirs > 0 && step < 0) {
            amrex::Print() << "WARNING: Output_StormTracker has no step at or before the restart step "
                           << resume_step << " written by every tracker; starting the track afresh" << std::endl;
        } else if (step >= 0) {
            if (step != resume_step) {
                amrex::Print() << "Storm tracker: restart from step " << resume_step
                               << " loads the track written at step " << step
                               << "; points between the two are not in the history" << std::endl;
            }
            auto find_track_file = [&] (const Category& c) -> fs::path {
                const fs::path dir = track_dir / c.subdir;
                if (fs::is_directory(dir)) {
                    for (const auto& entry : fs::directory_iterator(dir)) {
                        if (entry.is_regular_file() && step_of_file(entry.path(), c.ext) == step) {
                            return entry.path();
                        }
                    }
                }
                return fs::path{};
            };

            const fs::path path_latlon = find_track_file(out_kinds[0]);
            const fs::path path_maxvel = find_track_file(out_kinds[1]);
            const fs::path path_minpres   = find_track_file(out_kinds[2]);
            const fs::path path_flux    = find_track_file(out_kinds[3]);
            const fs::path path_xy     = find_track_file(out_kinds[4]);
            if (!path_latlon.empty()) { read_track_series(path_latlon, cyclone_eye_track_latlon); }
            if (!path_maxvel.empty()) { read_track_series(path_maxvel, cyclone_maxvel_vs_time); }
            if (!path_minpres.empty())   { read_track_series(path_minpres,   cyclone_minpressure_vs_time); }
            if (!path_flux.empty())    { read_track_series(path_flux,    cyclone_surface_fluxes_vs_time); }

            if (!path_xy.empty())
            {
                std::ifstream ifs(path_xy);
                if (!ifs.is_open()) {
                    Abort("Could not open " + path_xy.string());
                }
                std::string line;

                for (int i = 0; i < 4; ++i) {
                    std::getline(ifs, line);
                }

                std::getline(ifs, line);
                std::istringstream iss(line);
                std::string keyword, datatype;
                int npoints = 0;

                iss >> keyword >> npoints >> datatype;
                cyclone_eye_track_xy.clear();
                cyclone_eye_track_xy.reserve(npoints);

                for (int i = 0; i < npoints; ++i)
                {
                    Real x, y, z;
                    if (!(ifs >> x >> y >> z)) {
                        amrex::Print() << "WARNING: " << path_xy.string() << " holds " << i << " of its "
                                       << npoints << " points; the rest of the eye track is lost" << std::endl;
                        break;
                    }
                    cyclone_eye_track_xy.push_back({x, y});
                }
                if (cyclone_eye_track_xy.size() == 2 && cyclone_eye_track_latlon.size() == 1 &&
                    cyclone_eye_track_xy[0] == cyclone_eye_track_xy[1]) {
                    cyclone_eye_track_xy.pop_back();
                }
            }
        }
    }

    static_assert(sizeof(std::array<Real,2>) == 2*sizeof(Real),
                  "std::array<Real,2> must be two packed Reals");
    auto broadcast_series = [] (Vector<std::array<Real,2>>& hist)
    {
        const int root = ParallelDescriptor::IOProcessorNumber();
        int n = static_cast<int>(hist.size());
        ParallelDescriptor::Bcast(&n, 1, root);
        hist.resize(n);
        if (n > 0) {
            ParallelDescriptor::Bcast(hist[0].data(), 2*n, root);
        }
    };
    broadcast_series(cyclone_eye_track_xy);
    broadcast_series(cyclone_eye_track_latlon);
    broadcast_series(cyclone_maxvel_vs_time);
    broadcast_series(cyclone_minpressure_vs_time);
    broadcast_series(cyclone_surface_fluxes_vs_time);
}

void
ATMSIM::CycloneMaxVelTracker (const Geometry& lev_geom,
                             const MultiFab& mf_cc_velocity,
                             const double& time)
{
    const int ncomp = AMREX_SPACEDIM;

    Real* d_peak_speed_ptr;
    Gpu::DeviceVector<Real> d_peak_speed(1, -sentinel_large_value);
    d_peak_speed_ptr = d_peak_speed.data();

    const auto [anchor_x, anchor_y] = cyclone_eye_track_xy.back();
    const auto dx = lev_geom.CellSizeArray();
    const auto prob_lo = lev_geom.ProbLoArray();

    Real x_eye_val = anchor_x;
    Real y_eye_val = anchor_y;

    for (MFIter mfi(mf_cc_velocity); mfi.isValid(); ++mfi) {
        const Box& box = mfi.validbox();
        const auto& cc_vel_view = mf_cc_velocity.const_array(mfi);

        ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            Real x = prob_lo[0] + (i+half_value)*dx[0];
            Real y = prob_lo[1] + (j+half_value)*dx[1];
            Real dist = std::sqrt((x-x_eye_val)*(x-x_eye_val) +
                                         (y-y_eye_val)*(y-y_eye_val));
            if(k==0 && dist < 100e3) {
                Real speed_magnitude = zero;
                for (int comp = 0; comp < ncomp; ++comp) {
                    Real vel = cc_vel_view(i, j, k, comp);
                    speed_magnitude += vel * vel;
                }
                speed_magnitude = std::sqrt(speed_magnitude)*Real(3.6);
                Gpu::Atomic::Max(&d_peak_speed_ptr[0], speed_magnitude);
            }
        });
    }

    Gpu::synchronize();

    Real local_peak_speed = -sentinel_large_value;
    Gpu::copy(Gpu::deviceToHost, d_peak_speed.begin(), d_peak_speed.end(), &local_peak_speed);

    Real global_peak_speed = -sentinel_large_value;
    #ifdef AMREX_USE_MPI
        global_peak_speed = local_peak_speed;
        amrex::ParallelDescriptor::ReduceRealMax(global_peak_speed);
    #else
        global_peak_speed = local_peak_speed;
    #endif

    double time_hours = time / 3600.0;
    cyclone_maxvel_vs_time.push_back({static_cast<Real>(time_hours), global_peak_speed});
}

void
ATMSIM::CycloneMinPressureTracker (MoistureScheme moist_physics_kind,
                                  const Geometry& lev_geom,
                                  const MultiFab& mf_conserved_fields,
                                  const double& time)
{


    Real* d_lowest_value_ptr;
    Gpu::DeviceVector<Real> d_min_metric(1, sentinel_large_value);
    d_lowest_value_ptr = d_min_metric.data();

    const Real anchor_x = cyclone_eye_track_xy.back()[0];
    const Real anchor_y = cyclone_eye_track_xy.back()[1];
    const auto dx = lev_geom.CellSizeArray();
    const auto prob_lo = lev_geom.ProbLoArray();

    const int ncomp = mf_conserved_fields.nComp();
    bool moisture_active = (moist_physics_kind != MoistureScheme::None);

    for (MFIter mfi(mf_conserved_fields); mfi.isValid(); ++mfi) {
        const Box& box = mfi.validbox();
        const auto& cons_state_arr = mf_conserved_fields.const_array(mfi);

        ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            Real x = prob_lo[0] + (i+half_value)*dx[0];
            Real y = prob_lo[1] + (j+half_value)*dx[1];
            Real dist2 = (x-anchor_x)*(x-anchor_x) +
                                (y-anchor_y)*(y-anchor_y);
            if(k==0 && dist2 < 100e3*100e3) {
                const Real masstheta = cons_state_arr(i,j,k,RhoPotTemp_comp);
                const Real vapor_mix_for_pressure = (moisture_active && (ncomp > RhoMoist1_comp)) ? cons_state_arr(i,j,k,RhoMoist1_comp)/cons_state_arr(i,j,k,ConsDensity_comp) : 0;
                const Real pressure = getPressureFromRhoTheta(masstheta,vapor_mix_for_pressure);
                Gpu::Atomic::Min(&d_lowest_value_ptr[0], pressure);
            }
        });
    }

    Gpu::synchronize();

    Real local_min_metric = sentinel_large_value;
    Gpu::copy(Gpu::deviceToHost, d_min_metric.begin(), d_min_metric.end(), &local_min_metric);

    Real global_min_metric = local_min_metric;
    ParallelDescriptor::ReduceRealMin(global_min_metric);

    double time_hours = time / 3600.0;
    cyclone_minpressure_vs_time.push_back({static_cast<Real>(time_hours), global_min_metric});
}


void
ATMSIM::CycloneSurfaceFluxesTracker (const int& cyclone_eye_i_glob,
                                    const int& cyclone_eye_j_glob,
                                    const Real& cyclone_eye_latitude,
                                    const Real& cyclone_eye_longitude,
                                    const Real time)
{
    const int levc = finest_level;

    const MultiFab& surface_flux_field = mfs_surface_fluxes[levc];

    const IntVect center_iv(cyclone_eye_i_glob,
                         cyclone_eye_j_glob,
                         0);


    const Real half_span = 1.5;

    const Real lat_lower = cyclone_eye_latitude - half_span;
    const Real lat_upper = cyclone_eye_latitude + half_span;
    const Real lon_lower = cyclone_eye_longitude - half_span;
    const Real lon_upper = cyclone_eye_longitude + half_span;


    Gpu::DeviceVector<Real> d_flux_total(1, 0.0);
    Gpu::DeviceVector<Real> d_face_area(1, 0.0);

    Real* d_flux_total_ptr  = d_flux_total.data();
    Real* area_accum_ptr = d_face_area.data();


    for (MFIter mfi(surface_flux_field, TilingIfNotGPU());
         mfi.isValid();
         ++mfi)
    {
        const Box& box = mfi.validbox();

        const Array4<const Real> flux =
            surface_flux_field.const_array(mfi);

        const Array4<const Real> lat =
            (*(north_mf[levc]))[mfi].const_array();

        const Array4<const Real> lon =
            (*(lon_fields[levc]))[mfi].const_array();

        ParallelFor(
            box,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                if (k != 0)
                    return;

                const Real cell_latitude = lat(i,j,k);
                const Real cell_lambda = lon(i,j,k);

                if (cell_latitude >= lat_lower &&
                    cell_latitude <= lat_upper &&
                    cell_lambda >= lon_lower &&
                    cell_lambda <= lon_upper)
                {

                    Gpu::Atomic::Add(
                        d_flux_total_ptr,
                        flux(i,j,k,1));

                    Gpu::Atomic::Add(
                        area_accum_ptr,
                        Real(1.0));
                }
            });
    }

    Gpu::synchronize();


    Real rank_flux  = 0.0;
    Real rank_area = 0.0;

    Gpu::copy(Gpu::deviceToHost,
              d_flux_total.begin(), d_flux_total.end(),
              &rank_flux);

    Gpu::copy(Gpu::deviceToHost,
              d_face_area.begin(), d_face_area.end(),
              &rank_area);


    Real total_flux  = rank_flux;
    Real reduced_cell_area = rank_area;

#ifdef AMREX_USE_MPI
    ParallelDescriptor::ReduceRealSum(total_flux);
    ParallelDescriptor::ReduceRealSum(reduced_cell_area);
#endif


    Real mean_flux = 0.0;

    if (reduced_cell_area > 0.0)
        mean_flux = total_flux / reduced_cell_area;

    cyclone_surface_fluxes_vs_time.push_back(
        {time, mean_flux});

    if (ParallelDescriptor::IOProcessor())
    {
        Print() << "Eye lat/lon = "
                << cyclone_eye_latitude << " "
                << cyclone_eye_longitude << "\n";

        Print() << "3x3 degree average surface flux = "
                << mean_flux << "\n";
    }
}

void
ATMSIM::CycloneEyeTracker (const SolverSettings& sc,
                          const MultiFab& mf_cc_velocity,
                          int& cyclone_eye_i_glob,
                          int& cyclone_eye_j_glob,
                          Real& cyclone_eye_latitude,
                          Real& cyclone_eye_longitude)
{
    static bool tracker_unstarted = true;
    int levc=finest_level;

    cyclone_eye_latitude  = sc.cyclone_eye_latitude;
    cyclone_eye_longitude = sc.cyclone_eye_longitude;

    if(tracker_unstarted and restart_chkfile.empty()){
        CycloneEyeTrackerInitial(sc, geom[levc],
                                   vars_next[levc],
                                   cyclone_eye_i_glob,
                                   cyclone_eye_j_glob,
                                   cyclone_eye_latitude,
                                   cyclone_eye_longitude);
    } else {
        if (tracker_unstarted && !restart_chkfile.empty()) {
            ReadVortexTrackRestart();
        }
        CycloneEyeTrackerNotInitial(sc, geom[levc],
                                      mf_cc_velocity,
                                      vars_next[levc],
                                      cyclone_eye_i_glob,
                                      cyclone_eye_j_glob,
                                      cyclone_eye_latitude,
                                      cyclone_eye_longitude);
    }
    tracker_unstarted = false;
    CycloneTrackerCircle();
}
#endif
