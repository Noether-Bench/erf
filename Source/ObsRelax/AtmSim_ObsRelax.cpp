#include "AtmSim_ObsRelax.H"

#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <AMReX_Utility.H>

#include <iomanip>
#include <sstream>

#include "AtmSim_Constants.H"
#include "AtmSim_IndexMap.H"
#include "AtmSim_ProbCommon.H"
#include "ATMSIM_GroundLayerSlab.H"

using namespace amrex;

namespace obs_relax {

template <int Dir, bool HasTerrainZ>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
void
locate_point (int i, int j, int k,
              const Array4<const Real>& cons, const Array4<const Real>& znd,
              const Array4<const Real>& zs,
              const GpuArray<Real, AMREX_SPACEDIM>& problo,
              const GpuArray<Real, AMREX_SPACEDIM>& dx,
              Real& x, Real& y, Real& z, Real& zg, Real& rho) noexcept
{
    if constexpr (Dir == 0) {
        x   = problo[0] + Real(i) * dx[0];
        y   = problo[1] + (Real(j) + Real(0.5)) * dx[1];
        zg  = Real(0.5) * (zs(i,j,0) + zs(i,j+1,0));
        rho = Real(0.5) * (cons(i-1,j,k,ConsDensity_comp) + cons(i,j,k,ConsDensity_comp));
        if constexpr (HasTerrainZ) {
            z = Real(0.25) * (znd(i,j,k) + znd(i,j+1,k) + znd(i,j,k+1) + znd(i,j+1,k+1));
        } else {
            z = problo[2] + (Real(k) + Real(0.5)) * dx[2];
        }
    } else if constexpr (Dir == 1) {
        x   = problo[0] + (Real(i) + Real(0.5)) * dx[0];
        y   = problo[1] + Real(j) * dx[1];
        zg  = Real(0.5) * (zs(i,j,0) + zs(i+1,j,0));
        rho = Real(0.5) * (cons(i,j-1,k,ConsDensity_comp) + cons(i,j,k,ConsDensity_comp));
        if constexpr (HasTerrainZ) {
            z = Real(0.25) * (znd(i,j,k) + znd(i+1,j,k) + znd(i,j,k+1) + znd(i+1,j,k+1));
        } else {
            z = problo[2] + (Real(k) + Real(0.5)) * dx[2];
        }
    } else if constexpr (Dir == 2) {
        x   = problo[0] + (Real(i) + Real(0.5)) * dx[0];
        y   = problo[1] + (Real(j) + Real(0.5)) * dx[1];
        zg  = Real(0.25) * (zs(i,j,0) + zs(i+1,j,0) + zs(i,j+1,0) + zs(i+1,j+1,0));
        rho = Real(0.5) * (cons(i,j,k-1,ConsDensity_comp) + cons(i,j,k,ConsDensity_comp));
        if constexpr (HasTerrainZ) {
            z = Real(0.25) * (znd(i,j,k) + znd(i+1,j,k) + znd(i,j+1,k) + znd(i+1,j+1,k));
        } else {
            z = problo[2] + Real(k) * dx[2];
        }
    } else {
        x   = problo[0] + (Real(i) + Real(0.5)) * dx[0];
        y   = problo[1] + (Real(j) + Real(0.5)) * dx[1];
        zg  = Real(0.25) * (zs(i,j,0) + zs(i+1,j,0) + zs(i,j+1,0) + zs(i+1,j+1,0));
        rho = cons(i,j,k,ConsDensity_comp);
        if constexpr (HasTerrainZ) {
            z = Real(0.125) * (znd(i,j,k  ) + znd(i+1,j,k  ) + znd(i,j+1,k  ) + znd(i+1,j+1,k  ) +
                               znd(i,j,k+1) + znd(i+1,j,k+1) + znd(i,j+1,k+1) + znd(i+1,j+1,k+1));
        } else {
            z = problo[2] + (Real(k) + Real(0.5)) * dx[2];
        }
    }
}

template <int Dir, bool HasTerrainZ>
void
accum_face_source (const Box& bx, const Array4<Real>& src, const Array4<const Real>& vel,
                 const Array4<const Real>& cons, const Array4<const Real>& znd,
                 const Array4<const Real>& zs, const Array4<const Real>& blank, bool has_covered_mask,
                 const GpuArray<Real, AMREX_SPACEDIM> problo,
                 const GpuArray<Real, AMREX_SPACEDIM> dx,
                 int klo, int khi, const ObsRelaxView v, int comp)
{
    const bool exclude_wall_faces = (Dir == 2);

    ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        if (exclude_wall_faces && (k <= klo || k > khi)) { return; }

        Real x, y, z, zg, rho;
        locate_point<Dir, HasTerrainZ>(i, j, k, cons, znd, zs, problo, dx, x, y, z, zg, rho);

        Real tend = obs_relax_tendency(v, comp, x, y, z, zg, vel(i,j,k));
        if (has_covered_mask) { tend *= (Real(1.0) - blank(i,j,k)); }
        src(i,j,k) += rho * tend;
    });
}

template <bool HasTerrainZ>
void
accum_cell_theta_source (const Box& bx, const Array4<Real>& src,
                       const Array4<const Real>& cons, const Array4<const Real>& znd,
                       const Array4<const Real>& zs, const Array4<const Real>& blank, bool has_covered_mask,
                       const GpuArray<Real, AMREX_SPACEDIM> problo,
                       const GpuArray<Real, AMREX_SPACEDIM> dx,
                       const ObsRelaxView v)
{
    ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        Real x, y, z, zg, rho;
        locate_point<-1, HasTerrainZ>(i, j, k, cons, znd, zs, problo, dx, x, y, z, zg, rho);

        const Real pottemp = cons(i,j,k,RhoPotTemp_comp) / rho;

        Real tend = obs_relax_tendency(v, PotTemp, x, y, z, zg, pottemp);
        if (has_covered_mask) { tend *= (Real(1.0) - blank(i,j,k)); }
        src(i,j,k,RhoPotTemp_comp) += rho * tend;
    });
}

}

namespace {

void
load_station_file (ObsRelaxStation& st, Real no_data_value)
{
    if (!FileExists(st.file)) {
        Abort("sim.obs_relax." + st.name + ".file: cannot open '" + st.file + "'");
    }
    Vector<char> buffer;
    ParallelDescriptor::ReadAndBcastFile(st.file, buffer);
    std::istringstream is(std::string(buffer.dataPtr()), std::istringstream::in);

    std::string error;
    if (!obs_relax::parse_site_series(is, st.file, no_data_value, st.series, error)) {
        Abort("sim.obs_relax." + st.name + ".file: " + error);
    }
}

}

ObsRelax::ObsRelax (TerrainKind terrain_mode, ProblemSetup* prob,
                        bool datetime_on, double start_time)
    : m_terrain_kind(terrain_mode),
      m_problem(prob)
{
    if (terrain_mode == TerrainKind::EB) {
        Abort("sim.relax_from_observations does not support sim.terrain_mode = EB; "
              "use a terrain-fitted mesh or immersed_somewhere forcing");
    }

    ParmParse pp("sim.obs_relax");

    if (!pp.query("tau", m_relax_time)) {
        Abort("sim.relax_from_observations needs sim.obs_relax.tau, the relaxation time "
              "scale in seconds; there is no default");
    }
    if (!(m_relax_time > Real(0.0))) {
        Abort("sim.obs_relax.tau must be positive");
    }

    pp.query("horizontal_radius", m_horiz_influence);
    pp.query("vertical_radius", m_vert_influence);
    pp.query("cutoff", m_max_scaled_dist);
    pp.query("band_scale", m_band_scale);
    pp.query("no_data_value", m_nodata_value);
    pp.query("nudge_wind", m_relax_wind);
    pp.query("nudge_w", m_relax_w);
    pp.query("use_theta_nudge", m_relax_theta);

    if (!(m_horiz_influence > Real(0.0))) {
        Abort("sim.obs_relax.horizontal_radius must be positive");
    }
    if (!(m_vert_influence > Real(0.0))) {
        Abort("sim.obs_relax.vertical_radius must be positive");
    }
    if (!(m_max_scaled_dist > Real(0.0))) {
        Abort("sim.obs_relax.cutoff must be positive");
    }
    if (!(m_band_scale >= Real(0.0))) {
        Abort("sim.obs_relax.band_scale must not be negative");
    }
    if (!m_relax_wind && !m_relax_w && !m_relax_theta) {
        Abort("sim.obs_relax: nudge_wind, nudge_w and use_theta_nudge are all false, so "
              "nothing would be nudged");
    }

    std::string time_basis = "elapsed";
    pp.query("time_basis", time_basis);
    if (time_basis == "elapsed") {
        m_time_zero = 0.0;
    } else if (time_basis == "epoch") {
        if (!datetime_on) {
            Abort("sim.obs_relax.time_basis = epoch needs the run to know its start date "
                  "(begin_datetime, or a MESO or preprocfiles initialization)");
        }
        m_time_zero = start_time;
    } else {
        Abort("sim.obs_relax.time_basis must be elapsed or epoch, not '" + time_basis + "'");
    }

    const int nst = pp.countval("station_list");
    if (nst == 0) {
        Abort("sim.relax_from_observations needs sim.obs_relax.station_list, the names of "
              "the station_list");
    }
    Vector<std::string> names;
    pp.getarr("station_list", names);

    for (const auto& name : names)
    {
        for (const auto& st : m_probes) {
            if (st.name == name) {
                Abort("sim.obs_relax.station_list names '" + name + "' twice");
            }
        }

        ObsRelaxStation st;
        st.name = name;

        ParmParse pps("sim.obs_relax." + name);

        if (!pps.query("file", st.file)) {
            Abort("sim.obs_relax." + name + ".file is required");
        }

        const bool has_latitude = pps.contains("lat");
        const bool has_longitude = pps.contains("long") || pps.contains("lon");
        const bool has_x_coord   = pps.contains("x");
        const bool has_y_coord   = pps.contains("y");
        if ((has_latitude || has_longitude) && (has_x_coord || has_y_coord)) {
            Abort("sim.obs_relax." + name + ": give either lat/long or x/y, not both");
        }
        if (has_latitude || has_longitude) {
            if (!has_latitude || !has_longitude) {
                Abort("sim.obs_relax." + name + ": lat and long must both be given");
            }
            st.given_by_latlon = true;
            pps.get("lat", st.target_lat);
            if (!pps.query("long", st.target_lon)) { pps.get("lon", st.target_lon); }
            if (std::abs(st.target_lat) > Real(90.0) || std::abs(st.target_lon) > Real(360.0)) {
                Abort("sim.obs_relax." + name + ": lat must be in [-90, 90] and long in "
                      "[-360, 360] degrees");
            }
        } else {
            if (!has_x_coord || !has_y_coord) {
                Abort("sim.obs_relax." + name + ": give lat and long, or x and y in domain "
                      "coordinates");
            }
            pps.get("x", st.x);
            pps.get("y", st.y);
        }

        std::string frame = "is_geographic";
        pps.query("wind_frame", frame);
        if (frame == "is_geographic") {
            st.wind_earth_frame = true;
        } else if (frame == "grid") {
            st.wind_earth_frame = false;
        } else {
            Abort("sim.obs_relax." + name + ".wind_frame must be is_geographic or grid, not '" + frame + "'");
        }

        std::string height_datum = "agl";
        pps.query("height_datum", height_datum);
        if (height_datum == "agl") {
            st.agl = true;
        } else if (height_datum == "msl") {
            st.agl = false;
        } else {
            Abort("sim.obs_relax." + name + ".height_datum must be agl or msl, not '" +
                  height_datum + "'");
        }

        load_station_file(st, m_nodata_value);

        const auto& has = st.series.has;
        const bool used = (m_relax_wind && has[obs_relax::U]) ||
                          (m_relax_w && has[obs_relax::W]) ||
                          (m_relax_theta && has[obs_relax::PotTemp]);
        if (!used) {
            Warning("sim.obs_relax." + name + ": the file " + st.file + " has none of the "
                    "quantities this run nudges (see nudge_wind, nudge_w, use_theta_nudge), so the "
                    "station_id is not used");
            continue;
        }

        m_probes.push_back(std::move(st));
    }

    if (m_probes.empty()) {
        Abort("sim.obs_relax: no station_id measures any of the quantities this run nudges "
              "(see nudge_wind, nudge_w, use_theta_nudge)");
    }

    m_d_xpos.resize(m_probes.size());
    m_d_ypos.resize(m_probes.size());
    m_d_is_agl.resize(m_probes.size());
    m_d_profile_start.resize(obs_relax::NComp * m_probes.size());
    m_d_profile_len.resize(obs_relax::NComp * m_probes.size());
}

bool
ObsRelax::requests_latlon () const
{
    for (const auto& st : m_probes) {
        if (st.given_by_latlon || st.wind_earth_frame) { return true; }
    }
    return false;
}

void
ObsRelax::bind_positions (const Geometry& geom0, const GeoGridMap* geo_position)
{
    const auto problo = geom0.ProbLoArray();
    const auto probhi = geom0.ProbHiArray();

    for (auto& st : m_probes)
    {
        if (st.given_by_latlon) {
            if (geo_position == nullptr) {
                Abort("sim.obs_relax." + st.name + ": lat/long needs a run with geo_latitude/"
                      "geo_longitude arrays (a MESO or preprocfiles initialization, or a restart from "
                      "one).  Place the station_id with x and y in domain coordinates instead");
            }
            GeoLocation where;
            const GeoLookupStatus status = geo_position->locate(st.target_lat, st.target_lon, where);
            if (status == GeoLookupStatus::Degenerate) {
                Abort("sim.obs_relax." + st.name + ": the geo_latitude/geo_longitude arrays are "
                      "degenerate near the requested point, so it cannot be inverted");
            }
            if (status == GeoLookupStatus::FarFromGrid) {
                Abort("sim.obs_relax." + st.name + ": lat=" + std::to_string(st.target_lat) +
                      " long=" + std::to_string(st.target_lon) + " is more than one cell from the "
                      "nearest grid point (lat=" + std::to_string(where.grid_lat) + " long=" +
                      std::to_string(where.grid_lon) + "), so it is outside the domain");
            }
            st.x = where.x;
            st.y = where.y;
            st.snapped_lat = where.lat;
            st.snapped_lon = where.lon;
            if (st.wind_earth_frame) {
                st.grid_angle_cos = where.grid_angle_cos;
                st.rot_sin_mf = where.rot_sin_mf;
            }
        } else if (st.wind_earth_frame && geo_position != nullptr) {
            geo_position->angle_at(st.x, st.y, st.grid_angle_cos, st.rot_sin_mf);
        }

        if (st.x < problo[0] || st.x > probhi[0] || st.y < problo[1] || st.y > probhi[1]) {
            Abort("sim.obs_relax." + st.name + ": x=" + std::to_string(st.x) + " y=" +
                  std::to_string(st.y) + " is outside the problem domain");
        }
    }
}

void
ObsRelax::report_summary () const
{
    Print() << "Observation nudging: " << m_probes.size() << " station_id(s), tau = " << m_relax_time
            << " s, R_h = " << m_horiz_influence << " m, R_z = " << m_vert_influence
            << " m, cutoff = " << m_max_scaled_dist << ", band_scale = " << m_band_scale << "\n";
    for (const auto& st : m_probes)
    {
        const auto& s = st.series;
        std::ostringstream os;
        os << "  " << st.name << ": x = " << st.x << ", y = " << st.y;
        if (st.given_by_latlon) {
            os << " (lat " << st.target_lat << ", long " << st.target_lon << " -> "
               << st.snapped_lat << ", " << st.snapped_lon << ")";
        }
        const Real alpha = std::atan2(st.rot_sin_mf, st.grid_angle_cos) * Real(180.0) / PI;
        os << ", " << s.heights.size() << " height(s) " << s.heights.front() << " to "
           << s.heights.back() << " m " << (st.agl ? "above the terrain" : "above z = 0")
           << ", " << s.records.size() << " time(s) " << s.records.front().time << " to "
           << s.records.back().time << " s, wind frame " << (st.wind_earth_frame ? "is_geographic" : "grid")
           << " (rotated " << alpha << " deg), nudging";
        if (m_relax_wind  && s.has[obs_relax::U])     { os << " u v"; }
        if (m_relax_w     && s.has[obs_relax::W])     { os << " w"; }
        if (m_relax_theta && s.has[obs_relax::PotTemp]) { os << " pottemp"; }
        Print() << os.str() << "\n";
    }
}

void
ObsRelax::refresh_targets (double time)
{
    if (m_targets_ready && time == m_target_time) { return; }

    const int nst = static_cast<int>(m_probes.size());
    const bool relax_on[obs_relax::NComp] = {m_relax_wind, m_relax_wind, m_relax_w, m_relax_theta};

    Vector<Real> h_x(nst), h_y(nst);
    Vector<int>  h_is_agl(nst);
    Vector<int>  h_profile_start(obs_relax::NComp * nst, 0), host_count(obs_relax::NComp * nst, 0);
    Vector<Real> h_z, h_target_mean, h_target_sigma;

    for (int s = 0; s < nst; ++s)
    {
        const auto& st = m_probes[s];
        h_x[s]   = st.x;
        h_y[s]   = st.y;
        h_is_agl[s] = st.agl ? 1 : 0;

        std::array<obs_relax::Profile, obs_relax::NComp> prof;
        obs_relax::column_profiles_at_time(st.series, time + m_time_zero,
                                      st.grid_angle_cos, st.rot_sin_mf, prof);

        for (int c = 0; c < obs_relax::NComp; ++c) {
            if (!relax_on[c]) { continue; }
            const int idx = c*nst + s;
            h_profile_start[idx] = static_cast<int>(h_z.size());
            host_count[idx]  = static_cast<int>(prof[c].z.size());
            h_z.insert(h_z.end(), prof[c].z.begin(), prof[c].z.end());
            h_target_mean.insert(h_target_mean.end(), prof[c].mean.begin(), prof[c].mean.end());
            h_target_sigma.insert(h_target_sigma.end(), prof[c].sigma.begin(), prof[c].sigma.end());
        }
    }

    if (h_z.empty()) { h_z.push_back(Real(0.0)); h_target_mean.push_back(Real(0.0)); h_target_sigma.push_back(Real(0.0)); }

    m_d_zlev.resize(h_z.size());
    m_d_target_mean.resize(h_target_mean.size());
    m_d_target_sigma.resize(h_target_sigma.size());

    if (nst > 0) {
        Gpu::copy(Gpu::hostToDevice, h_x.begin(), h_x.end(), m_d_xpos.begin());
        Gpu::copy(Gpu::hostToDevice, h_y.begin(), h_y.end(), m_d_ypos.begin());
        Gpu::copy(Gpu::hostToDevice, h_is_agl.begin(), h_is_agl.end(), m_d_is_agl.begin());
        Gpu::copy(Gpu::hostToDevice, h_profile_start.begin(), h_profile_start.end(), m_d_profile_start.begin());
        Gpu::copy(Gpu::hostToDevice, host_count.begin(), host_count.end(), m_d_profile_len.begin());
    }
    Gpu::copy(Gpu::hostToDevice, h_z.begin(), h_z.end(), m_d_zlev.begin());
    Gpu::copy(Gpu::hostToDevice, h_target_mean.begin(), h_target_mean.end(), m_d_target_mean.begin());
    Gpu::copy(Gpu::hostToDevice, h_target_sigma.begin(), h_target_sigma.end(), m_d_target_sigma.begin());
    Gpu::streamSynchronize();

    m_targets_ready = true;
    m_target_time = time;
}

obs_relax::ObsRelaxView
ObsRelax::view (Real dt, const Geometry& geom) const
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(dt > Real(0.0), "ObsRelax: the time step must be positive");
    AMREX_ALWAYS_ASSERT(m_targets_ready);

    obs_relax::ObsRelaxView v;
    v.station_count    = static_cast<int>(m_probes.size());
    v.x            = m_d_xpos.data();
    v.y            = m_d_ypos.data();
    v.agl          = m_d_is_agl.data();
    v.offset       = m_d_profile_start.data();
    v.count        = m_d_profile_len.data();
    v.z            = m_d_zlev.data();
    v.mean         = m_d_target_mean.data();
    v.sigma        = m_d_target_sigma.data();
    v.inv_horiz_sq      = Real(1.0) / (m_horiz_influence * m_horiz_influence);
    v.inv_vert_sq      = Real(1.0) / (m_vert_influence * m_vert_influence);
    v.max_scaled_dist2         = m_max_scaled_dist * m_max_scaled_dist;
    v.band_scale = m_band_scale;
    v.inv_relax_time      = Real(1.0) / m_relax_time;
    v.peak_rate     = Real(1.0) / dt;
    v.periodic_len_x     = geom.isPeriodic(0) ? static_cast<Real>(geom.ProbLength(0)) : Real(0.0);
    v.periodic_len_y     = geom.isPeriodic(1) ? static_cast<Real>(geom.ProbLength(1)) : Real(0.0);
    return v;
}

const MultiFab&
ObsRelax::surface (int lev, const Geometry& geom, const MultiFab& cons,
                     const MultiFab* z_phys_nd, double time)
{
    if (lev >= static_cast<int>(m_surface_height.size())) {
        m_surface_height.resize(lev+1);
        m_height_grids.resize(lev+1);
        m_height_dm.resize(lev+1);
        m_surface_time.resize(lev+1, 0.0);
    }

    const bool fitted = (m_terrain_kind == TerrainKind::StaticConforming ||
                         m_terrain_kind == TerrainKind::DeformingMesh);
    const bool moving = (m_terrain_kind == TerrainKind::DeformingMesh);

    if (m_surface_height[lev] &&
        m_height_grids[lev] == cons.boxArray() && m_height_dm[lev] == cons.DistributionMap() &&
        (!moving || m_surface_time[lev] == time)) {
        return *m_surface_height[lev];
    }

    m_surface_height[lev] = std::make_unique<MultiFab>(lowest_node_layer(cons.boxArray(), geom),
                                              cons.DistributionMap(), 1, 0);
    MultiFab& zs = *m_surface_height[lev];

    if (fitted)
    {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(z_phys_nd != nullptr,
            "ObsRelax: a terrain-fitted mesh without z_phys_nd");
        zs.setVal(sentinel_large_value);
        zs.ParallelCopy(*z_phys_nd, 0, 0, 1, IntVect(0), IntVect(0));
        const Real zmax = zs.max(0);
        if (zmax > Real(0.5) * sentinel_large_value) {
            Abort("sim.relax_from_observations: the grids of level " + std::to_string(lev) +
                  " do not reach the bottom of the domain everywhere, so the terrain under "
                  "them is not known on that level.  With a terrain-fitted mesh every level "
                  "must reach the ground where it is refined");
        }
    }
    else if (m_terrain_kind == TerrainKind::BodyForcing)
    {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_problem != nullptr, "ObsRelax: no problem object");
        fill_surface_slab_values(zs, geom, *m_problem, time);
    }
    else
    {
        zs.setVal(geom.ProbLo(2));
    }

    m_height_grids[lev] = cons.boxArray();
    m_height_dm[lev] = cons.DistributionMap();
    m_surface_time[lev] = time;
    return zs;
}

void
ObsRelax::stage_level_inputs (int lev, const Geometry& geom, const MultiFab& cons,
                           const MultiFab* z_phys_nd, double time)
{
    surface(lev, geom, cons, z_phys_nd, time);
}

void
ObsRelax::accum_theta_source (int lev, double time, Real dt, const Geometry& geom,
                              const MultiFab& cons, MultiFab& center_source,
                              const MultiFab* z_phys_nd, const MultiFab* blank)
{
    if (!m_relax_theta) { return; }

    refresh_targets(time);
    const obs_relax::ObsRelaxView v = view(dt, geom);
    const MultiFab& zs = surface(lev, geom, cons, z_phys_nd, time);

    const auto problo = geom.ProbLoArray();
    const auto dx     = geom.CellSizeArray();
    const bool has_covered_mask = (blank != nullptr);

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(cons, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        const Array4<Real>&       src = center_source.array(mfi);
        const Array4<const Real>& c   = cons.const_array(mfi);
        const Array4<const Real>& s   = zs.const_array(mfi);
        const Array4<const Real>  b   = has_covered_mask ? blank->const_array(mfi) : Array4<const Real>{};
        if (z_phys_nd) {
            obs_relax::accum_cell_theta_source<true>(bx, src, c, z_phys_nd->const_array(mfi), s, b,
                                                     has_covered_mask, problo, dx, v);
        } else {
            obs_relax::accum_cell_theta_source<false>(bx, src, c, Array4<const Real>{}, s, b,
                                                      has_covered_mask, problo, dx, v);
        }
    }
}

void
ObsRelax::accum_momentum_sources (int lev, double time, Real dt, const Geometry& geom,
                                  const MultiFab& cons,
                                  const MultiFab& xvel, const MultiFab& yvel, const MultiFab& zvel,
                                  MultiFab& xmom_forcing, MultiFab& ymom_forcing, MultiFab& zmom_forcing,
                                  const MultiFab* z_phys_nd,
                                  const MultiFab* xface_blank, const MultiFab* yface_blank,
                                  const MultiFab* mask_z)
{
    if (!m_relax_wind && !m_relax_w) { return; }

    refresh_targets(time);
    const obs_relax::ObsRelaxView v = view(dt, geom);
    const MultiFab& zs = surface(lev, geom, cons, z_phys_nd, time);

    const auto problo = geom.ProbLoArray();
    const auto dx     = geom.CellSizeArray();
    const int  klo    = geom.Domain().smallEnd(2);
    const int  khi    = geom.Domain().bigEnd(2);
    const bool has_covered_mask = (xface_blank != nullptr);
    AMREX_ALWAYS_ASSERT((xface_blank != nullptr) == (yface_blank != nullptr) &&
                        (xface_blank != nullptr) == (mask_z != nullptr));

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(cons, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Array4<const Real>& c   = cons.const_array(mfi);
        const Array4<const Real>& s   = zs.const_array(mfi);
        const Array4<const Real>  znd = z_phys_nd ? z_phys_nd->const_array(mfi) : Array4<const Real>{};
        const Array4<const Real>  bx_ = has_covered_mask ? xface_blank->const_array(mfi) : Array4<const Real>{};
        const Array4<const Real>  by_ = has_covered_mask ? yface_blank->const_array(mfi) : Array4<const Real>{};
        const Array4<const Real>  bz_ = has_covered_mask ? mask_z->const_array(mfi) : Array4<const Real>{};

        if (m_relax_wind) {
            const Box tbx = mfi.nodaltilebox(0);
            const Box tby = mfi.nodaltilebox(1);
            if (z_phys_nd) {
                obs_relax::accum_face_source<0,true>(tbx, xmom_forcing.array(mfi), xvel.const_array(mfi), c, znd,
                                                     s, bx_, has_covered_mask, problo, dx, klo, khi, v, obs_relax::U);
                obs_relax::accum_face_source<1,true>(tby, ymom_forcing.array(mfi), yvel.const_array(mfi), c, znd,
                                                     s, by_, has_covered_mask, problo, dx, klo, khi, v, obs_relax::V);
            } else {
                obs_relax::accum_face_source<0,false>(tbx, xmom_forcing.array(mfi), xvel.const_array(mfi), c, znd,
                                                      s, bx_, has_covered_mask, problo, dx, klo, khi, v, obs_relax::U);
                obs_relax::accum_face_source<1,false>(tby, ymom_forcing.array(mfi), yvel.const_array(mfi), c, znd,
                                                      s, by_, has_covered_mask, problo, dx, klo, khi, v, obs_relax::V);
            }
        }
        if (m_relax_w) {
            const Box tbz = mfi.nodaltilebox(2);
            if (z_phys_nd) {
                obs_relax::accum_face_source<2,true>(tbz, zmom_forcing.array(mfi), zvel.const_array(mfi), c, znd,
                                                     s, bz_, has_covered_mask, problo, dx, klo, khi, v, obs_relax::W);
            } else {
                obs_relax::accum_face_source<2,false>(tbz, zmom_forcing.array(mfi), zvel.const_array(mfi), c, znd,
                                                      s, bz_, has_covered_mask, problo, dx, klo, khi, v, obs_relax::W);
            }
        }
    }
}
