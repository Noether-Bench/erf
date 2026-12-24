
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <utility>
#include <vector>

#include <AMReX_ParmParse.H>
#include <AMReX_Utility.H>

#include <ATMSIM.H>
#include <AtmSim_StationLog.H>
#include <AtmSim_Plotfile2DCatalog.H>
#include <AtmSim_Plotfile2DSampledLevel.H>
#include <AtmSim_Plotfile2DUtils.H>
#include <AtmSim_Plotfile2DWaterPath.H>
#include <AtmSim_Constants.H>
#include <AtmSim_EpochTime.H>
#include <AtmSim_LatLonMap.H>
#include <AtmSim_EarthRelativeWind.H>
#include <ATMSIM_GroundLayerSlab.H>
#include <ATMSIM_Utils.H>

using namespace amrex;

namespace {

constexpr int data_field_width      = 20;
constexpr int data_field_precision  = 10;
constexpr int time_fmt_digits = 13;

const char* const probe_format_tag = "atmsim-station_id-v1";

constexpr int layout_precision = 7;

std::string
layout_hash (const std::string& s)
{
    std::uint64_t h = 14695981039346656037ULL;
    for (const unsigned char c : s) {
        h ^= static_cast<std::uint64_t>(c);
        h *= 1099511628211ULL;
    }
    std::ostringstream os;
    os << std::hex << std::setw(16) << std::setfill('0') << h;
    return os.str();
}

std::string
locate_format_line (const std::vector<std::string>& header)
{
    const std::string prefix = "# format: ";
    for (const auto& line : header) {
        if (line.compare(0, prefix.size(), prefix) == 0) {
            return line.substr(prefix.size());
        }
    }
    return {};
}

std::string
probe_key_error (const std::string& station_id, const std::string& key, const std::string& why)
{
    return "SamplePoint '" + station_id + "': sim." + station_id + "." + key + " " + why;
}

std::vector<std::string>
read_header_lines (const std::string& filename)
{
    std::vector<std::string> header;
    std::ifstream is(filename);
    std::string line;
    while (std::getline(is, line)) {
        if (line.empty() || line[0] != '#') { break; }
        header.push_back(line);
    }
    return header;
}

int
trim_probe_file (const std::string& filename, amrex::Real first_time)
{
    std::vector<std::string> keep;
    int dropped = 0;

    const double t_scale_fac = std::max(1.0, std::abs(static_cast<double>(first_time)));
    const double time_cut   = static_cast<double>(first_time) - 1.0e-12 * t_scale_fac;

    {
        std::ifstream is(filename);
        std::string line;
        while (std::getline(is, line)) {
            if (line.empty() || line[0] == '#') {
                if (dropped == 0) { keep.push_back(line); }
                continue;
            }
            std::istringstream iss(line);
            double t = 0.0;
            if (!(iss >> t) || t < time_cut) { keep.push_back(line); } else { ++dropped; }
        }
    }

    if (dropped > 0) {
        const std::string scratch_name = filename + ".tmp";
        {
            std::ofstream os(scratch_name, std::ios::out | std::ios::trunc);
            if (!os.good()) { amrex::FileOpenFailed(scratch_name); }
            for (const auto& line : keep) { os << line << "\n"; }
            os.flush();
            if (!os.good()) { amrex::FileOpenFailed(scratch_name); }
        }
        if (std::rename(scratch_name.c_str(), filename.c_str()) != 0) {
            std::remove(filename.c_str());
            if (std::rename(scratch_name.c_str(), filename.c_str()) != 0) {
                amrex::Abort("SamplePoint output: could not move " + scratch_name + " onto " + filename +
                             " while dropping the rows written past the restart point");
            }
        }
    }
    return dropped;
}

void
verify_probe_name (const std::string& name)
{
    if (name.empty()) {
        amrex::Abort("SamplePoint names in sim.station_names cannot be empty");
    }
    if (name == "." || name == "..") {
        amrex::Abort("SamplePoint name '" + name + "' is not usable as a file name");
    }
    if (!(std::isalpha(static_cast<unsigned char>(name[0])) || name[0] == '_')) {
        amrex::Abort("SamplePoint name '" + name + "' must start with a letter or an underscore");
    }
    for (const char c : name) {
        if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-' || c == '.')) {
            amrex::Abort("SamplePoint name '" + name + "' contains '" + std::string(1,c) +
                         "'; station_id names are used as file names, so they are limited to "
                         "letters, digits, '_', '-' and '.'");
        }
    }
}

struct ProbeLevelStencil
{
    int ic = 0, jc = 0;
    int i0 = 0, j0 = 0;
    int i1 = 0, j1 = 0;
    amrex::Real wx = amrex::Real(0.0);
    amrex::Real wy = amrex::Real(0.0);
    int k_covered = -1;
};

}

ProbeSampler::ProbeSampler (const std::string& input_namespace)
{
    ParmParse pp(input_namespace);

    Vector<std::string> names;
    const int station_total = pp.countval("station_names");
    if (station_total > 0) {
        pp.getarr("station_names", names, 0, station_total);
    }

    pp.queryAdd("station_buffer_steps", m_steps_per_flush);
    if (m_steps_per_flush < 1) { m_steps_per_flush = 1; }

    pp.queryAdd("station_output_dir", m_dir);

    pp.queryAdd("station_allow_unavailable", m_tolerate_missing);

    for (const auto& name : names)
    {
        verify_probe_name(name);
        for (const auto& earlier : m_probes) {
            if (earlier.name == name) {
                amrex::Abort("SamplePoint '" + name + "' is named twice in sim.station_names; the "
                             "two would write the same file");
            }
        }

        SamplePoint station_id;
        station_id.name = name;

        ParmParse pps(input_namespace + "." + name);

        const int field_count = pps.countval("field");
        if (field_count <= 0) {
            Abort(probe_key_error(name, "field", "must name at least one variable"));
        }
        Vector<std::string> fields;
        pps.getarr("field", fields, 0, field_count);
        for (const auto& field : fields) {
            ProbeVar var;
            var.name = field;
            station_id.vars.push_back(var);
        }

        const std::string longitude_param = pps.contains("long") ? "long" : "lon";
        const bool has_latitude = pps.contains("lat");
        const bool has_longitude = pps.contains("long") || pps.contains("lon");
        const bool has_x_coord   = pps.contains("x");
        const bool has_y_coord   = pps.contains("y");

        if ((has_latitude || has_longitude) && (has_x_coord || has_y_coord)) {
            Abort("SamplePoint '" + name + "': specify either lat/long or x/y, not both");
        }

        if (has_latitude || has_longitude) {
            if (!has_latitude || !has_longitude) {
                Abort("SamplePoint '" + name + "': lat and long must both be given");
            }
            const int lat_count = pps.countval("lat");
            const int lon_count = pps.countval(longitude_param.c_str());
            if (lat_count != lon_count) {
                Abort("SamplePoint '" + name + "': lat has " + std::to_string(lat_count) +
                      " values but " + longitude_param + " has " + std::to_string(lon_count) +
                      "; they are paired, so the counts must match");
            }
            Vector<Real> lat, lon;
            pps.getarr("lat", lat, 0, lat_count);
            pps.getarr(longitude_param.c_str(), lon, 0, lon_count);
            for (int i = 0; i < lat_count; ++i) {
                ProbeLoc loc;
                loc.given_by_latlon = true;
                loc.target_lat = lat[i];
                loc.target_lon = lon[i];
                station_id.station_positions.push_back(loc);
            }
        } else {
            if (!has_x_coord || !has_y_coord) {
                Abort("SamplePoint '" + name + "': give either lat/long, or x and y in domain coordinates");
            }
            const int nx = pps.countval("x");
            const int ny = pps.countval("y");
            if (nx != ny) {
                Abort("SamplePoint '" + name + "': x has " + std::to_string(nx) +
                      " values but y has " + std::to_string(ny) +
                      "; they are paired, so the counts must match");
            }
            Vector<Real> xv, yv;
            pps.getarr("x", xv, 0, nx);
            pps.getarr("y", yv, 0, ny);
            for (int i = 0; i < nx; ++i) {
                ProbeLoc loc;
                loc.given_by_latlon = false;
                loc.x = xv[i];
                loc.y = yv[i];
                station_id.station_positions.push_back(loc);
            }
        }

        const int agl_count = pps.countval("altitude_above_ground");
        const int abs_count = pps.countval("height_abs");

        if (agl_count > 0 && abs_count > 0) {
            Abort("SamplePoint '" + name + "': give heights as either sim." + name +
                  ".altitude_above_ground (above the local terrain) or sim." + name +
                  ".height_abs (in the model's z coordinate), not both");
        }
        if (pps.contains("height")) {
            Abort("SamplePoint '" + name + "': sim." + name + ".height is not a key; say "
                  "sim." + name + ".altitude_above_ground for meters above the local terrain, or sim." +
                  name + ".height_abs for meters in the model's z coordinate");
        }

        station_id.heights_above_ground = (abs_count == 0);
        const char* height_param  = station_id.heights_above_ground ? "altitude_above_ground" : "height_abs";
        const int   station_height_total     = std::max(agl_count, abs_count);
        if (station_height_total > 0) {
            pps.getarr(height_param, station_id.heights, 0, station_height_total);
        }

        m_probes.push_back(std::move(station_id));
    }
}

void
ProbeSampler::layoutColumns ()
{
    m_column_count = 0;
    for (auto& station_id : m_probes) {
        station_id.columns.clear();
        for (int il = 0; il < static_cast<int>(station_id.station_positions.size()); ++il) {
            station_id.station_positions[il].col_begin = static_cast<int>(station_id.columns.size());
            for (int iv = 0; iv < static_cast<int>(station_id.vars.size()); ++iv) {
                if (station_id.vars[iv].is_planar) { station_id.columns.push_back(m_column_count++); }
            }
            for (int ih = 0; ih < static_cast<int>(station_id.heights.size()); ++ih) {
                for (int iv = 0; iv < static_cast<int>(station_id.vars.size()); ++iv) {
                    if (!station_id.vars[iv].is_planar) { station_id.columns.push_back(m_column_count++); }
                }
            }
        }
    }
}

void
ProbeSampler::pushSampleRow (Real time, Real unix_seconds, const Vector<Real>& values)
{
    AMREX_ALWAYS_ASSERT(static_cast<int>(values.size()) == m_column_count);

    if (ParallelDescriptor::IOProcessor()) {
        m_sample_times.push_back(time);
        m_unix_seconds.push_back(unix_seconds);
        m_sample_buffer.insert(m_sample_buffer.end(), values.begin(), values.end());

        if (static_cast<int>(m_sample_times.size()) >= m_steps_per_flush) { flush(); }
    }
}

std::string
ProbeSampler::layoutDescriptor (const SamplePoint& station_id) const
{
    std::ostringstream os;
    os << std::setprecision(layout_precision);
    os << probe_format_tag << '|' << station_id.name
       << "|ts=" << (m_timestamp_enabled ? 1 : 0);

    auto describe = [&](const ProbeVar& var, Real height, bool show_height)
    {
        os << '|' << var.name << ':' << var.units;
        if (show_height) {
            os << ':' << height << (station_id.heights_above_ground ? "agl" : "abs");
        } else {
            os << ":2d";
        }
        if (var.is_unavailable) { os << ":na"; }
    };

    for (const auto& loc : station_id.station_positions) {
        os << "|@";
        if (loc.given_by_latlon) {
            os << "ll=" << loc.target_lat << ',' << loc.target_lon;
        } else {
            os << "xy=" << loc.x << ',' << loc.y;
        }
        for (const auto& var : station_id.vars) {
            if (var.is_planar) { describe(var, Real(0.0), false); }
        }
        for (const auto height : station_id.heights) {
            for (const auto& var : station_id.vars) {
                if (!var.is_planar) { describe(var, height, true); }
            }
        }
    }
    return std::string(probe_format_tag) + " " + layout_hash(os.str());
}

void
ProbeSampler::writeHeader (const SamplePoint& station_id, std::ostream& os) const
{
    os << std::setprecision(data_field_precision);
    os << "# ATMSIM station_id time series\n";
    os << "# format: " << layoutDescriptor(station_id) << "\n";
    os << "# station_id: " << station_id.name << "\n";

    int col = 1;
    os << "# column " << col++ << ": time [s]\n";
    if (m_timestamp_enabled) {
        os << "# column " << col++ << ": UTC timestamp (" << m_timestamp_pattern
           << ", with 'T' where the format has a space, so the column is one field)\n";
    }

    const bool probe_heights_above_ground = station_id.heights_above_ground;

    auto describe = [&](const ProbeLoc& loc, const ProbeVar& var, Real height, bool show_height)
    {
        os << "# column " << col++ << ": " << var.name;
        if (!var.units.empty()) { os << " [" << var.units << "]"; }
        if (loc.given_by_latlon) {
            os << " at requested lat=" << loc.target_lat << " long=" << loc.target_lon
               << " (sampled lat=" << loc.snapped_lat << " long=" << loc.snapped_lon << ")";
        }
        os << " at x=" << loc.x << " y=" << loc.y;
        if (show_height) {
            os << ", height=" << height
               << (probe_heights_above_ground ? " m above local terrain" : " m (absolute, model z)");
            if (height < loc.lowest_center_height) {
                os << " -- below the first cell center, so sampled there, at height="
                   << loc.lowest_center_height << " m when this file was started";
            }
        }
        if (var.is_unavailable) { os << "  [NOT AVAILABLE in this run: constant " << var.no_data_value << "]"; }
        if (var.geographic_wind_mode != ProbeWindFrame::None) {
            os << " (is_geographic-relative; grid x axis at "
               << std::atan2(loc.rot_sin_mf, loc.grid_angle_cos) * Real(180.0) / PI
               << " deg counterclockwise from u_drift";
            if (var.geographic_wind_mode == ProbeWindFrame::WindBearing) {
                os << "; degrees clockwise from v_drift, wind from; " << var.no_data_value << " when calm";
            }
            os << ")";
        }
        os << "\n";
    };

    for (const auto& loc : station_id.station_positions) {
        for (const auto& var : station_id.vars) {
            if (var.is_planar) { describe(loc, var, Real(0.0), false); }
        }
        for (const auto height : station_id.heights) {
            for (const auto& var : station_id.vars) {
                if (!var.is_planar) { describe(loc, var, height, true); }
            }
        }
    }
    os << "#\n";
    os << "# Values are bilinearly interpolated in the horizontal and linearly\n";
    os << "# interpolated in the vertical, from the finest level that covers the\n";
    os << "# interpolation stencil.\n";
    os << "# A requested height below the first cell center of that level is\n";
    os << "# reported as the value at the first cell center; the columns where that\n";
    os << "# happens say so above.  Their sampled height is the one when this file\n";
    os << "# was started, and can change if regridding changes the level sampled from.\n";
}

void
ProbeSampler::verifyFileHeader (const SamplePoint& station_id, const std::string& filename) const
{
    const std::vector<std::string> found = read_header_lines(filename);
    const std::string existing_format = locate_format_line(found);
    const std::string expected_format  = layoutDescriptor(station_id);

    if (existing_format == expected_format) { return; }

    if (existing_format.empty()) {
        Abort("SamplePoint '" + station_id.name + "': " + filename + " has no '# format:' line, so it "
              "was not written by this version of ATMSIM's station_id output and cannot be appended "
              "to.  Move it aside and start a new series.");
    }

    const std::string existing_tag = existing_format.substr(0, existing_format.find(' '));
    if (existing_tag != std::string(probe_format_tag)) {
        Abort("SamplePoint '" + station_id.name + "': " + filename + " is in station_id file format '" +
              existing_tag + "' and this ATMSIM writes '" + probe_format_tag + "'.  Move it aside "
              "and start a new series.");
    }

    std::ostringstream expected;
    writeHeader(station_id, expected);
    std::vector<std::string> want;
    {
        std::istringstream is(expected.str());
        std::string line;
        while (std::getline(is, line)) { want.push_back(line); }
    }

    auto strip_format_lines = [](const std::vector<std::string>& lines) {
        std::vector<std::string> out;
        for (const auto& line : lines) {
            if (line.compare(0, 10, "# format: ") != 0) { out.push_back(line); }
        }
        return out;
    };
    const std::vector<std::string> expected_unsigned  = strip_format_lines(want);
    const std::vector<std::string> existing_unsigned = strip_format_lines(found);

    std::string detail = "\n  the difference is not one the header spells out";
    for (std::size_t i = 0; i < expected_unsigned.size() || i < existing_unsigned.size(); ++i) {
        const bool expected_has_line  = (i < expected_unsigned.size());
        const bool existing_has_line = (i < existing_unsigned.size());
        if (expected_has_line && existing_has_line && expected_unsigned[i] == existing_unsigned[i]) { continue; }
        if (expected_has_line && existing_has_line) {
            detail = "\n  the file says:        " + existing_unsigned[i] +
                     "\n  this run would write: " + expected_unsigned[i];
        } else if (existing_has_line) {
            detail = "\n  the file has a column this run does not: " + existing_unsigned[i];
        } else {
            detail = "\n  this run has a column the file does not: " + expected_unsigned[i];
        }
        break;
    }

    Abort("SamplePoint '" + station_id.name + "': " + filename + " describes a different set of "
          "columns than this restart would write -- a changed field, location, height or "
          "units list -- so appending to it would produce columns its header does not "
          "describe.  Change the configuration back, or move the file aside and start a "
          "new series." + detail);
}

void
ProbeSampler::verifyRestartFiles () const
{
    if (!m_resuming) { return; }
    if (!ParallelDescriptor::IOProcessor()) { return; }

    for (const auto& station_id : m_probes) {
        const std::string filename = m_dir + "/" + station_id.name + ".dat";
        if (FileExists(filename)) { verifyFileHeader(station_id, filename); }
    }
}

bool
ProbeSampler::layoutsValidFor (const Vector<BoxArray>& ba, int finest_level) const
{
    if (static_cast<int>(m_stencil_layouts.size()) != finest_level+1) { return false; }
    for (int lev = 0; lev <= finest_level; ++lev) {
        if (m_stencil_layouts[lev] != ba[lev]) { return false; }
    }
    return true;
}

void
ProbeSampler::recordStencilLayouts (const Vector<BoxArray>& ba, int finest_level)
{
    m_stencil_layouts.resize(finest_level+1);
    for (int lev = 0; lev <= finest_level; ++lev) { m_stencil_layouts[lev] = ba[lev]; }
}

void
ProbeSampler::flush ()
{
    if (!ParallelDescriptor::IOProcessor()) { return; }

    const int row_count = static_cast<int>(m_sample_times.size());
    if (row_count == 0) { return; }

    if (!m_file_open) {
        if (!UtilCreateDirectory(m_dir, 0755)) { CreateDirectoryFailed(m_dir); }
    }

    for (const auto& station_id : m_probes)
    {
        const std::string filename = m_dir + "/" + station_id.name + ".dat";

        const bool append = m_file_open || (m_resuming && FileExists(filename));

        if (append && !m_file_open) {
            const int dropped = trim_probe_file(filename, m_sample_times[0]);
            if (dropped > 0) {
                Print() << "SamplePoint output: dropped " << dropped << " row(s) at or after t = "
                        << m_sample_times[0] << " from " << filename << ", written by the run before "
                        << "the restart past the checkpoint it restarted from" << std::endl;
            }
        }

        std::ofstream os(filename, append ? (std::ios::out | std::ios::app)
                                          : (std::ios::out | std::ios::trunc));
        if (!os.good()) { FileOpenFailed(filename); }

        if (!m_file_open) {
            if (append) {
                os << "# restarted run resumes at t = "
                   << std::setprecision(time_fmt_digits) << m_sample_times[0] << "\n";
            } else {
                writeHeader(station_id, os);
            }
        }

        for (int irow = 0; irow < row_count; ++irow) {
            os << std::setw(data_field_width) << std::setprecision(time_fmt_digits) << m_sample_times[irow];
            if (m_timestamp_enabled) {
                std::string stamp = formatStamp(static_cast<double>(m_unix_seconds[irow]),
                                                 m_timestamp_pattern, false);
                std::replace(stamp.begin(), stamp.end(), ' ', 'T');
                os << std::setw(data_field_width) << stamp;
            }
            for (const int icol : station_id.columns) {
                os << std::setw(data_field_width) << std::setprecision(data_field_precision)
                   << m_sample_buffer[static_cast<std::size_t>(irow)*m_column_count + icol];
            }
            os << "\n";
        }
        os.close();
    }

    m_file_open = true;
    m_sample_times.clear();
    m_unix_seconds.clear();
    m_sample_buffer.clear();
}

void
ATMSIM::setup_station_sampler ()
{
    if (!station_sampler_obj) { return; }

    auto& station_list = station_sampler_obj->station_list();

    const bool has_sfc_layer_model =
        (physical_bc_kind[Orientation::zlo()] == ATMSIM_BC::sfc_layer) || eb_sfc_layer_on();
    const auto lsm_active_field_names = lsm.List_FieldNames();
    const auto available_planar = plotfile_slab::offered_diag_names(solveConfig,
                                                                    has_sfc_layer_model,
                                                                    lsm_active_field_names);

    Vector<std::string> requested_volume;
    Vector<std::string> requested_planar;

    for (auto& station_id : station_list)
    {
        for (auto& var : station_id.vars)
        {
            var.geographic_wind_mode = wind_frame_from_name(var.name);
            if (var.geographic_wind_mode != ProbeWindFrame::None) {
                var.is_planar = false;
                if (var.geographic_wind_mode == ProbeWindFrame::WindBearing) {
                    var.units = "degrees";
                    var.no_data_value = Real(-999.0);
                } else {
                    var.units = "m/s";
                }
                for (const char* uv : {"x_velocity", "y_velocity"}) {
                    if (!containerIncludes(requested_volume, uv)) { requested_volume.push_back(uv); }
                }
                continue;
            }

            Vector<std::string> probe{var.name};
            normalizePlot3DNames(probe);
            addPlot3DVariables(Vector<std::string>{var.name}, probe);
            if (containerIncludes(probe, var.name)) {
                var.is_planar = false;
                if (!containerIncludes(requested_volume, var.name)) {
                    requested_volume.push_back(var.name);
                }
                continue;
            }

            const auto* descriptor = plotfile_slab::lookup_diagnostic(var.name);
            if (descriptor == nullptr) {
                descriptor = plotfile_slab::lookup_dynamic_soil_diagnostic(var.name);
            }
            if (descriptor != nullptr) {
                var.is_planar  = true;
                var.units  = descriptor->units;
                if (containerIncludes(available_planar, var.name)) {
                    if (!containerIncludes(requested_planar, var.name)) {
                        requested_planar.push_back(var.name);
                    }
                    if (descriptor->absent_field_policy == plotfile_slab::AbsentFieldPolicy::SentinelFillIfAbsent) {
                        var.may_hold_fill_values = true;
                        var.no_data_value = Real(-999.0);
                    }
                } else {
                    var.is_unavailable = true;
                    var.no_data_value =
                        (descriptor->absent_field_policy == plotfile_slab::AbsentFieldPolicy::ZeroFillIfAbsent)
                        ? Real(0.0) : Real(-999.0);
                }
                continue;
            }

            if (containerIncludes(computed_field_names, var.name) ||
                containerIncludes(state_var_names, var.name)    ||
                var.name == "x_velocity" || var.name == "y_velocity" || var.name == "z_velocity")
            {
                if (!station_sampler_obj->missingAllowed()) {
                    Abort("SamplePoint '" + station_id.name + "': '" + var.name +
                          "' is a 3D plotfile variable but is not available in this configuration "
                          "(sim.station_allow_unavailable = true writes it as -999 instead)");
                }
                if (ParallelDescriptor::IOProcessor()) {
                    Warning("SamplePoint '" + station_id.name + "': '" + var.name +
                            "' is a 3D plotfile variable but is not available in this "
                            "configuration; it is written as -999");
                }
                var.is_planar = false;
                var.is_unavailable = true;
                var.no_data_value = Real(-999.0);
                continue;
            }
            Abort("SamplePoint '" + station_id.name + "': '" + var.name +
                  "' is neither a 3D plotfile variable nor a built-in 2D diagnostic, which "
                  "are the two catalogs a station_id can draw on (besides the is_geographic-relative "
                  "winds east_wind, north_wind, wind_speed_mf and wind_bearing_mf).  Note that a 2D plotfile can "
                  "also carry sampled-level fields, named for the field and the level such "
                  "as 'theta_z100m', and those are not among them: ask for the 3D variable "
                  "itself and give the station_id a height instead.  See sim.plot_vars_1 and "
                  "sim.plot2d_vars_1 in the documentation for the names that can be requested");
        }
    }

    station_fields_3d = requested_volume;
    normalizePlot3DNames(station_fields_3d);
    addPlot3DVariables(requested_volume, station_fields_3d);

    station_fields_2d = plotfile_slab::pick_requested_diag2d_vars(requested_planar, available_planar).accepted;

    for (auto& station_id : station_list) {
        for (auto& var : station_id.vars) {
            if (var.is_unavailable) { continue; }
            const auto& list = var.is_planar ? station_fields_2d : station_fields_3d;
            const bool is_geographic = (var.geographic_wind_mode != ProbeWindFrame::None);
            const std::string u_field_name = is_geographic ? std::string("x_velocity") : var.name;
            for (int i = 0; i < static_cast<int>(list.size()); ++i) {
                if (list[i] == u_field_name) { var.comp = i; break; }
            }
            if (is_geographic) {
                for (int i = 0; i < static_cast<int>(list.size()); ++i) {
                    if (list[i] == "y_velocity") { var.comp_vel_y = i; break; }
                }
            }
            AMREX_ALWAYS_ASSERT(var.comp >= 0);
            AMREX_ALWAYS_ASSERT(!is_geographic || var.comp_vel_y >= 0);
        }

        if (station_id.hasVolumeVars() && station_id.heights.empty()) {
            Abort("SamplePoint '" + station_id.name + "': sim." + station_id.name + ".altitude_above_ground or sim." +
                  station_id.name + ".height_abs must be given, since this station_id requests a 3D "
                  "variable");
        }
    }

    locate_station_pts();

    station_sampler_obj->layoutColumns();
    station_sampler_obj->setTimestampOutput(datetime_on, timestamp_pattern);

    station_sampler_obj->verifyRestartFiles();

    if (verbose > 0) {
        Print() << "SamplePoint output: " << station_list.size() << " station_id(s), "
                << station_sampler_obj->columnCount() << " column(s) per output step" << std::endl;
    }
}

static Real
terrain_at_probe (const Array4<const Real>& nd, int klo, Real x, Real y,
                    const GpuArray<Real,AMREX_SPACEDIM>& problo,
                    const GpuArray<Real,AMREX_SPACEDIM>& dx,
                    int i0, int i1, int j0, int j1)
{
    const Real fx = (x - problo[0]) / dx[0];
    const Real fy = (y - problo[1]) / dx[1];
    const int  in = std::clamp(static_cast<int>(std::floor(fx)), i0, i1);
    const int  jn = std::clamp(static_cast<int>(std::floor(fy)), j0, j1);
    const Real tx = std::clamp(fx - Real(in), Real(0.0), Real(1.0));
    const Real ty = std::clamp(fy - Real(jn), Real(0.0), Real(1.0));
    return (Real(1.0)-ty) * ( (Real(1.0)-tx)*nd(in,jn  ,klo) + tx*nd(in+1,jn  ,klo) )
         +            ty  * ( (Real(1.0)-tx)*nd(in,jn+1,klo) + tx*nd(in+1,jn+1,klo) );
}

void
ATMSIM::locate_station_pts ()
{
    auto& station_list = station_sampler_obj->station_list();

    bool any_given_by_latlon = false;
    bool any_wind_frame = false;
    for (const auto& station_id : station_list) {
        for (const auto& loc : station_id.station_positions) { any_given_by_latlon = any_given_by_latlon || loc.given_by_latlon; }
        for (const auto& var : station_id.vars) {
            any_wind_frame = any_wind_frame || (var.geographic_wind_mode != ProbeWindFrame::None);
        }
    }

    const auto  problo = geom[0].ProbLoArray();
    const auto  probhi = geom[0].ProbHiArray();

    const bool latlon_avail = (north_mf[0] != nullptr && lon_fields[0] != nullptr);

    if (any_given_by_latlon && !latlon_avail) {
        Abort("SamplePoint output: .lat/.long need a run with geo_latitude/geo_longitude arrays "
              "(a MESO or preprocfiles initialization, or a restart from one).  Place the "
              "station_list with .x and .y in domain coordinates instead");
    }

    if (latlon_avail && (any_given_by_latlon || any_wind_frame))
    {
        const GeoGridMap geo_map(*north_mf[0], *lon_fields[0], ba2d[0], dmap[0], geom[0]);

        for (auto& station_id : station_list)
        {
            for (auto& loc : station_id.station_positions)
            {
                if (!loc.given_by_latlon) {
                    geo_map.angle_at(loc.x, loc.y, loc.grid_angle_cos, loc.rot_sin_mf);
                    continue;
                }

                GeoLocation where;
                const GeoLookupStatus status = geo_map.locate(loc.target_lat, loc.target_lon, where);

                if (status == GeoLookupStatus::Degenerate) {
                    Abort("SamplePoint '" + station_id.name + "': the geo_latitude/geo_longitude arrays are "
                          "degenerate near the requested point, so it cannot be inverted");
                }
                if (status == GeoLookupStatus::FarFromGrid) {
                    Abort("SamplePoint '" + station_id.name + "': requested lat=" +
                          std::to_string(loc.target_lat) + " long=" + std::to_string(loc.target_lon) +
                          " resolved to a point more than one cell from the nearest grid "
                          "point (lat=" + std::to_string(where.grid_lat) + " long=" +
                          std::to_string(where.grid_lon) + "), which means it is outside the "
                          "domain, or that the geo_latitude/geo_longitude arrays are too distorted "
                          "near it to invert");
                }

                loc.x = where.x; loc.y = where.y; loc.snapped_lat = where.lat; loc.snapped_lon = where.lon;
                loc.grid_angle_cos = where.grid_angle_cos; loc.rot_sin_mf = where.rot_sin_mf;
            }
        }
    }

    for (const auto& station_id : station_list) {
        for (const auto& loc : station_id.station_positions) {
            if (loc.x < problo[0] || loc.x > probhi[0] ||
                loc.y < problo[1] || loc.y > probhi[1]) {
                Abort("SamplePoint '" + station_id.name + "': x=" + std::to_string(loc.x) +
                      " y=" + std::to_string(loc.y) + " is outside the problem domain");
            }
        }
    }
}

void
ATMSIM::locate_station_stencils ()
{
    const bool terr_moving_flag = (solveConfig.terrain_mode == TerrainKind::DeformingMesh);
    if (!terr_moving_flag && station_sampler_obj->layoutsValidFor(grids, finest_level)) { return; }

    auto& station_list = station_sampler_obj->station_list();

    Vector<std::pair<int,int>> all_points;
    for (int is = 0; is < static_cast<int>(station_list.size()); ++is) {
        for (int il = 0; il < static_cast<int>(station_list[is].station_positions.size()); ++il) {
            all_points.emplace_back(is, il);
        }
    }
    const int nloc = static_cast<int>(all_points.size());

    Vector<Vector<ProbeLevelStencil>> loc_stencils(nloc, Vector<ProbeLevelStencil>(finest_level+1));

    for (int lev = 0; lev <= finest_level; ++lev)
    {
        const auto  problo = geom[lev].ProbLoArray();
        const auto  dx     = geom[lev].CellSizeArray();
        const Box&  dom    = geom[lev].Domain();

        const int ilo = dom.smallEnd(0), ihi = dom.bigEnd(0);
        const int jlo = dom.smallEnd(1), jhi = dom.bigEnd(1);
        const int klo = dom.smallEnd(2), khi = dom.bigEnd(2);

        auto column_top_height = [&](int i, int j)
        {
            int ii = i, jj = j;
            if (geom[lev].isPeriodic(0)) {
                const int nx = dom.length(0);
                ii = ilo + ((i - ilo) % nx + nx) % nx;
            }
            if (geom[lev].isPeriodic(1)) {
                const int ny = dom.length(1);
                jj = jlo + ((j - jlo) % ny + ny) % ny;
            }
            if (ii < ilo || ii > ihi || jj < jlo || jj > jhi) { return klo-1; }

            std::vector<std::pair<int,Box>> isects;
            grids[lev].intersections(Box(IntVect(ii,jj,klo), IntVect(ii,jj,khi)), isects);

            int top_idx = klo-1;
            bool grew = true;
            while (grew) {
                grew = false;
                for (const auto& is : isects) {
                    if (is.second.smallEnd(2) <= top_idx+1 && is.second.bigEnd(2) > top_idx) {
                        top_idx = is.second.bigEnd(2);
                        grew = true;
                    }
                }
            }
            return top_idx;
        };

        for (int ip = 0; ip < nloc; ++ip)
        {
            const auto& loc = station_list[all_points[ip].first].station_positions[all_points[ip].second];
            auto& c = loc_stencils[ip][lev];

            int ic = ilo + static_cast<int>(std::floor((loc.x - problo[0]) / dx[0]));
            int jc = jlo + static_cast<int>(std::floor((loc.y - problo[1]) / dx[1]));
            ic = std::min(std::max(ic, ilo), ihi);
            jc = std::min(std::max(jc, jlo), jhi);

            const Real tx = (loc.x - (problo[0] + (Real(ic-ilo) + Real(0.5))*dx[0])) / dx[0];
            const Real ty = (loc.y - (problo[1] + (Real(jc-jlo) + Real(0.5))*dx[1])) / dx[1];

            int  i0 = (tx >= Real(0.0)) ? ic : ic-1;
            int  j0 = (ty >= Real(0.0)) ? jc : jc-1;
            Real wx = (tx >= Real(0.0)) ? tx : tx + Real(1.0);
            Real wy = (ty >= Real(0.0)) ? ty : ty + Real(1.0);
            int  i1 = i0 + 1;
            int  j1 = j0 + 1;

            if (!geom[lev].isPeriodic(0)) {
                if (i0 <  ilo) { i0 = i1 = ilo; wx = Real(0.0); }
                if (i1 >  ihi) { i0 = i1 = ihi; wx = Real(0.0); }
            }
            if (!geom[lev].isPeriodic(1)) {
                if (j0 <  jlo) { j0 = j1 = jlo; wy = Real(0.0); }
                if (j1 >  jhi) { j0 = j1 = jhi; wy = Real(0.0); }
            }

            c.ic = ic; c.jc = jc;
            c.i0 = i0; c.j0 = j0;
            c.i1 = i1; c.j1 = j1;
            c.wx = wx; c.wy = wy;
            c.k_covered = std::min(std::min(column_top_height(i0,j0), column_top_height(i1,j0)),
                              std::min(column_top_height(i0,j1), column_top_height(i1,j1)));
        }
    }

    const int io_rank = ParallelDescriptor::IOProcessorNumber();

    Vector<Vector<int>> level_candidates(finest_level+1);
    Vector<MultiFab> zc(finest_level+1), znd(finest_level+1);

    for (int lev = 0; lev <= finest_level; ++lev)
    {
        const Box& dom = geom[lev].Domain();
        const int  klo = dom.smallEnd(2);

        for (int ip = 0; ip < nloc; ++ip) {
            if (loc_stencils[ip][lev].k_covered >= klo) { level_candidates[lev].push_back(ip); }
        }
        AMREX_ALWAYS_ASSERT((z_phys_center[lev] != nullptr) == (z_phys_nd[lev] != nullptr));
        if (level_candidates[lev].empty() || !z_phys_center[lev]) { continue; }

        const Periodicity period(IntVect(geom[lev].isPeriodic(0) ? dom.length(0) : 0,
                                         geom[lev].isPeriodic(1) ? dom.length(1) : 0,
                                         0));

        BoxList center_boxes, bl_nodal;
        for (const int ip : level_candidates[lev]) {
            const auto& c = loc_stencils[ip][lev];
            center_boxes.push_back(Box(IntVect(c.i0,c.j0,klo), IntVect(c.i1,c.j1,c.k_covered)));
            bl_nodal.push_back(Box(IntVect(c.i0,c.j0,klo), IntVect(c.i1+1,c.j1+1,klo),
                                IntVect::TheNodeVector()));
        }

        Vector<int> pmap(static_cast<int>(center_boxes.size()), io_rank);
        DistributionMapping io_dist(pmap);
        MFInfo pinned = MFInfo().SetArena(The_Pinned_Arena());

        if (z_phys_center[lev]) {
            zc[lev].define(BoxArray(center_boxes), io_dist, 1, 0, pinned);
            zc[lev].setVal(Real(0.0));
            zc[lev].ParallelCopy(*z_phys_center[lev], 0, 0, 1, IntVect(0), IntVect(0), period);
        }
        if (z_phys_nd[lev]) {
            znd[lev].define(BoxArray(bl_nodal), io_dist, 1, 0, pinned);
            znd[lev].setVal(Real(0.0));
            znd[lev].ParallelCopy(station_floor_mf(lev), 0, 0, 1, IntVect(0), IntVect(0), period);
        }
    }

    Gpu::streamSynchronize();

    Vector<int> chosen(2*nloc, -1);
    Vector<Real> lowest_center_heights(nloc, Real(0.0));

    if (ParallelDescriptor::IOProcessor())
    {
        for (int ip = 0; ip < nloc; ++ip)
        {
            const SamplePoint& station_id = station_list[all_points[ip].first];

            const bool reads_volume = station_id.hasVolumeVars() && !station_id.heights.empty();

            for (int lev = finest_level; lev >= 0 && chosen[2*ip] < 0; --lev)
            {
                const auto& c = loc_stencils[ip][lev];

                const auto problo = geom[lev].ProbLoArray();
                const auto dx     = geom[lev].CellSizeArray();
                const Box& dom    = geom[lev].Domain();
                const int  klo    = dom.smallEnd(2);
                const int  khi    = dom.bigEnd(2);

                if (c.k_covered < klo) { continue; }

                if (!reads_volume) {
                    chosen[2*ip] = lev; chosen[2*ip+1] = klo;
                    break;
                }

                const int ib = static_cast<int>(
                    std::find(level_candidates[lev].begin(), level_candidates[lev].end(), ip) - level_candidates[lev].begin());

                auto bilinear = [&](const Array4<const Real>& a, int k)
                {
                    return (Real(1.0)-c.wy) * ( (Real(1.0)-c.wx)*a(c.i0,c.j0,k) + c.wx*a(c.i1,c.j0,k) )
                         +            c.wy  * ( (Real(1.0)-c.wx)*a(c.i0,c.j1,k) + c.wx*a(c.i1,c.j1,k) );
                };

                Array4<const Real> zc_view;
                if (z_phys_center[lev]) { zc_view = zc[lev].const_array(ib); }
                auto z_of_kidx = [&](int k)
                {
                    if (zc_view) { return bilinear(zc_view, k); }
                    return problo[2] + (Real(k-klo) + Real(0.5)) * dx[2];
                };

                Real z_surf_val = problo[2];
                if (z_phys_nd[lev]) {
                    const ProbeLoc& spot = station_id.station_positions[all_points[ip].second];
                    z_surf_val = terrain_at_probe(znd[lev].const_array(ib), klo, spot.x, spot.y,
                                                problo, dx, c.i0, c.i1, c.j0, c.j1);
                }

                const Real z_zero_val = station_id.heights_above_ground ? z_surf_val : Real(0.0);

                int  top_idx = klo;
                bool usable = true;
                bool below_lowest_center = false;
                for (const Real height : station_id.heights)
                {
                    const Real z_query = z_zero_val + height;
                    if (z_of_kidx(c.k_covered) < z_query && c.k_covered < khi) { usable = false; break; }

                    if (z_query < z_of_kidx(klo)) { below_lowest_center = true; }

                    int kk = klo;
                    while (kk < c.k_covered && z_of_kidx(kk+1) < z_query) { ++kk; }
                    top_idx = std::max(top_idx, std::min(kk+1, c.k_covered));
                }

                if (usable) {
                    chosen[2*ip] = lev;
                    chosen[2*ip+1] = top_idx;
                    lowest_center_heights[ip] = z_of_kidx(klo) - z_zero_val;

                    if (below_lowest_center && !station_sampler_obj->lowHeightWarningIssued()) {
                        station_sampler_obj->setLowHeightWarningIssued();
                        Warning("SamplePoint '" + station_id.name + "': a requested height is below the "
                                "first cell center of the level it is sampled from, so it is "
                                "reported as the value at that cell center -- there is no "
                                "similarity extrapolation to the requested height.  For 2 m or "
                                "10 m quantities, request the 2D diagnostics (temperature_2m, "
                                "water_vapor_mixing_ratio_2m, u_10m, v_10m, u_east_10m, "
                                "v_north_10m, and the other surface-layer diagnostics) "
                                "instead of a 3D variable at that height");
                    }
                }
            }
        }
    }

    ParallelDescriptor::Bcast(chosen.data(), chosen.size(), io_rank);
    ParallelDescriptor::Bcast(lowest_center_heights.data(), lowest_center_heights.size(), io_rank);

    for (int ip = 0; ip < nloc; ++ip)
    {
        AMREX_ALWAYS_ASSERT(chosen[2*ip] >= 0);

        auto& loc     = station_list[all_points[ip].first].station_positions[all_points[ip].second];
        const auto& c = loc_stencils[ip][chosen[2*ip]];

        loc.lev = chosen[2*ip];
        loc.ic = c.ic; loc.jc = c.jc;
        loc.i0 = c.i0; loc.j0 = c.j0;
        loc.i1 = c.i1; loc.j1 = c.j1;
        loc.wx = c.wx; loc.wy = c.wy;
        loc.top_idx = chosen[2*ip+1];
        loc.lowest_center_height = lowest_center_heights[ip];
    }

    station_sampler_obj->recordStencilLayouts(grids, finest_level);

    if (verbose > 0 && !station_sampler_obj->levelInfoPrinted())
    {
        station_sampler_obj->setLevelInfoPrinted();
        for (int ip = 0; ip < nloc; ++ip) {
            const SamplePoint&    station_id = station_list[all_points[ip].first];
            const ProbeLoc& loc     = station_id.station_positions[all_points[ip].second];
            Print() << "SamplePoint output: '" << station_id.name << "' at x=" << loc.x
                    << " y=" << loc.y << " is sampled from level " << loc.lev
                    << " (cell " << loc.ic << "," << loc.jc
                    << ", column through k=" << loc.top_idx << ")" << std::endl;
        }
    }
}

void
ATMSIM::sample_station_set (Real time)
{
    if (!station_sampler_obj || station_sampler_obj->empty()) { return; }

    BL_PROFILE("ATMSIM::sample_station_set()");

    auto& ss       = *station_sampler_obj;
    auto& station_list = ss.station_list();

    locate_station_stencils();

    const int n3d = static_cast<int>(station_fields_3d.size());
    const int n2d = static_cast<int>(station_fields_2d.size());

    Vector<int> level_has_probe(finest_level+1, 0);
    int top_probe_level = 0;
    for (const auto& station_id : station_list) {
        for (const auto& loc : station_id.station_positions) {
            level_has_probe[loc.lev] = 1;
            top_probe_level = std::max(top_probe_level, loc.lev);
        }
    }

    Vector<MultiFab> vol_fields(finest_level+1);
    Vector<MultiFab> mf2d(finest_level+1);

    if (n3d > 0) {
        Field3DWorkspace scratch;
        PreparePlot3DWorkspace(station_fields_3d, scratch, top_probe_level, false);
        for (int lev = 0; lev <= finest_level; ++lev) {
            if (!level_has_probe[lev]) { continue; }
            vol_fields[lev].define(grids[lev], dmap[lev], n3d, 0);
            PopulatePlot3DVars(lev, station_fields_3d, scratch, vol_fields[lev], n3d, time);
        }
    }

    if (n2d > 0) {
        const auto descriptors =
            plotfile_slab::build_probed_descs_from_specs({},
                                                                               station_fields_2d,
                                                                               solveConfig);
        for (int lev = 0; lev <= finest_level; ++lev) {
            if (!level_has_probe[lev]) { continue; }
            mf2d[lev].define(ba2d[lev], dmap[lev], n2d, 0);
            PopulatePlot2DVars(lev, station_fields_2d, station_fields_2d, descriptors, mf2d[lev], n2d);
        }
    }

    const int station_total = static_cast<int>(station_list.size());

    Vector<std::pair<int,int>> all_points;
    for (int is = 0; is < station_total; ++is) {
        for (int il = 0; il < static_cast<int>(station_list[is].station_positions.size()); ++il) {
            all_points.emplace_back(is, il);
        }
    }

    const int io_rank = ParallelDescriptor::IOProcessorNumber();

    Vector<Vector<int>> level_points(finest_level+1);
    for (int ip = 0; ip < static_cast<int>(all_points.size()); ++ip) {
        const auto& loc = station_list[all_points[ip].first].station_positions[all_points[ip].second];
        level_points[loc.lev].push_back(ip);
    }

    Vector<MultiFab> volume_buf(finest_level+1), planar_buf(finest_level+1);
    Vector<MultiFab> stz_cell_mf(finest_level+1), stz_node_mf(finest_level+1);

    for (int lev = 0; lev <= finest_level; ++lev)
    {
        if (level_points[lev].empty()) { continue; }

        const Box& dom = geom[lev].Domain();
        const int  klo = dom.smallEnd(2);

        const Periodicity period(IntVect(geom[lev].isPeriodic(0) ? dom.length(0) : 0,
                                         geom[lev].isPeriodic(1) ? dom.length(1) : 0,
                                         0));

        BoxList center_boxes, boxlist_2d, bl_nodal;
        for (const int ip : level_points[lev]) {
            const auto& loc = station_list[all_points[ip].first].station_positions[all_points[ip].second];
            Box cc(IntVect(loc.i0,loc.j0,klo), IntVect(loc.i1,loc.j1,loc.top_idx));
            center_boxes.push_back(cc);
            Box b2(IntVect(loc.i0,loc.j0,0), IntVect(loc.i1,loc.j1,0));
            boxlist_2d.push_back(b2);
            bl_nodal.push_back(Box(IntVect(loc.i0,loc.j0,klo), IntVect(loc.i1+1,loc.j1+1,klo),
                                IntVect::TheNodeVector()));
        }

        const int nbox = static_cast<int>(center_boxes.size());
        Vector<int> pmap(nbox, io_rank);
        DistributionMapping io_dist(pmap);
        MFInfo pinned = MFInfo().SetArena(The_Pinned_Arena());

        if (n3d > 0) {
            BoxArray ba(center_boxes);
            volume_buf[lev].define(ba, io_dist, n3d, 0, pinned);
            volume_buf[lev].setVal(Real(0.0));
            volume_buf[lev].ParallelCopy(vol_fields[lev], 0, 0, n3d, IntVect(0), IntVect(0), period);
        }
        if (n2d > 0) {
            BoxArray ba(boxlist_2d);
            planar_buf[lev].define(ba, io_dist, n2d, 0, pinned);
            planar_buf[lev].setVal(Real(0.0));
            planar_buf[lev].ParallelCopy(mf2d[lev], 0, 0, n2d, IntVect(0), IntVect(0), period);
        }
        if (z_phys_center[lev]) {
            BoxArray ba(center_boxes);
            stz_cell_mf[lev].define(ba, io_dist, 1, 0, pinned);
            stz_cell_mf[lev].setVal(Real(0.0));
            stz_cell_mf[lev].ParallelCopy(*z_phys_center[lev], 0, 0, 1, IntVect(0), IntVect(0), period);
        }
        if (z_phys_nd[lev]) {
            BoxArray ba(bl_nodal);
            stz_node_mf[lev].define(ba, io_dist, 1, 0, pinned);
            stz_node_mf[lev].setVal(Real(0.0));
            stz_node_mf[lev].ParallelCopy(station_floor_mf(lev), 0, 0, 1, IntVect(0), IntVect(0), period);
        }
    }

    Gpu::streamSynchronize();

    Vector<Real> row(ss.columnCount(), Real(0.0));

    if (ParallelDescriptor::IOProcessor())
    {
        for (int lev = 0; lev <= finest_level; ++lev)
        {
            if (level_points[lev].empty()) { continue; }

            const auto  problo = geom[lev].ProbLoArray();
            const auto  dx     = geom[lev].CellSizeArray();
            const Box&  dom    = geom[lev].Domain();
            const int   klo    = dom.smallEnd(2);

            for (int ib = 0; ib < static_cast<int>(level_points[lev].size()); ++ib)
            {
                const int ip = level_points[lev][ib];
                const SamplePoint&    station_id = station_list[all_points[ip].first];
                const ProbeLoc& loc     = station_id.station_positions[all_points[ip].second];

                const int i0 = loc.i0, j0 = loc.j0, i1 = loc.i1, j1 = loc.j1;
                const Real wx = loc.wx, wy = loc.wy;

                auto bilinear = [&](const Array4<const Real>& a, int comp, int k)
                {
                    return (Real(1.0)-wy) * ( (Real(1.0)-wx)*a(i0,j0,k,comp) + wx*a(i1,j0,k,comp) )
                         +            wy  * ( (Real(1.0)-wx)*a(i0,j1,k,comp) + wx*a(i1,j1,k,comp) );
                };

                Array4<const Real> zc_view;
                if (z_phys_center[lev]) { zc_view = stz_cell_mf[lev].const_array(ib); }
                auto z_of_kidx = [&](int k)
                {
                    if (zc_view) { return bilinear(zc_view, 0, k); }
                    return problo[2] + (Real(k-klo) + Real(0.5)) * dx[2];
                };

                Real z_surf_val = problo[2];
                if (z_phys_nd[lev]) {
                    z_surf_val = terrain_at_probe(stz_node_mf[lev].const_array(ib), klo, loc.x, loc.y,
                                                problo, dx, i0, i1, j0, j1);
                }

                Array4<const Real> a3, a2;
                if (n3d > 0) { a3 = volume_buf[lev].const_array(ib); }
                if (n2d > 0) { a2 = planar_buf[lev].const_array(ib); }

                int icol = loc.col_begin;

                for (const auto& var : station_id.vars) {
                    if (!var.is_planar) { continue; }
                    const int out_col = station_id.columns[icol++];
                    if (var.is_unavailable) {
                        row[out_col] = var.no_data_value;
                    } else if (var.may_hold_fill_values) {
                        row[out_col] = bilinear_ignore_fill(
                            a2(i0,j0,0,var.comp), a2(i1,j0,0,var.comp),
                            a2(i0,j1,0,var.comp), a2(i1,j1,0,var.comp),
                            wx, wy, var.no_data_value);
                    } else {
                        row[out_col] = bilinear(a2, var.comp, 0);
                    }
                }

                const Real z_zero_val = station_id.heights_above_ground ? z_surf_val : Real(0.0);

                for (const Real height : station_id.heights)
                {
                    const Real z_query = z_zero_val + height;

                    int kk = klo;
                    while (kk < loc.top_idx && z_of_kidx(kk+1) < z_query) { ++kk; }
                    const Real zk  = z_of_kidx(kk);
                    const Real zk1 = z_of_kidx(std::min(kk+1, loc.top_idx));
                    Real wz = (zk1 > zk) ? (z_query - zk) / (zk1 - zk) : Real(0.0);
                    wz = std::min(std::max(wz, Real(0.0)), Real(1.0));
                    const int k1 = std::min(kk+1, loc.top_idx);

                    auto interp_vertical = [&](int comp)
                    {
                        return (Real(1.0)-wz)*bilinear(a3, comp, kk) + wz*bilinear(a3, comp, k1);
                    };

                    for (const auto& var : station_id.vars) {
                        if (var.is_planar) { continue; }
                        const int out_col = station_id.columns[icol++];
                        if (var.is_unavailable) {
                            row[out_col] = var.no_data_value;
                        } else if (var.geographic_wind_mode != ProbeWindFrame::None) {
                            Real east_wind, north_wind;
                            atmsim_earth_wind::rotate_to_earth(interp_vertical(var.comp), interp_vertical(var.comp_vel_y),
                                                          loc.grid_angle_cos, loc.rot_sin_mf,
                                                          east_wind, north_wind);
                            switch (var.geographic_wind_mode) {
                            case ProbeWindFrame::WindEast:     row[out_col] = east_wind;  break;
                            case ProbeWindFrame::WindNorth:    row[out_col] = north_wind; break;
                            case ProbeWindFrame::WindMagnitude:
                                row[out_col] = atmsim_earth_wind::planar_wind_speed(east_wind, north_wind);
                                break;
                            default:
                                row[out_col] = atmsim_earth_wind::wind_from_direction(
                                    east_wind, north_wind, var.no_data_value);
                                break;
                            }
                        } else {
                            row[out_col] = interp_vertical(var.comp);
                        }
                    }
                }
            }
        }
    }

    ss.pushSampleRow(time, static_cast<Real>(start_time) + time, row);
}

const MultiFab&
ATMSIM::station_floor_mf (int lev)
{
    AMREX_ALWAYS_ASSERT(z_phys_nd[lev] != nullptr);
    const bool terrain_is_embedded = (solveConfig.terrain_mode == TerrainKind::BodyForcing ||
                                      solveConfig.terrain_mode == TerrainKind::EB);
    if (!terrain_is_embedded) {
        return *z_phys_nd[lev];
    }

    if (static_cast<int>(station_ib_floor.size()) <= lev) {
        station_ib_floor.resize(lev+1);
    }
    const BoxArray slab = lowest_node_layer(grids[lev], geom[lev]);
    if (!station_ib_floor[lev] ||
        !(station_ib_floor[lev]->boxArray() == slab) ||
        !(station_ib_floor[lev]->DistributionMap() == dmap[lev]))
    {
        station_ib_floor[lev] = std::make_unique<MultiFab>(slab, dmap[lev], 1, 0);
        if (solveConfig.terrain_mode == TerrainKind::EB && !prob->has_user_terrain()) {
            station_ib_floor[lev]->setVal(Real(0.0));
        } else {
            fill_surface_slab_values(*station_ib_floor[lev], geom[lev], *prob, t_new[lev]);
        }
    }
    return *station_ib_floor[lev];
}

void
ATMSIM::write_station_buffers () const
{
    if (station_sampler_obj) { station_sampler_obj->flush(); }
}
