#ifndef ATMSIM_PROBESAMPLER_H_
#define ATMSIM_PROBESAMPLER_H_

#include <algorithm>
#include <cmath>
#include <string>

#include <AMReX_BoxArray.H>
#include <AMReX_REAL.H>
#include <AMReX_Vector.H>

#include "AtmSim_LatLonMap.H"


enum class ProbeWindFrame { None, WindEast, WindNorth, WindMagnitude, WindBearing };

inline ProbeWindFrame
wind_frame_from_name (const std::string& name)
{
    if (name == "east_wind")     { return ProbeWindFrame::WindEast; }
    if (name == "north_wind")    { return ProbeWindFrame::WindNorth; }
    if (name == "wind_speed_mf") { return ProbeWindFrame::WindMagnitude; }
    if (name == "wind_bearing_mf")   { return ProbeWindFrame::WindBearing; }
    return ProbeWindFrame::None;
}

struct ProbeVar
{
    std::string name;
    std::string units;
    bool is_planar      = false;
    bool is_unavailable = false;
    bool may_hold_fill_values = false;
    amrex::Real no_data_value = amrex::Real(0.0);
    int comp = -1;
    ProbeWindFrame geographic_wind_mode = ProbeWindFrame::None;
    int comp_vel_y = -1;
};

inline amrex::Real
bilinear_ignore_fill (amrex::Real v00, amrex::Real v10,
                               amrex::Real v01, amrex::Real v11,
                               amrex::Real wx, amrex::Real wy,
                               amrex::Real no_data_value)
{
    const amrex::Real v[4] = {v00, v10, v01, v11};
    const amrex::Real w[4] = {(amrex::Real(1.0)-wx)*(amrex::Real(1.0)-wy),
                              wx*(amrex::Real(1.0)-wy),
                              (amrex::Real(1.0)-wx)*wy,
                              wx*wy};
    amrex::Real sum = amrex::Real(0.0);
    amrex::Real wsum = amrex::Real(0.0);
    for (int n = 0; n < 4; ++n) {
        if (w[n] > amrex::Real(0.0) && std::isfinite(v[n]) && v[n] != no_data_value) {
            sum  += w[n] * v[n];
            wsum += w[n];
        }
    }
    return (wsum > amrex::Real(0.0)) ? sum / wsum : no_data_value;
}

struct ProbeLoc
{
    bool given_by_latlon = false;

    amrex::Real target_lat = amrex::Real(0.0);
    amrex::Real target_lon = amrex::Real(0.0);

    amrex::Real x = amrex::Real(0.0);
    amrex::Real y = amrex::Real(0.0);

    amrex::Real snapped_lat = amrex::Real(0.0);
    amrex::Real snapped_lon = amrex::Real(0.0);

    amrex::Real grid_angle_cos = amrex::Real(1.0);
    amrex::Real rot_sin_mf = amrex::Real(0.0);

    int lev = 0;
    int ic  = 0;
    int jc  = 0;
    int i0  = 0;
    int j0  = 0;
    int i1  = 0;
    int j1  = 0;
    amrex::Real wx = amrex::Real(0.0);
    amrex::Real wy = amrex::Real(0.0);
    int top_idx = 0;

    amrex::Real lowest_center_height = amrex::Real(0.0);

    int col_begin = 0;
};

struct ProbeColumn
{
    int station_id = 0;
    int loc     = 0;
    int height  = -1;
    int var     = 0;
};

struct SamplePoint
{
    std::string name;
    amrex::Vector<ProbeVar>  vars;
    amrex::Vector<ProbeLoc>  station_positions;
    amrex::Vector<amrex::Real> heights;
    bool heights_above_ground = true;

    amrex::Vector<int> columns;

    bool hasVolumeVars () const {
        for (const auto& v : vars) { if (!v.is_planar) { return true; } }
        return false;
    }
};

class ProbeSampler
{
public:
    explicit ProbeSampler (const std::string& input_namespace);

    [[nodiscard]] bool empty () const { return m_probes.empty(); }

    amrex::Vector<SamplePoint>&       station_list ()       { return m_probes; }
    [[nodiscard]] const amrex::Vector<SamplePoint>& station_list () const { return m_probes; }

    [[nodiscard]] int columnCount () const { return m_column_count; }

    void layoutColumns ();

    void pushSampleRow (amrex::Real time, amrex::Real unix_seconds, const amrex::Vector<amrex::Real>& values);

    void flush ();

    void setResumed (bool resuming_run) { m_resuming = resuming_run; }

    void verifyRestartFiles () const;

    void setTimestampOutput (bool timestamp_enabled, const std::string& timestamp_pattern) {
        m_timestamp_enabled = timestamp_enabled;
        m_timestamp_pattern = timestamp_pattern;
    }

    [[nodiscard]] int stepsPerFlush () const { return m_steps_per_flush; }

    [[nodiscard]] bool missingAllowed () const { return m_tolerate_missing; }

    [[nodiscard]] bool lowHeightWarningIssued () const { return m_low_height_issued; }
    void setLowHeightWarningIssued () { m_low_height_issued = true; }

    [[nodiscard]] bool levelInfoPrinted () const { return m_level_info_printed; }
    void setLevelInfoPrinted () { m_level_info_printed = true; }

    [[nodiscard]] bool layoutsValidFor (const amrex::Vector<amrex::BoxArray>& ba,
                                         int finest_level) const;
    void recordStencilLayouts (const amrex::Vector<amrex::BoxArray>& ba, int finest_level);

private:
    void writeHeader (const SamplePoint& station_id, std::ostream& os) const;

    [[nodiscard]] std::string layoutDescriptor (const SamplePoint& station_id) const;

    void verifyFileHeader (const SamplePoint& station_id, const std::string& filename) const;

    amrex::Vector<SamplePoint> m_probes;
    int m_column_count    = 0;
    int m_steps_per_flush = 100;
    bool m_tolerate_missing = false;

    amrex::Vector<amrex::Real> m_sample_times;
    amrex::Vector<amrex::Real> m_unix_seconds;
    amrex::Vector<amrex::Real> m_sample_buffer;

    amrex::Vector<amrex::BoxArray> m_stencil_layouts;

    bool m_resuming = false;
    bool m_low_height_issued = false;
    bool m_level_info_printed = false;
    bool m_timestamp_enabled = false;
    std::string m_timestamp_pattern;

    std::string m_dir = "Output_Stations";
    bool m_file_open = false;
};

#endif
