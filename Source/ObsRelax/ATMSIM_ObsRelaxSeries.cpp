#include "ATMSIM_ObsRelaxSeries.H"
#include "AtmSim_NumConst.H"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <sstream>

using namespace amrex;

namespace obs_relax {

const char*
comp_name (int comp)
{
    switch (comp) {
        case U:     return "u";
        case V:     return "v";
        case W:     return "w";
        case PotTemp: return "pottemp";
        default:    return "?";
    }
}

namespace {

enum Column : int { EntryTime = 0, EntryZ, EntryU, EntryV, EntryW, EntryTheta,
                    EntrySigmaU, EntrySigmaV, EntrySigmaW, EntrySigmaTheta, EntrySpeed, EntryDirection, NEntries };

const char* entry_names[NEntries] = {"time", "z", "u", "v", "w", "pottemp",
                                      "su", "sv", "sw", "stheta", "speed", "direction"};

bool
remove_trailing_comment (std::string& line)
{
    const auto pos = line.find('#');
    if (pos != std::string::npos) { line.erase(pos); }
    return line.find_first_not_of(" \t\r") != std::string::npos;
}

bool
token_to_double (const std::string& token, double& value)
{
    const char* begin = token.c_str();
    char* end = nullptr;
    value = std::strtod(begin, &end);
    return end != begin && *end == '\0';
}

std::string
where (const std::string& source, int line_no)
{
    return source + ", line " + std::to_string(line_no) + ": ";
}

}

bool
parse_site_series (std::istream& is, const std::string& source, Real no_data_value,
                      SiteSeries& series, std::string& error)
{
    series = SiteSeries{};

    std::array<int, NEntries> entry_token_index;
    entry_token_index.fill(-1);
    int ncols = 0;

    const auto is_unavailable = [no_data_value] (double v) {
        return !std::isfinite(v) ||
               std::abs(v - static_cast<double>(no_data_value)) <=
               1.0e-6 * std::max(1.0, std::abs(static_cast<double>(no_data_value)));
    };

    std::string line;
    int line_no = 0;
    bool header_read = false;
    int series_height_total = 0;
    int ih = 0;

    while (std::getline(is, line))
    {
        ++line_no;
        if (!remove_trailing_comment(line)) { continue; }

        std::istringstream ls(line);
        std::vector<std::string> tokens;
        std::string tok;
        while (ls >> tok) { tokens.push_back(tok); }

        if (!header_read)
        {
            for (auto& t : tokens) {
                std::transform(t.begin(), t.end(), t.begin(),
                               [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                int found = -1;
                for (int c = 0; c < NEntries; ++c) {
                    if (t == entry_names[c]) { found = c; break; }
                }
                if (found < 0) {
                    error = where(source, line_no) + "unknown column '" + t + "'; the columns are "
                            "time z u v w pottemp su sv sw stheta speed direction";
                    return false;
                }
                if (entry_token_index[found] >= 0) {
                    error = where(source, line_no) + "column '" + t + "' is named twice";
                    return false;
                }
                entry_token_index[found] = ncols++;
            }

            const auto has = [&](int c) { return entry_token_index[c] >= 0; };
            if (!has(EntryTime) || !has(EntryZ)) {
                error = where(source, line_no) + "the header must name the columns time and z";
                return false;
            }
            if (has(EntryU) != has(EntryV)) {
                error = where(source, line_no) + "u and v must be given together";
                return false;
            }
            if (has(EntrySpeed) != has(EntryDirection)) {
                error = where(source, line_no) + "speed and direction must be given together";
                return false;
            }
            if (has(EntryU) && has(EntrySpeed)) {
                error = where(source, line_no) + "give the wind as u v or as speed direction, not both";
                return false;
            }
            const bool wind_present = has(EntryU) || has(EntrySpeed);
            if ((has(EntrySigmaU) || has(EntrySigmaV)) && !wind_present) {
                error = where(source, line_no) + "su/sv need a wind column";
                return false;
            }
            if (has(EntrySigmaW) && !has(EntryW)) {
                error = where(source, line_no) + "sw needs the column w";
                return false;
            }
            if (has(EntrySigmaTheta) && !has(EntryTheta)) {
                error = where(source, line_no) + "stheta needs the column pottemp";
                return false;
            }
            if (!wind_present && !has(EntryW) && !has(EntryTheta)) {
                error = where(source, line_no) + "the file has none of the nudged quantities "
                        "(u v, speed direction, w, pottemp)";
                return false;
            }

            series.has[U]     = wind_present;
            series.has[V]     = wind_present;
            series.has[W]     = has(EntryW);
            series.has[PotTemp] = has(EntryTheta);
            header_read = true;
            continue;
        }

        if (static_cast<int>(tokens.size()) != ncols) {
            error = where(source, line_no) + "expected " + std::to_string(ncols) +
                    " entries, found " + std::to_string(tokens.size());
            return false;
        }

        double v[NEntries];
        std::fill(v, v + NEntries, std::numeric_limits<double>::quiet_NaN());
        for (int c = 0; c < NEntries; ++c) {
            if (entry_token_index[c] < 0) { continue; }
            if (!token_to_double(tokens[entry_token_index[c]], v[c])) {
                error = where(source, line_no) + "'" + tokens[entry_token_index[c]] + "' in column " +
                        entry_names[c] + " is not a number";
                return false;
            }
        }

        if (is_unavailable(v[EntryTime]) || is_unavailable(v[EntryZ])) {
            error = where(source, line_no) + "time and z may not be missing";
            return false;
        }

        const double time = v[EntryTime];
        const Real   z    = static_cast<Real>(v[EntryZ]);
        if (series.records.empty() || time != series.records.back().time)
        {
            if (!series.records.empty()) {
                if (time < series.records.back().time) {
                    error = where(source, line_no) + "the times must increase down the file";
                    return false;
                }
                if (ih != series_height_total) {
                    error = where(source, line_no) + "the record at time " +
                            std::to_string(series.records.back().time) + " has " +
                            std::to_string(ih) + " heights, but the first record has " +
                            std::to_string(series_height_total) + "; every time needs the same heights";
                    return false;
                }
            }
            SiteRecord rec;
            rec.time = time;
            series.records.push_back(rec);
            ih = 0;
        }

        SiteRecord& rec = series.records.back();

        if (series.records.size() == 1) {
            if (!series.heights.empty() && z <= series.heights.back()) {
                error = where(source, line_no) + "the heights within a time must increase";
                return false;
            }
            series.heights.push_back(z);
            series_height_total = static_cast<int>(series.heights.size());
        } else if (ih >= series_height_total || z != series.heights[ih]) {
            error = where(source, line_no) + "height " + std::to_string(z) + " at time " +
                    std::to_string(time) + " does not match the heights of the first time; "
                    "every time needs the same heights, in the same order";
            return false;
        }

        const Real nan = std::numeric_limits<Real>::quiet_NaN();
        Real mean[NComp]  = {nan, nan, nan, nan};
        Real sigma[NComp] = {Real(0.0), Real(0.0), Real(0.0), Real(0.0)};

        if (entry_token_index[EntryU] >= 0 && !is_unavailable(v[EntryU]) && !is_unavailable(v[EntryV])) {
            mean[U] = static_cast<Real>(v[EntryU]);
            mean[V] = static_cast<Real>(v[EntryV]);
        }
        if (entry_token_index[EntrySpeed] >= 0 && !is_unavailable(v[EntrySpeed]) && !is_unavailable(v[EntryDirection])) {
            const double speed = v[EntrySpeed];
            const double dir   = v[EntryDirection];
            if (speed < 0.0) {
                error = where(source, line_no) + "the wind speed may not be negative";
                return false;
            }
            if (dir < 0.0 || dir > 360.0) {
                error = where(source, line_no) + "the wind direction must be in [0, 360] degrees";
                return false;
            }
            const double rad = dir * static_cast<double>(PI) / 180.0;
            mean[U] = static_cast<Real>(-speed * std::sin(rad));
            mean[V] = static_cast<Real>(-speed * std::cos(rad));
        }
        if (entry_token_index[EntryW] >= 0 && !is_unavailable(v[EntryW])) {
            mean[W] = static_cast<Real>(v[EntryW]);
        }
        if (entry_token_index[EntryTheta] >= 0 && !is_unavailable(v[EntryTheta])) {
            if (v[EntryTheta] <= 0.0) {
                error = where(source, line_no) + "pottemp must be positive (it is in kelvin)";
                return false;
            }
            mean[PotTemp] = static_cast<Real>(v[EntryTheta]);
        }

        const int sigma_entries[NComp] = {EntrySigmaU, EntrySigmaV, EntrySigmaW, EntrySigmaTheta};
        for (int c = 0; c < NComp; ++c) {
            if (entry_token_index[sigma_entries[c]] < 0 || is_unavailable(v[sigma_entries[c]])) { continue; }
            if (v[sigma_entries[c]] < 0.0) {
                error = where(source, line_no) + "the standard deviation " +
                        entry_names[sigma_entries[c]] + " may not be negative";
                return false;
            }
            sigma[c] = static_cast<Real>(v[sigma_entries[c]]);
        }

        for (int c = 0; c < NComp; ++c) {
            rec.mean[c].push_back(mean[c]);
            rec.sigma[c].push_back(sigma[c]);
        }
        ++ih;
    }

    if (!header_read) {
        error = source + ": the file has no header line naming its columns";
        return false;
    }
    if (series.records.empty()) {
        error = source + ": the file has a header but no measurements";
        return false;
    }
    if (ih != series_height_total) {
        error = source + ": the last record has " + std::to_string(ih) +
                " heights, but the first record has " + std::to_string(series_height_total) +
                "; every time needs the same heights";
        return false;
    }
    return true;
}

bool
column_profiles_at_time (const SiteSeries& series, double t,
                  Real grid_angle_cos, Real rot_sin_mf,
                  std::array<Profile, NComp>& profiles)
{
    for (auto& p : profiles) { p.clear(); }

    const auto& time_records = series.records;
    const int vals_per_face = static_cast<int>(time_records.size());
    if (vals_per_face == 0) { return false; }

    int n0 = 0, n1 = 0;
    double f = 0.0;
    if (vals_per_face > 1) {
        if (t < time_records.front().time || t > time_records.back().time) { return false; }
        while (n0 + 1 < vals_per_face - 1 && time_records[n0+1].time <= t) { ++n0; }
        n1 = n0 + 1;
        f = (t - time_records[n0].time) / (time_records[n1].time - time_records[n0].time);
    }

    const int nh = static_cast<int>(series.heights.size());
    const Real nan = std::numeric_limits<Real>::quiet_NaN();

    auto blend_records = [&](int c, int h, Real& mean, Real& sigma) {
        const Real m0 = time_records[n0].mean[c][h];
        const Real m1 = time_records[n1].mean[c][h];
        const Real s0 = time_records[n0].sigma[c][h];
        const Real s1 = time_records[n1].sigma[c][h];
        if (f <= 0.0) {
            mean = m0; sigma = s0;
        } else if (f >= 1.0) {
            mean = m1; sigma = s1;
        } else if (std::isfinite(m0) && std::isfinite(m1)) {
            const Real w1 = static_cast<Real>(f);
            const Real w0 = Real(1.0) - w1;
            mean  = w0*m0 + w1*m1;
            sigma = w0*s0 + w1*s1;
        } else {
            mean = nan; sigma = Real(0.0);
        }
    };

    const bool rotate = (grid_angle_cos != Real(1.0) || rot_sin_mf != Real(0.0));

    for (int h = 0; h < nh; ++h)
    {
        Real mean[NComp], sigma[NComp];
        for (int c = 0; c < NComp; ++c) { blend_records(c, h, mean[c], sigma[c]); }

        if (rotate) {
            if (std::isfinite(mean[U]) && std::isfinite(mean[V])) {
                const Real ug =  grid_angle_cos*mean[U] + rot_sin_mf*mean[V];
                const Real vg = -rot_sin_mf*mean[U] + grid_angle_cos*mean[V];
                const Real su = std::sqrt(grid_angle_cos*grid_angle_cos*sigma[U]*sigma[U] +
                                          rot_sin_mf*rot_sin_mf*sigma[V]*sigma[V]);
                const Real sv = std::sqrt(rot_sin_mf*rot_sin_mf*sigma[U]*sigma[U] +
                                          grid_angle_cos*grid_angle_cos*sigma[V]*sigma[V]);
                mean[U] = ug; mean[V] = vg; sigma[U] = su; sigma[V] = sv;
            } else {
                mean[U] = nan; mean[V] = nan;
            }
        }

        for (int c = 0; c < NComp; ++c) {
            if (!std::isfinite(mean[c])) { continue; }
            profiles[c].z.push_back(series.heights[h]);
            profiles[c].mean.push_back(mean[c]);
            profiles[c].sigma.push_back(sigma[c]);
        }
    }

    return true;
}

}
