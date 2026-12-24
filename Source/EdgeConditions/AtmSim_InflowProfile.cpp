#include <AtmSim_InflowProfile.H>
#include <AtmSim_Constants.H>

#include <AMReX.H>
#include <AMReX_Math.H>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <vector>

using namespace amrex;

void
InflowTable::push_profile_to_gpu ()
{
    auto copy = [] (const Vector<Real>& h, Gpu::DeviceVector<Real>& d) {
        d.resize(h.size());
        if (!h.empty()) {
            Gpu::copy(Gpu::hostToDevice, h.begin(), h.end(), d.begin());
        }
    };
    copy(z, z_d);
    copy(u, u_d);
    copy(v, v_d);
    copy(pottemp, pot_temp_prof_d);
    copy(tke, turb_energy_d);
}

namespace {

enum InflowColumnId { col_height, col_xvel, col_yvel, col_zvel, col_pot_temp, col_turb_kinetic };

std::string
line_context (const int lineno)
{
    return "line " + std::to_string(lineno) + ": ";
}

}

std::string
parse_inflow_table (std::istream& is, InflowTable& prof)
{
    std::vector<int> cols;
    std::vector<std::vector<Real>> rows;
    std::vector<int> row_source_line;

    std::string line;
    int lineno = 0;
    while (std::getline(is, line)) {
        ++lineno;
        const auto first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos) { continue; }

        if (line[first] == '#') {
            std::istringstream ws(line.substr(first + 1));
            std::vector<std::string> words;
            for (std::string w; ws >> w; ) {
                std::transform(w.begin(), w.end(), w.begin(),
                               [] (unsigned char c) { return static_cast<char>(std::tolower(c)); });
                words.push_back(w);
            }
            if (words.empty() || words[0] != "z") { continue; }
            if (!cols.empty() || !rows.empty()) {
                return line_context(lineno) + "the column header must come once, before the data";
            }
            for (const auto& w : words) {
                int c;
                if      (w == "z")                  { c = col_height; }
                else if (w == "u")                  { c = col_xvel; }
                else if (w == "v")                  { c = col_yvel; }
                else if (w == "w")                  { c = col_zvel; }
                else if (w == "t" || w == "pottemp")  { c = col_pot_temp; }
                else if (w == "tke" || w == "k")    { c = col_turb_kinetic; }
                else {
                    return line_context(lineno) + "unknown column '" + w + "' (accepted: z u v w T tke)";
                }
                if (std::find(cols.begin(), cols.end(), c) != cols.end()) {
                    return line_context(lineno) + "column '" + w + "' appears twice";
                }
                cols.push_back(c);
            }
            continue;
        }

        std::istringstream ls(line);
        std::vector<Real> vals;
        for (std::string tok; ls >> tok; ) {
            char* end = nullptr;
            const double d = std::strtod(tok.c_str(), &end);
            if (end == tok.c_str() || *end != '\0' || !std::isfinite(d)) {
                return line_context(lineno) + "'" + tok + "' is not a number";
            }
            vals.push_back(static_cast<Real>(d));
        }
        rows.push_back(vals);
        row_source_line.push_back(lineno);
    }

    if (rows.empty()) { return "no data rows"; }
    if (cols.empty()) {
        const auto nc = rows[0].size();
        if (nc == 4) {
            cols = {col_height, col_xvel, col_yvel, col_pot_temp};
        } else if (nc == 5) {
            cols = {col_height, col_xvel, col_yvel, col_pot_temp, col_turb_kinetic};
        } else {
            return "a table without a '# z ...' header needs 4 columns (z u v T) or 5 (z u v T tke), not "
                   + std::to_string(nc);
        }
    }
    auto has = [&cols] (int c) { return std::find(cols.begin(), cols.end(), c) != cols.end(); };
    if (!has(col_height) || !has(col_xvel) || !has(col_yvel)) {
        return "the columns must include z, u and v";
    }
    if (rows.size() < 2) { return "at least two heights are needed"; }

    Vector<Real> z, u, v, pottemp, tke;
    for (std::size_t r = 0; r < rows.size(); ++r) {
        if (rows[r].size() != cols.size()) {
            return line_context(row_source_line[r]) + "expected " + std::to_string(cols.size()) +
                   " columns, found " + std::to_string(rows[r].size());
        }
        for (std::size_t c = 0; c < cols.size(); ++c) {
            const Real x = rows[r][c];
            switch (cols[c]) {
                case col_height:     z.push_back(x);     break;
                case col_xvel:     u.push_back(x);     break;
                case col_yvel:     v.push_back(x);     break;
                case col_pot_temp: pottemp.push_back(x); break;
                case col_turb_kinetic:   tke.push_back(x);   break;
                default:                            break;
            }
        }
    }
    for (Long r = 1; r < z.size(); ++r) {
        if (!(z[r] > z[r-1])) {
            return line_context(row_source_line[r]) + "heights must increase strictly";
        }
    }
    for (Long r = 0; r < pottemp.size(); ++r) {
        if (!(pottemp[r] > Real(0.0))) { return line_context(row_source_line[r]) + "T must be positive"; }
    }
    for (Long r = 0; r < tke.size(); ++r) {
        if (tke[r] < Real(0.0)) { return line_context(row_source_line[r]) + "tke must not be negative"; }
    }

    prof.z = z;
    prof.u = u;
    prof.v = v;
    prof.pottemp = pottemp;
    prof.tke = tke;
    prof.has_potential_temp = !pottemp.empty();
    prof.has_turb_kinetic   = !tke.empty();
    prof.active    = true;
    return "";
}

void
load_inflow_table_file (const std::string& fname, InflowTable& prof)
{
    std::ifstream is(fname);
    if (!is.is_open()) {
        Abort("inflow_profile_file '" + fname + "' could not be opened");
    }
    const std::string err = parse_inflow_table(is, prof);
    if (!err.empty()) {
        Abort("inflow_profile_file '" + fname + "': " + err);
    }
    prof.source = fname;
}

std::string
build_wall_model_profile (const InflowWallModel& p, const Real ztop_val, InflowTable& prof)
{
    if (!(p.speed > Real(0.0)))      { return "inflow_log_law.speed must be positive"; }
    if (!(p.height > Real(0.0)))     { return "inflow_log_law.height must be positive"; }
    if (!(p.z0 > Real(0.0)))         { return "the rough_len length (inflow_log_law.z0 or sim.most.z0) must be positive"; }
    if (!(p.tke_height_scale > Real(0.0))) { return "inflow_log_law.tke_height_scale must be positive"; }
    if (!(p.turb_visc_coeff_base > Real(0.0)))       { return "turb_visc_coeff_base must be positive"; }
    if (!(ztop_val > Real(0.0)))         { return "the domain height must be positive"; }

    const Real ustar = VON_KARMAN * p.speed / std::log((p.height + p.z0) / p.z0);
    const Real dir   = p.direction * Math::pi<Real>() / Real(180.0);
    const Real ex    = -std::sin(dir);
    const Real ey    = -std::cos(dir);
    const Real tke_init_val  = ustar * ustar / (p.turb_visc_coeff_base * p.turb_visc_coeff_base);
    const Real small = Real(0.01);

    const int  n     = 400;
    const Real zmin  = std::min(Real(0.01), Real(0.5) * ztop_val);
    const Real ratio = std::pow(ztop_val / zmin, Real(1.0) / static_cast<Real>(n - 2));

    Vector<Real> z(n), u(n), v(n), tke(n);
    for (int m = 0; m < n; ++m) {
        const Real zm = (!((m == 0)) ? (zmin * std::pow(ratio, static_cast<Real>(m - 1))) : (Real(0.0)));
        Real s = ustar / VON_KARMAN * std::log((zm + p.z0) / p.z0);
        if (p.speed_cap > Real(0.0)) { s = std::min(s, p.speed_cap); }
        z[m]   = zm;
        u[m]   = s * ex;
        v[m]   = s * ey;
        tke[m] = tke_init_val * std::max((ustar * p.tke_height_scale - zm) / (std::max(ustar, small) * p.tke_height_scale), small);
    }

    prof.z = z;
    prof.u = u;
    prof.v = v;
    prof.pottemp.clear();
    prof.tke = tke;
    prof.has_potential_temp = false;
    prof.has_turb_kinetic   = true;
    prof.active    = true;
    prof.source    = "log_profile";
    return "";
}
