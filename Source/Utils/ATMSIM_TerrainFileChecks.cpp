#include "ATMSIM_TerrainFileChecks.H"

#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Reduce.H>

#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>

using namespace amrex;

namespace atmsim_terrain_file {

namespace {

Real
grid_x_at (bool is_gridded_table, int nx, const Vector<Real>& x, int i, int j)
{
    return is_gridded_table ? x[j*nx + i] : x[i];
}

Real
height_at (bool is_gridded_table, int nx, int ny, const Vector<Real>& z, int i, int j)
{
    return is_gridded_table ? z[j*nx + i] : z[i*ny + j];
}

template <typename F>
std::string
axis_coord_problem (const char* name, int n, F v, Real lo, Real hi, bool require_full_coverage)
{
    if (n == 1) { return ""; }
    for (int m = 1; m < n; ++m) {
        if (!(v(m) > v(m-1))) {
            std::ostringstream os;
            os << "the " << name << " values must increase strictly, but " << name << "[" << m
               << "] = " << v(m) << " follows " << name << "[" << m-1 << "] = " << v(m-1);
            return os.str();
        }
    }
    if (!require_full_coverage) { return ""; }
    const Real ulps = Real(8.) * std::numeric_limits<Real>::epsilon()
                    * amrex::max(std::abs(lo), std::abs(hi));
    const Real d_lo = v(1) - v(0);
    const Real d_hi = v(n-1) - v(n-2);
    const Real lower_edge_gap = v(0) - lo;
    const Real upper_edge_gap = hi - v(n-1);
    if (lower_edge_gap > d_lo + Real(1.e-3)*d_lo + ulps || upper_edge_gap > d_hi + Real(1.e-3)*d_hi + ulps) {
        std::ostringstream os;
        os << "the " << name << " values " << v(0) << " .. " << v(n-1) << " do not cover the domain "
           << lo << " .. " << hi << ": each end may stop at most one table spacing inside the"
           << " domain, since the reader only extends the heights from the edge of the table"
           << " (linearly before its first point, and in the ATMSIM format by holding the last"
           << " value after its last point)";
        return os.str();
    }
    return "";
}

}

std::string
DescribeGridProblem (bool is_gridded_table, int nx, int ny,
              const Vector<Real>& x, const Vector<Real>& y, const Vector<Real>& z,
              const GpuArray<Real,AMREX_SPACEDIM>& prob_lo,
              const GpuArray<Real,AMREX_SPACEDIM>& prob_hi,
              bool require_full_coverage)
{
    std::ostringstream os;
    const int nmin = is_gridded_table ? 2 : 1;
    if (nx < nmin || ny < nmin) {
        os << "nx = " << nx << " and ny = " << ny << " must both be at least " << nmin
           << (is_gridded_table ? " in the USGS format" : "");
        return os.str();
    }
    const Long npts = Long(nx) * Long(ny);
    const Long nxv  = is_gridded_table ? npts : Long(nx);
    if (Long(x.size()) != nxv || Long(y.size()) != Long(ny) || Long(z.size()) != npts) {
        os << "expected " << nxv << " x values, " << ny << " y values and " << npts
           << " heights, found " << x.size() << ", " << y.size() << " and " << z.size();
        return os.str();
    }
    auto finite = [] (const Vector<Real>& v, const char* name) -> std::string {
        for (Long n = 0; n < Long(v.size()); ++n) {
            if (!std::isfinite(v[n])) {
                std::ostringstream o;
                o << name << " value " << n << " is not finite (" << v[n] << ")";
                return o.str();
            }
        }
        return "";
    };
    for (const auto& s : {finite(x,"x"), finite(y,"y"), finite(z,"height")}) {
        if (!s.empty()) { return s; }
    }

    std::string s = axis_coord_problem("y", ny, [&] (int m) { return y[m]; }, prob_lo[1], prob_hi[1],
                                 require_full_coverage);
    if (!s.empty()) { return s; }
    if (is_gridded_table) {
        for (int j = 0; j < ny; ++j) {
            s = axis_coord_problem("x", nx, [&] (int m) { return x[j*nx + m]; }, prob_lo[0], prob_hi[0],
                             require_full_coverage);
            if (!s.empty()) {
                return s + " (row " + std::to_string(j) + " of the x-fastest USGS layout)";
            }
        }
    } else {
        s = axis_coord_problem("x", nx, [&] (int m) { return x[m]; }, prob_lo[0], prob_hi[0],
                         require_full_coverage);
        if (!s.empty()) { return s; }
    }
    return "";
}

std::string
DescribeGridSummary (const std::string& fname, bool is_gridded_table, int nx, int ny,
              const Vector<Real>& x, const Vector<Real>& y, const Vector<Real>& z)
{
    int imin = 0, jmin = 0, imax = 0, jmax = 0;
    Real zmin = height_at(is_gridded_table, nx, ny, z, 0, 0), zmax = zmin;
    Real sx = Real(-1.), sy = Real(-1.);
    Real xslope_pos_x = 0, xslope_pos_y = 0, yslope_pos_x = 0, yslope_pos_y = 0;
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const Real h = height_at(is_gridded_table, nx, ny, z, i, j);
            if (h < zmin) { zmin = h; imin = i; jmin = j; }
            if (h > zmax) { zmax = h; imax = i; jmax = j; }
            if (i+1 < nx) {
                const Real x0 = grid_x_at(is_gridded_table, nx, x, i, j), x1 = grid_x_at(is_gridded_table, nx, x, i+1, j);
                const Real s = std::abs(height_at(is_gridded_table, nx, ny, z, i+1, j) - h) / (x1 - x0);
                if (s > sx) { sx = s; xslope_pos_x = Real(0.5)*(x0 + x1); xslope_pos_y = y[j]; }
            }
            if (j+1 < ny) {
                const Real s = std::abs(height_at(is_gridded_table, nx, ny, z, i, j+1) - h) / (y[j+1] - y[j]);
                if (s > sy) { sy = s; yslope_pos_x = grid_x_at(is_gridded_table, nx, x, i, j); yslope_pos_y = Real(0.5)*(y[j] + y[j+1]); }
            }
        }
    }

    std::ostringstream os;
    os << "Height file " << fname << ": " << nx << " x " << ny << " heights over x "
       << grid_x_at(is_gridded_table, nx, x, 0, 0) << " .. " << grid_x_at(is_gridded_table, nx, x, nx-1, 0)
       << ", y " << y[0] << " .. " << y[ny-1] << "\n";
    if (is_gridded_table) {
        os << "    read in USGS order: x varies fastest, height n is at (x[n], y[n / nx])\n";
    } else {
        os << "    read in ATMSIM order: y varies fastest, height n is at (x[n / ny], y[n % ny])\n";
    }
    os << "    lowest  " << zmin << " m at (x, y) = (" << grid_x_at(is_gridded_table, nx, x, imin, jmin)
       << ", " << y[jmin] << ")\n";
    os << "    highest " << zmax << " m at (x, y) = (" << grid_x_at(is_gridded_table, nx, x, imax, jmax)
       << ", " << y[jmax] << ")\n";
    if (sx < Real(0.)) {
        os << "    one x value: constant in x";
    } else {
        os << "    largest |dh/dx| " << sx << " at (" << xslope_pos_x << ", " << xslope_pos_y << ")";
    }
    if (sy < Real(0.)) {
        os << ", one y value: constant in y\n";
    } else {
        os << ", largest |dh/dy| " << sy << " at (" << yslope_pos_x << ", " << yslope_pos_y << ")\n";
    }
    return os.str();
}

std::string
PadToPeriodicDomain (ElevationGrid& t,
                   const GpuArray<Real,AMREX_SPACEDIM>& prob_lo,
                   const GpuArray<Real,AMREX_SPACEDIM>& prob_hi,
                   const Array<bool,2>& periodic,
                   std::string& note)
{
    note.clear();
    const Real tke_depth = std::accumulate(t.z.begin(), t.z.end(), Real(1.),
                                           [](Real m, Real h) { return amrex::max(m, std::abs(h)); });
    const Real ztol_val = Real(1.e-6) * tke_depth;

    for (int d = 0; d < 2; ++d) {
        const int n = (d == 0) ? t.nx : t.ny;
        if (!periodic[d] || n == 1) { continue; }
        Vector<Real>& v = (d == 0) ? t.x : t.y;
        const char* name  = (d == 0) ? "x" : "y";
        const char* other = (d == 0) ? "y" : "x";
        const Real lo = prob_lo[d];
        const Real hi = prob_hi[d];
        const Real ulps = Real(8.) * std::numeric_limits<Real>::epsilon()
                        * amrex::max(std::abs(lo), std::abs(hi));
        const bool at_lo_edge = std::abs(v[0]   - lo) <= Real(1.e-3)*(v[1]   - v[0]  ) + ulps;
        const bool at_hi_edge = std::abs(v[n-1] - hi) <= Real(1.e-3)*(v[n-1] - v[n-2]) + ulps;

        const int n_cross_lines = (d == 0) ? t.ny : t.nx;
        auto idx = [&] (int m, int o) { return (d == 0) ? m*t.ny + o : o*t.ny + m; };
        auto cross_coord = [&] (int o) { return (d == 0) ? t.y[o] : t.x[o]; };

        std::ostringstream os;
        if (at_lo_edge && at_hi_edge) {
            Real dmax = Real(0.);
            int worst_idx = 0;
            for (int o = 0; o < n_cross_lines; ++o) {
                const Real diff = std::abs(t.z[idx(0,o)] - t.z[idx(n-1,o)]);
                if (diff > dmax) { dmax = diff; worst_idx = o; }
            }
            if (dmax > ztol_val) {
                os << name << " is periodic, but the heights on the two " << name << " faces differ: "
                   << t.z[idx(0,worst_idx)] << " at " << name << " = " << v[0] << " and "
                   << t.z[idx(n-1,worst_idx)] << " at " << name << " = " << v[n-1]
                   << " (" << other << " = " << cross_coord(worst_idx) << "), a difference of " << dmax
                   << " (allowed: " << ztol_val << "); a periodic domain needs the same terrain on both faces";
                return os.str();
            }
            os << "    " << name << " is periodic: the heights at " << name << " = " << v[0]
               << " and " << name << " = " << v[n-1] << " agree\n";
            note += os.str();
        } else if ((at_lo_edge && v[n-1] < hi) || (at_hi_edge && v[0] > lo)) {
            const int src = at_lo_edge ? 0 : n-1;
            const int nx_padded = (d == 0) ? t.nx + 1 : t.nx;
            const int ny_padded = (d == 1) ? t.ny + 1 : t.ny;
            Vector<Real> z_draw(Long(nx_padded) * Long(ny_padded));
            for (int i = 0; i < nx_padded; ++i) {
                for (int j = 0; j < ny_padded; ++j) {
                    const int merged_mass = (d == 0) ? i : j;
                    const int m_old = at_lo_edge ? ((merged_mass == n) ? src : merged_mass)
                                            : ((merged_mass == 0) ? src : merged_mass - 1);
                    const int source_i = (d == 0) ? m_old : i;
                    const int source_j = (d == 1) ? m_old : j;
                    z_draw[i*ny_padded + j] = t.z[source_i*t.ny + source_j];
                }
            }
            t.z = z_draw;
            if (at_lo_edge) {
                v.push_back(hi);
            } else {
                v.insert(v.begin(), lo);
            }
            t.nx = nx_padded;
            t.ny = ny_padded;
            os << "    " << name << " is periodic: no heights at " << name << " = "
               << (at_lo_edge ? hi : lo) << ", so the heights at " << name << " = "
               << (at_lo_edge ? v[0] : v[n]) << " are used there\n";
            note += os.str();
        } else {
            os << "    " << name << " is periodic, but the table (" << name << " = " << v[0] << " .. "
               << v[n-1] << ") has no point on either face, or runs past one, of the domain "
               << lo << " .. " << hi << "; its heights are used as they are\n";
            note += os.str();
        }
    }
    return "";
}

namespace {

ElevationGrid
load_table_all_ranks (const std::string& fname, bool is_gridded_table,
                    const GpuArray<Real,AMREX_SPACEDIM>& prob_lo,
                    const GpuArray<Real,AMREX_SPACEDIM>& prob_hi,
                    bool require_full_coverage,
                    const Array<bool,2>& periodic)
{
    ElevationGrid t;
    if (ParallelDescriptor::IOProcessor()) {
        Print() << "Reading terrain file: " << fname << std::endl;
        std::ifstream file(fname);
        if (!file.is_open()) {
            Abort("Error: Could not open the file " + fname + "\n");
        }
        if (file.peek() == std::ifstream::traits_type::eof()) {
            Abort("Error: The file  " + fname + " is empty.\n");
        }
        auto require_positive_dims = [&] (int nx, int ny, const std::string& where) {
            if (nx < 1 || ny < 1) {
                Abort("Terrain file " + fname + ": nx = " + std::to_string(nx) + " and ny = "
                      + std::to_string(ny) + " (" + where + ") must be positive");
            }
            if (Long(nx) * Long(ny) > Long(std::numeric_limits<int>::max())) {
                Abort("Terrain file " + fname + ": nx*ny is too large");
            }
        };

        if (is_gridded_table) {
            std::string line;
            int lineno = 0;
            auto read_next_nonblank = [&] () -> bool {
                while (std::getline(file, line)) {
                    ++lineno;
                    if (line.find_first_not_of(" \t\r") != std::string::npos) { return true; }
                }
                return false;
            };
            auto no_extra_tokens = [] (std::istringstream& ss) {
                std::string extra;
                return !(ss >> extra);
            };
            Real lon_lower = 0, lat_lower = 0;
            {
                std::istringstream ss;
                if (read_next_nonblank()) { ss.str(line); }
                if (!(ss >> lon_lower >> lat_lower) || !no_extra_tokens(ss)) {
                    Abort("Terrain file " + fname + ": the first line must give the geo_longitude"
                          " and geo_latitude of the origin");
                }
            }
            if (std::abs(lon_lower) > Real(180.0)) {
                Error("The value of geo_longitude for entry in the first line in " + fname
                      + " should not exceed 180. It is " + std::to_string(lon_lower));
            }
            if (std::abs(lat_lower) > Real(90.0)) {
                Error("The value of geo_latitude for entry in the first line in " + fname
                      + " should not exceed 90. It is " + std::to_string(lat_lower));
            }
            {
                std::istringstream ss;
                if (read_next_nonblank()) { ss.str(line); }
                if (!(ss >> t.nx >> t.ny) || !no_extra_tokens(ss)) {
                    Abort("Terrain file " + fname + ": the second line must give nx and ny");
                }
            }
            require_positive_dims(t.nx, t.ny, "line 2");
            const int npts = t.nx * t.ny;
            t.x.reserve(npts);
            t.z.reserve(npts);
            int counter = 0;
            while (read_next_nonblank()) {
                std::istringstream ss(line);
                Real xv, yv, zv;
                if (!(ss >> xv >> yv >> zv) || !no_extra_tokens(ss)) {
                    Abort("Terrain file " + fname + ": line " + std::to_string(lineno)
                          + " must hold exactly three numbers, x y height: '" + line + "'");
                }
                if (counter == npts) {
                    Abort("Terrain file " + fname + ": line " + std::to_string(lineno)
                          + " is beyond the nx*ny = " + std::to_string(npts) + " records nx and ny ask for");
                }
                t.x.push_back(xv);
                if (counter % t.nx == 0) {
                    t.y.push_back(yv);
                } else if (yv != t.y.back()) {
                    Abort("Terrain file " + fname + ": y changes within row " + std::to_string(counter/t.nx)
                          + " (line " + std::to_string(lineno) + "); each row of nx points must share"
                          + " one y, with x varying fastest");
                }
                t.z.push_back(zv);
                ++counter;
            }
            if (counter != npts) {
                Abort("Terrain file " + fname + ": expected nx*ny = " + std::to_string(npts)
                      + " lines of x y height after nx and ny, read " + std::to_string(counter));
            }
        } else {
            int cnt = 1;
            t.nx = atmsim_get_single_value<int>(file, cnt, fname); cnt++;
            t.ny = atmsim_get_single_value<int>(file, cnt, fname); cnt++;
            require_positive_dims(t.nx, t.ny, "lines 1 and 2");
            Print() << "Expecting " << t.nx << " values of x,    " << t.ny << " values of y, and "
                    << t.nx*t.ny << " values of z" << std::endl;
            t.x.resize(t.nx);
            t.y.resize(t.ny);
            t.z.resize(t.nx * t.ny);
            for (auto& v : t.x) { v = atmsim_get_single_value<Real>(file, cnt, fname); cnt++; }
            for (auto& v : t.y) { v = atmsim_get_single_value<Real>(file, cnt, fname); cnt++; }
            for (auto& v : t.z) { v = atmsim_get_single_value<Real>(file, cnt, fname); cnt++; }
            if (!(file >> std::ws).eof()) {
                Abort("Terrain file " + fname + ": text after line " + std::to_string(cnt-1)
                      + ", the last of the nx + ny + nx*ny values that nx = "
                      + std::to_string(t.nx) + " and ny = " + std::to_string(t.ny) + " ask for");
            }
        }

        const std::string problem = DescribeGridProblem(is_gridded_table, t.nx, t.ny, t.x, t.y, t.z,
                                                 prob_lo, prob_hi, require_full_coverage);
        if (!problem.empty()) {
            Abort("Terrain file " + fname + ": " + problem);
        }
        if (periodic[0] || periodic[1]) {
            if (is_gridded_table) {
                Print() << "Height file " << fname << ": the domain is periodic, but a table in"
                        << " the USGS layout is used as it is\n";
            } else {
                std::string note;
                const std::string periodic_problem = PadToPeriodicDomain(t, prob_lo, prob_hi, periodic, note);
                if (!periodic_problem.empty()) {
                    Abort("Terrain file " + fname + ": " + periodic_problem);
                }
                if (!note.empty()) {
                    Print() << "Height file " << fname << " in a periodic domain:\n" << note;
                }
            }
        }
        Print() << DescribeGridSummary(fname, is_gridded_table, t.nx, t.ny, t.x, t.y, t.z);
    }

    const int io = ParallelDescriptor::IOProcessorNumber();
    ParallelDescriptor::Bcast(&t.nx, 1, io);
    ParallelDescriptor::Bcast(&t.ny, 1, io);
    const int npts = t.nx * t.ny;
    t.x.resize(is_gridded_table ? npts : t.nx);
    t.y.resize(t.ny);
    t.z.resize(npts);
    ParallelDescriptor::Bcast(t.x.data(), t.x.size(), io);
    ParallelDescriptor::Bcast(t.y.data(), t.y.size(), io);
    ParallelDescriptor::Bcast(t.z.data(), t.z.size(), io);
    return t;
}

}

const ElevationGrid&
load_height_table (const std::string& fname, bool is_gridded_table,
                 const GpuArray<Real,AMREX_SPACEDIM>& prob_lo,
                 const GpuArray<Real,AMREX_SPACEDIM>& prob_hi,
                 bool require_full_coverage,
                 const Array<bool,2>& periodic)
{
    static std::map<std::string, ElevationGrid> tables;
    const std::string key = std::string(require_full_coverage ? "covered:" : "partial:")
                          + (periodic[0] ? "px:" : "") + (periodic[1] ? "py:" : "")
                          + (is_gridded_table ? "USGS:" : "ATMSIM:") + fname;
    auto it = tables.find(key);
    if (it == tables.end()) {
        it = tables.emplace(key, load_table_all_ranks(fname, is_gridded_table, prob_lo, prob_hi,
                                                    require_full_coverage, periodic)).first;
    }
    return it->second;
}

Array<Real,4>
EdgeBandSlopes (const MultiFab& z_phys_nd, const MultiFab& mf_scale_x, const MultiFab& mf_scale_y,
                const Geometry& geom, int band)
{
    AMREX_ALWAYS_ASSERT(band >= 1);
    const Box& dom = geom.Domain();
    const int klo = dom.smallEnd(2);
    const Real dxinv = geom.InvCellSize(0);
    const Real dyinv = geom.InvCellSize(1);

    Array<Box,4> temp_zones;
    for (int f = 0; f < 4; ++f) {
        Box b(dom);
        b.setRange(2, klo);
        const int dir = f / 2;
        if (f % 2 == 0) {
            b.setBig(dir, amrex::min(dom.smallEnd(dir) + band - 1, dom.bigEnd(dir)));
        } else {
            b.setSmall(dir, amrex::max(dom.bigEnd(dir) - band + 1, dom.smallEnd(dir)));
        }
        temp_zones[f] = b;
    }

    Array<Real,4> smax{Real(-1.), Real(-1.), Real(-1.), Real(-1.)};
    for (int f = 0; f < 4; ++f) {
        ReduceOps<ReduceOpMax> reduce_op;
        ReduceData<Real> reduce_data(reduce_op);
        using ReduceTuple = typename decltype(reduce_data)::Type;
        bool any = false;
        for (MFIter mfi(z_phys_nd); mfi.isValid(); ++mfi) {
            const Box bx = enclosedCells(mfi.validbox()) & temp_zones[f];
            if (bx.isEmpty()) { continue; }
            any = true;
            const Array4<const Real> z_node_heights = z_phys_nd.const_array(mfi);
            const Array4<const Real> mfx = mf_scale_x.const_array(mfi);
            const Array4<const Real> mfy = mf_scale_y.const_array(mfi);
            reduce_op.eval(bx, reduce_data, [=] AMREX_GPU_DEVICE (int i, int j, int k) -> ReduceTuple
            {
                return {CellSlopeNorm(i, j, k, z_node_heights, mfx(i,j,0), mfy(i,j,0), dxinv, dyinv)};
            });
        }
        if (any) { smax[f] = amrex::get<0>(reduce_data.value(reduce_op)); }
    }
    ParallelDescriptor::ReduceRealMax(smax.data(), 4);
    return smax;
}

std::string
OpenEdgeSlopeWarning (int lev, int band,
                      const Array<Real,4>& slopes,
                      const Array<bool,4>& open,
                      const Array<std::string,4>& face_bc_tags)
{
    static const char* boundary_face_labels[4] = {"xlo", "xhi", "ylo", "yhi"};
    std::ostringstream os;
    for (int f = 0; f < 4; ++f) {
        if (open[f] && slopes[f] > open_face_slope_limit) {
            os << "WARNING: at level " << lev << " the terrain slope |grad h| reaches " << slopes[f]
               << " within " << band << " cells of the " << boundary_face_labels[f] << " face ("
               << face_bc_tags[f] << "), above " << open_face_slope_limit << "\n";
        }
    }
    if (os.str().empty()) { return ""; }
    os << "    Flattening the terrain within " << band << " cells of inflow and outflow faces avoids"
       << " this.  With an eddy-soil_vapor_diffusivity closure, sim.planar_smag_slope_limiter or"
       << " sim.planar_smag_kh_cap (PlanarSmagorinsky), sim.implicit_terrain_coupling (needs"
       << " sim.vert_implicit_factor > 0) or sim.viscous_dt_limit limit the terrain-metric"
       << " diffusion on steep cells; none of them is on here\n";
    return os.str();
}

}
