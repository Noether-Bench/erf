#ifndef ATMSIM_SAMPLEDATA_H
#define ATMSIM_SAMPLEDATA_H

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <memory>

#include <AMReX_ParmParse.H>
#include <AMReX_MultiFab.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_PlotFileUtil.H>
#include <AMReX_RealVect.H>

#include <AtmSim_IndexMap.H>
#include <ATMSIM_STATE_LAW.H>
#include <AtmSim_Container.H>
#include <AtmSim_StateData.H>
#include <AtmSim_LatLonMap.H>

#include <iostream>

inline amrex::Real
read_masked_fill ()
{
    amrex::Real value = amrex::Real(-9999.0);
    amrex::ParmParse pp("sim");
    pp.queryAdd("read_masked_fill", value);
    return value;
}

inline int
count_populated_levels (const amrex::Vector<amrex::Vector<amrex::MultiFab>>& vars_next)
{
    int nlev = 0;
    while (nlev < static_cast<int>(vars_next.size()) &&
           static_cast<int>(vars_next[nlev].size()) > Vars::cons &&
           vars_next[nlev][Vars::cons].ok()) {
        ++nlev;
    }
    return nlev;
}

struct LineProbeSet
{
    LineProbeSet ()
    {
        amrex::ParmParse pp("sim");

        bool has_probe_by_index    = pp.contains("sample_line_lo") || pp.contains("sample_line_hi");
        bool has_probe_by_coords   = pp.contains("sample_line_lo_real") || pp.contains("sample_line_hi_real");
        bool has_probe_by_geo = pp.contains("sample_line_lo_latlon") || pp.contains("sample_line_hi_latlon");
        if (int(has_probe_by_index) + int(has_probe_by_coords) + int(has_probe_by_geo) > 1) {
            amrex::Abort("Specify only one of sim.sample_line_lo/hi, sim.sample_line_lo_real/hi_real"
                         " or sim.sample_line_lo_latlon/hi_latlon");
        }

        int lo_probe_count  = pp.countval("sample_line_lo") / AMREX_SPACEDIM;
        int hi_probe_count  = pp.countval("sample_line_hi") / AMREX_SPACEDIM;
        int lo_coords_count = pp.countval("sample_line_lo_real") / AMREX_SPACEDIM;
        int hi_coords_count = pp.countval("sample_line_hi_real") / AMREX_SPACEDIM;
        int lo_geo_count = pp.countval("sample_line_lo_latlon") / 3;
        int hi_geo_count = pp.countval("sample_line_hi_latlon") / 3;
        int dir_probe_count = pp.countval("sample_line_dir");
        if (has_probe_by_index) {
            AMREX_ALWAYS_ASSERT( (lo_probe_count==hi_probe_count ) &&
                                 (lo_probe_count==dir_probe_count) );
        } else if (has_probe_by_coords) {
            AMREX_ALWAYS_ASSERT( (lo_coords_count==hi_coords_count ) &&
                                 (lo_coords_count==dir_probe_count) );
        } else if (has_probe_by_geo) {
            if (pp.countval("sample_line_lo_latlon") != 3*lo_geo_count ||
                pp.countval("sample_line_hi_latlon") != 3*hi_geo_count ||
                lo_geo_count != hi_geo_count || lo_geo_count != dir_probe_count) {
                amrex::Abort("sim.sample_line_lo_latlon and sim.sample_line_hi_latlon must each give"
                             " lat, long and z for every line of sim.sample_line_dir");
            }
        }

        int line_count = 0;
        if (has_probe_by_index) {
            line_count = lo_probe_count;
            if (line_count > 0) {
                amrex::Vector<int> lo_cells; lo_cells.resize(line_count*AMREX_SPACEDIM);
                amrex::Vector<amrex::IntVect> lo_corners; lo_corners.resize(line_count);
                pp.queryarr("sample_line_lo",lo_cells,0,line_count*AMREX_SPACEDIM);
                for (int i(0); i < line_count; i++) {
                    amrex::IntVect iv(lo_cells[AMREX_SPACEDIM*i+0],
                                      lo_cells[AMREX_SPACEDIM*i+1],
                                      lo_cells[AMREX_SPACEDIM*i+2]);
                    lo_corners[i] = iv;
                }

                amrex::Vector<int> hi_cells; hi_cells.resize(line_count*AMREX_SPACEDIM);
                amrex::Vector<amrex::IntVect> hi_cell_index; hi_cell_index.resize(line_count);
                pp.queryarr("sample_line_hi",hi_cells,0,line_count*AMREX_SPACEDIM);
                for (int i(0); i < line_count; i++) {
                    amrex::IntVect iv(hi_cells[AMREX_SPACEDIM*i+0],
                                      hi_cells[AMREX_SPACEDIM*i+1],
                                      hi_cells[AMREX_SPACEDIM*i+2]);
                    hi_cell_index[i] = iv;
                }

                m_cell_boxes.resize(line_count);
                for (int i = 0; i < line_count; i++){
                    amrex::Box lbx(lo_corners[i],hi_cell_index[i]);
                    m_cell_boxes[i] = lbx;
                }

                m_max_level = 0;
                int input_max_level = 0;
                amrex::ParmParse("amr").query("max_level", input_max_level);
                if (input_max_level > 0) {
                    amrex::Print() << "Line sampling: sim.sample_line_lo/hi are level-0 indices, so "
                                   << "these lines are sampled on level 0 only; give "
                                   << "sim.sample_line_lo_real/hi_real to sample the finest level "
                                   << "that holds a line" << std::endl;
                }
            }
        } else if (has_probe_by_coords) {
            m_by_coords = true;
            line_count = lo_coords_count;
            if (line_count > 0) {
                amrex::Vector<amrex::Real> lo_coords_flat; lo_coords_flat.resize(line_count*AMREX_SPACEDIM);
                amrex::Vector<amrex::Vector<amrex::Real>> lo_vecs;
                pp.queryarr("sample_line_lo_real",lo_coords_flat,0,line_count*AMREX_SPACEDIM);
                for (int i(0); i < line_count; i++) {
                    amrex::Vector<amrex::Real> rv = {lo_coords_flat[AMREX_SPACEDIM*i+0],
                                                     lo_coords_flat[AMREX_SPACEDIM*i+1],
                                                     lo_coords_flat[AMREX_SPACEDIM*i+2]};
                    lo_vecs.push_back(rv);
                }

                amrex::Vector<amrex::Real> hi_coords_flat; hi_coords_flat.resize(line_count*AMREX_SPACEDIM);
                amrex::Vector<amrex::Vector<amrex::Real>> hi_vecs;
                pp.queryarr("sample_line_hi_real",hi_coords_flat,0,line_count*AMREX_SPACEDIM);
                for (int i(0); i < line_count; i++) {
                    amrex::Vector<amrex::Real> rv = {hi_coords_flat[AMREX_SPACEDIM*i+0],
                                                     hi_coords_flat[AMREX_SPACEDIM*i+1],
                                                     hi_coords_flat[AMREX_SPACEDIM*i+2]};
                    hi_vecs.push_back(rv);
                }

                m_real_boxes.resize(line_count);
                for (int i = 0; i < line_count; i++){
                    amrex::RealBox rbx(lo_vecs[i].data(),hi_vecs[i].data());
                    m_real_boxes[i] = rbx;
                }

                m_cell_boxes.resize(line_count);
            }
        } else if (has_probe_by_geo) {
            m_by_coords = true;
            m_geo_input  = true;
            line_count = lo_geo_count;
            if (line_count > 0) {
                pp.getarr("sample_line_lo_latlon", m_geo_corner_lo, 0, 3*line_count);
                pp.getarr("sample_line_hi_latlon", m_geo_corner_hi, 0, 3*line_count);
                m_real_boxes.resize(line_count);
                m_cell_boxes.resize(line_count);
            }
        }

        if (line_count > 0) {
            m_dir.resize(dir_probe_count);
            pp.queryarr("sample_line_dir",m_dir,0,dir_probe_count);

            for (int iline(0); iline<line_count; ++iline) {
                const int dir = m_dir[iline];
                if (dir < 0 || dir >= AMREX_SPACEDIM) {
                    amrex::Abort("sim.sample_line_dir must be 0, 1 or 2");
                }
                if (m_geo_input) { continue; }
                for (int d(0); d<AMREX_SPACEDIM; ++d) {
                    const bool differ = has_probe_by_index
                        ? (m_cell_boxes[iline].smallEnd(d) != m_cell_boxes[iline].bigEnd(d))
                        : (m_real_boxes[iline].lo(d) != m_real_boxes[iline].hi(d));
                    const bool reversed = has_probe_by_index
                        ? (m_cell_boxes[iline].smallEnd(d) > m_cell_boxes[iline].bigEnd(d))
                        : (m_real_boxes[iline].lo(d) > m_real_boxes[iline].hi(d));
                    if (d != dir && differ) {
                        amrex::Abort("Line " + std::to_string(iline) + " of sim.sample_line_lo/hi"
                                     + std::string(has_probe_by_index ? "" : "_real")
                                     + " is not along sim.sample_line_dir: its ends differ in direction "
                                     + std::to_string(d));
                    }
                    if (d == dir && reversed) {
                        amrex::Abort("Line " + std::to_string(iline) + " of sim.sample_line_lo/hi"
                                     + std::string(has_probe_by_index ? "" : "_real")
                                     + " has its lo end above its hi end");
                    }
                }
            }

            std::string plot_file_prefix = "plt_line_";
            m_name.resize(line_count);
            int name_count = pp.countval("sample_line_name");
            if (name_count > 0) {
                AMREX_ALWAYS_ASSERT( name_count==line_count );
                pp.queryarr("sample_line_name",m_name,0,name_count);
            } else {
                for (int iline(0); iline<line_count; ++iline) {
                    m_name[iline] = amrex::Concatenate(plot_file_prefix, iline , 5);
                }
            }

            m_lev.resize(dir_probe_count,0);

            m_probe_mfs.resize(line_count);

            if (pp.countval("line_sampling_vars") > 0) {
                m_sample_var_names.clear();
                amrex::Vector<std::string> wanted_var_names;
                pp.queryarr("line_sampling_vars",wanted_var_names);
                amrex::Print() << "Selected line sampling vars :";
                for (const auto& name : probe_var_order()) {
                    if (containerIncludes(wanted_var_names, name)) {
                        m_sample_var_names.push_back(name);
                        amrex::Print() << " " << name;
                    }
                }
                amrex::Print() << std::endl;
            }

            pp.queryAdd("line_sampling_text_output",m_text_output);

            pp.queryAdd("sample_line_z_agl",m_above_terrain);

            pp.queryAdd("sample_line_interp",m_interp);
            if (m_interp) {
                if (!m_by_coords) {
                    amrex::Abort("sim.sample_line_interp needs lines given by heights, with "
                                 "sim.sample_line_lo_real/hi_real or sim.sample_line_lo_latlon/hi_latlon; "
                                 "a line given by sim.sample_line_lo/hi names cells, not heights");
                }
                m_pt_count.assign(line_count, 0);
                const int pts_given = pp.countval("sample_line_npts");
                if (pts_given > 0) {
                    if (pts_given != line_count) {
                        amrex::Abort("sim.sample_line_npts must give one value per line (0 for a horizontal line)");
                    }
                    pp.getarr("sample_line_npts", m_pt_count, 0, line_count);
                } else {
                    for (int iline(0); iline<line_count; ++iline) {
                        if (m_dir[iline] == 2) { m_pt_count[iline] = 1; }
                    }
                }
                if (!m_geo_input) {
                    for (int iline(0); iline<line_count; ++iline) { check_resample_heights(iline); }
                }
            } else if (pp.contains("sample_line_npts")) {
                amrex::Abort("sim.sample_line_npts is used only with sim.sample_line_interp = true");
            }

            if (m_by_coords && heights_from_columns() &&
                SolverSettings::terrain_mode == TerrainKind::DeformingMesh) {
                amrex::Abort("Line sampling with sim.sample_line_lo_real/hi_real is not supported "
                             "with sim.terrain_mode = DeformingMesh");
            }

            if ((SolverSettings::grid_kind != MeshType::UniformSpacing || m_interp) &&
                !containerIncludes(m_sample_var_names, std::string("z"))) {
                const bool conserved_is_first = !m_sample_var_names.empty() && m_sample_var_names[0] == "conserved";
                m_sample_var_names.insert(m_sample_var_names.begin() + (conserved_is_first ? 1 : 0), "z");
            }
        }
    }

    LineProbeSet (const amrex::Vector<amrex::IntVect>& cells,
                 const amrex::Vector<std::string>& log_file_names,
                 const amrex::Box& domain)
    {
        AMREX_ALWAYS_ASSERT(cells.size() == log_file_names.size());
        const int line_count = static_cast<int>(cells.size());
        constexpr int dir = 2;

        m_cell_boxes.resize(line_count);
        for (int iline(0); iline<line_count; ++iline) {
            amrex::IntVect lo(cells[iline]); lo[dir] = domain.smallEnd(dir);
            amrex::IntVect hi(cells[iline]); hi[dir] = domain.bigEnd(dir);
            m_cell_boxes[iline] = amrex::Box(lo, hi);
        }
        m_dir.assign(line_count, dir);
        m_lev.assign(line_count, 0);
        m_probe_mfs.resize(line_count);
        m_name = log_file_names;
        m_max_level = 0;
        m_sample_var_names = {"conserved", "x_velocity", "y_velocity", "z_velocity",
                      "sgs_tau11", "sgs_tau12", "sgs_tau13", "sgs_tau22", "sgs_tau23", "sgs_tau33"};

        open_log_streams(log_file_names);
    }

    LineProbeSet (const amrex::Vector<amrex::IntVect>& cells,
                 const amrex::Vector<amrex::RealVect>& points,
                 const amrex::Vector<std::string>& log_file_names,
                 bool z_above_terrain)
    {
        AMREX_ALWAYS_ASSERT(cells.empty() || points.empty());
        const int line_count = static_cast<int>(log_file_names.size());
        AMREX_ALWAYS_ASSERT(static_cast<int>(cells.size() + points.size()) == line_count);

        m_cell_boxes.resize(line_count);
        if (!cells.empty()) {
            for (int iline(0); iline<line_count; ++iline) {
                m_cell_boxes[iline] = amrex::Box(cells[iline], cells[iline]);
            }
            m_max_level = 0;
        } else {
            m_by_coords = true;
            m_above_terrain = z_above_terrain;
            m_real_boxes.resize(line_count);
            for (int iline(0); iline<line_count; ++iline) {
                m_real_boxes[iline] = amrex::RealBox(points[iline].dataPtr(), points[iline].dataPtr());
            }
            if (heights_from_columns() && SolverSettings::terrain_mode == TerrainKind::DeformingMesh) {
                amrex::Abort("sim.sample_point_real and sim.sample_point_latlon are not supported "
                             "with sim.terrain_mode = DeformingMesh");
            }
        }
        m_dir.assign(line_count, 2);
        m_lev.assign(line_count, 0);
        m_probe_mfs.resize(line_count);
        m_name = log_file_names;
        m_sample_var_names = {"conserved"};

        open_log_streams(log_file_names);
    }

    void
    open_log_streams (const amrex::Vector<std::string>& log_file_names)
    {
        m_log_output = true;
        if (amrex::ParallelDescriptor::IOProcessor()) {
            const int line_count = static_cast<int>(log_file_names.size());
            m_log_streams.resize(line_count);
            for (int iline(0); iline<line_count; ++iline) {
                m_log_streams[iline] = std::make_unique<std::fstream>();
                m_log_streams[iline]->open(log_file_names[iline].c_str(),std::ios::out|std::ios::app);
                if (!m_log_streams[iline]->good()) {
                    amrex::FileOpenFailed(log_file_names[iline]);
                }
            }
        }
        amrex::ParallelDescriptor::Barrier("LineProbeSet::open_log_streams");
    }

    static const amrex::Vector<std::string>&
    probe_var_order ()
    {
        static const amrex::Vector<std::string> order = {
            "conserved", "z", "volfrac", "density", "x_velocity", "y_velocity", "z_velocity", "magvel", "pottemp",
            "qv", "qc", "pressure", "sgs_tke",
            "sgs_tau11", "sgs_tau12", "sgs_tau13", "sgs_tau22", "sgs_tau23", "sgs_tau33", "sgs_hfx3"};
        return order;
    }

    void
    insert_conserved_names (int ncons)
    {
        auto it = std::find(m_sample_var_names.begin(), m_sample_var_names.end(), std::string("conserved"));
        if (it == m_sample_var_names.end()) { m_cons_count = 0; return; }
        amrex::Vector<std::string> names;
        for (int n(0); n<ncons; ++n) { names.push_back(amrex::Concatenate("cons_", n, 1)); }
        it = m_sample_var_names.erase(it);
        m_sample_var_names.insert(it, names.begin(), names.end());
        m_cons_count = ncons;
    }

    void
    open_value_streams ()
    {
        if (!m_value_streams.empty() || !amrex::ParallelDescriptor::IOProcessor()) { return; }
        int line_count = static_cast<int>(m_name.size());
        int nvar = static_cast<int>(m_sample_var_names.size());
        m_value_streams.resize(line_count * nvar);
        int i = 0;
        for (int iline(0); iline<line_count; ++iline) {
            for (int ivar(0); ivar<nvar; ++ivar) {
                std::string filename = m_name[iline] + "." + m_sample_var_names[ivar];
                m_value_streams[i] = std::make_unique<std::fstream>();
                m_value_streams[i]->open(filename.c_str(),std::ios::out|std::ios::app);
                if (!m_value_streams[i]->good()) {
                    amrex::FileOpenFailed(filename);
                }
                i++;
            }
        }
    }

    [[nodiscard]] bool
    needs_latlon () const
    {
        return m_geo_input;
    }

    void
    bind_latlon_grid (const GeoGridMap& geo_map, const amrex::Geometry& geom0)
    {
        const int line_count = static_cast<int>(m_real_boxes.size());
        for (int iline(0); iline<line_count; ++iline) {
            const int dir = m_dir[iline];
            const std::string line = "Line " + std::to_string(iline) + " of sim.sample_line_lo/hi_latlon";
            const amrex::Real* req[2] = {&m_geo_corner_lo[3*iline], &m_geo_corner_hi[3*iline]};

            if (dir == 2) {
                if (req[0][0] != req[1][0] || req[0][1] != req[1][1]) {
                    amrex::Abort(line + " is vertical (sim.sample_line_dir = 2), so its two ends"
                                 " must give the same geo_latitude and geo_longitude");
                }
                if (req[0][2] > req[1][2]) {
                    amrex::Abort(line + " has its lo end above its hi end");
                }
            } else if (req[0][2] != req[1][2]) {
                amrex::Abort(line + " is horizontal, so its two ends must give the same z");
            }

            const int end_count = (dir == 2) ? 1 : 2;
            GeoLocation where[2];
            for (int e(0); e<end_count; ++e) {
                where[e] = geo_map.locate_or_fail(req[e][0], req[e][1],
                                                      line + (e == 0 ? ", lo end," : ", hi end,"));
            }
            if (dir == 2) { where[1] = where[0]; }

            amrex::Real lo[AMREX_SPACEDIM] = {where[0].x, where[0].y, req[0][2]};
            amrex::Real hi[AMREX_SPACEDIM] = {where[1].x, where[1].y, req[1][2]};
            amrex::Real cross_span = amrex::Real(0.0);
            if (dir != 2) {
                const int across = 1 - dir;
                cross_span = hi[across] - lo[across];
                const amrex::Real gap = std::abs(cross_span) / geom0.CellSize(across);
                if (gap > amrex::Real(1.0)) {
                    amrex::Abort(line + " is not along sim.sample_line_dir: its ends are " +
                                 std::to_string(gap) + " cells apart in direction " +
                                 std::to_string(across) + ", and a line between two lat/lon"
                                 " points is sampled along one grid direction, so its ends may"
                                 " be at most one cell apart across it");
                }
                if (hi[dir] < lo[dir]) {
                    amrex::Abort(line + " has its lo end beyond its hi end in direction " +
                                 std::to_string(dir) + "; swap the two ends");
                }
                hi[across] = lo[across];
            }
            m_real_boxes[iline] = amrex::RealBox(lo, hi);
            if (m_interp) { check_resample_heights(iline); }

            amrex::Print() << line << ": lo end at lat=" << where[0].lat << " long=" << where[0].lon
                           << " (x=" << lo[0] << " y=" << lo[1] << ")";
            if (dir != 2) {
                amrex::Print() << ", hi end at lat=" << where[1].lat << " long=" << where[1].lon
                               << " (x=" << hi[0] << " y=" << hi[1] << "), sampled along the line of cells"
                               << " through the lo end, " << std::abs(cross_span) << " m from the hi end";
            }
            amrex::Print() << std::endl;
        }
    }

    [[nodiscard]] bool
    wants_ground () const
    {
        return m_by_coords && (m_above_terrain || m_interp);
    }

    void
    check_resample_heights (int iline) const
    {
        const std::string line = "Line " + std::to_string(iline) + " of sim.sample_line_interp";
        const int n = m_pt_count[iline];
        const amrex::RealBox& rb = m_real_boxes[iline];
        if (m_dir[iline] != 2) {
            if (n != 0) {
                amrex::Abort(line + " is horizontal, so it is sampled once in every column it crosses: "
                             "its sim.sample_line_npts must be 0");
            }
        } else if (n < 1) {
            amrex::Abort(line + " is vertical: give sim.sample_line_npts, the number of heights (at least 1)");
        } else if (n == 1 && rb.lo(2) != rb.hi(2)) {
            amrex::Abort(line + " has one height, so its lo z and hi z must be equal; give sim.sample_line_npts "
                         "of at least 2 for heights from its lo z to its hi z");
        } else if (n > 1 && !(rb.lo(2) < rb.hi(2))) {
            amrex::Abort(line + " has " + std::to_string(n) + " heights, so its lo z must be below its hi z");
        }
    }

    [[nodiscard]] amrex::Vector<amrex::Real>
    resample_heights (int iline) const
    {
        const amrex::RealBox& rb = m_real_boxes[iline];
        if (m_dir[iline] != 2) { return {rb.lo(2)}; }
        const int n = m_pt_count[iline];
        amrex::Vector<amrex::Real> h(n, rb.lo(2));
        for (int m(1); m<n; ++m) {
            h[m] = rb.lo(2) + (rb.hi(2) - rb.lo(2)) * amrex::Real(m) / amrex::Real(n - 1);
        }
        return h;
    }

    [[nodiscard]] amrex::Box
    resample_column_box (int iline, const amrex::Box& cols) const
    {
        if (m_dir[iline] != 2) { return cols; }
        amrex::IntVect lo(cols.smallEnd()); lo[2] = 0;
        amrex::IntVect hi(cols.smallEnd()); hi[2] = m_pt_count[iline] - 1;
        return amrex::Box(lo, hi);
    }

    static amrex::Vector<amrex::Real>
    collect_box_values (const amrex::MultiFab& src, int scomp, int ncomp, const amrex::Box& bx, bool bcast_all_flag)
    {
        const int io = amrex::ParallelDescriptor::IOProcessorNumber();
        amrex::MultiFab dst(amrex::BoxArray(bx), amrex::DistributionMapping(amrex::Vector<int>{io}),
                            ncomp, 0, amrex::MFInfo().SetArena(amrex::The_Pinned_Arena()));
        dst.setVal(amrex::Real(0.0));
        dst.ParallelCopy(src, scomp, 0, ncomp);
        amrex::Gpu::streamSynchronize();
        amrex::Vector<amrex::Real> v(static_cast<std::size_t>(bx.numPts()) * ncomp, amrex::Real(0.0));
        if (amrex::ParallelDescriptor::IOProcessor()) {
            const amrex::Real* p = dst[0].dataPtr();
            std::copy(p, p + v.size(), v.begin());
        }
        if (bcast_all_flag) { amrex::ParallelDescriptor::Bcast(v.data(), v.size(), io); }
        return v;
    }

    struct HeightSamplePlan
    {
        amrex::BoxArray ba;
        bool holds{false};
        amrex::Box cols;
        amrex::Box cells;
        amrex::Vector<amrex::Real> zt;
        amrex::Vector<int> col, k0, k1;
        amrex::Vector<amrex::Real> w;
        amrex::Vector<char> missing;
    };

    HeightSamplePlan
    make_resample_plan (int iline, int lev, const amrex::Geometry& geom, const amrex::Geometry& geom0,
                      const amrex::MultiFab& z_cc_field, const amrex::MultiFab* z_node_heights,
                      const amrex::MultiFab* volfrac, const amrex::MultiFab* ground,
                      const amrex::MultiFab* terrain0) const
    {
        HeightSamplePlan plan;
        plan.ba = z_cc_field.boxArray();
        plan.cols = probeCellBoxXY(m_real_boxes[iline], geom);
        const amrex::Box& dom = geom.Domain();
        const int dom_bot_k = dom.smallEnd(2);
        const int nz = dom.length(2);
        const int col_total = static_cast<int>(plan.cols.numPts());
        const int dir = m_dir[iline];
        const int along = (dir == 2) ? 0 : dir;
        const amrex::IntVect clo = plan.cols.smallEnd();

        amrex::Box sample_column_box(plan.cols);
        sample_column_box.setSmall(2, dom_bot_k);
        sample_column_box.setBig(2, dom.bigEnd(2));
        amrex::MultiFab t(z_cc_field.boxArray(), z_cc_field.DistributionMap(), 3, 0);
        amrex::MultiFab::Copy(t, z_cc_field, 0, 0, 1, 0);
        t.setVal(amrex::Real(1.0), 1, 1, 0);
        if (volfrac != nullptr) {
            amrex::MultiFab::Copy(t, *volfrac, 0, 2, 1, 0);
        } else {
            t.setVal(amrex::Real(1.0), 2, 1, 0);
        }
        const amrex::Vector<amrex::Real> c = collect_box_values(t, 0, 3, sample_column_box, true);
        const auto ccol = static_cast<std::size_t>(sample_column_box.numPts());
        auto at = [&] (int icol, int k, int n) {
            return c[static_cast<std::size_t>(icol) + static_cast<std::size_t>(col_total) * k + ccol * n];
        };
        auto is_uncovered_at = [&] (int icol, int k) { return at(icol, k, 1) > amrex::Real(0.5); };

        auto column_node_average = [&] (const amrex::MultiFab& mf, int k) {
            amrex::IntVect nlo(clo); nlo[2] = k;
            amrex::IntVect nhi(plan.cols.bigEnd() + amrex::IntVect(1,1,0)); nhi[2] = k;
            const amrex::Box nbx(nlo, nhi, amrex::IntVect::TheNodeVector());
            const amrex::Vector<amrex::Real> g = collect_box_values(mf, 0, 1, nbx, true);
            const int nnx = nbx.length(0);
            amrex::Vector<amrex::Real> mean(col_total);
            for (int icol(0); icol<col_total; ++icol) {
                amrex::IntVect cell(clo);
                cell[along] += icol;
                const int i = cell[0] - nlo[0], j = cell[1] - nlo[1];
                mean[icol] = amrex::Real(0.25) * (g[i + nnx*j] + g[i+1 + nnx*j] + g[i + nnx*(j+1)] + g[i+1 + nnx*(j+1)]);
            }
            return mean;
        };

        amrex::Vector<amrex::Real> column_terrain(col_total, geom0.ProbLo(2));
        if (terrain0 != nullptr) {
            const amrex::Box& dom0 = geom0.Domain();
            amrex::Vector<int> i0(col_total), j0(col_total);
            amrex::Vector<amrex::Real> fx(col_total), fy(col_total);
            for (int icol(0); icol<col_total; ++icol) {
                amrex::IntVect cell(clo);
                cell[along] += icol;
                int* idx[2] = {&i0[icol], &j0[icol]};
                amrex::Real* f[2] = {&fx[icol], &fy[icol]};
                for (int d(0); d<2; ++d) {
                    const amrex::Real xc = geom.ProbLo(d) + (cell[d] + amrex::Real(0.5)) * geom.CellSize(d);
                    const amrex::Real s = (xc - geom0.ProbLo(d)) / geom0.CellSize(d);
                    *idx[d] = std::min(std::max(static_cast<int>(std::floor(s)), dom0.smallEnd(d)), dom0.bigEnd(d));
                    *f[d] = std::min(std::max(s - *idx[d], amrex::Real(0.0)), amrex::Real(1.0));
                }
            }
            const amrex::IntVect nlo(*std::min_element(i0.begin(), i0.end()), *std::min_element(j0.begin(), j0.end()),
                                     dom0.smallEnd(2));
            const amrex::IntVect nhi(*std::max_element(i0.begin(), i0.end()) + 1,
                                     *std::max_element(j0.begin(), j0.end()) + 1, dom0.smallEnd(2));
            const amrex::Box nbx(nlo, nhi, amrex::IntVect::TheNodeVector());
            const amrex::Vector<amrex::Real> g = collect_box_values(*terrain0, 0, 1, nbx, true);
            const int nnx = nbx.length(0);
            auto node = [&] (int i, int j) { return g[(i - nlo[0]) + nnx * (j - nlo[1])]; };
            for (int icol(0); icol<col_total; ++icol) {
                const int i = i0[icol], j = j0[icol];
                const amrex::Real wx = fx[icol], wy = fy[icol];
                column_terrain[icol] = (amrex::Real(1.0) - wy) * ((amrex::Real(1.0) - wx) * node(i,j)   + wx * node(i+1,j))
                                 +                    wy  * ((amrex::Real(1.0) - wx) * node(i,j+1) + wx * node(i+1,j+1));
            }
        }
        if (ground != nullptr) {
            const amrex::Vector<amrex::Real> own = column_node_average(*ground, dom_bot_k);
            for (int icol(0); icol<col_total; ++icol) {
                if (is_uncovered_at(icol, 0)) { column_terrain[icol] = own[icol]; }
            }
        }
        amrex::Vector<amrex::Real> col_top_z(col_total, geom.ProbHi(2));
        if (z_node_heights != nullptr) {
            const amrex::Vector<amrex::Real> own = column_node_average(*z_node_heights, dom.bigEnd(2) + 1);
            for (int icol(0); icol<col_total; ++icol) {
                if (is_uncovered_at(icol, nz-1)) { col_top_z[icol] = own[icol]; }
            }
        }

        const amrex::Vector<amrex::Real> h = resample_heights(iline);
        const int n_samples = (dir == 2) ? static_cast<int>(h.size()) : col_total;
        plan.zt.resize(n_samples);
        plan.col.resize(n_samples);
        plan.k0.assign(n_samples, 0);
        plan.k1.assign(n_samples, 0);
        plan.w.assign(n_samples, amrex::Real(0.0));
        plan.missing.assign(n_samples, 0);
        plan.holds = true;
        int kmin = nz, kmax = -1;
        for (int s(0); s<n_samples; ++s) {
            const int icol = (dir == 2) ? 0 : s;
            const amrex::Real hs = (dir == 2) ? h[s] : h[0];
            plan.col[s] = icol;
            plan.zt[s] = hs + (m_above_terrain ? column_terrain[icol] : amrex::Real(0.0));
            const amrex::Real z = plan.zt[s];
            if (z < column_terrain[icol] || z > col_top_z[icol]) { plan.missing[s] = 1; continue; }

            auto held  = [&] (int k) { return is_uncovered_at(icol, k); };
            auto fluid = [&] (int k) { return held(k) && at(icol, k, 2) > amrex::Real(0.0); };
            auto zc    = [&] (int k) { return at(icol, k, 0); };
            int k0 = -1, k1 = -1;
            amrex::Real w = amrex::Real(0.0);
            for (int k(0); k<nz-1 && k0 < 0; ++k) {
                if (fluid(k) && fluid(k+1) && zc(k) <= z && z < zc(k+1)) {
                    k0 = k; k1 = k+1; w = (z - zc(k)) / (zc(k+1) - zc(k));
                }
            }
            if (k0 < 0 && fluid(nz-1) && z >= zc(nz-1)) { k0 = k1 = nz-1; }
            if (k0 < 0) {
                int kf = 0;
                while (kf < nz && held(kf) && !fluid(kf)) { ++kf; }
                if (kf < nz && fluid(kf) && z < zc(kf)) { k0 = k1 = kf; }
            }
            if (k0 < 0) {
                if (lev == 0) { plan.missing[s] = 1; continue; }
                plan.holds = false;
                return plan;
            }
            plan.k0[s] = k0;
            plan.k1[s] = k1;
            plan.w[s] = w;
            kmin = std::min(kmin, k0);
            kmax = std::max(kmax, k1);
        }
        if (kmax >= kmin) {
            plan.cells = plan.cols;
            plan.cells.setSmall(2, dom_bot_k + kmin);
            plan.cells.setBig(2, dom_bot_k + kmax);
        }
        return plan;
    }

    static const amrex::MultiFab*
    level_ptr_or_null (const amrex::Vector<const amrex::MultiFab*>& v, int lev)
    {
        return lev < static_cast<int>(v.size()) ? v[lev] : nullptr;
    }

    const HeightSamplePlan&
    cachedHeightSamplePlan (int iline, int lev, const amrex::Geometry& geom, const amrex::Geometry& geom0,
                      const amrex::MultiFab& z_cc_field, const amrex::MultiFab* z_node_heights,
                      const amrex::MultiFab* volfrac, const amrex::MultiFab* ground,
                      const amrex::MultiFab* terrain0)
    {
        if (lev >= static_cast<int>(m_height_sample_plans.size())) { m_height_sample_plans.resize(lev+1); }
        auto& plans = m_height_sample_plans[lev];
        const int line_count = static_cast<int>(m_real_boxes.size());
        if (static_cast<int>(plans.size()) != line_count) { plans.assign(line_count, HeightSamplePlan{}); }
        if (plans[iline].ba.empty() || !(plans[iline].ba == z_cc_field.boxArray())) {
            plans[iline] = make_resample_plan(iline, lev, geom, geom0, z_cc_field, z_node_heights, volfrac, ground, terrain0);
        }
        return plans[iline];
    }

    amrex::MultiFab
    resample_probe_data (int iline, const HeightSamplePlan& plan, const amrex::MultiFab& data, int z_fixed_comp, int volfrac_comp) const
    {
        const int ncomp = data.nComp();
        const int n_samples = static_cast<int>(plan.zt.size());
        amrex::Vector<amrex::Real> d;
        if (plan.cells.ok()) { d = collect_box_values(data, 0, ncomp, plan.cells, false); }

        const amrex::Box sbx = resample_column_box(iline, plan.cols);
        const int io = amrex::ParallelDescriptor::IOProcessorNumber();
        amrex::MultiFab out(amrex::BoxArray(sbx), amrex::DistributionMapping(amrex::Vector<int>{io}), ncomp, 0);
        if (amrex::ParallelDescriptor::IOProcessor()) {
            const int col_total = static_cast<int>(plan.cols.numPts());
            const auto ncell = static_cast<std::size_t>(plan.cells.ok() ? plan.cells.numPts() : 0);
            const int kc0 = plan.cells.ok() ? plan.cells.smallEnd(2) - plan.cols.smallEnd(2) : 0;
            auto cell = [&] (int icol, int k, int n) {
                return d[static_cast<std::size_t>(icol) + static_cast<std::size_t>(col_total) * (k - kc0) + ncell * n];
            };
            amrex::Vector<amrex::Real> v(static_cast<std::size_t>(n_samples) * ncomp);
            for (int n(0); n<ncomp; ++n) {
                for (int s(0); s<n_samples; ++s) {
                    amrex::Real val;
                    if (n == z_fixed_comp) {
                        val = plan.zt[s];
                    } else if (plan.missing[s] != 0) {
                        val = (n == volfrac_comp) ? amrex::Real(0.0) : m_masked_fill;
                    } else {
                        const amrex::Real w = plan.w[s];
                        val = (amrex::Real(1.0) - w) * cell(plan.col[s], plan.k0[s], n);
                        if (w > amrex::Real(0.0)) { val += w * cell(plan.col[s], plan.k1[s], n); }
                    }
                    v[static_cast<std::size_t>(s) + static_cast<std::size_t>(n_samples) * n] = val;
                }
            }
            amrex::Gpu::copy(amrex::Gpu::hostToDevice, v.begin(), v.end(), out[0].dataPtr());
        }
        return out;
    }

    [[nodiscard]] bool
    heights_from_columns () const
    {
        return m_above_terrain || SolverSettings::grid_kind != MeshType::UniformSpacing;
    }

    static amrex::Vector<amrex::Gpu::HostVector<amrex::Real>>
    column_edge_heights (const amrex::MultiFab& z_node_heights, const amrex::Geometry& geom,
                         const amrex::IntVect& cell)
    {
        const amrex::Box& dom = geom.Domain();
        amrex::IntVect lo(cell); lo[2] = dom.smallEnd(2);
        amrex::IntVect hi(cell); hi[2] = dom.bigEnd(2);
        const amrex::Box col(lo, hi);

        amrex::MultiFab f(amrex::convert(z_node_heights.boxArray(), amrex::IntVect(0)),
                          z_node_heights.DistributionMap(), 3, 0);
        f.setVal(amrex::Real(0.0));
        for (amrex::MFIter mfi(f); mfi.isValid(); ++mfi) {
            const amrex::Box b = mfi.validbox() & col;
            if (!b.ok()) { continue; }
            const auto& out = f.array(mfi);
            const auto& z = z_node_heights.const_array(mfi);
            amrex::ParallelFor(b, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                out(i,j,k,0) = amrex::Real(0.25) * (z(i,j,k  ) + z(i+1,j,k  ) + z(i,j+1,k  ) + z(i+1,j+1,k  ));
                out(i,j,k,1) = amrex::Real(0.25) * (z(i,j,k+1) + z(i+1,j,k+1) + z(i,j+1,k+1) + z(i+1,j+1,k+1));
                out(i,j,k,2) = amrex::Real(1.0);
            });
        }
        return {amrex::sumToLine(f, 0, 1, col, 2), amrex::sumToLine(f, 1, 1, col, 2),
                amrex::sumToLine(f, 2, 1, col, 2)};
    }

    static amrex::Real
    column_terrain_height (const amrex::MultiFab& terrain_nd, const amrex::Geometry& geom,
                   const amrex::IntVect& cell)
    {
        const int i = cell[0], j = cell[1], k = geom.Domain().smallEnd(2);
        amrex::ReduceOps<amrex::ReduceOpSum> reduce_op;
        amrex::ReduceData<amrex::Real> reduce_data(reduce_op);
        for (amrex::MFIter mfi(terrain_nd); mfi.isValid(); ++mfi) {
            const amrex::Box& vb = mfi.validbox();
            if (i < vb.smallEnd(0) || i >= vb.bigEnd(0) ||
                j < vb.smallEnd(1) || j >= vb.bigEnd(1) ||
                k < vb.smallEnd(2) || k >  vb.bigEnd(2)) { continue; }
            const auto& z = terrain_nd.const_array(mfi);
            reduce_op.eval(amrex::Box(amrex::IntVect(i,j,k), amrex::IntVect(i,j,k)), reduce_data,
                [=] AMREX_GPU_DEVICE (int ii, int jj, int kk) -> amrex::GpuTuple<amrex::Real> {
                    return { amrex::Real(0.25) * (z(ii,jj,kk) + z(ii+1,jj,kk) + z(ii,jj+1,kk) + z(ii+1,jj+1,kk)) };
                });
        }
        amrex::Real ground = amrex::get<0>(reduce_data.value(reduce_op));
        amrex::ParallelAllReduce::Sum(ground, amrex::ParallelContext::CommunicatorSub());
        return ground;
    }

    amrex::Real
    probe_terrain (int iline, const amrex::Geometry& geom0, const amrex::MultiFab* terrain_nd)
    {
        if (!m_above_terrain) { return amrex::Real(0.0); }
        if (m_terrain.empty()) {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(terrain_nd != nullptr,
                "sim.sample_line_z_agl needs the height of the ground on level 0");
            const int line_count = static_cast<int>(m_real_boxes.size());
            m_terrain.resize(line_count);
            for (int l(0); l<line_count; ++l) {
                const amrex::Box ibx = probeCellBoxXY(m_real_boxes[l], geom0);
                m_terrain[l] = column_terrain_height(*terrain_nd, geom0, ibx.smallEnd());
            }
        }
        return m_terrain[iline];
    }

    const amrex::Box&
    cachedProbeCellBox (int iline, int lev, const amrex::Geometry& geom,
                        const amrex::MultiFab& z_node_heights, amrex::Real ground)
    {
        if (lev >= static_cast<int>(m_cell_box_cache.size())) {
            m_cell_box_cache.resize(lev+1);
            m_cell_box_cache_filled.resize(lev+1);
            m_cell_box_cache_ba.resize(lev+1);
        }
        const int line_count = static_cast<int>(m_real_boxes.size());
        if (static_cast<int>(m_cell_box_cache[lev].size()) != line_count || !(m_cell_box_cache_ba[lev] == z_node_heights.boxArray())) {
            m_cell_box_cache[lev].assign(line_count, amrex::Box());
            m_cell_box_cache_filled[lev].assign(line_count, 0);
            m_cell_box_cache_ba[lev] = z_node_heights.boxArray();
        }
        if (m_cell_box_cache_filled[lev][iline] == 0) {
            m_cell_box_cache[lev][iline] = probeCellBox(iline, geom, z_node_heights, ground);
            m_cell_box_cache_filled[lev][iline] = 1;
        }
        return m_cell_box_cache[lev][iline];
    }

    amrex::Box
    probeCellBox (int iline, const amrex::Geometry& geom, const amrex::MultiFab& z_node_heights,
                  amrex::Real ground)
    {
        const amrex::RealBox& rb = m_real_boxes[iline];
        const amrex::Box ibx = probeCellBoxXY(rb, geom);
        const amrex::IntVect cell = ibx.smallEnd();
        const auto h = column_edge_heights(z_node_heights, geom, cell);
        const auto& zl = h[0];
        const auto& zu = h[1];
        const auto& held = h[2];
        const int n = static_cast<int>(zl.size());
        const int dom_bot_k = geom.Domain().smallEnd(2);
        const amrex::Real offset = m_above_terrain ? ground : amrex::Real(0.0);

        auto cell_at_height = [&] (amrex::Real z) -> int {
            if (held[0] > amrex::Real(0.5) && z < zl[0]) { return 0; }
            if (held[n-1] > amrex::Real(0.5) && z >= zu[n-1]) { return n-1; }
            for (int m = 0; m < n; ++m) {
                if (held[m] > amrex::Real(0.5) && zl[m] <= z && z < zu[m]) { return m; }
            }
            return -1;
        };
        const int mlo = cell_at_height(rb.lo(2) + offset);
        const int mhi = (m_dir[iline] == 2) ? cell_at_height(rb.hi(2) + offset) : mlo;
        if (mlo < 0 || mhi < 0 || mhi < mlo) { return amrex::Box(); }
        for (int m = mlo; m <= mhi; ++m) {
            if (held[m] < amrex::Real(0.5)) { return amrex::Box(); }
        }
        amrex::IntVect lo(ibx.smallEnd()); lo[2] = dom_bot_k + mlo;
        amrex::IntVect hi(ibx.bigEnd());   hi[2] = dom_bot_k + mhi;
        return amrex::Box(lo, hi);
    }

    static amrex::Box
    probeCellBoxXY (const amrex::RealBox& rb, const amrex::Geometry& geom)
    {
        amrex::IntVect lo, hi;
        for (int d(0); d<2; ++d) {
            lo[d] = static_cast<int>(std::floor((rb.lo(d) - geom.ProbLo(d))/geom.CellSize(d)));
            hi[d] = static_cast<int>(std::floor((rb.hi(d) - geom.ProbLo(d))/geom.CellSize(d)));
            lo[d] = std::max(lo[d], geom.Domain().smallEnd(d));
            hi[d] = std::min(hi[d], geom.Domain().bigEnd(d));
        }
        lo[2] = hi[2] = geom.Domain().smallEnd(2);
        return amrex::Box(lo, hi);
    }

    amrex::Box
    getIndexBox (const amrex::RealBox& real_box,
                 const amrex::Geometry& geom) {
        amrex::IntVect slice_lo, slice_hi;

        AMREX_D_TERM(slice_lo[0]=static_cast<int>(std::floor((real_box.lo(0) - geom.ProbLo(0))/geom.CellSize(0)));,
                     slice_lo[1]=static_cast<int>(std::floor((real_box.lo(1) - geom.ProbLo(1))/geom.CellSize(1)));,
                     slice_lo[2]=static_cast<int>(std::floor((real_box.lo(2) - geom.ProbLo(2))/geom.CellSize(2))););

        AMREX_D_TERM(slice_hi[0]=static_cast<int>(std::floor((real_box.hi(0) - geom.ProbLo(0))/geom.CellSize(0)));,
                     slice_hi[1]=static_cast<int>(std::floor((real_box.hi(1) - geom.ProbLo(1))/geom.CellSize(1)));,
                     slice_hi[2]=static_cast<int>(std::floor((real_box.hi(2) - geom.ProbLo(2))/geom.CellSize(2))););

        return amrex::Box(slice_lo, slice_hi) & geom.Domain();
    }

    void
    dump_coords (amrex::Vector<std::unique_ptr<amrex::MultiFab> >& z_phys_center,
                  amrex::Vector<std::unique_ptr<amrex::MultiFab> >& z_phys_nd,
                  amrex::Vector<amrex::Geometry>& geom,
                  const amrex::MultiFab* terrain_nd = nullptr,
                  const amrex::Vector<const amrex::MultiFab*>& ground_by_level = {},
                  const amrex::Vector<const amrex::MultiFab*>& open_fraction_by_level = {})
    {
        if (!m_text_output) return;

        int nlev = static_cast<int>(z_phys_center.size());
        if (m_max_level >= 0) { nlev = std::min(nlev, m_max_level + 1); }
        for (int lev(0); lev < nlev; ++lev) {
            if (!z_phys_center[lev] || lev >= static_cast<int>(z_phys_nd.size()) || !z_phys_nd[lev]) { break; }

            if (lev >= static_cast<int>(m_center_z_ba.size())) { m_center_z_ba.resize(lev+1); }
            if (m_center_z_ba[lev] == z_phys_center[lev]->boxArray()) { continue; }
            m_center_z_ba[lev] = z_phys_center[lev]->boxArray();

            amrex::Print() << "Writing out line coordinates of level " << lev << " to text" << std::endl;

            std::ofstream outfile;
            if (amrex::ParallelDescriptor::IOProcessor()) {
                std::string fname = amrex::Concatenate("plt_line_lev", lev, 1);
                fname += ".zcc";
                outfile.open(fname);

                if (!outfile.is_open()) {
                    amrex::AllPrint() << "Could not open " << fname << std::endl;
                }
            }

            int line_count = static_cast<int>(m_probe_mfs.size());
            for (int iline(0); iline<line_count; ++iline) {
                int dir = m_dir[iline];
                if (m_interp) {
                    const HeightSamplePlan& plan = cachedHeightSamplePlan(iline, lev, geom[lev], geom[0], *z_phys_center[lev],
                                                              z_phys_nd[lev].get(), level_ptr_or_null(open_fraction_by_level, lev),
                                                              level_ptr_or_null(ground_by_level, lev), terrain_nd);
                    if (amrex::ParallelDescriptor::IOProcessor()) {
                        if (plan.holds) {
                            for (const auto& k_frac : plan.zt) { outfile << " " << k_frac; }
                        }
                        outfile << std::endl;
                    }
                    continue;
                }
                amrex::Box bnd_bx;
                if (m_by_coords && heights_from_columns()) {
                    const amrex::Real ground = probe_terrain(iline, geom[0], terrain_nd);
                    bnd_bx = cachedProbeCellBox(iline, lev, geom[lev], *z_phys_nd[lev], ground);
                    if (bnd_bx.isEmpty()) {
                        if (amrex::ParallelDescriptor::IOProcessor()) { outfile << std::endl; }
                        continue;
                    }
                } else {
                    bnd_bx = (m_by_coords) ? getIndexBox(m_real_boxes[iline], geom[lev])
                                             : m_cell_boxes[iline];
                }
                amrex::IntVect start_cell = bnd_bx.smallEnd();

                amrex::MultiFab probe_height_mf = get_line_data(
                    *z_phys_center[lev], dir, start_cell, bnd_bx
                );

                amrex::Gpu::HostVector<amrex::Real> vec = sumToLine(
                    probe_height_mf, 0, 1, bnd_bx, dir
                );

                if (amrex::ParallelDescriptor::IOProcessor()) {
                    for (const auto& k_frac : vec) {
                        outfile << " " << k_frac;
                    }
                    outfile << std::endl;
                }
            }

            outfile.close();
        }
    }

    void
    get_probe_data (amrex::Vector<amrex::Geometry>& geom,
                     amrex::Vector<amrex::Vector<amrex::MultiFab>>& vars_next,
                     const amrex::Vector<amrex::Vector<amrex::MultiFab*>>& sgs_stress_lev = {},
                     const amrex::Vector<amrex::MultiFab*>& heatflux_lev = {},
                     const amrex::Vector<int>& has_prognostic_tke = {},
                     const amrex::Vector<amrex::MultiFab*>& center_z_lev = {},
                     const amrex::Vector<amrex::MultiFab*>& node_z_lev = {},
                     const amrex::MultiFab* terrain_nd = nullptr,
                     const amrex::Vector<const amrex::MultiFab*>& open_fraction_by_level = {},
                     const amrex::Vector<const amrex::MultiFab*>& ground_by_level = {})
    {
        if (m_cons_count < 0) { insert_conserved_names(vars_next[0][Vars::cons].nComp()); }

        int nlev  = count_populated_levels(vars_next);
        if (m_max_level >= 0) { nlev = std::min(nlev, m_max_level + 1); }
        int line_count = static_cast<int>(m_cell_boxes.size());
        int ncomp = static_cast<int>(m_sample_var_names.size());

        int vap_comp_index = -1;

        auto lookup_tau = [&] (int ilev, int stress_kind) -> amrex::MultiFab* {
            if (ilev >= static_cast<int>(sgs_stress_lev.size()) ||
                stress_kind >= static_cast<int>(sgs_stress_lev[ilev].size())) { return nullptr; }
            return sgs_stress_lev[ilev][stress_kind];
        };

        const bool height_indexed = m_by_coords && heights_from_columns();
        if (height_indexed) {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!node_z_lev.empty() && node_z_lev[0] != nullptr,
                "Line sampling by height needs the nodal heights of each level");
        }
        auto resample_plan = [&] (int iline, int ilev) -> const HeightSamplePlan& {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ilev < static_cast<int>(center_z_lev.size()) && center_z_lev[ilev] != nullptr,
                "Line sampling with sim.sample_line_interp needs the cell-center heights of each level");
            const amrex::MultiFab* z_node_heights = ilev < static_cast<int>(node_z_lev.size()) ? node_z_lev[ilev] : nullptr;
            return cachedHeightSamplePlan(iline, ilev, geom[ilev], geom[0], *center_z_lev[ilev], z_node_heights,
                                    level_ptr_or_null(open_fraction_by_level, ilev), level_ptr_or_null(ground_by_level, ilev), terrain_nd);
        };
        auto probe_cell_box = [&] (int iline, int ilev) -> amrex::Box {
            if (m_interp) {
                const HeightSamplePlan& plan = resample_plan(iline, ilev);
                return plan.holds ? plan.cols : amrex::Box();
            }
            if (height_indexed) {
                if (ilev >= static_cast<int>(node_z_lev.size()) || node_z_lev[ilev] == nullptr) { return amrex::Box(); }
                return cachedProbeCellBox(iline, ilev, geom[ilev], *node_z_lev[ilev],
                                          probe_terrain(iline, geom[0], terrain_nd));
            }
            return (m_by_coords) ? getIndexBox(m_real_boxes[iline], geom[ilev]) : m_cell_boxes[iline];
        };

        amrex::Vector<int> done(line_count, 0);
        for (int ilev(nlev-1); ilev>=0; --ilev) {
            amrex::Vector<int> lines;
            amrex::Vector<amrex::Box> boxes;
            for (int iline(0); iline<line_count; ++iline) {
                if (done[iline] != 0) { continue; }
                const amrex::Box bnd_bx = probe_cell_box(iline, ilev);
                if (bnd_bx.isEmpty()) { continue; }
                lines.push_back(iline);
                boxes.push_back(bnd_bx);
            }
            if (lines.empty()) { continue; }

            amrex::MultiFab mf_cc_velocity;
            auto ba = vars_next[ilev][Vars::cons].boxArray();
            auto dm = vars_next[ilev][Vars::cons].DistributionMap();
            mf_cc_velocity.define(ba, dm, AMREX_SPACEDIM, amrex::IntVect(1,1,1));
            average_face_to_cellcenter(mf_cc_velocity,0,
                                       amrex::Array<const amrex::MultiFab*,3>{&vars_next[ilev][Vars::xvel],
                                                                              &vars_next[ilev][Vars::yvel],
                                                                              &vars_next[ilev][Vars::zvel]});

            amrex::MultiFab center_data_mf;
            center_data_mf.define(ba, dm, ncomp, 1);

            int plot_comp_cursor = 0;
            int z_fixed_comp  = -1;
            int volfrac_comp = -1;

            if (m_cons_count > 0) {
                amrex::MultiFab::Copy(center_data_mf, vars_next[ilev][Vars::cons], 0, plot_comp_cursor, m_cons_count, 0);
                plot_comp_cursor += m_cons_count;
            }

            if (containerIncludes(m_sample_var_names, std::string("z"))) {
                amrex::MultiFab* z_cc_field = ilev < static_cast<int>(center_z_lev.size()) ? center_z_lev[ilev] : nullptr;
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(z_cc_field != nullptr,
                    "Line sampling of z needs the cell-center heights of each level");
                amrex::MultiFab::Copy(center_data_mf, *z_cc_field, 0, plot_comp_cursor, 1, 0);
                z_fixed_comp = plot_comp_cursor;
                plot_comp_cursor += 1;
            }

            const amrex::MultiFab* volfrac = ilev < static_cast<int>(open_fraction_by_level.size())
                ? open_fraction_by_level[ilev] : nullptr;
            if (containerIncludes(m_sample_var_names, std::string("volfrac"))) {
                if (volfrac != nullptr) {
                    amrex::MultiFab::Copy(center_data_mf, *volfrac, 0, plot_comp_cursor, 1, 0);
                } else {
                    center_data_mf.setVal(1.0, plot_comp_cursor, 1, 0);
                }
                volfrac_comp = plot_comp_cursor;
                plot_comp_cursor += 1;
            }

            if (containerIncludes(m_sample_var_names, "density")) {
                amrex::MultiFab::Copy(center_data_mf, vars_next[ilev][Vars::cons], ConsDensity_comp, plot_comp_cursor, 1, 0);
                plot_comp_cursor += 1;
            }

            if (containerIncludes(m_sample_var_names, "x_velocity")) {
                amrex::MultiFab::Copy(center_data_mf, mf_cc_velocity, 0, plot_comp_cursor, 1, 0);
                plot_comp_cursor += 1;
            }
            if (containerIncludes(m_sample_var_names, "y_velocity")) {
                amrex::MultiFab::Copy(center_data_mf, mf_cc_velocity, 1, plot_comp_cursor, 1, 0);
                plot_comp_cursor += 1;
            }
            if (containerIncludes(m_sample_var_names, "z_velocity")) {
                amrex::MultiFab::Copy(center_data_mf, mf_cc_velocity, 2, plot_comp_cursor, 1, 0);
                plot_comp_cursor += 1;
            }

            if (containerIncludes(m_sample_var_names, "magvel")) {
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
                for (amrex::MFIter mfi(center_data_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                    const amrex::Box& tbx = mfi.tilebox();
                    auto const& dfab = center_data_mf.array(mfi);
                    auto const& vfab = mf_cc_velocity.array(mfi);

                    amrex::ParallelFor(tbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                    {
                        dfab(i,j,k,plot_comp_cursor) = std::sqrt(vfab(i,j,k,0)*vfab(i,j,k,0)
                                                      + vfab(i,j,k,1)*vfab(i,j,k,1)
                                                      + vfab(i,j,k,2)*vfab(i,j,k,2)) ;
                    });
                }
                plot_comp_cursor += 1;
            }

            if (containerIncludes(m_sample_var_names, "pottemp")) {
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
                for (amrex::MFIter mfi(center_data_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                    const amrex::Box& tbx = mfi.tilebox();
                    auto const& dfab = center_data_mf.array(mfi);
                    auto const& cfab = vars_next[ilev][Vars::cons].array(mfi);

                    amrex::ParallelFor(tbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                    {
                        dfab(i,j,k,plot_comp_cursor) = cfab(i,j,k,RhoPotTemp_comp) / cfab(i,j,k,ConsDensity_comp);
                    });
                }
                plot_comp_cursor += 1;
            }

            if (containerIncludes(m_sample_var_names, "qv")) {
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(vars_next[ilev][Vars::cons].nComp() > RhoMoist1_comp,
                    "qv sampling requested but humidity_in components not present in state");
                if (vap_comp_index >= 0) AMREX_ALWAYS_ASSERT(vap_comp_index == plot_comp_cursor);
                vap_comp_index = plot_comp_cursor;
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
                for (amrex::MFIter mfi(center_data_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                    const amrex::Box& tbx = mfi.tilebox();
                    auto const& dfab = center_data_mf.array(mfi);
                    auto const& cfab = vars_next[ilev][Vars::cons].array(mfi);

                    amrex::ParallelFor(tbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                    {
                        dfab(i,j,k,plot_comp_cursor) = cfab(i,j,k,RhoMoist1_comp) / cfab(i,j,k,ConsDensity_comp);
                    });
                }
                plot_comp_cursor += 1;
            }
            if (containerIncludes(m_sample_var_names, "qc")) {
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(vars_next[ilev][Vars::cons].nComp() > RhoMoist2_comp,
                    "qc sampling requested but humidity_in components not present in state");
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
                for (amrex::MFIter mfi(center_data_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                    const amrex::Box& tbx = mfi.tilebox();
                    auto const& dfab = center_data_mf.array(mfi);
                    auto const& cfab = vars_next[ilev][Vars::cons].array(mfi);

                    amrex::ParallelFor(tbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                    {
                        dfab(i,j,k,plot_comp_cursor) = cfab(i,j,k,RhoMoist2_comp) / cfab(i,j,k,ConsDensity_comp);
                    });
                }
                plot_comp_cursor += 1;
            }

            if (containerIncludes(m_sample_var_names, "pressure")) {
                if (vars_next[ilev][Vars::cons].nComp() > RhoMoist1_comp) {
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
                    for (amrex::MFIter mfi(center_data_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                        const amrex::Box& tbx = mfi.tilebox();
                        auto const& dfab = center_data_mf.array(mfi);
                        auto const& cfab = vars_next[ilev][Vars::cons].array(mfi);

                        amrex::ParallelFor(tbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                        {
                            amrex::Real vap_sample_val = (vap_comp_index >= 0) ? dfab(i,j,k,vap_comp_index)
                                                                 : cfab(i,j,k,RhoMoist1_comp) / cfab(i,j,k,ConsDensity_comp);
                            dfab(i,j,k,plot_comp_cursor) = getPressureFromRhoTheta(cfab(i,j,k,RhoPotTemp_comp), vap_sample_val);
                        });
                    }
                } else {
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
                    for (amrex::MFIter mfi(center_data_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                        const amrex::Box& tbx = mfi.tilebox();
                        auto const& dfab = center_data_mf.array(mfi);
                        auto const& cfab = vars_next[ilev][Vars::cons].array(mfi);

                        amrex::ParallelFor(tbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                        {
                            dfab(i,j,k,plot_comp_cursor) = getPressureFromRhoTheta(cfab(i,j,k,RhoPotTemp_comp));
                        });
                    }
                }
                plot_comp_cursor += 1;
            }

            if (containerIncludes(m_sample_var_names, "sgs_tke")) {
                const bool tke_ready =
                    ilev < static_cast<int>(has_prognostic_tke.size()) &&
                    has_prognostic_tke[ilev] != 0;
                if (!tke_ready) {
                    center_data_mf.setVal(amrex::Real(0.0), plot_comp_cursor, 1, 0);
                } else {
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
                for (amrex::MFIter mfi(center_data_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                    const amrex::Box& tbx = mfi.tilebox();
                    const auto& out = center_data_mf.array(mfi);
                    const auto& state = vars_next[ilev][Vars::cons].const_array(mfi);
                    amrex::ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                        out(i,j,k,plot_comp_cursor) = state(i,j,k,RhoTurbEnergy_comp) / state(i,j,k,ConsDensity_comp);
                        });
                    }
                }
                plot_comp_cursor += 1;
            }

            auto fill_tau_component = [&] (const char* name, int stress_kind,
                                   amrex::IntVect const& e1, amrex::IntVect const& e2) {
                if (!containerIncludes(m_sample_var_names, std::string(name))) { return; }
                amrex::MultiFab* tau = lookup_tau(ilev, stress_kind);
                if (tau != nullptr) {
                    const bool is_unstaggered = (e1 == amrex::IntVect(0));
                    const int comp = plot_comp_cursor;
                    const int ax = e1[0], ay = e1[1], az = e1[2];
                    const int bx = e2[0], by = e2[1], bz = e2[2];
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
                    for (amrex::MFIter mfi(center_data_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                        const amrex::Box& tbx = mfi.tilebox();
                        const auto& out = center_data_mf.array(mfi);
                        const auto& t = tau->const_array(mfi);
                        amrex::ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                            out(i,j,k,comp) = is_unstaggered ? t(i,j,k) : amrex::Real(0.25) *
                                (t(i,j,k) + t(i+ax,j+ay,k+az) +
                                 t(i+bx,j+by,k+bz) + t(i+ax+bx,j+ay+by,k+az+bz));
                        });
                    }
                } else {
                    center_data_mf.setVal(0.0, plot_comp_cursor, 1, 0);
                }
                plot_comp_cursor += 1;
            };
            const amrex::IntVect ex(1,0,0), ey(0,1,0), ez(0,0,1), e0(0);
            fill_tau_component("sgs_tau11", StressIndex::stress_xx, e0, e0);
            fill_tau_component("sgs_tau12", StressIndex::shear_stress_12, ex, ey);
            fill_tau_component("sgs_tau13", StressIndex::stress13_mf, ex, ez);
            fill_tau_component("sgs_tau22", StressIndex::stress_yy, e0, e0);
            fill_tau_component("sgs_tau23", StressIndex::stress23_mf, ey, ez);
            fill_tau_component("sgs_tau33", StressIndex::stress_zz, e0, e0);

            if (containerIncludes(m_sample_var_names, "sgs_hfx3")) {
                amrex::MultiFab* heat_flux_zface = ilev < static_cast<int>(heatflux_lev.size())
                    ? heatflux_lev[ilev] : nullptr;
                if (heat_flux_zface != nullptr) {
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
                    for (amrex::MFIter mfi(center_data_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                        const amrex::Box& tbx = mfi.tilebox();
                        const auto& out = center_data_mf.array(mfi);
                        const auto& hfx = heat_flux_zface->const_array(mfi);
                        amrex::ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                            out(i,j,k,plot_comp_cursor) = amrex::Real(0.5) * (hfx(i,j,k) + hfx(i,j,k+1));
                        });
                    }
                } else {
                    center_data_mf.setVal(0.0, plot_comp_cursor, 1, 0);
                }
                plot_comp_cursor += 1;
            }

            if (volfrac != nullptr) {
                const amrex::Real covered_value = m_masked_fill;
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
                for (amrex::MFIter mfi(center_data_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                    const amrex::Box& tbx = mfi.tilebox();
                    const auto& out = center_data_mf.array(mfi);
                    const auto& vf  = volfrac->const_array(mfi);
                    amrex::ParallelFor(tbx, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept {
                        if (vf(i,j,k) == amrex::Real(0.0) && n != z_fixed_comp && n != volfrac_comp) {
                            out(i,j,k,n) = covered_value;
                        }
                    });
                }
            }

            for (int n(0); n<static_cast<int>(lines.size()); ++n) {
                const int iline = lines[n];
                const amrex::Box& bnd_bx = boxes[n];
                m_lev[iline] = ilev;
                if (m_interp) {
                    m_probe_mfs[iline] = resample_probe_data(iline, resample_plan(iline, ilev), center_data_mf, z_fixed_comp, volfrac_comp);
                    done[iline] = 1;
                    continue;
                }
                m_probe_mfs[iline] = get_line_data(center_data_mf, m_dir[iline], bnd_bx.smallEnd(), bnd_bx);

                if (bnd_bx == m_probe_mfs[iline].boxArray().minimalBox()) { done[iline] = 1; }
            }
        }

        if (m_by_coords) {
            for (int iline(0); iline<line_count; ++iline) {
                m_cell_boxes[iline] = m_probe_mfs[iline].boxArray().minimalBox();
            }
        }
    }

    void
    dump_probe_data (amrex::Vector<double>& time,
                       amrex::Vector<int>& level_steps,
                       amrex::Vector<amrex::IntVect>& ref_ratio,
                       amrex::Vector<amrex::Geometry>& geom)
    {
        if (m_log_output) {
            write_probe_log(time);
        } else if (m_text_output) {
            write_probe_ascii(time);
        } else {
            write_probe_plotfile(time, level_steps, ref_ratio, geom);
        }
    }

    void
    write_probe_log (amrex::Vector<double>& time)
    {
        constexpr int data_field_width = 14;
        constexpr int data_field_precision = 6;

        int line_count = static_cast<int>(m_probe_mfs.size());
        int nvar  = static_cast<int>(m_sample_var_names.size());
        for (int iline(0); iline<line_count; ++iline) {
            int dir = m_dir[iline];
            double m_time = time[m_lev[iline]];
            amrex::Box m_domain_box = m_cell_boxes[iline];

            amrex::Vector<amrex::Gpu::HostVector<amrex::Real>> var_columns(nvar);
            for (int ivar(0); ivar<nvar; ++ivar) {
                var_columns[ivar] = sumToLine(m_probe_mfs[iline], ivar, 1, m_domain_box, dir);
            }

            if (amrex::ParallelDescriptor::IOProcessor()) {
                std::ostream& fs = *m_log_streams[iline];
                if (fs.good()) {
                    fs << std::setw(data_field_width) << std::setprecision(data_field_precision) << m_time;
                    for (const auto& vec : var_columns) {
                        for (const auto& val : vec) {
                            fs << std::setw(data_field_width) << std::setprecision(data_field_precision) << val;
                        }
                    }
                    fs << std::endl;
                }
            }
        }
    }

    void
    write_probe_ascii (amrex::Vector<double>& time)
    {
        constexpr int data_field_width = 14;
        constexpr int data_field_precision = 6;
        constexpr int time_fmt_digits = 13;

        open_value_streams();

        int line_count = static_cast<int>(m_probe_mfs.size());
        int nvar  = static_cast<int>(m_sample_var_names.size());
        for (int iline(0); iline<line_count; ++iline) {
            int dir = m_dir[iline];
            int lev = m_lev[iline];
            double m_time = time[lev];
            amrex::Box m_domain_box   = m_cell_boxes[iline];

            for (int ivar(0); ivar<nvar; ++ivar) {
                amrex::Gpu::HostVector<amrex::Real> vec = sumToLine(m_probe_mfs[iline], ivar, 1, m_domain_box, dir);

                if (amrex::ParallelDescriptor::IOProcessor()) {
                    int ifile = iline*nvar + ivar;
                    std::ostream& fs = *m_value_streams[ifile];
                    fs << std::setw(data_field_width) << std::setprecision(time_fmt_digits) << m_time
                       << std::setw(data_field_width) << std::setprecision(data_field_precision);
                    for (const auto& val : vec) {
                        fs << " " << val;
                    }
                    fs << std::endl;
                }
            }
        }
    }

    void
    write_probe_plotfile (amrex::Vector<double>& time,
                         amrex::Vector<int>& level_steps,
                         amrex::Vector<amrex::IntVect>& ref_ratio,
                         amrex::Vector<amrex::Geometry>& geom)
    {
        int line_count = static_cast<int>(m_probe_mfs.size());
        for (int iline(0); iline<line_count; ++iline) {
            int dir = m_dir[iline];
            int lev = m_lev[iline];
            double m_time = time[lev];
            amrex::Vector<int> m_level_steps = {level_steps[lev]};
            amrex::Vector<amrex::IntVect> m_ref_ratio  = {ref_ratio[lev]};

            auto plo = geom[lev].ProbLo();
            auto dx  = geom[lev].CellSize();
            amrex::Vector<amrex::Geometry> m_geom; m_geom.resize(1);
            amrex::Vector<int> is_per(AMREX_SPACEDIM,0);
            amrex::Box m_domain_box = m_cell_boxes[iline];
            amrex::RealBox m_plot_box;
            for (int d(0); d<AMREX_SPACEDIM; ++d) {
                amrex::Real offset = (d==dir) ? 0 : half_value;
                amrex::Real lo = plo[d] + ( m_domain_box.smallEnd(d) - offset ) * dx[d];
                amrex::Real hi = plo[d] + ( m_domain_box.bigEnd(d)   + offset ) * dx[d];

                m_plot_box.setLo(d,lo);
                m_plot_box.setHi(d,hi);

                is_per[d] = geom[lev].isPeriodic(d);
            }
            if (m_interp) {
                const amrex::Vector<amrex::Real> h = resample_heights(iline);
                const int nh = static_cast<int>(h.size());
                const amrex::Real dh = (nh > 1) ? (h[nh-1] - h[0]) / amrex::Real(nh - 1) : dx[2];
                m_plot_box.setLo(2, h[0] - half_value * dh);
                m_plot_box.setHi(2, h[nh-1] + half_value * dh);
                is_per[2] = 0;
            }
            m_geom[0].define(m_domain_box, &m_plot_box, geom[lev].Coord(), is_per.data());

            std::string probe_plot_base = m_name[iline];
            probe_plot_base += "_step_";
            std::string plotfilename = amrex::Concatenate(probe_plot_base, m_level_steps[0], 5);

            amrex::Vector<const amrex::MultiFab*> mf = {&(m_probe_mfs[iline])};

            WriteMultiLevelPlotfile(plotfilename, 1, mf,
                                    m_sample_var_names, m_geom, static_cast<amrex::Real>(m_time),
                                    m_level_steps, m_ref_ratio);
        }
    }

    amrex::Vector<int> m_dir;
    amrex::Vector<int> m_lev;
    amrex::Vector<amrex::Box> m_cell_boxes;
    amrex::Vector<amrex::RealBox> m_real_boxes;
    amrex::Vector<amrex::MultiFab> m_probe_mfs;
    amrex::Vector<std::string> m_name;

    bool m_by_coords{false};
    bool m_geo_input{false};
    amrex::Vector<amrex::Real> m_geo_corner_lo, m_geo_corner_hi;
    bool m_text_output{false};
    bool m_log_output{false};
    bool m_above_terrain{false};
    bool m_interp{false};
    amrex::Vector<int> m_pt_count;
    amrex::Real m_masked_fill{read_masked_fill()};
    int  m_max_level{-1};
    int  m_cons_count{-1};
    amrex::Vector<std::string> m_sample_var_names {"magvel","pottemp"};
    amrex::Vector<std::unique_ptr<std::fstream> > m_value_streams;
    amrex::Vector<std::unique_ptr<std::fstream> > m_log_streams;

    amrex::Vector<amrex::Real> m_terrain;
    amrex::Vector<amrex::Vector<amrex::Box>> m_cell_box_cache;
    amrex::Vector<amrex::Vector<int>> m_cell_box_cache_filled;
    amrex::Vector<amrex::BoxArray> m_cell_box_cache_ba;
    amrex::Vector<amrex::BoxArray> m_center_z_ba;
    amrex::Vector<amrex::Vector<HeightSamplePlan>> m_height_sample_plans;
};


struct PlaneProbeSet
{
    PlaneProbeSet ()
    {
        amrex::ParmParse pp("sim");

        int lo_plane_count  = pp.countval("sample_plane_lo") / AMREX_SPACEDIM;
        int hi_plane_count  = pp.countval("sample_plane_hi") / AMREX_SPACEDIM;
        int dir_plane_count = pp.countval("sample_plane_dir");
        AMREX_ALWAYS_ASSERT( (lo_plane_count==hi_plane_count ) &&
                             (lo_plane_count==dir_plane_count) );

        if (lo_plane_count > 0) {
            amrex::Vector<amrex::Real> plane_lower_coords; plane_lower_coords.resize(lo_plane_count*AMREX_SPACEDIM);
            amrex::Vector<amrex::Vector<amrex::Real>> lo_vecs;
            pp.queryarr("sample_plane_lo",plane_lower_coords,0,lo_plane_count*AMREX_SPACEDIM);
            for (int i(0); i < lo_plane_count; i++) {
                amrex::Vector<amrex::Real> rv = {plane_lower_coords[AMREX_SPACEDIM*i+0],
                                                 plane_lower_coords[AMREX_SPACEDIM*i+1],
                                                 plane_lower_coords[AMREX_SPACEDIM*i+2]};
                lo_vecs.push_back(rv);
            }

            amrex::Vector<amrex::Real> plane_upper_coords; plane_upper_coords.resize(hi_plane_count*AMREX_SPACEDIM);
            amrex::Vector<amrex::Vector<amrex::Real>> hi_vecs;
            pp.queryarr("sample_plane_hi",plane_upper_coords,0,hi_plane_count*AMREX_SPACEDIM);
            for (int i(0); i < hi_plane_count; i++) {
                amrex::Vector<amrex::Real> rv = {plane_upper_coords[AMREX_SPACEDIM*i+0],
                                                 plane_upper_coords[AMREX_SPACEDIM*i+1],
                                                 plane_upper_coords[AMREX_SPACEDIM*i+2]};
                hi_vecs.push_back(rv);
            }

            m_real_boxes.resize(lo_plane_count);
            for (int i(0); i < hi_plane_count; i++){
                amrex::RealBox rbx(lo_vecs[i].data(),hi_vecs[i].data());
                m_real_boxes[i] = rbx;
            }

            m_dir.resize(dir_plane_count);
            pp.queryarr("sample_plane_dir",m_dir,0,dir_plane_count);

            std::string plot_file_prefix = "plt_plane_";
            m_name.resize(lo_plane_count);
            int name_count = pp.countval("sample_plane_name");
            if (name_count > 0) {
                AMREX_ALWAYS_ASSERT( name_count==lo_plane_count );
                pp.queryarr("sample_plane_name",m_name,0,name_count);
            } else {
                for (int plane_ordinal(0); plane_ordinal<lo_plane_count; ++plane_ordinal) {
                    m_name[plane_ordinal] = amrex::Concatenate(plot_file_prefix, plane_ordinal , 5);
                }
            }

            pp.queryAdd("plane_sampling_max_level", m_max_level);

            m_plane_mfs.resize(lo_plane_count);

            if (pp.countval("plane_sampling_vars") > 0) {
                m_sample_var_names.clear();
                amrex::Vector<std::string> wanted_var_names;
                pp.queryarr("plane_sampling_vars",wanted_var_names);
                amrex::Print() << "Selected plane sampling vars :";
                if (containerIncludes(wanted_var_names, "density")) {
                    m_sample_var_names.push_back("density");
                    amrex::Print() << " " << "density";
                }
                if (containerIncludes(wanted_var_names, "x_velocity")) {
                    m_sample_var_names.push_back("x_velocity");
                    amrex::Print() << " " << "x_velocity";
                }
                if (containerIncludes(wanted_var_names, "y_velocity")) {
                    m_sample_var_names.push_back("y_velocity");
                    amrex::Print() << " " << "y_velocity";
                }
                if (containerIncludes(wanted_var_names, "z_velocity")) {
                    m_sample_var_names.push_back("z_velocity");
                    amrex::Print() << " " << "z_velocity";
                }
                if (containerIncludes(wanted_var_names, "magvel")) {
                    m_sample_var_names.push_back("magvel");
                    amrex::Print() << " " << "magvel";
                }
                if (containerIncludes(wanted_var_names, "pottemp")) {
                    m_sample_var_names.push_back("pottemp");
                    amrex::Print() << " " << "pottemp";
                }
                if (containerIncludes(wanted_var_names, "qv")) {
                    m_sample_var_names.push_back("qv");
                    amrex::Print() << " " << "qv";
                }
                if (containerIncludes(wanted_var_names, "qc")) {
                    m_sample_var_names.push_back("qc");
                    amrex::Print() << " " << "qc";
                }
                if (containerIncludes(wanted_var_names, "pressure")) {
                    m_sample_var_names.push_back("pressure");
                    amrex::Print() << " " << "pressure";
                }
                if (containerIncludes(wanted_var_names, "z_phys_mf") ||
                    containerIncludes(wanted_var_names, "z")) {
                    m_sample_var_names.push_back("z_phys_mf");
                    amrex::Print() << " " << "z_phys_mf";
                }
                if (containerIncludes(wanted_var_names, "volfrac")) {
                    m_sample_var_names.push_back("volfrac");
                    amrex::Print() << " " << "volfrac";
                }
                amrex::Print() << std::endl;
            }

            if (SolverSettings::grid_kind != MeshType::UniformSpacing &&
                !containerIncludes(m_sample_var_names, "z_phys_mf")) {
                auto it = std::find(m_sample_var_names.begin(), m_sample_var_names.end(), "volfrac");
                m_sample_var_names.insert(it, "z_phys_mf");
            }
        }
    }

    amrex::Box
    getIndexBox (const amrex::RealBox& real_box,
                 const amrex::Geometry& geom) {
        amrex::IntVect slice_lo, slice_hi;

        AMREX_D_TERM(slice_lo[0]=static_cast<int>(std::floor((real_box.lo(0) - geom.ProbLo(0))/geom.CellSize(0)));,
                     slice_lo[1]=static_cast<int>(std::floor((real_box.lo(1) - geom.ProbLo(1))/geom.CellSize(1)));,
                     slice_lo[2]=static_cast<int>(std::floor((real_box.lo(2) - geom.ProbLo(2))/geom.CellSize(2))););

        AMREX_D_TERM(slice_hi[0]=static_cast<int>(std::floor((real_box.hi(0) - geom.ProbLo(0))/geom.CellSize(0)));,
                     slice_hi[1]=static_cast<int>(std::floor((real_box.hi(1) - geom.ProbLo(1))/geom.CellSize(1)));,
                     slice_hi[2]=static_cast<int>(std::floor((real_box.hi(2) - geom.ProbLo(2))/geom.CellSize(2))););

        return amrex::Box(slice_lo, slice_hi) & geom.Domain();
    }

    void
    get_probe_data (amrex::Vector<amrex::Geometry>& geom,
                     amrex::Vector<amrex::Vector<amrex::MultiFab>>& vars_next,
                     const amrex::Vector<std::unique_ptr<amrex::MultiFab>>& z_phys_center,
                     const amrex::Vector<const amrex::MultiFab*>& open_fraction_by_level = {})
    {
        int nlev   = count_populated_levels(vars_next);
        int n_sample_planes = static_cast<int>(m_real_boxes.size());
        int ncomp  = static_cast<int>(m_sample_var_names.size());
        bool interpolate = true;

        int vap_comp_index = -1;

        for (int plane_ordinal(0); plane_ordinal<n_sample_planes; ++plane_ordinal) {
            int dir = m_dir[plane_ordinal];
            amrex::RealBox bnd_rbx  = m_real_boxes[plane_ordinal];
            amrex::Real point = bnd_rbx.lo(dir);

            int top_index_cap = (m_max_level >= 0 && m_max_level < nlev-1) ? m_max_level : nlev-1;
            m_plane_mfs[plane_ordinal].clear();

            for (int ilev(0); ilev<=top_index_cap; ++ilev) {

                {
                    amrex::Box plane_cell_box = getIndexBox(bnd_rbx, geom[ilev]);
                    int k_l = static_cast<int>(std::floor((point - geom[ilev].ProbLo(dir))
                                                          / geom[ilev].CellSize(dir)));
                    plane_cell_box.setSmall(dir, k_l); plane_cell_box.setBig(dir, k_l);
                    if (!vars_next[ilev][Vars::cons].boxArray().intersects(plane_cell_box)) { break; }
                }

                amrex::MultiFab mf_cc_velocity;
                auto ba = vars_next[ilev][Vars::cons].boxArray();
                auto dm = vars_next[ilev][Vars::cons].DistributionMap();
                mf_cc_velocity.define(ba, dm, AMREX_SPACEDIM, amrex::IntVect(1,1,1));
                average_face_to_cellcenter(mf_cc_velocity,0,
                                           amrex::Array<const amrex::MultiFab*,3>{&vars_next[ilev][Vars::xvel],
                                                                                  &vars_next[ilev][Vars::yvel],
                                                                                  &vars_next[ilev][Vars::zvel]});

                amrex::MultiFab center_data_mf;
                center_data_mf.define(ba, dm, ncomp+1, 1);

                int plot_comp_cursor = 0;

                if (containerIncludes(m_sample_var_names, "density")) {
                    amrex::MultiFab::Copy(center_data_mf, vars_next[ilev][Vars::cons], ConsDensity_comp, plot_comp_cursor, 1, 0);
                    plot_comp_cursor += 1;
                }

                if (containerIncludes(m_sample_var_names, "x_velocity")) {
                    amrex::MultiFab::Copy(center_data_mf, mf_cc_velocity, 0, plot_comp_cursor, 1, 0);
                    plot_comp_cursor += 1;
                }
                if (containerIncludes(m_sample_var_names, "y_velocity")) {
                    amrex::MultiFab::Copy(center_data_mf, mf_cc_velocity, 1, plot_comp_cursor, 1, 0);
                    plot_comp_cursor += 1;
                }
                if (containerIncludes(m_sample_var_names, "z_velocity")) {
                    amrex::MultiFab::Copy(center_data_mf, mf_cc_velocity, 2, plot_comp_cursor, 1, 0);
                    plot_comp_cursor += 1;
                }

                if (containerIncludes(m_sample_var_names, "magvel")) {
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
                    for (amrex::MFIter mfi(center_data_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                        const amrex::Box& tbx = mfi.tilebox();
                        auto const& dfab = center_data_mf.array(mfi);
                        auto const& vfab = mf_cc_velocity.array(mfi);

                        amrex::ParallelFor(tbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                        {
                            dfab(i,j,k,plot_comp_cursor) = std::sqrt(vfab(i,j,k,0)*vfab(i,j,k,0)
                                                           + vfab(i,j,k,1)*vfab(i,j,k,1)
                                                           + vfab(i,j,k,2)*vfab(i,j,k,2));
                        });
                    }
                    plot_comp_cursor += 1;
                }

                if (containerIncludes(m_sample_var_names, "pottemp")) {
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
                    for (amrex::MFIter mfi(center_data_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                        const amrex::Box& tbx = mfi.tilebox();
                        auto const& dfab = center_data_mf.array(mfi);
                        auto const& cfab = vars_next[ilev][Vars::cons].array(mfi);

                        amrex::ParallelFor(tbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                        {
                            dfab(i,j,k,plot_comp_cursor) = cfab(i,j,k,RhoPotTemp_comp) / cfab(i,j,k,ConsDensity_comp);
                        });
                    }
                    plot_comp_cursor += 1;
                }

                if (containerIncludes(m_sample_var_names, "qv")) {
                    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(vars_next[ilev][Vars::cons].nComp() > RhoMoist1_comp,
                        "qv sampling requested but humidity_in components not present in state");
                    if (vap_comp_index >= 0) AMREX_ALWAYS_ASSERT(vap_comp_index == plot_comp_cursor);
                    vap_comp_index = plot_comp_cursor;
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
                    for (amrex::MFIter mfi(center_data_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                        const amrex::Box& tbx = mfi.tilebox();
                        auto const& dfab = center_data_mf.array(mfi);
                        auto const& cfab = vars_next[ilev][Vars::cons].array(mfi);

                        amrex::ParallelFor(tbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                        {
                            dfab(i,j,k,plot_comp_cursor) = cfab(i,j,k,RhoMoist1_comp) / cfab(i,j,k,ConsDensity_comp);
                        });
                    }
                    plot_comp_cursor += 1;
                }
                if (containerIncludes(m_sample_var_names, "qc")) {
                    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(vars_next[ilev][Vars::cons].nComp() > RhoMoist2_comp,
                        "qc sampling requested but humidity_in components not present in state");
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
                    for (amrex::MFIter mfi(center_data_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                        const amrex::Box& tbx = mfi.tilebox();
                        auto const& dfab = center_data_mf.array(mfi);
                        auto const& cfab = vars_next[ilev][Vars::cons].array(mfi);

                        amrex::ParallelFor(tbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                        {
                            dfab(i,j,k,plot_comp_cursor) = cfab(i,j,k,RhoMoist2_comp) / cfab(i,j,k,ConsDensity_comp);
                        });
                    }
                    plot_comp_cursor += 1;
                }

                if (containerIncludes(m_sample_var_names, "pressure")) {
                    if (vars_next[ilev][Vars::cons].nComp() > RhoMoist1_comp) {
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
                        for (amrex::MFIter mfi(center_data_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                            const amrex::Box& tbx = mfi.tilebox();
                            auto const& dfab = center_data_mf.array(mfi);
                            auto const& cfab = vars_next[ilev][Vars::cons].array(mfi);

                            amrex::ParallelFor(tbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                            {
                                amrex::Real vap_sample_val = (vap_comp_index >= 0) ? dfab(i,j,k,vap_comp_index)
                                                                     : cfab(i,j,k,RhoMoist1_comp) / cfab(i,j,k,ConsDensity_comp);
                                dfab(i,j,k,plot_comp_cursor) = getPressureFromRhoTheta(cfab(i,j,k,RhoPotTemp_comp), vap_sample_val);
                            });
                        }
                    } else {
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
                        for (amrex::MFIter mfi(center_data_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                            const amrex::Box& tbx = mfi.tilebox();
                            auto const& dfab = center_data_mf.array(mfi);
                            auto const& cfab = vars_next[ilev][Vars::cons].array(mfi);

                            amrex::ParallelFor(tbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                            {
                                dfab(i,j,k,plot_comp_cursor) = getPressureFromRhoTheta(cfab(i,j,k,RhoPotTemp_comp));
                            });
                        }
                    }
                    plot_comp_cursor += 1;
                }

                int z_fixed_comp = -1;
                if (containerIncludes(m_sample_var_names, "z_phys_mf")) {
                    amrex::MultiFab::Copy(center_data_mf, *z_phys_center[ilev], 0, plot_comp_cursor, 1, 0);
                    z_fixed_comp = plot_comp_cursor;
                    plot_comp_cursor += 1;
                }

                const amrex::MultiFab* volfrac = ilev < static_cast<int>(open_fraction_by_level.size())
                    ? open_fraction_by_level[ilev] : nullptr;
                int volfrac_comp = -1;
                if (containerIncludes(m_sample_var_names, "volfrac")) {
                    if (volfrac != nullptr) {
                        amrex::MultiFab::Copy(center_data_mf, *volfrac, 0, plot_comp_cursor, 1, 1);
                    } else {
                        center_data_mf.setVal(1.0, plot_comp_cursor, 1, 1);
                    }
                    volfrac_comp = plot_comp_cursor;
                    plot_comp_cursor += 1;
                }
                if (volfrac != nullptr) {
                    const int coverage_comp = ncomp;
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
                    for (amrex::MFIter mfi(center_data_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                        const amrex::Box& gbx = mfi.growntilebox(1);
                        const auto& out = center_data_mf.array(mfi);
                        const auto& vf  = volfrac->const_array(mfi);
                        amrex::ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                            out(i,j,k,coverage_comp) = (vf(i,j,k) == amrex::Real(0.0)) ? amrex::Real(1.0)
                                                                                  : amrex::Real(0.0);
                        });
                    }
                } else {
                    center_data_mf.setVal(0.0, ncomp, 1, 1);
                }

                {
                    const int fdir = dir;
                    for (amrex::MFIter mfi(center_data_mf); mfi.isValid(); ++mfi) {
                        const amrex::Box& vbx = mfi.validbox();
                        const int vlo = vbx.smallEnd(fdir);
                        const int vhi = vbx.bigEnd(fdir);
                        auto const& dfab = center_data_mf.array(mfi);
                        amrex::ParallelFor(amrex::grow(vbx, fdir, 1), ncomp+1,
                        [=] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept
                        {
                            amrex::IntVect iv(i,j,k);
                            if (iv[fdir] < vlo || iv[fdir] > vhi) {
                                iv[fdir] = amrex::min(amrex::max(iv[fdir], vlo), vhi);
                                dfab(i,j,k,n) = dfab(iv,n);
                            }
                        });
                    }
                    center_data_mf.FillBoundary(geom[ilev].periodicity());
                }

                auto slice = get_slice_data(dir, point, center_data_mf, geom[ilev],
                                            0, ncomp+1, interpolate, bnd_rbx);

                if (!slice || slice->boxArray().size() == 0) { break; }

                const int lev_ratio    = 1 << ilev;
                const int slice_index = slice->boxArray().minimalBox().smallEnd(dir);
                const int level_dir   = dir;
                const amrex::Real covered_value = m_masked_fill;

                amrex::BoxList bl;
                const amrex::BoxArray& slice_ba = slice->boxArray();
                for (int ib(0); ib<static_cast<int>(slice_ba.size()); ++ib) {
                    amrex::Box b = slice_ba[ib];
                    b.setSmall(dir, 0);
                    b.setBig(dir, lev_ratio - 1);
                    bl.push_back(b);
                }
                amrex::BoxArray subregion_ba(std::move(bl));
                auto slice_mf = std::make_unique<amrex::MultiFab>(subregion_ba, slice->DistributionMap(),
                                                                ncomp, 0);

                for (amrex::MFIter mfi(*slice_mf); mfi.isValid(); ++mfi) {
                    const amrex::Box& obx = mfi.validbox();
                    auto const& ofab = slice_mf->array(mfi);
                    auto const& sfab = slice->array(mfi);
                    amrex::ParallelFor(obx, ncomp, [=] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept
                    {
                        int si = i, sj = j, sk = k;
                        if      (level_dir == 0) { si = slice_index; }
                        else if (level_dir == 1) { sj = slice_index; }
                        else                 { sk = slice_index; }
                        ofab(i,j,k,n) = (sfab(si,sj,sk,ncomp) > amrex::Real(0.0) &&
                                         n != volfrac_comp && n != z_fixed_comp)
                                      ? covered_value : sfab(si,sj,sk,n);
                    });
                }

                m_plane_mfs[plane_ordinal].push_back(std::move(slice_mf));

            }
        }
    }

    void
    dump_probe_data (amrex::Vector<double>& time,
                       amrex::Vector<int>& level_steps,
                       amrex::Vector<amrex::IntVect>& ref_ratio,
                       amrex::Vector<amrex::Geometry>& geom)
    {
        amrex::ignore_unused(ref_ratio);
        int n_sample_planes = m_plane_mfs.size();
        for (int plane_ordinal(0); plane_ordinal<n_sample_planes; ++plane_ordinal) {
            int plane_lev_count = static_cast<int>(m_plane_mfs[plane_ordinal].size());
            if (plane_lev_count == 0) { continue; }

            int dir = m_dir[plane_ordinal];
            amrex::RealBox bnd_rbx = m_real_boxes[plane_ordinal];
            amrex::Real point = bnd_rbx.lo(dir);

            amrex::Real dx0 = geom[0].CellSize(dir);
            amrex::RealBox slab_real_box = bnd_rbx;
            slab_real_box.setLo(dir, point - half_value*dx0);
            slab_real_box.setHi(dir, point + half_value*dx0);

            amrex::Vector<int> is_per(AMREX_SPACEDIM,0);
            for (int d(0); d<AMREX_SPACEDIM; ++d) { is_per[d] = geom[0].isPeriodic(d); }

            amrex::Box B0 = getIndexBox(bnd_rbx, geom[0]);

            amrex::Vector<const amrex::MultiFab*> mf(plane_lev_count);
            amrex::Vector<amrex::Geometry>        m_geom(plane_lev_count);
            amrex::Vector<int>                    m_level_steps(plane_lev_count);
            amrex::Vector<amrex::IntVect>         m_ref_ratio(plane_lev_count-1, amrex::IntVect(2));

            for (int l(0); l<plane_lev_count; ++l) {
                const int lev_ratio = 1 << l;

                for (int d(0); d<AMREX_SPACEDIM; ++d) {
                    amrex::Real ratio = geom[0].CellSize(d) / geom[l].CellSize(d);
                    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                        std::abs(ratio - static_cast<amrex::Real>(lev_ratio)) < amrex::Real(1.e-6) * lev_ratio,
                        "PlaneProbeSet multi-level output requires factor-2 isotropic refinement (amr.ref_ratio = 2 2 2)");
                }

                amrex::Box level_plane_box = amrex::refine(B0, lev_ratio);
                level_plane_box.setSmall(dir, 0);
                level_plane_box.setBig(dir, lev_ratio - 1);

                mf[l] = m_plane_mfs[plane_ordinal][l].get();
                m_geom[l].define(level_plane_box, &slab_real_box, geom[l].Coord(), is_per.data());
                m_level_steps[l] = level_steps[l];
                AMREX_ASSERT(level_plane_box.contains(mf[l]->boxArray().minimalBox()));
            }

            std::string plane_plot_base = m_name[plane_ordinal];
            plane_plot_base += "_step_";
            std::string plotfilename = amrex::Concatenate(plane_plot_base, m_level_steps[0], 5);

            WriteMultiLevelPlotfile(plotfilename, plane_lev_count, mf,
                                    m_sample_var_names, m_geom, static_cast<amrex::Real>(time[0]),
                                    m_level_steps, m_ref_ratio);
        }
    }

    int m_max_level = -1;
    amrex::Vector<int> m_dir;
    amrex::Vector<amrex::RealBox> m_real_boxes;
    amrex::Vector<amrex::Vector<std::unique_ptr<amrex::MultiFab>>> m_plane_mfs;
    amrex::Vector<std::string> m_name;

    amrex::Vector<std::string> m_sample_var_names {"magvel","pottemp"};
    amrex::Real m_masked_fill{read_masked_fill()};
};
#endif
