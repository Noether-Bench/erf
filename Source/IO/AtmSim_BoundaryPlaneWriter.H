#ifndef ATMSIM_BOUNDARY_PLANE_WRITER_H
#define ATMSIM_BOUNDARY_PLANE_WRITER_H

#include "AMReX_Gpu.H"
#include "AMReX_AmrCore.H"
#include <AMReX_BndryRegister.H>


class BoundaryPlaneWriter
{
public:
    explicit BoundaryPlaneWriter (amrex::Vector<amrex::BoxArray>& grids,
                               amrex::Vector<amrex::Geometry>& geom);

    void save_planes (int t_steps_now, double time,
                       amrex::Vector<amrex::Vector<amrex::MultiFab>>& vars_next,
                       bool moist_enabled);

    bool begin_series (int start_step, double start_time, bool restarting);

    static int get_plane_level () { return boundary_level; }

    static int retained_row_count (const amrex::Vector<int>& steps, const amrex::Vector<double>& times,
                             int start_step, double start_time, bool restarting);

private:

    amrex::Box tgt_box_out;

    amrex::Vector<amrex::Geometry>& m_geom;

    std::string m_source_path{""};

    std::string m_time_table_path{""};

    amrex::Vector<std::string> m_var_names;

    amrex::Vector<std::string> m_retained_rows;

    bool m_time_file_stale = false;

    amrex::Vector<double> m_input_times;
    amrex::Vector<int> m_input_steps;

    static int boundary_level;

    int m_inner_width        = 1;
    const int m_outer_width = 1;
    const int m_pad_width = 0;
};

#endif
