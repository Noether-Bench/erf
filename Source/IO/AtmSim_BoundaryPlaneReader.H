#ifndef ATMSIM_BOUNDARYPLANE_H
#define ATMSIM_BOUNDARYPLANE_H

#include "AMReX_Gpu.H"
#include "AMReX_AmrCore.H"
#include <AMReX_BndryRegister.H>
#include "AtmSim_IndexMap.H"
#include "AtmSim_StateData.H"

#include <string>

using PlaneList = amrex::Vector<amrex::FArrayBox>;

class BoundaryPlaneReader
{

public:
    static int plane_component_index (const std::string& var_name)
    {
        if (var_name == "density")     { return BoundaryFieldIds::ConsDensity_bc_comp; }
        if (var_name == "pottemp")       { return BoundaryFieldIds::RhoPotTemp_bc_comp; }
        if (var_name == "temperature") { return BoundaryFieldIds::RhoPotTemp_bc_comp; }
        if (var_name == "ke")          { return BoundaryFieldIds::RhoTurbEnergy_bc_comp; }
        if (var_name == "scalar")      { return BoundaryFieldIds::RhoTracer_bc_comp; }
        if (var_name == "qv")          { return BoundaryFieldIds::RhoMoist1_bc_comp; }
        if (var_name == "qc")          { return BoundaryFieldIds::RhoMoist2_bc_comp; }
        if (var_name == "velocity")    { return BoundaryFieldIds::x_vel_bc; }
        return -1;
    }

    explicit BoundaryPlaneReader (const amrex::Geometry& geom,
                              const amrex::Real& rdOverCp_in);

    void allocate_level_storage (int lev);

    void load_time_table ();

    void ingest_input_files (double time,
                           double dt,
                           amrex::Array<amrex::Array<amrex::Real, AMREX_SPACEDIM*2>, AMREX_SPACEDIM+NBOUNDARY_max> m_bc_fixed_vals);

    void read_file (int idx,
                    amrex::Vector<std::unique_ptr<PlaneList>>& plane_fill_target,
                    amrex::Array<amrex::Array<amrex::Real, AMREX_SPACEDIM*2>, AMREX_SPACEDIM+NBOUNDARY_max> m_bc_fixed_vals);

    amrex::Vector<std::unique_ptr<PlaneList>>& interp_in_time (const double& time);

    amrex::Vector<std::unique_ptr<PlaneList>>& tendency_for_time (const double& time);

    [[nodiscard]] double interp_time () const { return m_interp_time; }

    [[nodiscard]] bool files_loaded () const { return (last_file_index >= 0); }

    [[nodiscard]] int from_file_velocity () const {return velocity_in_file;}
    [[nodiscard]] int from_file_theta ()    const {return (temperature_in_file || theta_in_file);}
    [[nodiscard]] int from_file_density ()  const {return density_in_file;}
    [[nodiscard]] int from_file_scalar ()   const {return scalar_in_file;}
    [[nodiscard]] int from_file_q1 ()       const {return q1_in_file;}
    [[nodiscard]] int from_file_q2 ()       const {return q2_in_file;}
    [[nodiscard]] int from_file_KE ()       const {return KE_in_file;}

private:

    double m_time_prev;
    double m_time_next;
    double m_time_next2;

    amrex::Vector<std::unique_ptr<PlaneList>> m_plane_n;

    amrex::Vector<std::unique_ptr<PlaneList>> m_plane_np1;

    amrex::Vector<std::unique_ptr<PlaneList>> m_plane_np2;

    amrex::Vector<std::unique_ptr<PlaneList>> m_plane_interp;

    amrex::Vector<std::unique_ptr<PlaneList>> m_plane_tendency;

    double m_interp_time{-1.0};

    amrex::Geometry m_geom;

    std::string m_source_path{""};

    std::string m_time_table_path{""};

    amrex::Vector<double> m_input_times;
    amrex::Vector<int> m_input_steps;

    amrex::Vector<std::string> m_var_names;

    int m_inner_width        = 1;
    const int m_outer_width = 1;
    const int m_pad_width = 0;

    bool m_use_file_driven_bcs = false;

    const amrex::Real m_rdOverCp;

    int velocity_in_file;
    int density_in_file;
    int temperature_in_file;
    int theta_in_file;
    int scalar_in_file;
    int q1_in_file;
    int q2_in_file;
    int KE_in_file;

    int last_file_index;
};

#endif
