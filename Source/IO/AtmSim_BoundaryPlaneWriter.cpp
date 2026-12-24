#include "AMReX_Gpu.H"
#include "AMReX_ParmParse.H"
#include "AMReX_PlotFileUtil.H"
#include "AMReX_MultiFabUtil.H"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <system_error>
#include "AtmSim_BoundaryPlaneWriter.H"
#include "AtmSim_IndexMap.H"
#include "AtmSim_DeriveFields.H"

using namespace amrex;

void rebase_register (OrientationIter oit, const BndryRegister& b1, BndryRegister& b2)
{
    auto ori = oit();
    int ncomp = b1[ori].nComp();
    if (ori.coordDir() < 2) {
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for (FabSetIter bfsi(b1[ori]); bfsi.isValid(); ++bfsi) {
            int idx = bfsi.index();
            const Box& bx1 = b1[ori].boxArray()[idx];
            const Box& bx2 = b2[ori].boxArray()[idx];

            Array4<Real>       dest_arr = b2[ori][idx].array();
            Array4<Real const>  src_cell_view = b1[ori][idx].const_array();
            int ioff = bx1.smallEnd(0) - bx2.smallEnd(0);
            int joff = bx1.smallEnd(1) - bx2.smallEnd(1);
            ParallelFor(bx2, ncomp,
            [=] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept
            {
                dest_arr(i,j,k,n) = src_cell_view(i+ioff,j+joff,k,n);
            });
        }
    }
}

int BoundaryPlaneWriter::boundary_level = 0;

BoundaryPlaneWriter::BoundaryPlaneWriter (Vector<BoxArray>& grids,
                                    Vector<Geometry>& geom) : m_geom(geom)
{
    ParmParse pp("sim");

    pp.queryAdd("in_rad",m_inner_width);

    std::vector<Real> box_lo(3), box_hi(3);
    pp.getarr("bndry_output_box_lo",box_lo,0,2);
    pp.getarr("bndry_output_box_hi",box_hi,0,2);

    for (int ilev = 0; ilev < grids.size(); ilev++) {

        const Real* xLo   = m_geom[ilev].ProbLo();
        auto const dxi    = geom[ilev].InvCellSizeArray();
        const Box& domain = m_geom[ilev].Domain();

        int ilo = static_cast<int>(Math::floor((box_lo[0] - xLo[0]) * dxi[0] + Real(.5)));
        int jlo = static_cast<int>(Math::floor((box_lo[1] - xLo[1]) * dxi[1] + Real(.5)));
        int ihi = static_cast<int>(Math::floor((box_hi[0] - xLo[0]) * dxi[0] + Real(.5)))-1;
        int jhi = static_cast<int>(Math::floor((box_hi[1] - xLo[1]) * dxi[1] + Real(.5)))-1;

        Box level_output_box(IntVect(ilo,jlo,0),
                         IntVect(ihi,jhi,domain.bigEnd(2)));

        Box gbx = level_output_box; gbx.grow(IntVect(m_outer_width,m_outer_width,0));
        gbx &= domain;

        if (ilev == 0) {
            if (!level_output_box.ok()) {
                Abort("BoundaryPlaneWriter: sim.bndry_output_box_lo/hi do not contain any cell centers");
            }
            if (!domain.contains(level_output_box)) {
                Abort("BoundaryPlaneWriter: the box given by sim.bndry_output_box_lo/hi must lie"
                      " inside the domain");
            }

            tgt_box_out = level_output_box;
        }

        if (grids[ilev].contains(gbx)) {
            boundary_level  = ilev;
            tgt_box_out = level_output_box;
        }
    }

    pp.get("bndry_output_planes_file", m_source_path);

    m_time_table_path = m_source_path + "/time.dat";

    if (pp.contains("bndry_output_var_names"))
    {
        int num_var_names = pp.countval("bndry_output_var_names");
        m_var_names.resize(num_var_names);
        pp.queryarr("bndry_output_var_names",m_var_names,0,num_var_names);
    }
}

int BoundaryPlaneWriter::retained_row_count (const Vector<int>& steps, const Vector<double>& times,
                                    const int start_step, const double start_time,
                                    const bool restarting)
{
    if (!restarting) { return 0; }
    const double tol = 16.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::abs(start_time));
    int n_retained = 0;
    for (int i = 0; i < steps.size(); ++i) {
        if (steps[i] > start_step || times[i] > start_time + tol) { break; }
        if (i > 0 && (steps[i] <= steps[i-1] || times[i] <= times[i-1])) { break; }
        if (steps[i] == start_step && std::abs(times[i] - start_time) > tol) { break; }
        ++n_retained;
    }
    return n_retained;
}

bool BoundaryPlaneWriter::begin_series (const int start_step, const double start_time,
                                     const bool restarting)
{
    int has_begin_plane = 0;
    if (ParallelDescriptor::IOProcessor()) {
        std::ifstream in(m_time_table_path);
        if (in.good()) {
            Vector<std::string> rows;
            Vector<int> steps;
            Vector<double> times;
            int nlines = 0;
            std::string line;
            while (std::getline(in, line)) {
                ++nlines;
                std::istringstream row(line);
                int step;
                double time;
                if (static_cast<int>(rows.size()) + 1 < nlines || !(row >> step >> time)) { continue; }
                rows.push_back(line);
                steps.push_back(step);
                times.push_back(time);
            }
            in.close();

            const int n_retained = retained_row_count(steps, times, start_step, start_time, restarting);
            has_begin_plane = (n_retained > 0 && steps[n_retained-1] == start_step) ? 1 : 0;

            bool broken = false;
            for (int i = 1; i < rows.size(); ++i) {
                if (steps[i] <= steps[i-1] || times[i] <= times[i-1]) { broken = true; }
            }
            if (restarting && n_retained < rows.size() && steps[n_retained] <= start_step) { broken = true; }

            if (restarting && broken) {
                Warning("BoundaryPlaneWriter: " + m_time_table_path + " does not hold one run's series: a step "
                        "or time does not increase, or a row at or before the restart step " +
                        std::to_string(start_step) + " is not at a time of this run. Only its first " +
                        std::to_string(n_retained) + " rows are kept. A series that an earlier ATMSIM version "
                        "wrote across a restart has such a row, and its step-0 plane holds the "
                        "restart state; write that series again.");
            } else if (n_retained < nlines) {
                if (restarting) {
                    Print() << "BoundaryPlaneWriter: keeping " << n_retained << " of the " << nlines
                            << " rows of " << m_time_table_path << " up to the restart step "
                            << start_step << ", from this run's first plane on" << std::endl;
                } else {
                    Print() << "BoundaryPlaneWriter: a fresh start begins a new series; the "
                            << nlines << " rows of " << m_time_table_path
                            << " are dropped with this run's first plane" << std::endl;
                }
            }

            m_retained_rows.clear();
            for (int i = 0; i < n_retained; ++i) {
                m_retained_rows.push_back(rows[i]);
            }
            m_time_file_stale = true;
        }
    }
    ParallelDescriptor::Bcast(&has_begin_plane, 1, ParallelDescriptor::IOProcessorNumber(),
                              ParallelDescriptor::Communicator());
    return has_begin_plane == 1;
}

void BoundaryPlaneWriter::save_planes (const int t_steps_now, const double t_fill_now,
                                     Vector<Vector<MultiFab>>& vars_next,
                                     bool moist_enabled)
{
    BL_PROFILE("ATMSIM::BoundaryPlaneWriter::save_planes");

    MultiFab& S    = vars_next[boundary_level][Vars::cons];
    MultiFab& xvel = vars_next[boundary_level][Vars::xvel];
    MultiFab& yvel = vars_next[boundary_level][Vars::yvel];
    MultiFab& zvel = vars_next[boundary_level][Vars::zvel];

    if (moist_enabled) {
        bool emit_temperature = false;
        bool emit_qv          = false;
        for (const auto& name : m_var_names) {
            if (name == "temperature") { emit_temperature = true; }
            if (name == "qv")          { emit_qv          = true; }
        }
        if (emit_temperature && !emit_qv) {
            Abort("sim.bndry_output_var_names writes temperature but not qv in a moisture_flag run: the"
                  " temperature includes qv, and the reader needs the qv planes to convert it back"
                  " to pottemp.  Add qv to sim.bndry_output_var_names, or write pottemp instead of"
                  " temperature");
        }
    }

    const std::string step_dir_path =
        m_source_path + Concatenate("/bndry_output", t_steps_now);


    const std::string level_prefix = "Level_";
    PreBuildDirectorHierarchy(step_dir_path, level_prefix, 1, true);

    BoxArray ba(tgt_box_out);
    DistributionMapping dm{ba};

    IntVect rebased_hi = tgt_box_out.bigEnd() - tgt_box_out.smallEnd();
    Box rebased_box(IntVect(0,0,0),rebased_hi);
    BoxArray rebased_box_array(rebased_box);

    for (int i = 0; i < m_var_names.size(); i++)
    {
        std::string var_name = m_var_names[i];
        std::string filename = MultiFabFileFullPrefix(boundary_level, step_dir_path, level_prefix, var_name);

        int ncomp;
        if (var_name == "velocity") {
            ncomp = AMREX_SPACEDIM;
        } else {
            ncomp = 1;
        }

        BndryRegister bndry        (ba        , dm, m_inner_width, m_outer_width, m_pad_width, ncomp);
        BndryRegister rebased_register(rebased_box_array, dm, m_inner_width, m_outer_width, m_pad_width, ncomp);

        int nghost = m_outer_width;
        if (var_name == "density")
        {
            bndry.copyFrom(S, nghost, ConsDensity_comp, 0, ncomp, m_geom[boundary_level].periodicity());

        } else if (var_name == "temperature") {
            MultiFab Temp(S.boxArray(),S.DistributionMap(),ncomp,m_outer_width);
            for (MFIter mfi(Temp, TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                const Box& bx = mfi.growntilebox(m_outer_width);
                Real time = static_cast<Real>(t_fill_now);
                if (moist_enabled) {
                    derived::derive_moist_temp(bx, Temp[mfi], 0, 1, S[mfi], S[mfi], m_geom[boundary_level], time, nullptr, boundary_level);
                } else {
                    derived::derive_temp(bx, Temp[mfi], 0, 1, S[mfi], S[mfi], m_geom[boundary_level], time, nullptr, boundary_level);
                }
            }
            bndry.copyFrom(Temp, nghost, 0, 0, ncomp, m_geom[boundary_level].periodicity());
        } else if (var_name == "pottemp") {
            MultiFab Temp(S.boxArray(),S.DistributionMap(),ncomp,m_outer_width);
            for (MFIter mfi(Temp, TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                const Box& bx = mfi.growntilebox(m_outer_width);
                derived::derive_rhodivide(bx, Temp[mfi], S[mfi], RhoPotTemp_comp);
            }
            bndry.copyFrom(Temp, nghost, 0, 0, ncomp, m_geom[boundary_level].periodicity());
        } else if (var_name == "scalar") {
            MultiFab Temp(S.boxArray(),S.DistributionMap(),ncomp,m_outer_width);
            for (MFIter mfi(Temp, TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                const Box& bx = mfi.growntilebox(m_outer_width);
                derived::derive_rhodivide(bx, Temp[mfi], S[mfi], RhoTracer_comp);
            }
            bndry.copyFrom(Temp, nghost, 0, 0, ncomp, m_geom[boundary_level].periodicity());
        } else if (var_name == "ke") {
            MultiFab Temp(S.boxArray(),S.DistributionMap(),ncomp,m_outer_width);
            for (MFIter mfi(Temp, TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                const Box& bx = mfi.growntilebox(m_outer_width);
                derived::derive_rhodivide(bx, Temp[mfi], S[mfi], RhoTurbEnergy_comp);
            }
            bndry.copyFrom(Temp, nghost, 0, 0, ncomp, m_geom[boundary_level].periodicity());
        } else if (var_name == "qv") {
            MultiFab Temp(S.boxArray(),S.DistributionMap(),ncomp,m_outer_width);
            if (S.nComp() > RhoMoist2_comp) {
                for (MFIter mfi(Temp, TilingIfNotGPU()); mfi.isValid(); ++mfi)
                {
                    const Box& bx = mfi.growntilebox(m_outer_width);
                    derived::derive_rhodivide(bx, Temp[mfi], S[mfi], RhoMoist1_comp);
                }
            } else {
                Temp.setVal(0.);
            }
            bndry.copyFrom(Temp, nghost, 0, 0, ncomp, m_geom[boundary_level].periodicity());
        } else if (var_name == "qc") {
            MultiFab Temp(S.boxArray(),S.DistributionMap(),ncomp,m_outer_width);
            if (S.nComp() > RhoMoist2_comp) {
                for (MFIter mfi(Temp, TilingIfNotGPU()); mfi.isValid(); ++mfi)
                {
                    const Box& bx = mfi.growntilebox(m_outer_width);
                    derived::derive_rhodivide(bx, Temp[mfi], S[mfi], RhoMoist2_comp);
                }
            } else {
                Temp.setVal(0.);
            }
            bndry.copyFrom(Temp, nghost, 0, 0, ncomp, m_geom[boundary_level].periodicity());
        } else if (var_name == "velocity") {
            MultiFab Vel(S.boxArray(), S.DistributionMap(), 3, m_outer_width);
            average_face_to_cellcenter(Vel,0,Array<const MultiFab*,3>{&xvel,&yvel,&zvel},m_outer_width);
            bndry.copyFrom(Vel, nghost, 0, 0, ncomp, m_geom[boundary_level].periodicity());
        } else {
            Error("Don't know how to output this variable");
        }

        for (OrientationIter oit; oit != nullptr; ++oit) {
            auto ori = oit();
            if (ori.coordDir() < 2) {
                std::string facename = Concatenate(filename + '_', ori, 1);
                rebase_register(oit, bndry, rebased_register);
                rebased_register[ori].write(facename);
            }
        }

    }

    if (ParallelDescriptor::IOProcessor()) {
        if (m_time_file_stale) {
            const std::string scratch_path = m_time_table_path + ".tmp";
            std::ofstream out(scratch_path, std::ios::out | std::ios::trunc);
            for (const auto& row : m_retained_rows) {
                out << row << '\n';
            }
            out.close();
            if (out.fail()) {
                Abort("BoundaryPlaneWriter: cannot write " + scratch_path);
            }
            std::error_code ec;
            std::filesystem::rename(scratch_path, m_time_table_path, ec);
            if (ec) {
                Abort("BoundaryPlaneWriter: cannot replace " + m_time_table_path + " with " + scratch_path + ": " + ec.message());
            }
            m_time_file_stale = false;
            m_retained_rows.clear();
        }
        std::ofstream time_log_out(m_time_table_path, std::ios::out | std::ios::app);
        time_log_out << std::setprecision(17) << t_steps_now << ' ' << t_fill_now << '\n';
        time_log_out.close();
    }
}
