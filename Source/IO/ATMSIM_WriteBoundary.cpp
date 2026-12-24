#include "ATMSIM_WriteBoundary.H"
#include <AMReX_PlotFileUtil.H>
#include <AMReX_VisMF.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

using namespace amrex;

void InitAtmSimBoundaryFile (const std::string& lateral_file_name,
                     int ntimes,
                     const Vector<double>& lateral_times,
                     const Box& domain,
                     int nvars,
                     int forcing_width)
{
    if (ParallelDescriptor::IOProcessor())
    {
        if (!amrex::UtilCreateDirectory(lateral_file_name, 0755)) {
            amrex::CreateDirectoryFailed(lateral_file_name);
        }

        std::string HeaderFileName = lateral_file_name + "/Header";
        std::ofstream HeaderFile;
        HeaderFile.open(HeaderFileName.c_str(), std::ofstream::out | std::ofstream::trunc);

        if (!HeaderFile.good()) {
            amrex::FileOpenFailed(HeaderFileName);
        }

        HeaderFile.precision(17);

        HeaderFile << "ATMSIMBdy file for ATMSIM\n";

        HeaderFile << ntimes << "\n";
        HeaderFile << nvars << "\n";
        HeaderFile << forcing_width << "\n";

        for (int i = 0; i < ntimes; ++i) {
            HeaderFile << lateral_times[i];
            if (i < ntimes - 1) {
                HeaderFile << " ";
            }
        }
        HeaderFile << "\n";

        HeaderFile << domain.smallEnd(0) << " " << domain.smallEnd(1) << " " << domain.smallEnd(2) << "\n";
        HeaderFile << domain.bigEnd(0) << " " << domain.bigEnd(1) << " " << domain.bigEnd(2) << "\n";

        HeaderFile.close();
    }

    ParallelDescriptor::Barrier();
}

void WriteAtmSimBoundarySlice (const std::string& lateral_file_name,
                           int time_slot,
                           const Vector<FArrayBox>& face_data_xlo,
                           const Vector<FArrayBox>& face_data_xhi,
                           const Vector<FArrayBox>& face_data_ylo,
                           const Vector<FArrayBox>& face_data_yhi,
                           int nvars)
{
    std::string time_step_dir = lateral_file_name + "/Time_" + Concatenate("", time_slot, 6);

    if (ParallelDescriptor::IOProcessor())
    {
        if (!amrex::UtilCreateDirectory(time_step_dir, 0755)) {
            amrex::CreateDirectoryFailed(time_step_dir);
        }
    }

    ParallelDescriptor::Barrier();

    if (ParallelDescriptor::IOProcessor())
    {
        for (int ivar = 0; ivar < nvars; ++ivar)
        {
            if (face_data_xlo.size() > 0 && ivar < face_data_xlo.size()) {
                std::string filename = time_step_dir + "/BdyData_xlo_var" + std::to_string(ivar);
                std::ofstream ofs(filename.c_str(), std::ios::out | std::ios::binary);
                face_data_xlo[ivar].writeOn(ofs);
                ofs.close();
            }

            if (face_data_xhi.size() > 0 && ivar < face_data_xhi.size()) {
                std::string filename = time_step_dir + "/BdyData_xhi_var" + std::to_string(ivar);
                std::ofstream ofs(filename.c_str(), std::ios::out | std::ios::binary);
                face_data_xhi[ivar].writeOn(ofs);
                ofs.close();
            }

            if (face_data_ylo.size() > 0 && ivar < face_data_ylo.size()) {
                std::string filename = time_step_dir + "/BdyData_ylo_var" + std::to_string(ivar);
                std::ofstream ofs(filename.c_str(), std::ios::out | std::ios::binary);
                face_data_ylo[ivar].writeOn(ofs);
                ofs.close();
            }

            if (face_data_yhi.size() > 0 && ivar < face_data_yhi.size()) {
                std::string filename = time_step_dir + "/BdyData_yhi_var" + std::to_string(ivar);
                std::ofstream ofs(filename.c_str(), std::ios::out | std::ios::binary);
                face_data_yhi[ivar].writeOn(ofs);
                ofs.close();
            }
        }
    }

    ParallelDescriptor::Barrier();
}
