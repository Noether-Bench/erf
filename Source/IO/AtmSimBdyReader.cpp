#include "AtmSimBdyReader.H"
#include <AMReX.H>
#include <AMReX_VisMF.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <fstream>
#include <sstream>

using namespace amrex;

double
read_times_from_atmsimbdy (const std::string& lateral_file_name,
                        const Box& domain,
                        int& ntimes,
                        int& nvars,
                        int& forcing_width,
                        Vector<double>& lateral_times,
                        double& boundary_start_time,
                        double& final_lateral_time)
{
    std::string HeaderFileName = lateral_file_name + "/Header";

    std::ifstream HeaderFile;
    HeaderFile.open(HeaderFileName.c_str(), std::ifstream::in);

    if (!HeaderFile.good()) {
        amrex::FileOpenFailed(HeaderFileName);
    }

    std::string line;

    std::getline(HeaderFile, line);

    HeaderFile >> ntimes;
    HeaderFile >> nvars;
    HeaderFile >> forcing_width;

    lateral_times.resize(ntimes);
    for (int i = 0; i < ntimes; ++i) {
        HeaderFile >> lateral_times[i];
    }

    int sml[3], big[3];
    HeaderFile >> sml[0] >> sml[1] >> sml[2];
    HeaderFile >> big[0] >> big[1] >> big[2];

    HeaderFile.close();

    const Box lateral_domain(IntVect(AMREX_D_DECL(sml[0],sml[1],sml[2])),
                         IntVect(AMREX_D_DECL(big[0],big[1],big[2])));
    if (lateral_domain != domain) {
        std::ostringstream msg;
        msg << "The boundary file " << lateral_file_name << " was written for the domain "
            << lateral_domain << " but this run has the domain " << domain
            << " -- please remove or rename " << lateral_file_name
            << ", or name a different file with sim.atmsimbdy_file";
        amrex::Abort(msg.str());
    }

    AMREX_ALWAYS_ASSERT(ntimes >= 2);

    boundary_start_time = lateral_times[0];
    final_lateral_time = lateral_times[ntimes - 1];

    double lateral_time_interval = lateral_times[1] - lateral_times[0];

    return lateral_time_interval;
}

void
read_from_atmsimbdy (int time_slot,
                  const std::string& lateral_file_name,
                  Vector<Vector<FArrayBox>>& face_data_xlo,
                  Vector<Vector<FArrayBox>>& face_data_xhi,
                  Vector<Vector<FArrayBox>>& face_data_ylo,
                  Vector<Vector<FArrayBox>>& face_data_yhi,
                  int nvars, int  )
{
    Print() << "Reading ATMSIM boundary data for time index " << time_slot << std::endl;
    std::string time_step_dir = lateral_file_name + "/Time_" + Concatenate("", time_slot, 6);

    Arena* Chosen_Arena = The_Arena();
#ifdef AMREX_USE_GPU
    Chosen_Arena = The_Pinned_Arena();
#endif

    if (face_data_xlo[time_slot].empty()) {
        face_data_xlo[time_slot].resize(nvars);
        face_data_xhi[time_slot].resize(nvars);
        face_data_ylo[time_slot].resize(nvars);
        face_data_yhi[time_slot].resize(nvars);
    }

    for (int ivar = 0; ivar < nvars; ++ivar)
    {
        {
            std::string filename = time_step_dir + "/BdyData_xlo_var" + std::to_string(ivar);
            std::ifstream ifs(filename.c_str(), std::ios::in | std::ios::binary);

            FArrayBox tmp_fab(amrex::The_Pinned_Arena());

            tmp_fab.readFrom(ifs);
            face_data_xlo[time_slot][ivar].resize(tmp_fab.box(), tmp_fab.nComp(), Chosen_Arena);
            face_data_xlo[time_slot][ivar].template copy<RunOn::Host>(tmp_fab, 0, 0, tmp_fab.nComp());
            ifs.close();
        }

        {
            std::string filename = time_step_dir + "/BdyData_xhi_var" + std::to_string(ivar);
            std::ifstream ifs(filename.c_str(), std::ios::in | std::ios::binary);

            FArrayBox tmp_fab(amrex::The_Pinned_Arena());

            tmp_fab.readFrom(ifs);
            face_data_xhi[time_slot][ivar].resize(tmp_fab.box(), tmp_fab.nComp(), Chosen_Arena);
            face_data_xhi[time_slot][ivar].template copy<RunOn::Host>(tmp_fab, 0, 0, tmp_fab.nComp());
            ifs.close();
        }

        {
            std::string filename = time_step_dir + "/BdyData_ylo_var" + std::to_string(ivar);
            std::ifstream ifs(filename.c_str(), std::ios::in | std::ios::binary);

            FArrayBox tmp_fab(amrex::The_Pinned_Arena());

            tmp_fab.readFrom(ifs);
            face_data_ylo[time_slot][ivar].resize(tmp_fab.box(), tmp_fab.nComp(), Chosen_Arena);
            face_data_ylo[time_slot][ivar].template copy<RunOn::Host>(tmp_fab, 0, 0, tmp_fab.nComp());
            ifs.close();
        }

        {
            std::string filename = time_step_dir + "/BdyData_yhi_var" + std::to_string(ivar);
            std::ifstream ifs(filename.c_str(), std::ios::in | std::ios::binary);

            FArrayBox tmp_fab(amrex::The_Pinned_Arena());

            tmp_fab.readFrom(ifs);
            face_data_yhi[time_slot][ivar].resize(tmp_fab.box(), tmp_fab.nComp(), Chosen_Arena);
            face_data_yhi[time_slot][ivar].template copy<RunOn::Host>(tmp_fab, 0, 0, tmp_fab.nComp());
            ifs.close();
        }
    }

    ParallelDescriptor::Barrier();
}
