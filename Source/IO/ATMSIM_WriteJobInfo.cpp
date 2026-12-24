#include <ATMSIM.H>
#include <AtmSim_InputsName.H>
#include <AtmSim_EpochTime.H>
#include <AMReX_buildInfo.H>
#include <AtmSim_RunRecord.H>
#include <AtmSim_LsmSourceGitHash.H>

#include <iomanip>

using namespace amrex;

void
ATMSIM::emitJobInfo (const std::string& dir,
                   atmsim_provenance::ArtifactKind written_kind,
                   int written_step,
                   double written_time_seconds) const
{
    if (!ParallelDescriptor::IOProcessor()) {
        return;
    }

    std::ofstream jobInfoStream;
    std::string JobInfoPath = dir;
    JobInfoPath += "/job_info";
    jobInfoStream.open(JobInfoPath.c_str(), std::ios::out | std::ios::trunc);
    if (!jobInfoStream.good()) {
        FileOpenFailed(JobInfoPath);
    }

    atmsim_provenance::ProvenanceEntry provenance;
    provenance.execution = run_lineage;
    provenance.artifact.artifact_guid = atmsim_provenance::make_random_guid();
    provenance.artifact.written_kind = written_kind;
    provenance.artifact.written_step = written_step;
    provenance.artifact.written_time_seconds = written_time_seconds;
    provenance.artifact.artifact_written_utc = atmsim_provenance::now_utc_string();

    std::string EqualsRule = "==================================================="
      "============================\n";
    std::string DashRule = "----------------------------------------------------"
      "----------------------------\n";
    std::string IndentPad = "        ";

    jobInfoStream << EqualsRule;
    jobInfoStream << " ATMSIM Job Information\n";
    jobInfoStream << EqualsRule;

    jobInfoStream << atmsim_provenance::encode_provenance_block(provenance);
    jobInfoStream << "\n";

    jobInfoStream << "inputs file: " << input_file_name << "\n\n";

    jobInfoStream << "number of MPI processes: "
                << ParallelDescriptor::NProcs() << "\n";
#ifdef _OPENMP
    jobInfoStream << "number of threads:       " << omp_get_max_threads() << "\n";
#endif

    jobInfoStream << "\n";
    jobInfoStream << "CPU time used since start of simulation (CPU-hours): "
                << getAggregateCoreSeconds() / Real(3600.0);

    jobInfoStream << "\n\n";

    if (datetime_on) {
        const std::string stamp_pattern = "%Y-%m-%d %H:%M:%S";
        jobInfoStream << "Simulation time: " << formatStamp(start_time+written_time_seconds, stamp_pattern) << "\n";
        jobInfoStream << "\n\n";
    }

    jobInfoStream << EqualsRule;
    jobInfoStream << " Output Information\n";
    jobInfoStream << EqualsRule;

    jobInfoStream << "artifact type:    "
                << atmsim_provenance::artifact_kind_name(written_kind) << "\n";
    jobInfoStream << "artifact step:    " << written_step << "\n";
    const auto prior_precision = jobInfoStream.precision();
    jobInfoStream << std::setprecision(17)
                << "simulation time:  " << written_time_seconds << "\n";
    jobInfoStream.precision(prior_precision);

    time_t now = time(nullptr);

    tm* local_clock = localtime(&now);
    jobInfoStream << "output data / time: " << asctime(local_clock);

    std::string workingDir = FileSystem::CurrentPath();
    jobInfoStream << "output dir:         " << workingDir << "\n";

    jobInfoStream << "\n\n";

    jobInfoStream << EqualsRule;
    jobInfoStream << " Build Information\n";
    jobInfoStream << EqualsRule;

    jobInfoStream << "build date:    " << buildInfoGetBuildDate() << "\n";
    jobInfoStream << "build machine: " << buildInfoGetBuildMachine() << "\n";
    jobInfoStream << "build dir:     " << buildInfoGetBuildDir() << "\n";
    jobInfoStream << "AMReX dir:     " << buildInfoGetAMReXDir() << "\n";

    jobInfoStream << "\n";

    jobInfoStream << "COMP:          " << buildInfoGetComp() << "\n";
    jobInfoStream << "COMP version:  " << buildInfoGetCompVersion() << "\n";

    jobInfoStream << "\n";

    for (int n = 1; n <= buildInfoGetNumModules(); n++) {
      jobInfoStream << buildInfoGetModuleName(n) << ": "
                  << buildInfoGetModuleVal(n) << "\n";
    }

    jobInfoStream << "\n";

    const char* source_sha = buildInfoGetGitHash(1);
    const char* amrex_sha = buildInfoGetGitHash(2);
    const char* lsmmp_sha = LandModelGitHash();
    if (strlen(source_sha) > 0) {
      jobInfoStream << "ATMSIM       git hash: " << source_sha << "\n";
    }
    if (strlen(amrex_sha) > 0) {
      jobInfoStream << "AMReX       git hash: " << amrex_sha << "\n";
    }
    if (strlen(lsmmp_sha) > 0) {
      jobInfoStream << "LSM-MP   git hash: " << lsmmp_sha << "\n";
    }

    const char* build_commit_hash = buildInfoGetBuildGitHash();
    const char* build_repo_label = buildInfoGetBuildGitName();
    if (strlen(build_commit_hash) > 0) {
      jobInfoStream << build_repo_label << " git hash: " << build_commit_hash << "\n";
    }

    jobInfoStream << "\n\n";

    jobInfoStream << EqualsRule;
    jobInfoStream << " Grid Information\n";
    jobInfoStream << EqualsRule;

    int f_lev = finest_level;

    for (int i = 0; i <= f_lev; i++) {
      jobInfoStream << " level: " << i << "\n";
      jobInfoStream << "   number of boxes = " << grids[i].size() << "\n";
      jobInfoStream << "   maximum zones   = ";
      for (int n = 0; n < AMREX_SPACEDIM; n++) {
        jobInfoStream << geom[i].Domain().length(n) << " ";
      }
      jobInfoStream << "\n\n";
    }

    jobInfoStream << " Boundary conditions\n";

    jobInfoStream << "   -x: " << side_bc_kind[0] << "\n";
    jobInfoStream << "   +x: " << side_bc_kind[3] << "\n";
    jobInfoStream << "   -y: " << side_bc_kind[1] << "\n";
    jobInfoStream << "   +y: " << side_bc_kind[4] << "\n";
    jobInfoStream << "   -z: " << side_bc_kind[2] << "\n";
    jobInfoStream << "   +z: " << side_bc_kind[5] << "\n";

    jobInfoStream << "\n\n";

    jobInfoStream << EqualsRule;
    jobInfoStream << " Inputs File Parameters\n";
    jobInfoStream << EqualsRule;

    ParmParse::dumpTable(jobInfoStream, true);
    jobInfoStream.close();
}

void
ATMSIM::emitBuildInfo (std::ostream& os)
{
    std::string EqualsRule = std::string(78, '=') + "\n";
    std::string DashRule = std::string(78, '-') + "\n";
    std::string IndentPad = std::string(8, ' ');

    os << EqualsRule;
    os << " ATMSIM Build Information\n";
    os << EqualsRule;

    os << "build date:    " << buildInfoGetBuildDate() << "\n";
    os << "build machine: " << buildInfoGetBuildMachine() << "\n";
    os << "build dir:     " << buildInfoGetBuildDir() << "\n";
    os << "AMReX dir:     " << buildInfoGetAMReXDir() << "\n";

    os << "\n";

    os << "COMP:          " << buildInfoGetComp() << "\n";
    os << "COMP version:  " << buildInfoGetCompVersion() << "\n";

    os << "C++ compiler:  " << buildInfoGetCXXName() << "\n";
    os << "C++ flags:     " << buildInfoGetCXXFlags() << "\n";

    os << "\n";

    os << "Link flags:    " << buildInfoGetLinkFlags() << "\n";
    os << "Libraries:     " << buildInfoGetLibraries() << "\n";

    os << "\n";

    for (int n = 1; n <= buildInfoGetNumModules(); n++) {
      os << buildInfoGetModuleName(n) << ": "
         << buildInfoGetModuleVal(n) << "\n";
    }

    os << "\n";
    const char* source_sha = buildInfoGetGitHash(1);
    const char* amrex_sha = buildInfoGetGitHash(2);
    const char* lsmmp_sha = LandModelGitHash();
    if (strlen(source_sha) > 0) {
      os << "ATMSIM       git hash: " << source_sha << "\n";
    }
    if (strlen(amrex_sha) > 0) {
      os << "AMReX       git hash: " << amrex_sha << "\n";
    }
    if (strlen(lsmmp_sha) > 0) {
      os << "LSM-MP   git hash: " << lsmmp_sha << "\n";
    }

    const char* build_commit_hash = buildInfoGetBuildGitHash();
    const char* build_repo_label = buildInfoGetBuildGitName();
    if (strlen(build_commit_hash) > 0) {
      os << build_repo_label << " git hash: " << build_commit_hash << "\n";
    }

    os << "\n";
    os << " ATMSIM Compile time variables: \n";

    os << "\n";
    os << " ATMSIM Defines: \n";
#ifdef _OPENMP
    os << std::setw(35) << std::left << "_OPENMP " << std::setw(6) << "ON"
       << std::endl;
#else
    os << std::setw(35) << std::left << "_OPENMP " << std::setw(6) << "OFF"
       << std::endl;
#endif

#ifdef STD_MAJOR_VERSION
    os << std::setw(35) << std::left << "STD_MAJOR_VERSION " << std::setw(6)
       << STD_MAJOR_VERSION << std::endl;
#else
    os << std::setw(35) << std::left << "STD_MAJOR_VERSION " << std::setw(6)
       << "UNDEFINED" << std::endl;
#endif

#ifdef STD_MINOR_VERSION
    os << std::setw(35) << std::left << "STD_MINOR_VERSION " << std::setw(6)
       << STD_MINOR_VERSION << std::endl;
#else
    os << std::setw(35) << std::left << "STD_MINOR_VERSION " << std::setw(6)
       << "UNDEFINED" << std::endl;
#endif

    os << "\n\n";
}
