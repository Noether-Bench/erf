#include <chrono>
#include <cstring>
#include <ctime>
#include "ATMSIM.H"
#include "AMReX.H"
#include "AMReX_Vector.H"
#include "AtmSim_LsmSourceGitHash.H"


namespace amrex {
const char* buildInfoGetBuildDate ();
const char* buildInfoGetComp ();
const char* buildInfoGetGitHash (int i);
const char* buildInfoGetCompVersion ();
}


namespace {
const std::string double_rule = std::string(78, '=') + "\n";
const std::string dash_line = "\n" + std::string(78, '-') + "\n";
}

void ATMSIM::print_usage (MPI_Comm comm, std::ostream& out)
{
#ifdef AMREX_USE_MPI
    int rank_index = 0;
    int rank_count = 1;
    MPI_Comm_size(comm, &rank_count);
    MPI_Comm_rank(comm, &rank_index);

    if (rank_index != 0) return;
#else
    amrex::ignore_unused(comm);
#endif

    out << R"doc(Usage:
    AtmSim3d.*.ex <input_file> [param=value] [param=value] ...

Required:
    input_file   : Input file with simulation settings

Optional:
    param=value  : Overrides for parameters during runtime
    --describe   : Human-readable build information (no input file required)
    --describe-json : JSON build capabilities (no input file required)
    --describe-yaml_output : INDENTED build capabilities (same fields as JSON)
    --validate-input : check FILE and any param=value overrides without running;
                       add --format=json or --format=yaml_output; exits 0 (ok), 2 (invalid), 3 (could not inspect)
)doc" << std::endl;
}

void ATMSIM::emit_error (MPI_Comm comm, const std::string& msg)
{
#ifdef AMREX_USE_MPI
    int rank_index = 0;
    int rank_count = 1;
    MPI_Comm_size(comm, &rank_count);
    MPI_Comm_rank(comm, &rank_index);

    if (rank_index != 0) return;
#else
    amrex::ignore_unused(comm);
#endif

    std::cout << "ERROR: " << msg << std::endl;
}

void ATMSIM::emit_banner (MPI_Comm comm, std::ostream& out)
{
#ifdef AMREX_USE_MPI
    int rank_index = 0;
    int rank_count = 1;
    MPI_Comm_size(comm, &rank_count);
    MPI_Comm_rank(comm, &rank_index);

    if (rank_index != 0) return;
#else
    amrex::ignore_unused(comm);
#endif

    auto now_point = std::chrono::system_clock::now();
    auto now_time_t = std::chrono::system_clock::to_time_t(now_point);
    char clock_text_buf[64];
#ifndef _WIN32
    ctime_r(&now_time_t, clock_text_buf);
#else
    format_wall_time_s(clock_text_buf, sizeof(clock_text_buf), &now_time_t);
#endif
    const std::string exec_time_text(clock_text_buf);

    const char* source_sha = amrex::buildInfoGetGitHash(1);
    const char* amrex_sha = amrex::buildInfoGetGitHash(2);
    const char* lsmmp_sha = LandModelGitHash();

    out << double_rule
        << "                                  ATMSIM"
        << std::endl << std::endl
        << "  ATMSIM Git SHA      :: " << source_sha << std::endl
        << "  AMReX Git SHA    :: " << amrex_sha << std::endl
        << "  AMReX version    :: " << amrex::Version() << std::endl;

    if (strlen(lsmmp_sha) > 0) {
        out << "  LSM-MP Git SHA  :: " << lsmmp_sha << std::endl;
    }

    out << std::endl
        << "  Exec. time       :: " << exec_time_text
        << "  Build time       :: " << amrex::buildInfoGetBuildDate() << std::endl
        << "  C++ compiler     :: " << amrex::buildInfoGetComp()
        << " " << amrex::buildInfoGetCompVersion() << std::endl << std::endl
        << "  MPI              :: "
#ifdef AMREX_USE_MPI
        << "ON    (Num. ranks = " << rank_count << ")" << std::endl
#else
        << "OFF " << std::endl
#endif
        << "  GPU              :: "
#ifdef AMREX_USE_GPU
        << "ON    "
#if defined(AMREX_USE_CUDA)
        << "(Backend: CUDA)"
#elif defined(AMREX_USE_HIP)
        << "(Backend: HIP)"
#elif defined(AMREX_USE_SYCL)
        << "(Backend: SYCL)"
#endif
        << std::endl
#else
        << "OFF" << std::endl
#endif
        << "  OpenMP           :: "
#ifdef AMREX_USE_OMP
        << "ON    (Num. threads = " << omp_get_max_threads() << ")" << std::endl
#else
        << "OFF" << std::endl
#endif
        << std::endl;

    emit_lib_list(out);

    out << "           This software is released under the BSD 3-clause license.           "
        << std::endl
        << "                       See LICENSE.md for details.                             "
        << dash_line << std::endl;
}

void ATMSIM::emit_lib_list (std::ostream& out)
{
    amrex::Vector<std::string> lib_names;

#ifdef AMREX_USE_SUNDIALS
    lib_names.push_back(std::string("SUNDIALS     ") + SUNDIALS_VERSION);
#endif

    if (!lib_names.empty()) {
        out << "  Enabled third-party libraries: ";
        for (const auto& val : lib_names) {
            out << "\n    " << val;
        }
        out << std::endl << std::endl;
    } else {
        out << "  No additional third-party libraries enabled" << std::endl
            << std::endl;
    }
}

