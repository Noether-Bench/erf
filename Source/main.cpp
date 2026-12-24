#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>

#include <AMReX.H>
#include <AMReX_BLProfiler.H>
#include <AMReX_ParallelDescriptor.H>

#include "ATMSIM.H"
#include "AtmSim_InputsName.H"
#include "AtmSim_InputPreflight.H"
#include "ATMSIM_ReadFromMESOInput.H"


std::string input_file_name;

using namespace amrex;


void add_par () {
   ParmParse pp("amr");
   ParmParse pp_atmsim("sim");

   pp.add("refine_grid_layout_x",1);
   pp.add("refine_grid_layout_y",1);
   pp.add("refine_grid_layout_z",0);

   int no_box_split_dir = 2;
   pp.queryAdd("no_box_split_dir",no_box_split_dir);

   pp.add("n_proper",2);

   int max_grid_size = 2048;
   pp.queryAdd("max_grid_size",max_grid_size);

   int blocking_factor = 1;
   pp.queryAdd("blocking_factor",blocking_factor);

   int n_error_buf = 0;
   pp.queryAdd("n_error_buf",n_error_buf);

   amrex::Vector<int> amr_n_cell;
   amrex::Vector<int> atmsim_n_cell;
   const bool has_amr_n_cell = pp.queryarr("n_cell", amr_n_cell);
   const bool has_atmsim_n_cell = pp_atmsim.queryarr("n_cell", atmsim_n_cell);
   if (has_atmsim_n_cell && has_amr_n_cell) {
      amrex::Abort("sim.n_cell and amr.n_cell are both specified. Please use only one!");
   }
   if (has_atmsim_n_cell) {
      pp.addarr("n_cell", atmsim_n_cell);
   }

   ParmParse geom_params("geometry");
   amrex::Vector<amrex::Real> geom_prob_lo;
   amrex::Vector<amrex::Real> geom_prob_hi;
   amrex::Vector<amrex::Real> geom_prob_extent;
   amrex::Vector<int> geom_is_periodic;
   amrex::Vector<amrex::Real> atmsim_prob_lo;
   amrex::Vector<amrex::Real> atmsim_prob_hi;
   amrex::Vector<amrex::Real> atmsim_prob_extent;
   amrex::Vector<int> atmsim_is_periodic;

   const bool has_geom_prob_lo = geom_params.queryarr("prob_lo", geom_prob_lo);
   const bool has_geom_prob_hi = geom_params.queryarr("prob_hi", geom_prob_hi);
   const bool has_geom_prob_extent = geom_params.queryarr("prob_extent", geom_prob_extent);
   const bool has_geom_is_periodic = geom_params.queryarr("is_periodic", geom_is_periodic);

   const bool has_atmsim_prob_lo = pp_atmsim.queryarr("prob_lo", atmsim_prob_lo);
   const bool has_atmsim_prob_hi = pp_atmsim.queryarr("prob_hi", atmsim_prob_hi);
   const bool has_atmsim_prob_extent = pp_atmsim.queryarr("prob_extent", atmsim_prob_extent);
   const bool has_atmsim_is_periodic = pp_atmsim.queryarr("is_periodic", atmsim_is_periodic);

   if (has_atmsim_prob_lo && has_geom_prob_lo) {
      amrex::Abort("sim.prob_lo and geometry.prob_lo are both specified. Please use only one!");
   }
   if ((has_atmsim_prob_hi || has_atmsim_prob_extent) && !has_atmsim_prob_lo) {
      amrex::Abort("ATMSIM prefixed geometry requires sim.prob_lo together with sim.prob_hi or sim.prob_extent.");
   }
   if (has_atmsim_is_periodic && has_geom_is_periodic) {
      amrex::Abort("sim.is_periodic and geometry.is_periodic are both specified. Please use only one!");
   }
   if (has_atmsim_prob_hi && has_geom_prob_hi) {
      amrex::Abort("sim.prob_hi and geometry.prob_hi are both specified. Please use only one!");
   }
   if (has_atmsim_prob_extent && has_geom_prob_extent) {
      amrex::Abort("sim.prob_extent and geometry.prob_extent are both specified. Please use only one!");
   }
   if (has_atmsim_prob_hi || has_atmsim_prob_extent) {
      if (has_geom_prob_hi || has_geom_prob_extent) {
         amrex::Abort("ATMSIM prefixed geometry and legacy geometry.prob_hi/prob_extent are both specified. Please use only one form.");
      }
   }
   if (has_atmsim_prob_hi && has_atmsim_prob_extent) {
      amrex::Vector<amrex::Real> upper_from_extent(atmsim_prob_extent.size(), 0.0);
      for (int i = 0; i < static_cast<int>(atmsim_prob_extent.size()); ++i) {
         upper_from_extent[i] = (i < static_cast<int>(atmsim_prob_lo.size()) ? atmsim_prob_lo[i] : 0.0) + atmsim_prob_extent[i];
      }
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
         upper_from_extent.size() == atmsim_prob_hi.size(),
         "sim.prob_hi and sim.prob_extent have inconsistent lengths.");
      for (int i = 0; i < static_cast<int>(atmsim_prob_hi.size()); ++i) {
         const amrex::Real lo = (i < static_cast<int>(atmsim_prob_lo.size()) ? atmsim_prob_lo[i] : 0.0);
         const amrex::Real scale = std::max({std::abs(lo), std::abs(atmsim_prob_extent[i]), std::abs(atmsim_prob_hi[i])});
         const amrex::Real tol = amrex::Real(100.0) * std::numeric_limits<amrex::Real>::epsilon() * scale;
         if (std::abs(upper_from_extent[i] - atmsim_prob_hi[i]) > tol) {
            amrex::Abort("sim.prob_hi and sim.prob_extent are both specified but inconsistent.");
         }
      }
   }

   if (has_atmsim_prob_lo) {
      geom_params.addarr("prob_lo", atmsim_prob_lo);
   }
   if (has_atmsim_prob_hi) {
      geom_params.addarr("prob_hi", atmsim_prob_hi);
   } else if (has_atmsim_prob_extent) {
      amrex::Vector<amrex::Real> upper_from_extent(atmsim_prob_extent.size(), 0.0);
      for (int i = 0; i < static_cast<int>(atmsim_prob_extent.size()); ++i) {
         upper_from_extent[i] = (i < static_cast<int>(atmsim_prob_lo.size()) ? atmsim_prob_lo[i] : 0.0) + atmsim_prob_extent[i];
      }
      geom_params.addarr("prob_hi", upper_from_extent);
   }
   if (has_atmsim_is_periodic) {
      geom_params.addarr("is_periodic", atmsim_is_periodic);
   }

}

static void atmsim_flush_fortran_units () {}

void register_exit_flush ()
{
    std::atexit([]() {
        if (amrex::Initialized()) {
            std::cout.flush();
            std::clog.flush();
            std::cerr.flush();
            atmsim_flush_fortran_units();
            std::fflush(nullptr);
            std::fputs("ATMSIM: exit() was called while AMReX was still initialized, so the run "
                       "stopped before finishing; the reason should be printed above (a "
                       "Fortran STOP in a coupled library such as LSM-MP, an error exit in "
                       "ATMSIM, or an amrex::Abort under an MPI whose MPI_Abort calls exit()). "
                       "Reporting failure whatever exit status was requested.\n",
                       stderr);
            std::fflush(stderr);
#ifdef AMREX_USE_MPI
            static bool aborting = false;
            int mpi_init_flag = 0, mpi_finalized_flag = 0;
            MPI_Initialized(&mpi_init_flag);
            MPI_Finalized(&mpi_finalized_flag);
            if (mpi_init_flag && !mpi_finalized_flag && !aborting) {
                aborting = true;
                MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
            }
#endif
            std::_Exit(EXIT_FAILURE);
        }
    });
}

int main (int argc, char* argv[])
{

auto mpi_shutdown_exit = [](int code) {
#ifdef AMREX_USE_MPI
    MPI_Finalize();
#endif
    return code;
};

#if defined(AMREX_MPI_THREAD_MULTIPLE)
    int requested = MPI_THREAD_MULTIPLE;
    int provided = -1;
    MPI_Init_thread(&argc, &argv, requested, &provided);
#elif defined(AMREX_USE_MPI)
    MPI_Init(&argc, &argv);
#endif

    if (argc < 2) {
        ATMSIM::print_usage(MPI_COMM_WORLD, std::cout);
        ATMSIM::emit_error(
            MPI_COMM_WORLD, "No input file provided. Exiting!!");
        return mpi_shutdown_exit(1);
    }

    for (auto i = 1; i < argc; i++) {
        if (std::string(argv[i]) == "--validate-input") {
            return mpi_shutdown_exit(atmsim_preflight::run(argc, argv));
        }
    }

    for (auto i = 1; i < argc; i++) {
        const std::string param(argv[i]);
        if ((param == "--help") || (param == "-h") || (param == "--usage")) {
            ATMSIM::emit_banner(MPI_COMM_WORLD, std::cout);
            ATMSIM::print_usage(MPI_COMM_WORLD, std::cout);
            return mpi_shutdown_exit(0);
        }
    }

    if (argc >= 2) {
        for (auto i = 1; i < argc; i++) {
            const std::string option(argv[i]);
            if (option == "--describe" || option == "--describe-json" || option == "--describe-yaml_output") {
                int rank = 0;
#ifdef AMREX_USE_MPI
                MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
                if (rank == 0) {
                    if (option == "--describe-json") {
                        ATMSIM::emitBuildInfoJSON(std::cout);
                    } else if (option == "--describe-yaml_output") {
                        ATMSIM::emitBuildInfoYAML(std::cout);
                    } else {
                        ATMSIM::emitBuildInfo(std::cout);
                    }
                }
                return mpi_shutdown_exit(0);
            }
        }
    }

    if (!strchr(argv[1], '=') && !amrex::FileSystem::Exists(std::string(argv[1])))
    {
        ATMSIM::print_usage(MPI_COMM_WORLD, std::cout);
        ATMSIM::emit_error(
            MPI_COMM_WORLD, "Input file does not exist = " +
                                std::string(argv[1]) + ". Exiting!!");
        return mpi_shutdown_exit(1);
    }

    amrex::Initialize(argc,argv,true,MPI_COMM_WORLD,add_par);

    register_exit_flush();

    if (argc > 1 && std::string(argv[1]).find('=') == std::string::npos) {
        VerifyUniqueInputs(argv[1]);
    }

    if (!strchr(argv[1], '=')) {
      input_file_name = argv[1];
    }

    BL_PROFILE_VAR("main()", pmain);

    const double strt_total = amrex::second();

    {
        ATMSIM sim;

        sim.InitData();

        sim.Evolve();

        double end_total = amrex::second() - strt_total;

        ParallelDescriptor::ReduceRealMax(end_total ,ParallelDescriptor::IOProcessorNumber());
        if (sim.Verbose()) {
            amrex::Print() << "\nTotal Time: " << end_total << '\n';
        }
    }

    BL_PROFILE_VAR_STOP(pmain);


    amrex::Finalize();
#ifdef AMREX_USE_MPI
    MPI_Finalize();
#endif
}
