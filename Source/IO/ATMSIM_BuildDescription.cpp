#include <ATMSIM.H>
#include <AMReX_buildInfo.H>
#include <AtmSim_LsmSourceGitHash.H>
#include <AtmSim_DescriptionWriter.H>
#include <climits>



#define ATMSIM_STRINGIFY_(x) #x
#define ATMSIM_STRINGIFY(x) ATMSIM_STRINGIFY_(x)

namespace {

const char* fft_backend_version ()
{
    return nullptr;
}

void emit_build_description (std::ostream& os, atmsim_description::Format format)
{
    atmsim_description::SchemaWriter writer(os, format);
    writer.value("prov_schema_rev", 1);
    writer.value("application", "ATMSIM");
    writer.put_string_or_null("source_describe", amrex::buildInfoGetGitHash(1));
    writer.value("dimension", AMREX_SPACEDIM);
    writer.value("real_bits", static_cast<int>(sizeof(amrex::Real) * CHAR_BIT));
    writer.value("particle_real_bits", static_cast<int>(sizeof(amrex::ParticleReal) * CHAR_BIT));
#if defined(AMREX_USE_CUDA)
    writer.value("gpu_backend", "cuda");
#elif defined(AMREX_USE_HIP)
    writer.value("gpu_backend", "hip");
#elif defined(AMREX_USE_SYCL)
    writer.value("gpu_backend", "sycl");
#else
    writer.value("gpu_backend", "none");
#endif

    writer.open_group("features");
#ifdef AMREX_USE_MPI
    writer.value("mpi", true);
#else
    writer.value("mpi", false);
#endif
#ifdef AMREX_USE_OMP
    writer.value("openmp", true);
#else
    writer.value("openmp", false);
#endif
    writer.value("kokkos", false);
    writer.value("particles", true);
    writer.value("fft", false);
    writer.value("arrayfile", false);
#ifdef AMREX_USE_HDF5
    writer.value("hdf5", true);
#else
    writer.value("hdf5", false);
#endif
    writer.value("multiphys", false);
    writer.value("correlated_k", false);
    writer.value("rrtmgp_amrex", false);
    writer.value("wind_farm_obj", true);
    writer.value("fire", false);
    writer.value("flood", false);
    writer.value("moving_bodies", false);
    writer.value("multiblock", false);
    writer.value("terrain_velocity", false);
    writer.value("morrison_fortran", false);
    writer.value("wsm6_fortran", false);
    writer.value("wdm6_fortran", false);
    writer.value("ml_uphys_diagnostics", false);
    writer.close_group();

    writer.open_group("compiler");
    writer.put_string_or_null("name", amrex::buildInfoGetComp());
    writer.put_string_or_null("version", amrex::buildInfoGetCompVersion());
    writer.close_group();

    writer.open_group("dependencies");
    writer.open_group("amrex");
    writer.put_string_or_null("version", amrex::Version().c_str());
    writer.close_group();
    writer.open_group("multiphys");
    writer.put_string_or_null("describe", LandModelGitHash());
    writer.close_group();
    writer.open_group("arrayfile");
    writer.value("version", nullptr);
    writer.close_group();
    writer.open_group("fft");
    writer.value("provider", nullptr);
    writer.put_string_or_null("version", fft_backend_version());
    writer.close_group();
    writer.close_group();

#ifdef AMREX_USE_MPI
    writer.open_group("mpi_standard");
    writer.value("major", STD_MAJOR_VERSION);
    writer.value("minor", STD_MINOR_VERSION);
    writer.close_group();
#else
    writer.value("mpi_standard", nullptr);
#endif
    writer.finish();
}

}

#undef ATMSIM_STRINGIFY
#undef ATMSIM_STRINGIFY_

void ATMSIM::emitBuildInfoJSON (std::ostream& os)
{
    emit_build_description(os, atmsim_description::Format::JSON);
}

void ATMSIM::emitBuildInfoYAML (std::ostream& os)
{
    emit_build_description(os, atmsim_description::Format::INDENTED);
}
