#ifndef ATMSIM_DIAG2DUTILS_H_
#define ATMSIM_DIAG2DUTILS_H_

#include <string>

#include <AMReX_GpuQualifiers.H>
#include <AMReX_Vector.H>


namespace plotfile_slab
{

AMREX_FORCE_INLINE
bool shoc_flux_feeds_plot (bool native_pbl_owns_scalar_fluxes,
                                           bool native_pbl_has_consumed_fluxes,
                                           bool host_flux_ready) noexcept
{
    return native_pbl_owns_scalar_fluxes &&
           native_pbl_has_consumed_fluxes &&
           host_flux_ready;
}

struct Diag2DVarChoice
{
    amrex::Vector<std::string> accepted;
    amrex::Vector<std::string> unavailable;
};

Diag2DVarChoice pick_requested_diag2d_vars (const amrex::Vector<std::string>& requested,
                                                       const amrex::Vector<std::string>& available);

std::string unavailable_diag2d_message (const std::string& option_key,
                                                    const std::string& missing_var_name,
                                                    const amrex::Vector<std::string>& plottable_names);

std::string label_diag2d_param (const std::string& input_namespace,
                                          const std::string& option_key);

std::string describe_planar_count_error (int lev, int filled, int expected);

std::string describe_bad_stream_index (int which);

}

#endif
