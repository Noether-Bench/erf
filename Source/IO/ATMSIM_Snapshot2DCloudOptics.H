#ifndef ATMSIM_SNAPSHOT2DCLOUDOPTICS_H_
#define ATMSIM_SNAPSHOT2DCLOUDOPTICS_H_

#include <string>

#include <AMReX_Geometry.H>
#include <AMReX_Math.H>
#include <AMReX_MultiFab.H>
#include "AtmSim_StateData.H"
#include "AtmSim_NumConst.H"

namespace plotfile_slab {

struct CloudOpticsSettings
{
    amrex::GpuArray<amrex::Real, 5> extinction_coeffs{{amrex::Real(150.), amrex::Real(65.4),
                                          amrex::Real(3.), amrex::Real(30.),
                                          amrex::Real(7.5)}};
    amrex::Real reflectance_gain = amrex::Real(7.7);
};

constexpr amrex::Real cloud_optics_nodata = amrex::Real(-999.);

std::string
cloud_optics_settings_error (const CloudOpticsSettings& parameters);
CloudOpticsSettings read_optics_params ();
void report_cloud_optics_params (const CloudOpticsSettings& parameters);
bool cloud_optics_supported (const MoistureSlots& indices) noexcept;

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
reflectance_from_tau (amrex::Real tau, amrex::Real scale) noexcept
{
    if (!amrex::Math::isfinite(tau) || tau < zero ||
        !amrex::Math::isfinite(scale) || scale <= zero) {
        return cloud_optics_nodata;
    }
    if (tau == zero) {
        return zero;
    }
    const amrex::Real value = tau > scale ? one / (one + scale / tau)
                                          : (tau / scale) / (one + tau / scale);
    return amrex::min(amrex::Real(one), amrex::max(amrex::Real(zero), value));
}

void compute_cloud_optics (amrex::MultiFab& dst,
                        int tau_out_index,
                        int albedo_out_index,
                        const amrex::MultiFab& cons,
                        const MoistureSlots& indices,
                        const CloudOpticsSettings& parameters,
                        const amrex::Geometry& geom,
                        const amrex::MultiFab& detJ);

}
#endif
