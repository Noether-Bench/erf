#include "ATMSIM_Snapshot2DCloudOptics.H"
#include "AtmSim_PlanarBoundary.H"
#include "ATMSIM_HorizontalTiles.H"

#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <cmath>
#include <limits>

using namespace amrex;

namespace plotfile_slab {
namespace {
constexpr const char* extinction_key_names[] = {"kext_qc", "kext_qi", "kext_qr",
                                            "kext_qs", "kext_qg"};

GpuArray<int, 5>
hydrometeor_indices (const MoistureSlots& mi) noexcept
{
    return {{mi.qc, mi.qi, mi.qr, mi.qs, mi.qg}};
}
}

std::string
cloud_optics_settings_error (const CloudOpticsSettings& parameters)
{
    for (int n = 0; n < 5; ++n) {
        if (!std::isfinite(parameters.extinction_coeffs[n]) || parameters.extinction_coeffs[n] < zero) {
            return std::string("sim.plot2d.cloud_optics.") +
                   extinction_key_names[n] + " must be finite and nonnegative";
        }
    }
    if (!std::isfinite(parameters.reflectance_gain) ||
        parameters.reflectance_gain <= zero) {
        return "sim.plot2d.cloud_optics.reflectance_gain must be finite and "
               "positive";
    }
    return {};
}

CloudOpticsSettings
read_optics_params ()
{
    CloudOpticsSettings parameters;
    ParmParse pp("sim.plot2d.cloud_optics");
    pp.query("kext_qc", parameters.extinction_coeffs[0]);
    pp.query("kext_qi", parameters.extinction_coeffs[1]);
    pp.query("kext_qr", parameters.extinction_coeffs[2]);
    pp.query("kext_qs", parameters.extinction_coeffs[3]);
    pp.query("kext_qg", parameters.extinction_coeffs[4]);
    pp.query("reflectance_gain", parameters.reflectance_gain);
    const auto error = cloud_optics_settings_error(parameters);
    if (!error.empty()) {
        Abort(error);
    }
    return parameters;
}

void
report_cloud_optics_params (const CloudOpticsSettings& parameters)
{
    amrex::Print output;
    output.SetPrecision(std::numeric_limits<Real>::max_digits10);
    output << "Plot2D condensevapor optics: illustrative extinction_coeffs [m^2/kg]";
    for (int n = 0; n < 5; ++n) {
        output << " " << extinction_key_names[n] << "=" << parameters.extinction_coeffs[n];
    }
    output << " reflectance_gain=" << parameters.reflectance_gain << "\n";
}

bool
cloud_optics_supported (const MoistureSlots& indices) noexcept
{
    for (int comp : hydrometeor_indices(indices)) {
        if (comp >= 0) {
            return true;
        }
    }
    return false;
}

void
compute_cloud_optics (MultiFab& dst,
                   int tau_out_index,
                   int albedo_out_index,
                   const MultiFab& cons,
                   const MoistureSlots& indices,
                   const CloudOpticsSettings& parameters,
                   const Geometry& geom,
                   const MultiFab& detJ)
{
    if (tau_out_index < 0 && albedo_out_index < 0) {
        return;
    }
    const auto error = cloud_optics_settings_error(parameters);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(error.empty(), error);
    AMREX_ALWAYS_ASSERT(tau_out_index < dst.nComp() &&
                        albedo_out_index < dst.nComp());
    AMREX_ALWAYS_ASSERT(tau_out_index < 0 || tau_out_index != albedo_out_index);
    const auto components = hydrometeor_indices(indices);
    for (int comp : components) {
        AMREX_ALWAYS_ASSERT(comp < cons.nComp());
    }
    if (!cloud_optics_supported(indices)) {
        if (tau_out_index >= 0) {
            dst.setVal(cloud_optics_nodata, tau_out_index, 1, 0);
        }
        if (albedo_out_index >= 0) {
            dst.setVal(cloud_optics_nodata, albedo_out_index, 1, 0);
        }
        return;
    }

    MultiFab tau(dst.boxArray(), dst.DistributionMap(), 1, 0);
    tau.setVal(zero);
    const bool metric_on = SolverSettings::grid_kind != MeshType::UniformSpacing;
    const auto coefficients = parameters.extinction_coeffs;
    const Real invalid = std::numeric_limits<Real>::quiet_NaN();

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(cons, TileXYOnly()); mfi.isValid(); ++mfi) {
        const auto src = cons.const_array(mfi);
        const auto out = tau.array(mfi);
        const auto metric =
            metric_on ? detJ.const_array(mfi) : Array4<const Real>{};
        ParallelFor(mfi.tilebox(),
                    [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                        Real extinction_weighted_sum = zero;
                        for (int n = 0; n < 5; ++n) {
                            if (components[n] >= 0) {
                                const Real mass = src(i, j, k, components[n]);
                                if (!Math::isfinite(mass)) {
                                    extinction_weighted_sum = invalid;
                                    break;
                                }
                                extinction_weighted_sum += coefficients[n] *
                                                 amrex::max(Real(zero), mass);
                            }
                        }
                        if (metric_on) {
                            const Real jac = metric(i, j, k);
                            extinction_weighted_sum = Math::isfinite(jac) && jac > zero
                                                ? extinction_weighted_sum * jac
                                                : invalid;
                        }
                        HostDevice::Atomic::Add(&out(i, j, 0), extinction_weighted_sum);
                    });
    }
    tau.mult(geom.CellSize(2), 0, 1, 0);
    accumulate_column_sum(tau, 0, 1);
    const Real scale = parameters.reflectance_gain;
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(dst, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const auto in = tau.const_array(mfi);
        const auto out = dst.array(mfi);
        ParallelFor(mfi.tilebox(),
                    [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                        const Real value = in(i, j, k);
                        const bool valid = Math::isfinite(value) && value >= zero;
                        if (tau_out_index >= 0) {
                            out(i, j, k, tau_out_index) = valid ? value : cloud_optics_nodata;
                        }
                        if (albedo_out_index >= 0) {
                            out(i, j, k, albedo_out_index) =
                                valid ? reflectance_from_tau(value, scale) : cloud_optics_nodata;
                        }
                    });
    }
}
}
