#include <algorithm>
#include <cmath>
#include <limits>

#include <AMReX.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MFIter.H>
#include <AMReX_Math.H>
#include <AMReX_Reduce.H>

#include "ATMSIM_EBALLandMask.H"
#include "ATMSIM_EBALSoilInit.H"

using namespace amrex;

bool
ebal_soil_layer_weights (const Vector<Real>& slab_depth, const Real depth, Vector<Real>& weights)
{
    weights.clear();
    if (slab_depth.empty() || !(std::isfinite(depth) && depth > Real(0.0))) { return false; }

    Vector<Real> overlap(slab_depth.size(), Real(0.0));
    Real top = Real(0.0);
    Real covered = Real(0.0);
    for (int n = 0; n < static_cast<int>(slab_depth.size()); ++n) {
        if (!(std::isfinite(slab_depth[n]) && slab_depth[n] > Real(0.0))) { return false; }
        const Real bottom = top + slab_depth[n];
        overlap[n] = std::max(Real(0.0), std::min(bottom, depth) - top);
        covered += overlap[n];
        top = bottom;
    }
    if (covered < depth * (Real(1.0) - ebal_soil_depth_rel_tol)) { return false; }

    weights.resize(slab_depth.size());
    for (int n = 0; n < static_cast<int>(slab_depth.size()); ++n) {
        weights[n] = overlap[n] / covered;
    }
    return true;
}

EBALSoilInitReport
ebal_init_soil_moisture_from_file (MultiFab& q, const MultiFab& loaded_wetness_field,
                                  const Vector<Real>& weights, const iMultiFab* land_flag_map,
                                  const Real q_lo, const Real q_hi)
{
    if (q.boxArray() != loaded_wetness_field.boxArray() ||
        q.DistributionMap() != loaded_wetness_field.DistributionMap()) {
        Abort("ebal_init_soil_moisture_from_file: the file's soil humidity_in is not on the grids "
              "of the balance's soil water");
    }
    const int layer_count = static_cast<int>(weights.size());
    if (layer_count < 1 || layer_count != loaded_wetness_field.nComp()) {
        Abort("ebal_init_soil_moisture_from_file: " + std::to_string(layer_count) +
              " layer weight(s) for a soil humidity_in field of " +
              std::to_string(loaded_wetness_field.nComp()) + " layer(s)");
    }
    ebal_assert_surface_mask_layout(land_flag_map, q, "ebal_init_soil_moisture_from_file");

    Gpu::DeviceVector<Real> weights_device(layer_count);
    Gpu::copy(Gpu::hostToDevice, weights.begin(), weights.end(), weights_device.begin());
    const Real* w = weights_device.data();

    ReduceOps<ReduceOpSum, ReduceOpSum, ReduceOpMin, ReduceOpMax, ReduceOpMax> reduce_op;
    ReduceData<Long, Long, Real, Real, Real> reduce_data(reduce_op);
    using ReduceTuple = typename decltype(reduce_data)::Type;
    const Real huge = std::numeric_limits<Real>::max();
    const Real moisture_lo_ok = q_lo - ebal_soil_value_rel_tol * std::abs(q_lo);
    const Real moisture_hi_ok = q_hi + ebal_soil_value_rel_tol * std::abs(q_hi);

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(q, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        const Array4<Real>& dst = q.array(mfi);
        const Array4<const Real>& file = loaded_wetness_field.const_array(mfi);
        const EBALLandMaskView mask = ebal_surface_mask_view(land_flag_map, mfi);
        reduce_op.eval(bx, reduce_data,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept -> ReduceTuple
        {
            if (mask.water(i, j)) { return {Long(0), Long(0), huge, -huge, -huge}; }
            Real mean = Real(0.0);
            Real lowest = huge;
            Real highest = -huge;
            for (int n = 0; n < layer_count; ++n) {
                if (w[n] > Real(0.0)) {
                    const Real value = file(i, j, k, n);
                    mean += w[n] * value;
                    lowest = amrex::min(lowest, value);
                    highest = amrex::max(highest, value);
                }
            }
            if (!amrex::Math::isfinite(mean)) { return {Long(0), Long(1), huge, -huge, -huge}; }
            mean = amrex::min(amrex::max(mean, lowest), highest);
            if (mean < moisture_lo_ok || mean > moisture_hi_ok) { return {Long(0), Long(1), huge, -huge, mean}; }
            mean = amrex::min(amrex::max(mean, q_lo), q_hi);
            dst(i, j, k) = mean;
            return {Long(1), Long(0), mean, mean, -huge};
        });
    }

    const ReduceTuple result = reduce_data.value(reduce_op);
    EBALSoilInitReport report;
    report.set_count = amrex::get<0>(result);
    report.refused_count = amrex::get<1>(result);
    report.q_min = amrex::get<2>(result);
    report.q_max = amrex::get<3>(result);
    report.refused_moisture_max = amrex::get<4>(result);
    return report;
}
