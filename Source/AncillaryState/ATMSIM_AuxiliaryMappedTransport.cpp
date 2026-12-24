#include "ATMSIM_AuxiliaryMappedTransport.H"

#include <AMReX_Math.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cmath>
#include <limits>

namespace atmsim_ancillary {

bool SameHorizontalBoxes (const amrex::MultiFab& centered_field,
                           const amrex::MultiFab& horizontal_map)
{
    if (centered_field.DistributionMap() != horizontal_map.DistributionMap() ||
        centered_field.boxArray().size() != horizontal_map.boxArray().size()) {
        return false;
    }
    for (int index = 0; index < static_cast<int>(centered_field.boxArray().size()); ++index) {
        const auto& cell_box = centered_field.boxArray()[index];
        const auto& horizontal_map_box = horizontal_map.boxArray()[index];
        if (cell_box.smallEnd(0) != horizontal_map_box.smallEnd(0) ||
            cell_box.bigEnd(0) != horizontal_map_box.bigEnd(0) ||
            cell_box.smallEnd(1) != horizontal_map_box.smallEnd(1) ||
            cell_box.bigEnd(1) != horizontal_map_box.bigEnd(1) ||
            horizontal_map_box.smallEnd(2) != 0 || horizontal_map_box.bigEnd(2) != 0) {
            return false;
        }
    }
    return true;
}

bool SameBoxLayout (const amrex::MultiFab& lhs, const amrex::MultiFab& rhs)
{
    return lhs.boxArray() == rhs.boxArray() &&
           lhs.DistributionMap() == rhs.DistributionMap();
}

bool BuildCellMeasure (amrex::MultiFab& omega,
                             const amrex::MultiFab& detJ,
                             const amrex::MultiFab& mx,
                             const amrex::MultiFab& my,
                             std::string& diagnostic)
{
    diagnostic.clear();
    if (omega.nComp() != 1 || detJ.nComp() < 1 || mx.nComp() < 1 || my.nComp() < 1 ||
        !SameBoxLayout(omega, detJ) || !SameHorizontalBoxes(omega, mx) ||
        !SameHorizontalBoxes(omega, my) ||
        mx.boxArray() != my.boxArray() || mx.DistributionMap() != my.DistributionMap()) {
        diagnostic = "mapped measure requires a cell-centered Jacobian, matching horizontal map-factor layouts, and one output component";
        return false;
    }

    amrex::MultiFab invalid(omega.boxArray(), omega.DistributionMap(), 1, 0);
    invalid.setVal(amrex::Real(0.0));
    for (amrex::MFIter mfi(omega, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box bx = mfi.tilebox();
        const auto det = detJ.const_array(mfi);
        const auto metric_x = mx.const_array(mfi);
        const auto metric_y = my.const_array(mfi);
        const auto out = omega.array(mfi);
        const auto bad = invalid.array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const amrex::Real d = det(i, j, k, 0);
            const amrex::Real x = metric_x(i, j, 0, 0);
            const amrex::Real y = metric_y(i, j, 0, 0);
            const amrex::Real measure = d / (x * y);
            const bool valid = amrex::Math::isfinite(d) && d > amrex::Real(0.0) &&
                               amrex::Math::isfinite(x) && x > amrex::Real(0.0) &&
                               amrex::Math::isfinite(y) && y > amrex::Real(0.0) &&
                               amrex::Math::isfinite(measure) && measure > amrex::Real(0.0);
            out(i, j, k, 0) = valid ? measure : amrex::Real(0.0);
            bad(i, j, k, 0) = valid ? amrex::Real(0.0) : amrex::Real(1.0);
        });
    }

    const amrex::Real bad_cell_count = invalid.sum(0);
    if (bad_cell_count != amrex::Real(0.0)) {
        diagnostic = "detJ, horizontal map factors, and mapped measure must be finite and positive";
        return false;
    }
    return true;
}

bool BuildDryAirFaceRate (
    FaceFluxRate& rate,
    const amrex::MultiFab& x_momentum_arr,
    const amrex::MultiFab& y_momentum_arr,
    const amrex::MultiFab& omega,
    const amrex::MultiFab& ax,
    const amrex::MultiFab& ay,
    const amrex::MultiFab& az,
    const amrex::MultiFab& mf_u_yface,
    const amrex::MultiFab& mf_v_xface,
    const amrex::MultiFab& mx,
    const amrex::MultiFab& my,
    std::string& diagnostic)
{
    diagnostic.clear();
    if (!rate.is_defined() || rate.nComp() != 1 || x_momentum_arr.nComp() < 1 ||
        y_momentum_arr.nComp() < 1 || omega.nComp() < 1 || ax.nComp() < 1 ||
        ay.nComp() < 1 || az.nComp() < 1 || mf_u_yface.nComp() < 1 ||
        mf_v_xface.nComp() < 1 || mx.nComp() < 1 || my.nComp() < 1 ||
        x_momentum_arr.boxArray() != rate.dir(0).boxArray() ||
        x_momentum_arr.DistributionMap() != rate.dir(0).DistributionMap() ||
        ax.boxArray() != rate.dir(0).boxArray() ||
        ax.DistributionMap() != rate.dir(0).DistributionMap() ||
        y_momentum_arr.boxArray() != rate.dir(1).boxArray() ||
        y_momentum_arr.DistributionMap() != rate.dir(1).DistributionMap() ||
        ay.boxArray() != rate.dir(1).boxArray() ||
        ay.DistributionMap() != rate.dir(1).DistributionMap() ||
        omega.boxArray() != rate.dir(2).boxArray() ||
        omega.DistributionMap() != rate.dir(2).DistributionMap() ||
        az.boxArray() != rate.dir(2).boxArray() ||
        az.DistributionMap() != rate.dir(2).DistributionMap() ||
        !SameHorizontalBoxes(rate.dir(0), mf_u_yface) ||
        !SameHorizontalBoxes(rate.dir(1), mf_v_xface) ||
        mx.boxArray() != my.boxArray() ||
        mx.DistributionMap() != my.DistributionMap() ||
        !SameHorizontalBoxes(rate.dir(2), mx) ||
        !SameHorizontalBoxes(rate.dir(2), my)) {
        diagnostic = "mapped dry-air carrier_fields rates require matching staggered momentum, area, map-factor, and output layouts";
        return false;
    }

    for (amrex::MFIter mfi(rate.dir(0), amrex::TilingIfNotGPU());
         mfi.isValid(); ++mfi) {
        const amrex::Box bx = mfi.tilebox();
        const auto momentum = x_momentum_arr.const_array(mfi);
        const auto area = ax.const_array(mfi);
        const auto map = mf_u_yface.const_array(mfi);
        const auto out = rate.dir(0).array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            out(i, j, k, 0) = area(i, j, k, 0) * momentum(i, j, k, 0) /
                              map(i, j, 0, 0);
        });
    }
    for (amrex::MFIter mfi(rate.dir(1), amrex::TilingIfNotGPU());
         mfi.isValid(); ++mfi) {
        const amrex::Box bx = mfi.tilebox();
        const auto momentum = y_momentum_arr.const_array(mfi);
        const auto area = ay.const_array(mfi);
        const auto map = mf_v_xface.const_array(mfi);
        const auto out = rate.dir(1).array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            out(i, j, k, 0) = area(i, j, k, 0) * momentum(i, j, k, 0) /
                              map(i, j, 0, 0);
        });
    }
    for (amrex::MFIter mfi(rate.dir(2), amrex::TilingIfNotGPU());
         mfi.isValid(); ++mfi) {
        const amrex::Box bx = mfi.tilebox();
        const auto vertical_momentum_arr = omega.const_array(mfi);
        const auto area = az.const_array(mfi);
        const auto metric_x = mx.const_array(mfi);
        const auto metric_y = my.const_array(mfi);
        const auto out = rate.dir(2).array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            out(i, j, k, 0) = area(i, j, k, 0) *
                              vertical_momentum_arr(i, j, k, 0) /
                              (metric_x(i, j, 0, 0) * metric_y(i, j, 0, 0));
        });
    }

    if (!rate.dir(0).is_finite(0, 1, 0) ||
        !rate.dir(1).is_finite(0, 1, 0) ||
        !rate.dir(2).is_finite(0, 1, 0)) {
        diagnostic = "mapped dry-air carrier_fields face rates are nonfinite";
        return false;
    }
    return true;
}

bool CopyNativeDryAirRate (
    FaceFluxRate& rate,
    const amrex::MultiFab& x_momentum_arr,
    const amrex::MultiFab& y_momentum_arr,
    const amrex::MultiFab& rho_zface_store,
    std::string& diagnostic)
{
    diagnostic.clear();
    if (AMREX_SPACEDIM != 3 || !rate.is_defined() || rate.nComp() != 1 ||
        x_momentum_arr.nComp() < 1 || y_momentum_arr.nComp() < 1 || rho_zface_store.nComp() < 1) {
        diagnostic = "native mapped dry-air carrier_fields requires three dimensions, "
                     "one output component, and one component per input face";
        return false;
    }

    const amrex::MultiFab* input_face_ptrs[3] = {&x_momentum_arr, &y_momentum_arr, &rho_zface_store};
    for (int dir = 0; dir < 3; ++dir) {
        const auto& output = rate.dir(dir);
        const auto& input = *input_face_ptrs[dir];
        if (output.boxArray() != input.boxArray() ||
            output.DistributionMap() != input.DistributionMap()) {
            diagnostic = "native mapped dry-air carrier_fields input must match the "
                         "output's x/y/z face staggering and distribution map";
            return false;
        }
    }

    for (int dir = 0; dir < 3; ++dir) {
        amrex::MultiFab::Copy(rate.dir(dir), *input_face_ptrs[dir], 0, 0, 1, 0);
    }
    if (!rate.dir(0).is_finite(0, 1, 0) ||
        !rate.dir(1).is_finite(0, 1, 0) ||
        !rate.dir(2).is_finite(0, 1, 0)) {
        diagnostic = "native mapped dry-air carrier_fields face values are nonfinite";
        return false;
    }
    return true;
}

bool ComputeMaxOutgoingRate (
    const FaceFluxRate& rate,
    const amrex::MultiFab& measure,
    const amrex::MultiFab& conserved,
    const int density_index,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& inv_cell_size,
    amrex::Real& peak_rate,
    std::string& diagnostic)
{
    diagnostic.clear();
    peak_rate = amrex::Real(0.0);
    if (!rate.is_defined() || rate.nComp() != 1 ||
        !FaceLayoutMatchesCells(rate, measure) ||
        !SameBoxLayout(measure, conserved) || measure.nComp() < 1) {
        diagnostic = "mapped upwind_value-rate reduction received incompatible cell or face layouts";
        return false;
    }
    if (!CheckPositiveFiniteComponent(measure, 0, diagnostic)) return false;
    if (!CheckPositiveFiniteComponent(conserved, density_index,
                                         diagnostic)) return false;

    amrex::MultiFab cell_outgoing_rate(measure.boxArray(), measure.DistributionMap(), 1,
                              0);
    for (amrex::MFIter mfi(cell_outgoing_rate, amrex::TilingIfNotGPU()); mfi.isValid();
         ++mfi) {
        const amrex::Box bx = mfi.tilebox();
        const auto fx = rate.dir(0).const_array(mfi);
        const auto fy = rate.dir(1).const_array(mfi);
        const auto fz = rate.dir(2).const_array(mfi);
        const auto omega = measure.const_array(mfi);
        const auto rho = conserved.const_array(mfi);
        const auto out = cell_outgoing_rate.array(mfi);
        const int density_comp = density_index;
        const auto inv = inv_cell_size;
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            out(i, j, k, 0) = OutflowDemandRate(
                fx(i + 1, j, k, 0), fx(i, j, k, 0),
                fy(i, j + 1, k, 0), fy(i, j, k, 0),
                fz(i, j, k + 1, 0), fz(i, j, k, 0),
                omega(i, j, k, 0), rho(i, j, k, density_comp), inv);
        });
    }
    peak_rate = cell_outgoing_rate.max(0);
    if (!std::isfinite(peak_rate) || peak_rate < amrex::Real(0.0)) {
        diagnostic = "mapped upwind_value outgoing-rate maximum is nonfinite or negative";
        return false;
    }
    return true;
}

bool FixedDtExceedsDonorLimit (const double pinned_dt,
                                     const amrex::Real peak_out_rate,
                                     double& donor_dt_cap) noexcept
{
    donor_dt_cap = std::numeric_limits<double>::infinity();
    if (std::isfinite(peak_out_rate) &&
        peak_out_rate > amrex::Real(0.0)) {
        donor_dt_cap = 1.0 / static_cast<double>(peak_out_rate);
    }
    if (peak_out_rate == amrex::Real(0.0) || pinned_dt <= 0.0)
        return false;
    if (!std::isfinite(pinned_dt) ||
        !std::isfinite(peak_out_rate) ||
        peak_out_rate < amrex::Real(0.0)) {
        donor_dt_cap = 0.0;
        return true;
    }

    if (!std::isfinite(donor_dt_cap)) return false;
    const double scale = std::max(std::abs(pinned_dt), std::abs(donor_dt_cap));
    const double tolerance = 64.0 *
        static_cast<double>(std::numeric_limits<amrex::Real>::epsilon()) *
        scale;
    return pinned_dt - donor_dt_cap > tolerance;
}

bool CheckPositiveFiniteComponent (const amrex::MultiFab& field,
                                      const int component,
                                      std::string& diagnostic)
{
    diagnostic.clear();
    if (component < 0 || component >= field.nComp()) {
        diagnostic = "positive finite field validation received an invalid component";
        return false;
    }
    amrex::MultiFab invalid(field.boxArray(), field.DistributionMap(), 1, 0);
    invalid.setVal(amrex::Real(0.0));
    for (amrex::MFIter mfi(field, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box bx = mfi.tilebox();
        const auto values = field.const_array(mfi);
        const auto bad = invalid.array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const amrex::Real value = values(i, j, k, component);
            const bool valid = amrex::Math::isfinite(value) && value > amrex::Real(0.0);
            bad(i, j, k, 0) = valid ? amrex::Real(0.0) : amrex::Real(1.0);
        });
    }
    if (invalid.sum(0) != amrex::Real(0.0)) {
        diagnostic = "selected field component must be finite and positive in every valid cell";
        return false;
    }
    return true;
}

bool CheckFiniteComponent (const amrex::MultiFab& field,
                              const int component,
                              std::string& diagnostic)
{
    diagnostic.clear();
    if (component < 0 || component >= field.nComp()) {
        diagnostic = "finite field validation received an invalid component";
        return false;
    }
    amrex::MultiFab invalid(field.boxArray(), field.DistributionMap(), 1, 0);
    invalid.setVal(amrex::Real(0.0));
    for (amrex::MFIter mfi(field, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box bx = mfi.tilebox();
        const auto values = field.const_array(mfi);
        const auto bad = invalid.array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            bad(i, j, k, 0) = amrex::Math::isfinite(values(i, j, k, component)) ?
                amrex::Real(0.0) : amrex::Real(1.0);
        });
    }
    if (invalid.sum(0) != amrex::Real(0.0)) {
        diagnostic = "selected field component must be finite in every valid cell";
        return false;
    }
    return true;
}

amrex::Real MaxFaceDifference (const FaceFluxRate& lhs,
                                  const int left_slot,
                                  const FaceFluxRate& rhs,
                                  const int rhs_comp)
{
    AMREX_ALWAYS_ASSERT(lhs.is_defined() && rhs.is_defined());
    AMREX_ALWAYS_ASSERT(left_slot >= 0 && left_slot < lhs.nComp());
    AMREX_ALWAYS_ASSERT(rhs_comp >= 0 && rhs_comp < rhs.nComp());
    AMREX_ALWAYS_ASSERT(SameFaceLayout(lhs, rhs));
    amrex::Real maximum = amrex::Real(0.0);
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        const auto& a = lhs.dir(dir);
        const auto& b = rhs.dir(dir);
        amrex::MultiFab difference(a.boxArray(), a.DistributionMap(), 1, 0);
        for (amrex::MFIter mfi(difference, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const amrex::Box bx = mfi.tilebox();
            const auto av = a.const_array(mfi);
            const auto bv = b.const_array(mfi);
            const auto out = difference.array(mfi);
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                out(i, j, k, 0) = amrex::Math::abs(av(i, j, k, left_slot) -
                                                    bv(i, j, k, rhs_comp));
            });
        }
        maximum = amrex::max(maximum, difference.norm0(0));
    }
    return maximum;
}

void AccumulateFaceFlux (AccumulatedFaceFlux& flux_tally,
                                 const FaceFluxRate& rate,
                                 const amrex::Real weight)
{
    AMREX_ALWAYS_ASSERT(flux_tally.is_defined() && rate.is_defined());
    AMREX_ALWAYS_ASSERT(flux_tally.nComp() == rate.nComp());
    AMREX_ALWAYS_ASSERT(SameFaceLayout(flux_tally, rate));
    AMREX_ALWAYS_ASSERT(std::isfinite(weight) && weight >= amrex::Real(0.0));
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        amrex::MultiFab::Saxpy(flux_tally.dir(dir), weight, rate.dir(dir),
                               0, 0, flux_tally.nComp(), 0);
    }
}

}
