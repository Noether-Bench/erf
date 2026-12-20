#ifndef ATMSIM_GRID_UTILS_H_
#define ATMSIM_GRID_UTILS_H_

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <string>

#include <AMReX.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Math.H>
#include <AMReX_REAL.H>
#include <AMReX_Vector.H>

namespace atmsim_grid_utils {

struct UniformGridInfo
{
    int nx{0};
    int ny{0};
    amrex::Real dx{amrex::Real(0.0)};
    amrex::Real dy{amrex::Real(0.0)};
    amrex::Real xmin{amrex::Real(0.0)};
    amrex::Real ymin{amrex::Real(0.0)};
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
contrast_tolerance (amrex::Real lhs, amrex::Real rhs) noexcept
{
    amrex::Real scale = amrex::Real(1.0);
    const amrex::Real lhs_magnitude = amrex::Math::abs(lhs);
    const amrex::Real rhs_magnitude = amrex::Math::abs(rhs);
    if (lhs_magnitude > scale) scale = lhs_magnitude;
    if (rhs_magnitude > scale) scale = rhs_magnitude;
    const amrex::Real real_tol =
        amrex::Real(64.0) * std::numeric_limits<amrex::Real>::epsilon() * scale;
    const amrex::Real float_tol =
        amrex::Real(8.0) * static_cast<amrex::Real>(std::numeric_limits<float>::epsilon()) * scale;
    return (real_tol > float_tol) ? real_tol : float_tol;
}

inline bool
nearly_equal (amrex::Real lhs, amrex::Real rhs)
{
    return std::abs(lhs - rhs) <= contrast_tolerance(lhs, rhs);
}

inline std::string
check_uniform_axis (const amrex::Vector<amrex::Real>& coordinates,
                       int expect_count,
                       const std::string& axis_label,
                       const std::string& field_caption,
                       amrex::Real& origin,
                       amrex::Real& spacing)
{
    if (expect_count < 2) {
        return field_caption + " requires at least two " + axis_label +
               " coordinates for bilinear interpolation";
    }
    if (coordinates.size() != static_cast<amrex::Long>(expect_count)) {
        return field_caption + " has " + axis_label + " coordinate length " +
               std::to_string(coordinates.size()) + ", expected " +
               std::to_string(expect_count);
    }

    origin = coordinates.front();
    spacing = (coordinates[expect_count-1] - coordinates.front()) /
              static_cast<amrex::Real>(expect_count - 1);
    if (!std::isfinite(origin) || !std::isfinite(spacing) || spacing <= amrex::Real(0.0)) {
        return field_caption + " must have finite, strictly increasing " +
               axis_label + " coordinates with nonzero spacing";
    }

    for (int index = 1; index < expect_count; ++index) {
        const amrex::Real coordinate = coordinates[index];
        if (!std::isfinite(coordinate) || coordinate <= coordinates[index-1]) {
            return field_caption + " must have finite, strictly increasing " +
                   axis_label + " coordinates";
        }
        const amrex::Real local_step = coordinate - coordinates[index-1];
        const amrex::Real step_tolerance = std::max(
            amrex::Real(0.05) * std::abs(spacing),
            contrast_tolerance(coordinate, coordinates[index-1]));
        if (std::abs(local_step - spacing) > step_tolerance) {
            return field_caption + " has nonuniform " + axis_label +
                   " coordinates, which are not supported";
        }
    }

    return {};
}

inline std::string
check_grids_match (const UniformGridInfo& reference,
                        const UniformGridInfo& candidate,
                        const std::string& reference_label,
                        const std::string& candidate_label)
{
    if (candidate.nx != reference.nx || candidate.ny != reference.ny) {
        return candidate_label + " dimensions (" + std::to_string(candidate.nx) +
               " x " + std::to_string(candidate.ny) + ") do not match " +
               reference_label + " dimensions (" + std::to_string(reference.nx) +
               " x " + std::to_string(reference.ny) + ")";
    }

    struct GridMetricRow {
        const char* name;
        amrex::Real reference_value;
        amrex::Real candidate_metric;
    };
    const GridMetricRow values[] = {
        {"x spacing", reference.dx, candidate.dx},
        {"y spacing", reference.dy, candidate.dy},
        {"x origin", reference.xmin, candidate.xmin},
        {"y origin", reference.ymin, candidate.ymin}
    };
    for (const auto& value : values) {
        if (!nearly_equal(value.reference_value, value.candidate_metric)) {
            std::ostringstream message;
            message << candidate_label << " " << value.name << " ("
                    << value.candidate_metric << ") does not match "
                    << reference_label << " (" << value.reference_value << ")";
            return message.str();
        }
    }

    return {};
}

struct StretchSpec
{
    amrex::Real dz0{amrex::Real(0.0)};
    amrex::Real ratio{amrex::Real(1.0)};
    amrex::Real residual{amrex::Real(0.0)};
    bool uniform{false};
    bool converged{false};
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
StretchSpec
solve_stretch_ratio (amrex::Real dz0,
                   amrex::Real z_top_val,
                   int nz,
                   amrex::Real tol) noexcept
{
    StretchSpec gs;

    const amrex::Real Nz = static_cast<amrex::Real>(nz);
    if (nz < 1 || !(z_top_val > amrex::Real(0.0)) || !(dz0 > amrex::Real(0.0))) {
        return gs;
    }

    if (nz == 1 || dz0 >= z_top_val/Nz) {
        gs.dz0       = z_top_val/Nz;
        gs.ratio     = amrex::Real(1.0);
        gs.residual  = amrex::Real(0.0);
        gs.uniform   = true;
        gs.converged = true;
        return gs;
    }

    amrex::Real StretchFactor = amrex::Real(1.03);
    amrex::Real F     = dz0 * ( (std::pow(StretchFactor,Nz) - amrex::Real(1.0)) / (StretchFactor - amrex::Real(1.0)) ) - z_top_val;

    const int max_iter = 50;
    int iter = 0;
    while (amrex::Math::abs(F) > tol && iter < max_iter) {
        const amrex::Real dResid_dStretch = dz0 * ( Nz * std::pow(StretchFactor,Nz-amrex::Real(1.0)) * (StretchFactor - amrex::Real(1.0))
                                        - std::pow(StretchFactor,Nz) + amrex::Real(1.0) ) /
                                        std::pow(StretchFactor-amrex::Real(1.0),amrex::Real(2.0));
        StretchFactor -= F/dResid_dStretch;
        const amrex::Real StretchFactorMin = amrex::Real(1.0) + tol;
        StretchFactor  = (StretchFactor > StretchFactorMin) ? StretchFactor : StretchFactorMin;
        F      = dz0 * ( (std::pow(StretchFactor,Nz) - amrex::Real(1.0)) / (StretchFactor - amrex::Real(1.0)) ) - z_top_val;
        ++iter;
    }

    gs.dz0       = dz0;
    gs.ratio     = StretchFactor;
    gs.residual  = F;
    gs.uniform   = false;
    gs.converged = (amrex::Math::abs(F) <= tol);
    return gs;
}

inline StretchSpec
build_stretched_levels (amrex::Vector<amrex::Real>& zlev_vec,
                         amrex::Real dz0,
                         amrex::Real z_top_val,
                         amrex::Real tol)
{
    const int nz = static_cast<int>(zlev_vec.size()) - 1;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(nz >= 1,
        "build_stretched_levels needs a zlev_vec array of at least two entries");

    const StretchSpec gs = solve_stretch_ratio(dz0, z_top_val, nz, tol);

    amrex::Real dz = gs.dz0;
    zlev_vec[0] = amrex::Real(0.0);
    for (int k(1); k<=nz; ++k) {
        zlev_vec[k] = zlev_vec[k-1] + dz;
        dz *= gs.ratio;
    }
    zlev_vec[nz] = z_top_val;

    return gs;
}

struct LinearStencil
{
    int lower{0};
    amrex::Real weight{amrex::Real(0.0)};
    bool inside{false};
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
LinearStencil
locate_uniform_cell (amrex::Real coordinate,
                               amrex::Real origin,
                               amrex::Real spacing,
                               int grid_point_count) noexcept
{
    LinearStencil stencil;
    if (grid_point_count < 2 || spacing <= amrex::Real(0.0)) {
        return stencil;
    }

    const amrex::Real upper = origin + static_cast<amrex::Real>(grid_point_count - 1) * spacing;
    const amrex::Real lo_tol = contrast_tolerance(coordinate, origin);
    const amrex::Real hi_tol = contrast_tolerance(coordinate, upper);

    if (coordinate < origin - lo_tol || coordinate > upper + hi_tol) {
        return stencil;
    }

    const amrex::Real clamped_coord =
        (coordinate <= origin + lo_tol) ? origin :
        ((coordinate >= upper - hi_tol) ? upper : coordinate);
    const amrex::Real grid_pos = (clamped_coord - origin) / spacing;
    int lower = static_cast<int>(amrex::Math::floor(grid_pos));
    lower = (lower < grid_point_count - 1) ? lower : grid_point_count - 2;

    amrex::Real weight = grid_pos - static_cast<amrex::Real>(lower);
    weight = (weight < amrex::Real(0.0)) ? amrex::Real(0.0) :
             ((weight > amrex::Real(1.0)) ? amrex::Real(1.0) : weight);

    stencil.lower = lower;
    stencil.weight = weight;
    stencil.inside = true;
    return stencil;
}

}

#endif
