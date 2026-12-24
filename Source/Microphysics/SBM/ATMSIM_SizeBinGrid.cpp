#include "ATMSIM_SizeBinGrid.H"
#include "ATMSIM_SBMPortableSignature.H"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace atmsim_sbm {

GridCheckResult SizeBinGrid::validate (const SizeBinGridSpec& spec)
{
    if (spec.edges.size() < 2) return {false, "spectral grid needs at least one bin"};
    if (spec.coord_unit_text.empty()) return {false, "spectral coordinate units are required"};
    for (std::size_t i = 0; i < spec.edges.size(); ++i) {
        const auto edge = spec.edges[i];
        if (!std::isfinite(edge) || edge < amrex::Real(0.0)) return {false, "edges must be finite and nonnegative"};
        if (i > 0) {
            const auto lower = spec.edges[i-1];
            if (!(lower < edge)) return {false, "edges must be strictly increasing"};
            const auto width = edge - lower;
            const auto scale = std::max(std::abs(lower), std::abs(edge));
            if (scale > amrex::Real(0.0) &&
                width < amrex::Real(1000.0) * std::numeric_limits<amrex::Real>::epsilon() * scale) {
                return {false, "spectral bin edge separation is below the relative conditioning threshold"};
            }
        }
    }
    if (spec.bin_anchors.size() != spec.edges.size() - 1) return {false, "one positive pivot is required per bin"};
    for (std::size_t i = 0; i < spec.bin_anchors.size(); ++i) {
        const auto pivot = spec.bin_anchors[i];
        if (!std::isfinite(pivot) || pivot <= amrex::Real(0.0)) return {false, "bin_anchors must be finite and positive"};
        if (!(spec.edges[i] <= pivot && pivot <= spec.edges[i+1])) return {false, "pivot must lie inside its bin"};
    }
    return {true, {}};
}

SizeBinGrid::SizeBinGrid (SizeBinGridSpec spec) : m_grid_spec(std::move(spec))
{
    const auto result = validate(m_grid_spec);
    if (!result.valid) throw std::invalid_argument("invalid spectral grid: " + result.message);
}

std::string SizeBinGrid::identity () const
{
    std::ostringstream out;
    out << "spectral-grid-v4|kind=" << static_cast<int>(m_grid_spec.grid_coordinate)
        << "|coord_unit_text=" << m_grid_spec.coord_unit_text << "|edges=";
    for (const auto x : m_grid_spec.edges) out << portable_real(x) << ',';
    out << "|bin_anchors=";
    for (const auto x : m_grid_spec.bin_anchors) out << portable_real(x) << ',';
    return out.str();
}

bool SizeBinGrid::moments_realizable (const amrex::Real C, const amrex::Real M,
                                          const amrex::Real lower, const amrex::Real upper) noexcept
{
    EdgeMapResult result;
    return try_moments_to_edges(C, M, lower, upper, result);
}

EdgeMapResult
SizeBinGrid::dual_moment_to_endpoints (const amrex::Real C, const amrex::Real M,
                                       const amrex::Real lower, const amrex::Real upper)
{
    EdgeMapResult result;
    if (!try_moments_to_edges(C, M, lower, upper, result)) {
        throw std::invalid_argument("invalid or materially non-realizable two-moment state");
    }
    return result;
}

std::pair<amrex::Real, amrex::Real>
SizeBinGrid::endpoints_to_dual_moment (const amrex::Real L, const amrex::Real H,
                                       const amrex::Real lower, const amrex::Real upper)
{
    amrex::Real C = amrex::Real(0.0);
    amrex::Real M = amrex::Real(0.0);
    if (!try_edges_to_moments(L, H, lower, upper, C, M)) {
        throw std::invalid_argument("invalid two-moment endpoint state");
    }
    return {C, M};
}

}
