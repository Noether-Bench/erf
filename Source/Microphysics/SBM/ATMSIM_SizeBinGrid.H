#ifndef ATMSIM_SIZE_BIN_GRID_H_
#define ATMSIM_SIZE_BIN_GRID_H_

#include <AMReX_REAL.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Math.H>

#include <cmath>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace atmsim_sbm {

enum class SpectrumAxisKind { Mass, Radius };
enum class MomentDegree { SingleMoment, DoubleMoment };

struct SizeBinGridSpec {
    SpectrumAxisKind grid_coordinate{SpectrumAxisKind::Mass};
    std::string coord_unit_text{"kg"};
    std::vector<amrex::Real> edges;
    std::vector<amrex::Real> bin_anchors;
};

struct GridCheckResult {
    bool valid{false};
    std::string message;
};

struct EdgeMapResult {
    amrex::Real L{0.0};
    amrex::Real H{0.0};
    amrex::Real moment_slack{0.0};
    amrex::Real edge_slack{0.0};
    bool snapped_to_edge{false};
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool try_moments_to_edges (const amrex::Real C, const amrex::Real M,
                                  const amrex::Real lower, const amrex::Real upper,
                                  EdgeMapResult& result) noexcept
{
    if (!amrex::Math::isfinite(C) || !amrex::Math::isfinite(M) || !amrex::Math::isfinite(lower) ||
        !amrex::Math::isfinite(upper) || lower < amrex::Real(0.0) ||
        !(lower < upper) || C < amrex::Real(0.0)) {
        return false;
    }
    const amrex::Real scale = std::abs(M) + std::abs(lower * C) + std::abs(upper * C);
    const amrex::Real moment_slack = amrex::Real(128.0) *
        std::numeric_limits<amrex::Real>::epsilon() * scale;
    const amrex::Real low_edge_residual = std::fma(upper, C, -M);
    const amrex::Real high_edge_residual = std::fma(-lower, C, M);
    if (!amrex::Math::isfinite(scale) || !amrex::Math::isfinite(moment_slack) ||
        !amrex::Math::isfinite(low_edge_residual) || !amrex::Math::isfinite(high_edge_residual) ||
        low_edge_residual < -moment_slack || high_edge_residual < -moment_slack) {
        return false;
    }
    if (C == amrex::Real(0.0)) {
        if (std::abs(M) > moment_slack) return false;
        result = {amrex::Real(0.0), amrex::Real(0.0), moment_slack,
                  moment_slack / (upper - lower), M != amrex::Real(0.0)};
        return amrex::Math::isfinite(result.edge_slack);
    }
    const amrex::Real denominator = upper - lower;
    amrex::Real L = low_edge_residual / denominator;
    amrex::Real H = high_edge_residual / denominator;
    const amrex::Real edge_slack = moment_slack / denominator;
    if (!amrex::Math::isfinite(L) || !amrex::Math::isfinite(H) || !amrex::Math::isfinite(edge_slack)) {
        return false;
    }
    const bool normalized = L < amrex::Real(0.0) || H < amrex::Real(0.0);
    if (L < amrex::Real(0.0)) L = amrex::Real(0.0);
    if (H < amrex::Real(0.0)) H = amrex::Real(0.0);
    result = {L, H, moment_slack, edge_slack, normalized};
    return true;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool try_edges_to_moments (const amrex::Real L, const amrex::Real H,
                                  const amrex::Real lower, const amrex::Real upper,
                                  amrex::Real& C, amrex::Real& M) noexcept
{
    if (!amrex::Math::isfinite(L) || !amrex::Math::isfinite(H) || !amrex::Math::isfinite(lower) ||
        !amrex::Math::isfinite(upper) || L < amrex::Real(0.0) || H < amrex::Real(0.0) ||
        lower < amrex::Real(0.0) || !(lower < upper)) {
        return false;
    }
    const amrex::Real count = L + H;
    const amrex::Real mass = std::fma(lower, L, upper * H);
    if (!amrex::Math::isfinite(count) || !amrex::Math::isfinite(mass) ||
        count < amrex::Real(0.0) || mass < amrex::Real(0.0)) {
        return false;
    }
    C = count;
    M = mass;
    return true;
}

class SizeBinGrid {
public:
    static GridCheckResult validate (const SizeBinGridSpec& spec);

    explicit SizeBinGrid (SizeBinGridSpec spec);

    [[nodiscard]] SpectrumAxisKind grid_coordinate () const noexcept { return m_grid_spec.grid_coordinate; }
    [[nodiscard]] const std::string& coord_unit_text () const noexcept { return m_grid_spec.coord_unit_text; }
    [[nodiscard]] const std::vector<amrex::Real>& edges () const noexcept { return m_grid_spec.edges; }
    [[nodiscard]] const std::vector<amrex::Real>& bin_anchors () const noexcept { return m_grid_spec.bin_anchors; }
    [[nodiscard]] int nbins () const noexcept { return static_cast<int>(m_grid_spec.edges.size()) - 1; }

    [[nodiscard]] amrex::Real pivot (const int bin) const { return m_grid_spec.bin_anchors.at(static_cast<std::size_t>(bin)); }
    [[nodiscard]] std::string identity () const;

    [[nodiscard]] static bool moments_realizable (amrex::Real C, amrex::Real M,
                                                     amrex::Real lower, amrex::Real upper) noexcept;
    [[nodiscard]] static EdgeMapResult
    dual_moment_to_endpoints (amrex::Real C, amrex::Real M,
                             amrex::Real lower, amrex::Real upper);
    [[nodiscard]] static std::pair<amrex::Real, amrex::Real>
    endpoints_to_dual_moment (amrex::Real L, amrex::Real H,
                             amrex::Real lower, amrex::Real upper);

private:
    SizeBinGridSpec m_grid_spec;
};

}

#endif
