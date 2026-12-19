#ifndef ATMSIM_SBM_DOMAIN_FACES_H_
#define ATMSIM_SBM_DOMAIN_FACES_H_

#include "ATMSIM_SBMAdvectionBoundary.H"
#include "ATMSIM_SBMSchema.H"
#include "ATMSIM_AncillaryDiffusionFace.H"
#include "AtmSim_IndexMap.H"

#include <AMReX_Orientation.H>
#include <AMReX_REAL.H>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace atmsim_sbm {

inline constexpr int domain_face_count = 2 * AMREX_SPACEDIM;

struct SBMDomainFaceConfig {
    std::array<AdvectionFaceCondition, domain_face_count> kind{};
    std::array<std::vector<amrex::Real>, domain_face_count> inflow_heights;
    std::array<atmsim_ancillary::FaceBoundaryType, domain_face_count> diffusion{};

    [[nodiscard]] bool all_periodic () const noexcept;
    [[nodiscard]] bool periodic_along (int dir) const noexcept;
    [[nodiscard]] std::string identity () const;
    [[nodiscard]] bool has_open_face () const noexcept;
};

[[nodiscard]] const char* face_label (int face) noexcept;
[[nodiscard]] const char* face_class_name (AdvectionFaceCondition kind) noexcept;
[[nodiscard]] const char* diffusion_face_class_name (atmsim_ancillary::FaceBoundaryType kind) noexcept;

[[nodiscard]] bool map_atmsim_boundary (ATMSIM_BC bc, AdvectionFaceCondition& kind,
                                     std::string& reason);

[[nodiscard]] atmsim_ancillary::FaceBoundaryType map_atmsim_diffusion (ATMSIM_BC bc) noexcept;

[[nodiscard]] bool check_inflow_profile (const SBMSchema& layout,
                                          const std::vector<amrex::Real>& z,
                                          std::string& reason);

struct SBMBoundaryBudget {
    int ncomp{0};
    std::vector<double> outward;
    std::vector<double> magnitude_flux_sum;
    std::uint64_t stage_term_mask{0};

    void reset (int components);
    [[nodiscard]] double total_outflow (int component) const;
    [[nodiscard]] double total_throughput (int component) const;
    [[nodiscard]] std::string serialize () const;
    [[nodiscard]] static bool parse (const std::string& text, int components,
                                     SBMBoundaryBudget& flux_tally,
                                     std::string& reason);
};

}

#endif
