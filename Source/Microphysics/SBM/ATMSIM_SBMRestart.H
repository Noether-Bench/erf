#ifndef ATMSIM_SBM_RESTART_H_
#define ATMSIM_SBM_RESTART_H_

#include "ATMSIM_SBMCloudRainSplit.H"

#include <AMReX_MultiFab.H>

#include <cstdint>
#include <memory>
#include <string>

namespace atmsim_sbm {

[[nodiscard]] std::string restart_manifest (
    const SBMSchema& layout,
    const std::string& boundary_tag = "boundary=triply-periodic-v1",
    const std::string& mixing_tag = "");

[[nodiscard]] bool restart_manifest_matches (
    const SBMSchema& layout, const std::string& persisted,
    const std::string& boundary_tag = "boundary=triply-periodic-v1",
    const std::string& mixing_tag = "");

[[nodiscard]] bool authoritative_state_acceptable (
    const amrex::MultiFab& spectrum, const SBMSchema& layout, int level,
    std::string* diagnostic = nullptr);

class SBMStateValidator {
public:
    explicit SBMStateValidator (const SBMSchema& layout);
    ~SBMStateValidator ();
    SBMStateValidator (const SBMStateValidator&) = delete;
    SBMStateValidator& operator= (const SBMStateValidator&) = delete;

    void allocate_level_flags (int level, const amrex::BoxArray& grids,
                       const amrex::DistributionMapping& mapping);
    void release_level_flags (int level);
    [[nodiscard]] bool is_feasible (const amrex::MultiFab& spectrum, int level,
                                   std::string& diagnostic) const;

    struct Counters {
        std::uint64_t device_validation_count{0};
        std::uint64_t host_scan_count{0};
        std::uint64_t host_scan_byte_sum{0};
        std::uint64_t host_transfer_bytes{0};
        std::uint64_t passed_validation_count{0};
        std::uint64_t reduction_call_count{0};
    };
    [[nodiscard]] Counters counters () const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

[[nodiscard]] bool restart_core_agrees (const amrex::MultiFab& spectrum,
                                               const amrex::MultiFab& stored_core,
                                               const SBMCloudRainSplit& projection,
                                               int cloud_state_index, int rain_state_index,
                                               amrex::Real tolerance_factor = amrex::Real(128.0));

}

#endif
