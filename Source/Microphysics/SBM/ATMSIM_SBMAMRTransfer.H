#ifndef ATMSIM_SBM_AMR_TRANSFER_H_
#define ATMSIM_SBM_AMR_TRANSFER_H_

#include "ATMSIM_SBMSchema.H"

#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>

#include <string>
#include <cstdint>
#include <optional>
#include <vector>

namespace atmsim_sbm {

class SBMStateValidator;

struct SBMTransferMemoryLedger {
    std::uint64_t start_bytes{0};
    std::uint64_t high_water_bytes{0};
    std::uint64_t shrink_collective_votes{0};
    std::vector<int> chunk_lead_components;
    void begin () noexcept;
    void sample () noexcept;
    [[nodiscard]] std::uint64_t extra_high_water_bytes () const noexcept
    { return high_water_bytes > start_bytes ? high_water_bytes - start_bytes : 0; }
};

struct SBMAMRLevelView {
    const amrex::MultiFab* spectrum{nullptr};
    double spectrum_clock{0.0};
    const amrex::MultiFab* dry_rho_field{nullptr};
    int density_index{-1};
    double dry_rho_clock{0.0};
    const amrex::MultiFab* mapped_weight{nullptr};
    int weight_component{-1};
    double weight_clock{0.0};
};

bool CoarsenMappedSpectrum (const SBMSchema& layout,
                             const SBMAMRLevelView& fine,
                             const SBMAMRLevelView& coarse,
                             const amrex::IntVect& ratio,
                             int coarse_level,
                             amrex::MultiFab& coarse_trial,
                             std::string& diagnostic,
                             int groups_per_chunk_cap = 16,
                             bool backward_chunk_order = false,
                             const SBMStateValidator* intake_gate = nullptr,
                             SBMTransferMemoryLedger* memory_ledger = nullptr,
                             std::optional<double> cross_level_step_min = std::nullopt);

bool CoarsenMappedSpectrumExclusive (const SBMSchema& layout,
                                    const SBMAMRLevelView& fine,
                                    const SBMAMRLevelView& coarse,
                                    const amrex::IntVect& ratio,
                                    int coarse_level,
                                    amrex::MultiFab& private_trial,
                                    std::string& diagnostic,
                                    int groups_per_chunk_cap = 16,
                                    bool backward_chunk_order = false,
                                    const SBMStateValidator* intake_gate = nullptr,
                                    SBMTransferMemoryLedger* memory_ledger = nullptr,
                                    std::optional<double> cross_level_step_min = std::nullopt,
                                    const amrex::MultiFab* shadowed_coarse_mask = nullptr);

bool RefineCarrierRelativeSpectrum (const SBMSchema& layout,
                                     const SBMAMRLevelView& coarse,
                                     const SBMAMRLevelView& fine_bin_target,
                                     const amrex::Geometry& parent_geometry,
                                     const amrex::Geometry& fine_grid,
                                     const amrex::IntVect& ratio,
                                     int fine_level,
                                     amrex::MultiFab& fine_trial,
                                     std::string& diagnostic,
                                     int groups_per_chunk_cap = 16,
                                     bool backward_chunk_order = false,
                                     const SBMStateValidator* intake_gate = nullptr,
                                     SBMTransferMemoryLedger* memory_ledger = nullptr);

bool RefineCarrierRelativeSpectrumExclusive (
    const SBMSchema& layout,
    const SBMAMRLevelView& coarse,
    const SBMAMRLevelView& fine_bin_target,
    const amrex::Geometry& parent_geometry,
    const amrex::Geometry& fine_grid,
    const amrex::IntVect& ratio,
    int fine_level,
    amrex::MultiFab& private_trial,
    std::string& diagnostic,
    int groups_per_chunk_cap = 16,
    bool backward_chunk_order = false,
    const SBMStateValidator* intake_gate = nullptr,
    SBMTransferMemoryLedger* memory_ledger = nullptr);

struct SBMRegridTally {
    amrex::Long cells{0};
    amrex::Long retained{0};
    amrex::Long prolong_count{0};
    amrex::Long released{0};
};

[[nodiscard]] SBMRegridTally TallyReboxCells (
    const amrex::BoxArray& prior_grids, const amrex::BoxArray& new_grids);

bool RemapReboxedSpectrumExclusive (
    const SBMSchema& layout,
    const SBMAMRLevelView& coarse,
    const amrex::MultiFab& kept_spectrum,
    const amrex::MultiFab& fine_dry_rho, int density_index,
    const amrex::MultiFab& fine_cell_weight, int weight_component,
    double logical_stamp,
    const amrex::Geometry& parent_geometry,
    const amrex::Geometry& fine_grid,
    const amrex::IntVect& ratio,
    int fine_level,
    amrex::MultiFab& private_trial,
    std::string& diagnostic,
    int groups_per_chunk_cap = 16,
    const SBMStateValidator* coarse_gate = nullptr,
    const SBMStateValidator* fine_gate = nullptr,
    SBMTransferMemoryLedger* memory_ledger = nullptr);

[[nodiscard]] bool ApplyMappedSeamCorrectionChunk (
    amrex::MultiFab& private_trial,
    const amrex::MultiFab& reflux_increment,
    const amrex::MultiFab& mapped_weight,
    const amrex::MultiFab& shadowed_coarse_mask,
    const std::vector<int>& global_comp_ids,
    amrex::MultiFab& bad_cell_mask, std::string& diagnostic);

[[nodiscard]] bool MappedSeamCorrectionMaskIsValid (
    const amrex::MultiFab& bad_cell_mask, std::string& diagnostic);

}

#endif
