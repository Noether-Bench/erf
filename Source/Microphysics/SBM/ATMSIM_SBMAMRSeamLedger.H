#ifndef ATMSIM_SBM_AMR_SEAM_LEDGER_H_
#define ATMSIM_SBM_AMR_SEAM_LEDGER_H_

#include "AncillaryState/ATMSIM_AuxiliaryMappedTransport.H"
#include "AncillaryState/ATMSIM_AuxiliaryStage.H"

#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_YAFluxRegister.H>

#include <memory>
#include <cstdint>
#include <string>
#include <vector>

namespace atmsim_sbm {

class SBMAMRSeamLedger {
public:
    SBMAMRSeamLedger () = default;
    SBMAMRSeamLedger (const SBMAMRSeamLedger&) = delete;
    SBMAMRSeamLedger& operator= (const SBMAMRSeamLedger&) = delete;

    void define (const amrex::BoxArray& fine_ba,
                 const amrex::BoxArray& parent_grids,
                 const amrex::DistributionMapping& fine_dm,
                 const amrex::DistributionMapping& coarse_mapping,
                 const amrex::Geometry& fine_geom,
                 const amrex::Geometry& parent_geom,
                 const amrex::IntVect& ratio,
                 int fine_level,
                 int ncomp);
    void clear ();

    bool open_window (double coarse_start_time, double coarse_stop_time,
                         int planned_fine_substeps, std::string& diagnostic);
    bool open_level_step (bool on_coarse_side, double step_t_begin,
                           double step_stop_time, std::string& diagnostic);
    bool enter_stage (bool on_coarse_side,
                      atmsim_ancillary::HostTimeScheme method, int stage,
                      double step_t_begin, std::string& diagnostic);
    bool fold_stage_rates (bool on_coarse_side,
                          const atmsim_ancillary::FaceFluxRate& committed_rate,
                          const std::vector<int>& chunk_comp_ids,
                          double ledger_time_weight,
                          std::string& diagnostic);
    bool close_stage (bool on_coarse_side, std::string& diagnostic);
    bool commit_level_step (bool on_coarse_side, double step_t_begin,
                            double step_stop_time, std::string& diagnostic);

    [[nodiscard]] bool flux_ready () const noexcept;
    [[nodiscard]] bool has_unsettled_amount () const noexcept;
    [[nodiscard]] double smallest_fine_step () const noexcept
    { return m_smallest_fine_step; }
    [[nodiscard]] std::uint64_t flux_call_tally () const noexcept
    { return m_flux_call_tally; }
    [[nodiscard]] std::uint64_t flux_sync_tally () const noexcept
    { return m_flux_sync_tally; }
    [[nodiscard]] const amrex::MultiFab& shadowed_coarse_mask () const noexcept
    { return m_parent_shadow; }
    bool reflux (amrex::MultiFab& mapped_trial,
                 std::string& diagnostic);
    bool flush_components (amrex::MultiFab& reflux_increment,
                            const std::vector<int>& global_comp_ids,
                            std::string& diagnostic);
    bool probe_commit_pending (std::string& diagnostic) const;
    bool commit_pending_amount (std::string& diagnostic);
    bool drop_pending_window (std::string& diagnostic);

private:
    struct SeamSide {
        bool step_in_progress{false};
        bool stage_open{false};
        bool step_committed{false};
        double step_t_begin{0.0};
        double step_stop_time{0.0};
        double stage_clock{0.0};
        atmsim_ancillary::HostTimeScheme method{
            atmsim_ancillary::HostTimeScheme::CompressibleThreeStage};
        int pending_stage{0};
        std::vector<unsigned char> comp_touched;
    };

    [[nodiscard]] int stage_total (atmsim_ancillary::HostTimeScheme method) const noexcept;
    void clear_edge (SeamSide& side) const;
    bool all_ranks_verdict (bool rank_ok, const std::string& local_failure_text,
                           const char* peer_failure_text,
                           std::string& diagnostic) const;

    std::unique_ptr<amrex::YAFluxRegister> m_ya_ledger;
    amrex::MultiFab m_parent_shadow;
    amrex::BoxArray m_fine_ba;
    amrex::BoxArray m_coarse_boxes;
    amrex::DistributionMapping m_fine_dm;
    amrex::DistributionMapping m_coarse_mapping;
    amrex::Geometry m_fine_geom;
    amrex::Geometry m_coarse_grid;
    amrex::IntVect m_ratio{1};
    int m_fine_level{0};
    int m_ncomp{0};

    bool m_window_open{false};
    bool m_coarse_step_committed{false};
    bool m_flux_applied{false};
    std::vector<unsigned char> m_comp_touched;
    bool m_mcoef_drained{true};
    double m_window_start{0.0};
    double m_window_stop{0.0};
    double m_smallest_fine_step{0.0};
    int m_planned_substeps{0};
    int m_substeps_done{0};
    std::uint64_t m_flux_call_tally{0};
    std::uint64_t m_flux_sync_tally{0};
    SeamSide m_coarse_seam;
    SeamSide m_fine_seam;
};

}

#endif
