#ifndef ATMSIM_SBM_STATE_MANAGER_H_
#define ATMSIM_SBM_STATE_MANAGER_H_

#include "ATMSIM_SBMCloudRainSplit.H"

#include <AMReX_MultiFab.H>

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace atmsim_sbm {

class SBMLevelStore {
public:
    SBMLevelStore (SBMSchema layout, int nlevels);

    [[nodiscard]] const SBMSchema& layout () const noexcept { return m_state_plan; }
    [[nodiscard]] int nlevels () const noexcept { return static_cast<int>(m_levels.size()); }
    [[nodiscard]] bool is_defined (int lev) const;

    void define (int lev, const amrex::BoxArray& grids,
                 const amrex::DistributionMapping& mapping,
                 double current_time, int ngrow = 0);
    void destroy (int lev);

    [[nodiscard]] const amrex::MultiFab& old_state (int lev) const;
    [[nodiscard]] double old_time (int lev) const;
    [[nodiscard]] bool old_is_ready (int lev) const;

    [[nodiscard]] const amrex::MultiFab& new_state (int lev) const;
    [[nodiscard]] double new_time (int lev) const;
    [[nodiscard]] bool new_is_ready (int lev) const;

    [[nodiscard]] amrex::MultiFab& writable_init_state (int lev);

    [[nodiscard]] amrex::MultiFab& stage_target_storage (int lev);

    bool open_step (int lev, double step_t_before, std::string& diagnostic,
                     std::optional<double> dt_min = std::nullopt);

    bool commit_stage_target (int lev, double stage_out_time,
                              bool closes_time_step,
                              std::string& diagnostic);
    bool commit_synced_state (int lev,
                                   const amrex::MultiFab& candidate,
                                   double logical_stamp,
                                   std::string& diagnostic);
    bool can_commit_synced_state (int lev,
                                        const amrex::MultiFab& candidate,
                                        double logical_stamp,
                                        std::string& diagnostic) const;
    void publish_synced_state (int lev,
                                     const amrex::MultiFab& candidate);
    bool can_swap_level (int lev, const amrex::MultiFab& candidate,
                            double logical_stamp, std::string& diagnostic) const;
    void swap_level (int lev, amrex::MultiFab&& candidate,
                        double logical_stamp);
    [[nodiscard]] bool step_in_progress (int lev) const;

    void fill_core_from_state (int lev, amrex::MultiFab& core,
                          int cloud_state_index, int rain_state_index) const;

private:
    struct TimedStatePair {
        std::unique_ptr<amrex::MultiFab> old_state;
        std::unique_ptr<amrex::MultiFab> new_state;
        double old_time{0.0};
        double new_time{0.0};
        bool old_is_ready{false};
        bool new_is_ready{false};
        bool step_in_progress{false};
    };

    [[nodiscard]] TimedStatePair& level (int lev);
    [[nodiscard]] const TimedStatePair& level (int lev) const;

    SBMSchema m_state_plan;
    SBMCloudRainSplit m_auxiliary_mapping;
    std::vector<TimedStatePair> m_levels;
};

}

#endif
