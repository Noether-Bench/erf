#ifndef ATMSIM_INTERVAL_MEANS_CHECKPOINT_H_
#define ATMSIM_INTERVAL_MEANS_CHECKPOINT_H_

#include <cmath>
#include <istream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include <AMReX_BoxArray.H>
#include <AMReX_IntVect.H>
#include <AMReX_Vector.H>

namespace atmsim_interval_means {

namespace detail {

inline bool
parse_index_vec (std::istream& input, amrex::IntVect& value)
{
    char delimiter;
    if (!(input >> delimiter) || delimiter != '(') return false;
    for (int idir = 0; idir < AMREX_SPACEDIM; ++idir) {
        if (idir > 0 && (!(input >> delimiter) || delimiter != ',')) return false;
        if (!(input >> value[idir])) return false;
    }
    return static_cast<bool>(input >> delimiter) && delimiter == ')';
}

inline bool
parse_box_list (std::istream& input, amrex::BoxArray& result)
{
    char delimiter;
    long long box_record_count;
    unsigned long long hash;
    if (!(input >> delimiter) || delimiter != '(' ||
        !(input >> box_record_count >> hash) || box_record_count < 0 ||
        box_record_count > static_cast<long long>(std::numeric_limits<int>::max())) {
        return false;
    }

    std::vector<amrex::Box> boxes;
    boxes.reserve(static_cast<std::size_t>(box_record_count));
    for (long long ibox = 0; ibox < box_record_count; ++ibox) {
        if (!(input >> delimiter) || delimiter != '(') return false;
        amrex::IntVect small, big, type;
        if (!parse_index_vec(input, small) || !parse_index_vec(input, big) ||
            !parse_index_vec(input, type) ||
            !(input >> delimiter) || delimiter != ')') {
            return false;
        }
        boxes.emplace_back(small, big, type);
    }
    if (!(input >> delimiter) || delimiter != ')') return false;

    result = boxes.empty()
        ? amrex::BoxArray{}
        : amrex::BoxArray(boxes.data(), static_cast<int>(boxes.size()));
    return true;
}

}

struct AccumLevelInfo
{
    int level{-1};
    double tally_count{0.0};
    int reset_applied{0};
    amrex::BoxArray boxes;
    amrex::Vector<int> rank_map;
};

struct Metadata
{
    int levels{0};
    int components{0};
    amrex::Vector<AccumLevelInfo> level;
};

inline bool
decode_metadata_stream (std::istream& input, Metadata& result, std::string& error)
{
    std::string title;
    if (!std::getline(input, title) || title != "ATMSIM interval means checkpoint v1") {
        error = "expected ATMSIM interval means checkpoint v1 title";
        return false;
    }
    if (!(input >> result.levels >> result.components) || result.levels < 0 ||
        result.components < 0) {
        error = "missing or invalid interval-mean level/component counts";
        return false;
    }

    result.level.clear();
    result.level.resize(result.levels);
    for (int lev = 0; lev < result.levels; ++lev) {
        auto& record = result.level[lev];
        if (!(input >> record.level >> record.tally_count >> record.reset_applied) ||
            record.level != lev || !std::isfinite(record.tally_count) ||
            record.tally_count < 0.0 ||
            (record.reset_applied != 0 && record.reset_applied != 1)) {
            error = "invalid interval-mean level record " + std::to_string(lev);
            return false;
        }

        if (!detail::parse_box_list(input, record.boxes)) {
            error = "truncated interval-mean BoxArray record for level " +
                    std::to_string(lev);
            return false;
        }
        std::string box_tail_line;
        if (!std::getline(input, box_tail_line)) {
            error = "truncated interval-mean BoxArray line for level " +
                    std::to_string(lev);
            return false;
        }

        long long rank_map_len = -1;
        if (!(input >> rank_map_len) || rank_map_len < 0 ||
            rank_map_len != static_cast<long long>(record.boxes.size())) {
            error = "invalid interval-mean processor-map size for level " +
                    std::to_string(lev);
            return false;
        }
        record.rank_map.resize(static_cast<std::size_t>(rank_map_len));
        for (long long ibox = 0; ibox < rank_map_len; ++ibox) {
            int& rank = record.rank_map[static_cast<std::size_t>(ibox)];
            if (!(input >> rank)) {
                error = "truncated interval-mean processor map for level " +
                        std::to_string(lev);
                return false;
            }
            if (rank < 0) {
                error = "invalid interval-mean processor-map rank " +
                        std::to_string(rank) + " for level " + std::to_string(lev);
                return false;
            }
        }
    }
    return true;
}

inline std::string
check_header (const Metadata& metadata,
                   int expected_num_levels,
                   int expected_num_comp,
                   const amrex::Vector<amrex::BoxArray>& expected_box_arrays)
{
    if (metadata.levels != expected_num_levels || metadata.components != expected_num_comp) {
        return "expected " + std::to_string(expected_num_levels) + " levels and " +
               std::to_string(expected_num_comp) + " components";
    }
    if (static_cast<int>(expected_box_arrays.size()) < expected_num_levels ||
        static_cast<int>(metadata.level.size()) != expected_num_levels) {
        return "interval-mean metadata level count does not match the restart";
    }
    for (int lev = 0; lev < expected_num_levels; ++lev) {
        if (!(metadata.level[lev].boxes == expected_box_arrays[lev])) {
            return "interval-mean checkpoint BoxArray does not match level " +
                   std::to_string(lev);
        }
    }
    return {};
}

inline int
metadata_reset_state (const Metadata& metadata)
{
    for (const auto& record : metadata.level) {
        if (record.reset_applied != 0) return 1;
    }
    return 0;
}

inline int
clock_reset_state (bool reset_on_time, double snapshot_time, double reset_clock_time)
{
    return reset_on_time && snapshot_time >= reset_clock_time ? 1 : 0;
}

inline bool
startup_accumulates_state (bool restarting) noexcept
{
    return !restarting;
}

inline bool
startup_clears_window (bool restarting,
                                bool accumulate_mean_vars,
                                const std::string& reset_trigger) noexcept
{
    return !restarting && accumulate_mean_vars && reset_trigger == "plotfile";
}

}

#endif
