#ifndef ATMSIM_MESO_NEST_HIERARCHY_H_
#define ATMSIM_MESO_NEST_HIERARCHY_H_

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <AMReX_Box.H>
#include <AMReX_IntVect.H>

namespace atmsim_meso_nest {

struct MesoNestFileMeta {
    std::string path;
    int level = 0;
    int file_ordinal = 0;

    int nx = 0;
    int ny = 0;
    int nz = 0;

    int parent_origin_x = 0;
    int parent_origin_y = 0;
    int parent_refine_ratio = 1;

    double dx = 0.0;
    double dy = 0.0;

    bool grid_id_present = false;
    int grid_id = -1;

    bool parent_id_present = false;
    int parent_id = -1;

    bool start_time_present = false;
    double start_time = 0.0;
    std::string start_stamp;
};

struct MesoNestNode {
    MesoNestFileMeta meta;
    int parent_position = -1;
    int lo_x = 0;
    int lo_y = 0;
    int hi_x = -1;
    int hi_y = -1;
    std::string grid_chain;

    [[nodiscard]] amrex::Box global_box_input_z () const noexcept
    {
        return amrex::Box(amrex::IntVect(lo_x, lo_y, 0),
                          amrex::IntVect(hi_x, hi_y, meta.nz - 1));
    }

    [[nodiscard]] amrex::Box local_box_input_z () const noexcept
    {
        const int r = meta.parent_refine_ratio;
        const int x0 = r * meta.parent_origin_x;
        const int y0 = r * meta.parent_origin_y;
        return amrex::Box(amrex::IntVect(x0, y0, 0),
                          amrex::IntVect(x0 + meta.nx - 1, y0 + meta.ny - 1, meta.nz - 1));
    }

    [[nodiscard]] amrex::Box planar_box () const noexcept
    {
        return amrex::Box(amrex::IntVect(lo_x, lo_y, 0),
                          amrex::IntVect(hi_x, hi_y, 0));
    }
};

struct MesoNestHierarchy {
    std::vector<std::vector<MesoNestNode>> levels;

    [[nodiscard]] bool empty () const noexcept { return levels.empty(); }

    [[nodiscard]] bool level_populated (int lev) const noexcept
    {
        return lev >= 0 && lev < static_cast<int>(levels.size()) && !levels[lev].empty();
    }
};

enum class PeerContact {
    NoContact,
    TouchAtCorner,
    TouchAlongFace,
    Overlapping
};

[[nodiscard]] inline PeerContact
classify_peer_contact (int first_lo_x, int first_lo_y, int first_hi_x, int first_hi_y,
                          int second_lo_x, int second_lo_y, int second_hi_x, int second_hi_y) noexcept
{
    const bool x_intersects = (first_lo_x <= second_hi_x && second_lo_x <= first_hi_x);
    const bool y_intersects = (first_lo_y <= second_hi_y && second_lo_y <= first_hi_y);
    if (x_intersects && y_intersects) {
        return PeerContact::Overlapping;
    }
    const bool x_adjacent = (first_lo_x <= second_hi_x + 1 && second_lo_x <= first_hi_x + 1);
    const bool y_adjacent = (first_lo_y <= second_hi_y + 1 && second_lo_y <= first_hi_y + 1);
    if (x_adjacent && y_adjacent) {
        if (x_intersects || y_intersects) {
            return PeerContact::TouchAlongFace;
        }
        return PeerContact::TouchAtCorner;
    }
    return PeerContact::NoContact;
}

inline std::string
format_cell_rect (int lo_x, int lo_y, int hi_x, int hi_y)
{
    std::ostringstream os;
    os << "(" << lo_x << "," << lo_y << ")..(" << hi_x << "," << hi_y << ")";
    return os.str();
}

inline bool
build_meso_nest_hierarchy (const std::vector<std::vector<MesoNestFileMeta>>& meta_by_level,
                          const std::vector<amrex::IntVect>& ref_ratios,
                          int base_domain_nz,
                          MesoNestHierarchy& out,
                          std::string& error)
{
    out.levels.clear();
    error.clear();

    if (meta_by_level.empty() || meta_by_level[0].empty()) {
        error = "MESOInput hierarchy requires at least one mesoinput file at level 0 (sim.nc_init_file_0).";
        return false;
    }

    const int nlev = static_cast<int>(meta_by_level.size());
    out.levels.resize(nlev);

    std::map<int, std::string> claimed_grid_ids;

    for (std::size_t k0 = 0; k0 < meta_by_level[0].size(); ++k0) {
        const MesoNestFileMeta& m0 = meta_by_level[0][k0];
        if (m0.nx <= 0 || m0.ny <= 0 || m0.nz <= 0) {
            error = "MESOInput file '" + m0.path + "' at level 0 has non-positive grid dimensions (" +
                    std::to_string(m0.nx) + " x " + std::to_string(m0.ny) + " x " +
                    std::to_string(m0.nz) + ").";
            return false;
        }
        if (base_domain_nz > 0 && m0.nz < base_domain_nz) {
            error = "MESOInput file '" + m0.path + "' at level 0 has " + std::to_string(m0.nz) +
                    " vertical layers, fewer than ATMSIM domain amr.n_cell[2] = " +
                    std::to_string(base_domain_nz) + ".";
            return false;
        }
        MesoNestNode root;
        root.meta = m0;
        root.parent_position = -1;
        root.lo_x = 0;
        root.lo_y = 0;
        root.hi_x = m0.nx - 1;
        root.hi_y = m0.ny - 1;
        if (m0.grid_id_present) {
            if (k0 == 0) {
                claimed_grid_ids[m0.grid_id] = m0.path;
            }
            root.grid_chain = std::to_string(m0.grid_id);
        }
        out.levels[0].push_back(std::move(root));
    }

    const int root_layer_count = out.levels[0][0].meta.nz;

    for (int lev = 1; lev < nlev; ++lev) {
        if (meta_by_level[lev].empty()) {
            continue;
        }

        if (out.levels[lev - 1].empty()) {
            error = "MESOInput level " + std::to_string(lev) + " (file '" + meta_by_level[lev][0].path +
                    "') requires parent level " + std::to_string(lev - 1) +
                    " to also be initialized from mesoinput (sim.nc_init_file_" +
                    std::to_string(lev - 1) + "); ATMSIM-only levels are only supported finer than "
                    "MESO-initialized levels.";
            return false;
        }

        if (lev - 1 >= static_cast<int>(ref_ratios.size())) {
            error = "MESOInput level " + std::to_string(lev) +
                    " has no corresponding refinement ratio entry in amr.ref_ratio_vect.";
            return false;
        }

        const amrex::IntVect& level_ref_ratio = ref_ratios[lev - 1];
        const auto& parents = out.levels[lev - 1];
        const bool several_parents = (lev > 1 && parents.size() > 1);

        std::map<int, int> parent_position_by_id;
        for (int p = 0; p < static_cast<int>(parents.size()); ++p) {
            if (parents[p].meta.grid_id_present) {
                parent_position_by_id[parents[p].meta.grid_id] = p;
            } else if (several_parents) {
                error = "MESOInput file '" + parents[p].meta.path + "' at level " +
                        std::to_string(lev - 1) +
                        " is missing global attribute GRID_ID, which is required to resolve "
                        "children at level " + std::to_string(lev) + " among multiple sibling parents.";
                return false;
            }
        }

        out.levels[lev].reserve(meta_by_level[lev].size());

        for (int idx = 0; idx < static_cast<int>(meta_by_level[lev].size()); ++idx) {
            const MesoNestFileMeta& m = meta_by_level[lev][idx];

            if (m.nx <= 0 || m.ny <= 0 || m.nz <= 0) {
                error = "MESOInput file '" + m.path + "' at level " + std::to_string(lev) +
                        " has non-positive grid dimensions (" + std::to_string(m.nx) + " x " +
                        std::to_string(m.ny) + " x " + std::to_string(m.nz) + ").";
                return false;
            }

            if (base_domain_nz > 0 && m.nz < base_domain_nz) {
                error = "MESOInput file '" + m.path + "' at level " + std::to_string(lev) +
                        " has " + std::to_string(m.nz) +
                        " vertical layers, fewer than ATMSIM level-0 amr.n_cell[2] = " +
                        std::to_string(base_domain_nz) + ".";
                return false;
            }
            if (m.nz != root_layer_count) {
                error = "MESOInput file '" + m.path + "' at level " + std::to_string(lev) +
                        " has BOTTOM-TOP_GRID_DIMENSION-1 = " + std::to_string(m.nz) +
                        ", which does not match level-0 file '" + out.levels[0][0].meta.path +
                        "' (" + std::to_string(root_layer_count) +
                        "). ATMSIM expects every nested mesoinput file to carry the same eta layers "
                        "as level 0; vertical refinement is controlled solely by amr.ref_ratio_vect.";
                return false;
            }

            if (m.grid_id_present) {
                auto it = claimed_grid_ids.find(m.grid_id);
                if (it != claimed_grid_ids.end()) {
                    error = "Duplicate MESO GRID_ID = " + std::to_string(m.grid_id) +
                            " in level-" + std::to_string(lev) + " file '" + m.path +
                            "' (already used by '" + it->second + "').";
                    return false;
                }
                claimed_grid_ids[m.grid_id] = m.path;
            }

            if (m.parent_refine_ratio <= 0 ||
                m.parent_refine_ratio != level_ref_ratio[0] ||
                m.parent_refine_ratio != level_ref_ratio[1]) {
                error = "MESO input file '" + m.path + "' at level " + std::to_string(lev) +
                        " has PARENT_GRID_RATIO = " + std::to_string(m.parent_refine_ratio) +
                        ", but ATMSIM expects horizontal refinement ratios x=" +
                        std::to_string(level_ref_ratio[0]) + ", y=" +
                        std::to_string(level_ref_ratio[1]) +
                        ". Update amr.ref_ratio or amr.ref_ratio_vect to match the file.";
                return false;
            }

            if ((m.nx % m.parent_refine_ratio != 0) || (m.ny % m.parent_refine_ratio != 0)) {
                error = "MESO input file '" + m.path + "' at level " + std::to_string(lev) +
                        " has horizontal cell counts " + std::to_string(m.nx) + " x " +
                        std::to_string(m.ny) + ", which must both be divisible by "
                        "PARENT_GRID_RATIO = " + std::to_string(m.parent_refine_ratio) + ".";
                return false;
            }

            int chosen_parent_pos = -1;
            if (several_parents) {
                if (!m.parent_id_present) {
                    error = "MESOInput file '" + m.path + "' at level " + std::to_string(lev) +
                            " is missing global attribute PARENT_ID, which is required when "
                            "level " + std::to_string(lev - 1) + " has " +
                            std::to_string(parents.size()) + " sibling parent files.";
                    return false;
                }
                auto pit = parent_position_by_id.find(m.parent_id);
                if (pit == parent_position_by_id.end()) {
                    std::ostringstream parent_listing;
                    for (std::size_t p = 0; p < parents.size(); ++p) {
                        if (p > 0) { parent_listing << ", "; }
                        parent_listing << parents[p].meta.grid_id << " ('" << parents[p].meta.path << "')";
                    }
                    error = "MESOInput file '" + m.path + "' at level " + std::to_string(lev) +
                            " has PARENT_ID = " + std::to_string(m.parent_id) +
                            ", which does not match any parent GRID_ID at level " +
                            std::to_string(lev - 1) + " (available: " + parent_listing.str() + ").";
                    return false;
                }
                chosen_parent_pos = pit->second;
            } else {
                const MesoNestNode& lone_parent = parents[0];
                if (m.parent_id_present && lone_parent.meta.grid_id_present &&
                    m.parent_id != lone_parent.meta.grid_id) {
                    error = "MESOInput file '" + m.path + "' at level " + std::to_string(lev) +
                            " has PARENT_ID = " + std::to_string(m.parent_id) +
                            ", but the only supplied level-" + std::to_string(lev - 1) +
                            " parent file '" + lone_parent.meta.path + "' has GRID_ID = " +
                            std::to_string(lone_parent.meta.grid_id) + ".";
                    return false;
                }
                chosen_parent_pos = 0;
            }

            const MesoNestNode& parent = parents[chosen_parent_pos];

            const double r = static_cast<double>(m.parent_refine_ratio);
            if (parent.meta.dx > 0.0 && m.dx > 0.0) {
                const double dx_mismatch = std::fabs(m.dx * r - parent.meta.dx) / parent.meta.dx;
                if (dx_mismatch > 1.0e-3) {
                    error = "MESOInput file '" + m.path + "' at level " + std::to_string(lev) +
                            " has DX = " + std::to_string(m.dx) +
                            ", which is inconsistent with parent '" + parent.meta.path +
                            "' DX = " + std::to_string(parent.meta.dx) +
                            " and PARENT_GRID_RATIO = " + std::to_string(m.parent_refine_ratio) + ".";
                    return false;
                }
            }
            if (parent.meta.dy > 0.0 && m.dy > 0.0) {
                const double dy_mismatch = std::fabs(m.dy * r - parent.meta.dy) / parent.meta.dy;
                if (dy_mismatch > 1.0e-3) {
                    error = "MESOInput file '" + m.path + "' at level " + std::to_string(lev) +
                            " has DY = " + std::to_string(m.dy) +
                            ", which is inconsistent with parent '" + parent.meta.path +
                            "' DY = " + std::to_string(parent.meta.dy) +
                            " and PARENT_GRID_RATIO = " + std::to_string(m.parent_refine_ratio) + ".";
                    return false;
                }
            }

            const int parent_extent_x = m.nx / m.parent_refine_ratio;
            const int parent_extent_y = m.ny / m.parent_refine_ratio;
            if (m.parent_origin_x < 0 || m.parent_origin_y < 0 ||
                m.parent_origin_x + parent_extent_x > parent.meta.nx ||
                m.parent_origin_y + parent_extent_y > parent.meta.ny) {
                error = "MESOInput file '" + m.path + "' at level " + std::to_string(lev) +
                        " spans parent-relative cells " +
                        format_cell_rect(m.parent_origin_x, m.parent_origin_y,
                                         m.parent_origin_x + parent_extent_x - 1,
                                         m.parent_origin_y + parent_extent_y - 1) +
                        ", which exceeds resolved parent '" + parent.meta.path +
                        "' dimensions (" + std::to_string(parent.meta.nx) + " x " +
                        std::to_string(parent.meta.ny) + ").";
                return false;
            }

            if (m.start_time_present && parent.meta.start_time_present &&
                m.start_time + 1.0e-6 < parent.meta.start_time) {
                error = "MESOInput file '" + m.path + "' at level " + std::to_string(lev) +
                        " starts at " + m.start_stamp +
                        ", before its resolved parent '" + parent.meta.path + "' (" +
                        parent.meta.start_stamp + ").";
                return false;
            }

            MesoNestNode node;
            node.meta = m;
            node.parent_position = chosen_parent_pos;
            node.lo_x = m.parent_refine_ratio * (parent.lo_x + m.parent_origin_x);
            node.lo_y = m.parent_refine_ratio * (parent.lo_y + m.parent_origin_y);
            node.hi_x = node.lo_x + m.nx - 1;
            node.hi_y = node.lo_y + m.ny - 1;
            if (m.grid_id_present) {
                node.grid_chain = parent.grid_chain.empty()
                                    ? std::to_string(m.grid_id)
                                    : (parent.grid_chain + "->" + std::to_string(m.grid_id));
            }
            out.levels[lev].push_back(std::move(node));
        }

        const auto& peers = out.levels[lev];
        for (std::size_t a = 0; a < peers.size(); ++a) {
            for (std::size_t b = a + 1; b < peers.size(); ++b) {
                const PeerContact contact = classify_peer_contact(
                    peers[a].lo_x, peers[a].lo_y, peers[a].hi_x, peers[a].hi_y,
                    peers[b].lo_x, peers[b].lo_y, peers[b].hi_x, peers[b].hi_y);
                if (contact != PeerContact::NoContact) {
                    const char* kind =
                        (contact == PeerContact::Overlapping)    ? "overlap" :
                        (contact == PeerContact::TouchAlongFace)   ? "touch along a shared face" :
                                                                      "touch at a shared corner node";
                    error = "MESOInput sibling nests at level " + std::to_string(lev) + " " + kind +
                            ": '" + peers[a].meta.path + "' footprint " +
                            format_cell_rect(peers[a].lo_x, peers[a].lo_y, peers[a].hi_x, peers[a].hi_y) +
                            " and '" + peers[b].meta.path + "' footprint " +
                            format_cell_rect(peers[b].lo_x, peers[b].lo_y, peers[b].hi_x, peers[b].hi_y) +
                            ". Independently initialized sibling MESO nests must be separated by at "
                            "least one fine cell (no shared cells, staggered faces, or terrain nodes) "
                            "so initialization is independent of input file ordering.";
                    return false;
                }
            }
        }
    }

    return true;
}


[[nodiscard]] inline int
accumulated_z_ratio (const std::vector<amrex::IntVect>& ref_ratios, int lev) noexcept
{
    int z_ratio_product = 1;
    for (int l = 0; l < lev && l < static_cast<int>(ref_ratios.size()); ++l) {
        z_ratio_product *= ref_ratios[l][2];
    }
    return z_ratio_product;
}

[[nodiscard]] inline std::pair<int, int>
meso_source_z_to_parent_z (int source_low_k, int source_hi_z,
                          int parent_z_ratio,
                          int parent_domain_lo_z, int parent_domain_hi_z) noexcept
{
    const int remapped_lo = source_low_k * parent_z_ratio;
    const int remapped_hi = (source_hi_z + 1) * parent_z_ratio - 1;
    return {std::max(remapped_lo, parent_domain_lo_z), std::min(remapped_hi, parent_domain_hi_z)};
}

[[nodiscard]] inline std::pair<int, int>
meso_parent_z_to_child_z (int parent_lo_z, int parent_hi_z, int z_ratio_step) noexcept
{
    return {parent_lo_z * z_ratio_step, (parent_hi_z + 1) * z_ratio_step - 1};
}


inline bool
validate_peer_start_times (const MesoNestHierarchy& h, std::string& error)
{
    error.clear();
    for (int lev = 1; lev < static_cast<int>(h.levels.size()); ++lev) {
        const auto& peers = h.levels[lev];
        if (peers.size() <= 1) { continue; }
        if (!peers[0].meta.start_time_present) { continue; }

        const double t0 = peers[0].meta.start_time;
        for (std::size_t i = 1; i < peers.size(); ++i) {
            if (!peers[i].meta.start_time_present) { continue; }
            if (std::fabs(peers[i].meta.start_time - t0) > 1.0e-6) {
                std::ostringstream os;
                os << "LSM-MP does not support staggered start times for sibling MESO nests on "
                   << "level " << lev << ": ";
                for (std::size_t k = 0; k < peers.size(); ++k) {
                    if (k > 0) { os << ", "; }
                    os << "'" << peers[k].meta.path << "' starts at " << peers[k].meta.start_stamp
                       << " (" << std::fixed << std::setprecision(1) << peers[k].meta.start_time << " s)";
                }
                os << ". Activating an additional sibling after level " << lev
                   << " has begun integrating requires RemakeLevel, which cannot redistribute "
                      "live per-box LSM-MP soil/snowfall_src state. Use coincident start times for all "
                      "siblings on level " << lev
                   << " (either all at t=0 or all delayed to the same activation time).";
                error = os.str();
                return false;
            }
        }
    }
    return true;
}


struct LandRestartEntry {
    int level = 0;
    int slot = -1;
    std::string file;
    int lo_x = 0;
    int lo_y = 0;
    int hi_x = -1;
    int hi_y = -1;
    int nx = 0;
    int ny = 0;
    int x_origin = 0;
    int y_origin = 0;
    int grid_id = -1;
    std::string grid_chain;
    double dx = 0.0;
    double dy = 0.0;
    int soil_layer_total = 4;
    int snow_layers = 4;
};

struct LandRestartNcMeta {
    int nx = 0;
    int ny = 0;
    bool has_soil_count = false;
    int soil_layer_total = 0;
    bool has_snow_layers = false;
    int snow_layers = 0;
    bool has_extent = false;
    int lo_x = 0;
    int lo_y = 0;
    int hi_x = -1;
    int hi_y = -1;
    bool has_origin_offset = false;
    int x_origin = 0;
    int y_origin = 0;
    int grid_id = -1;
    std::string grid_chain;
};

inline bool
validate_land_restart_nc_meta (const LandRestartEntry& expected,
                                 const LandRestartNcMeta& actual,
                                 const std::string& path,
                                 std::string& error,
                                 bool fallback_footprint_match = false)
{
    error.clear();
    if (actual.nx != expected.nx || actual.ny != expected.ny) {
        error = "MultiPhys restart ArrayFile payload '" + path +
                "' has dimensions (" + std::to_string(actual.nx) + " x " +
                std::to_string(actual.ny) + "), expected (" +
                std::to_string(expected.nx) + " x " +
                std::to_string(expected.ny) + ") for level " +
                std::to_string(expected.level) + ".";
        return false;
    }
    if (!actual.has_soil_count || !actual.has_snow_layers) {
        error = "MultiPhys restart ArrayFile payload '" + path +
                "' is missing required NSOIL/NSNOW global attributes for level " +
                std::to_string(expected.level) + ".";
        return false;
    }
    if (actual.soil_layer_total != expected.soil_layer_total || actual.snow_layers != expected.snow_layers) {
        error = "MultiPhys restart ArrayFile payload '" + path +
                "' has layer counts (NSOIL=" + std::to_string(actual.soil_layer_total) +
                ", NSNOW=" + std::to_string(actual.snow_layers) +
                "), expected (NSOIL=" + std::to_string(expected.soil_layer_total) +
                ", NSNOW=" + std::to_string(expected.snow_layers) +
                ") for level " + std::to_string(expected.level) + ".";
        return false;
    }
    if (fallback_footprint_match && actual.has_extent) {
        error = "MultiPhys restart ArrayFile payload '" + path +
                "' carries stamped ATMSIM_NEST_* identity attributes, which is inconsistent with "
                "a legacy pre-stamp V1 full-setup-file manifest footprint for cropped active "
                "footprint " +
                format_cell_rect(expected.lo_x, expected.lo_y, expected.hi_x, expected.hi_y) +
                " at level " + std::to_string(expected.level) + ".";
        return false;
    }
    if (actual.has_extent) {
        if (actual.lo_x != expected.lo_x || actual.lo_y != expected.lo_y ||
            actual.hi_x != expected.hi_x || actual.hi_y != expected.hi_y) {
            error = "MultiPhys restart ArrayFile payload '" + path +
                    "' carries embedded nest footprint " +
                    format_cell_rect(actual.lo_x, actual.lo_y, actual.hi_x, actual.hi_y) +
                    ", expected " +
                    format_cell_rect(expected.lo_x, expected.lo_y, expected.hi_x, expected.hi_y) +
                    " for level " + std::to_string(expected.level) +
                    " (possible swapped or mislabeled restart file).";
            return false;
        }
        if (actual.has_origin_offset &&
            (actual.x_origin != expected.x_origin || actual.y_origin != expected.y_origin)) {
            error = "MultiPhys restart ArrayFile payload '" + path +
                    "' carries embedded payload offset (" +
                    std::to_string(actual.x_origin) + "," + std::to_string(actual.y_origin) +
                    "), expected (" +
                    std::to_string(expected.x_origin) + "," + std::to_string(expected.y_origin) +
                    ") for level " + std::to_string(expected.level) + ".";
            return false;
        }
        if (expected.grid_id >= 0 && actual.grid_id >= 0 && actual.grid_id != expected.grid_id) {
            error = "MultiPhys restart ArrayFile payload '" + path +
                    "' carries embedded GRID_ID=" + std::to_string(actual.grid_id) +
                    ", expected GRID_ID=" + std::to_string(expected.grid_id) +
                    " for level " + std::to_string(expected.level) +
                    " (possible swapped or mislabeled restart file).";
            return false;
        }
        if (!expected.grid_chain.empty() && !actual.grid_chain.empty() &&
            actual.grid_chain != expected.grid_chain) {
            error = "MultiPhys restart ArrayFile payload '" + path +
                    "' carries embedded grid_chain '" + actual.grid_chain +
                    "', expected '" + expected.grid_chain +
                    "' for level " + std::to_string(expected.level) +
                    " (possible swapped or mislabeled restart file).";
            return false;
        }
    }
    return true;
}

inline std::string
format_restart_index (const std::vector<LandRestartEntry>& entries)
{
    std::ostringstream os;
    os << "LSMMP_RESTART_MANIFEST_V1\n";
    os << "COUNT " << entries.size() << "\n";
    os << std::setprecision(17);
    for (const auto& e : entries) {
        const std::string grid_chain_text = e.grid_chain.empty() ? "-" : e.grid_chain;
        os << "NEST"
           << " " << e.level
           << " " << e.slot
           << " " << e.file
           << " " << e.lo_x
           << " " << e.lo_y
           << " " << e.hi_x
           << " " << e.hi_y
           << " " << e.nx
           << " " << e.ny
           << " " << e.grid_id
           << " " << grid_chain_text
           << " " << e.dx
           << " " << e.dy
           << " " << e.soil_layer_total
           << " " << e.snow_layers
           << "\n";
    }
    return os.str();
}

inline bool
parse_restart_index (const std::string& text,
                               std::vector<LandRestartEntry>& entries,
                               std::string& error)
{
    entries.clear();
    error.clear();

    std::istringstream in(text);
    std::string header;
    if (!std::getline(in, header) || header != "LSMMP_RESTART_MANIFEST_V1") {
        error = "Unrecognized or corrupt landmodel_restart/Manifest header '" + header + "'.";
        return false;
    }

    std::string count_keyword;
    std::size_t declared_count = 0;
    if (!(in >> count_keyword >> declared_count) || count_keyword != "COUNT") {
        error = "Corrupt landmodel_restart/Manifest: missing valid COUNT line.";
        return false;
    }

    std::string line;
    std::getline(in, line);
    while (std::getline(in, line)) {
        if (line.empty()) { continue; }
        std::istringstream ls(line);
        std::string kw;
        LandRestartEntry e;
        if (!(ls >> kw >> e.level >> e.slot >> e.file
                 >> e.lo_x >> e.lo_y >> e.hi_x >> e.hi_y
                 >> e.nx >> e.ny >> e.grid_id >> e.grid_chain
                 >> e.dx >> e.dy >> e.soil_layer_total >> e.snow_layers) || kw != "NEST") {
            error = "Corrupt landmodel_restart/Manifest record: '" + line + "'.";
            return false;
        }
        if (e.grid_chain == "-") { e.grid_chain.clear(); }
        const int used_cells_x = e.hi_x - e.lo_x + 1;
        const int used_cells_y = e.hi_y - e.lo_y + 1;
        if (e.lo_x > e.hi_x || e.lo_y > e.hi_y ||
            e.nx <= 0 || e.ny <= 0 ||
            used_cells_x > e.nx || used_cells_y > e.ny) {
            error = "Inconsistent footprint/dimensions in landmodel_restart/Manifest for '" +
                    e.file + "' at level " + std::to_string(e.level) + ".";
            return false;
        }
        entries.push_back(std::move(e));
    }

    if (entries.size() != declared_count) {
        error = "Corrupt landmodel_restart/Manifest: COUNT declared " +
                std::to_string(declared_count) + " entries, found " +
                std::to_string(entries.size()) + ".";
        return false;
    }
    return true;
}

inline bool
match_restart_level (int lev,
                            const std::vector<LandRestartEntry>& required_nests,
                            const std::vector<LandRestartEntry>& saved_manifest_entries,
                            std::vector<int>& matched_slots,
                            std::vector<std::string>& matched_files,
                            std::string& error,
                            std::vector<bool>* used_fallback_footprint = nullptr)
{
    matched_slots.clear();
    matched_files.clear();
    if (used_fallback_footprint) { used_fallback_footprint->clear(); }
    error.clear();

    std::vector<LandRestartEntry> recorded;
    for (const auto& e : saved_manifest_entries) {
        if (e.level == lev) { recorded.push_back(e); }
    }

    if (recorded.size() != required_nests.size()) {
        error = "LSM-MP restart manifest mismatch at level " + std::to_string(lev) +
                ": run expects " + std::to_string(required_nests.size()) +
                " nest(s), but checkpoint manifest records " +
                std::to_string(recorded.size()) + ".";
        return false;
    }

    std::set<std::string> claimed_files;
    std::set<int> claimed_slots;
    std::set<std::string> claimed_footprints;
    for (const auto& r : recorded) {
        const std::string footprint_label = format_cell_rect(r.lo_x, r.lo_y, r.hi_x, r.hi_y);
        if (!claimed_files.insert(r.file).second) {
            error = "Duplicate checkpoint filename '" + r.file + "' at level " +
                    std::to_string(lev) + " in landmodel_restart/Manifest.";
            return false;
        }
        if (!claimed_slots.insert(r.slot).second) {
            error = "Duplicate checkpoint slot " + std::to_string(r.slot) + " at level " +
                    std::to_string(lev) + " in landmodel_restart/Manifest.";
            return false;
        }
        if (!claimed_footprints.insert(footprint_label).second) {
            error = "Duplicate nest footprint " + footprint_label + " at level " +
                    std::to_string(lev) + " in landmodel_restart/Manifest.";
            return false;
        }
    }

    std::vector<bool> used(recorded.size(), false);
    matched_slots.resize(required_nests.size(), -1);
    matched_files.resize(required_nests.size());
    std::vector<bool> fallback_flags(required_nests.size(), false);

    for (std::size_t i = 0; i < required_nests.size(); ++i) {
        const auto& exp = required_nests[i];
        int found_idx = -1;
        bool matched_via_fallback = false;
        for (std::size_t j = 0; j < recorded.size(); ++j) {
            const auto& rec = recorded[j];
            if (rec.lo_x == exp.lo_x && rec.lo_y == exp.lo_y &&
                rec.hi_x == exp.hi_x && rec.hi_y == exp.hi_y) {
                if (found_idx >= 0) {
                    error = "Ambiguous LSM-MP restart match at level " + std::to_string(lev) +
                            " for footprint " + format_cell_rect(exp.lo_x, exp.lo_y, exp.hi_x, exp.hi_y) + ".";
                    return false;
                }
                found_idx = static_cast<int>(j);
            }
        }
        if (found_idx < 0 && exp.nx > 0 && exp.ny > 0) {
            const int whole_lo_x = exp.x_origin;
            const int whole_lo_y = exp.y_origin;
            const int whole_hi_x = exp.x_origin + exp.nx - 1;
            const int whole_hi_y = exp.y_origin + exp.ny - 1;
            const bool is_partial_window =
                (exp.lo_x >= whole_lo_x && exp.hi_x <= whole_hi_x &&
                 exp.lo_y >= whole_lo_y && exp.hi_y <= whole_hi_y) &&
                (exp.lo_x > whole_lo_x || exp.hi_x < whole_hi_x ||
                 exp.lo_y > whole_lo_y || exp.hi_y < whole_hi_y);
            if (is_partial_window) {
                for (std::size_t j = 0; j < recorded.size(); ++j) {
                    const auto& rec = recorded[j];
                    if (rec.lo_x == whole_lo_x && rec.lo_y == whole_lo_y &&
                        rec.hi_x == whole_hi_x && rec.hi_y == whole_hi_y) {
                        if (found_idx >= 0) {
                            error = "Ambiguous legacy V1 LSM-MP restart match at level " +
                                    std::to_string(lev) + " for cropped footprint " +
                                    format_cell_rect(exp.lo_x, exp.lo_y, exp.hi_x, exp.hi_y) + ".";
                            return false;
                        }
                        found_idx = static_cast<int>(j);
                        matched_via_fallback = true;
                    }
                }
            }
        }
        if (found_idx < 0) {
            error = "LSM-MP restart checkpoint at level " + std::to_string(lev) +
                    " has no payload matching active nest footprint " +
                    format_cell_rect(exp.lo_x, exp.lo_y, exp.hi_x, exp.hi_y) +
                    (exp.grid_chain.empty() ? "" : (" (grid_chain " + exp.grid_chain + ")")) + ".";
            return false;
        }
        if (used[found_idx]) {
            error = "Duplicate active nest footprint " +
                    format_cell_rect(exp.lo_x, exp.lo_y, exp.hi_x, exp.hi_y) +
                    " at level " + std::to_string(lev) + ".";
            return false;
        }
        fallback_flags[i] = matched_via_fallback;

        const auto& rec = recorded[found_idx];
        if (rec.nx != exp.nx || rec.ny != exp.ny) {
            error = "LSM-MP restart dimension mismatch for footprint " +
                    format_cell_rect(exp.lo_x, exp.lo_y, exp.hi_x, exp.hi_y) +
                    " at level " + std::to_string(lev) + ".";
            return false;
        }
        if (rec.soil_layer_total != exp.soil_layer_total || rec.snow_layers != exp.snow_layers) {
            error = "LSM-MP restart soil/snowfall_src layer mismatch for '" + rec.file + "' at level " +
                    std::to_string(lev) + ": checkpoint has NSOIL=" + std::to_string(rec.soil_layer_total) +
                    ", NSNOW=" + std::to_string(rec.snow_layers) + "; run expects NSOIL=" +
                    std::to_string(exp.soil_layer_total) + ", NSNOW=" + std::to_string(exp.snow_layers) + ".";
            return false;
        }
        if (rec.dx > 0.0 && exp.dx > 0.0 && std::fabs(rec.dx - exp.dx) > 1.0e-3 * exp.dx) {
            error = "LSM-MP restart DX mismatch for '" + rec.file + "' at level " +
                    std::to_string(lev) + ": checkpoint DX=" + std::to_string(rec.dx) +
                    ", run DX=" + std::to_string(exp.dx) + ".";
            return false;
        }
        if (rec.dy > 0.0 && exp.dy > 0.0 && std::fabs(rec.dy - exp.dy) > 1.0e-3 * exp.dy) {
            error = "LSM-MP restart DY mismatch for '" + rec.file + "' at level " +
                    std::to_string(lev) + ": checkpoint DY=" + std::to_string(rec.dy) +
                    ", run DY=" + std::to_string(exp.dy) + ".";
            return false;
        }
        if (rec.grid_id >= 0 && exp.grid_id >= 0 && rec.grid_id != exp.grid_id) {
            error = "LSM-MP restart GRID_ID mismatch for footprint " +
                    format_cell_rect(exp.lo_x, exp.lo_y, exp.hi_x, exp.hi_y) +
                    " at level " + std::to_string(lev) + ": checkpoint GRID_ID=" +
                    std::to_string(rec.grid_id) + ", run GRID_ID=" +
                    std::to_string(exp.grid_id) + ".";
            return false;
        }
        if (!rec.grid_chain.empty() && !exp.grid_chain.empty() && rec.grid_chain != exp.grid_chain) {
            error = "LSM-MP restart MESO grid_chain mismatch for footprint " +
                    format_cell_rect(exp.lo_x, exp.lo_y, exp.hi_x, exp.hi_y) +
                    " at level " + std::to_string(lev) + ": checkpoint grid_chain='" +
                    rec.grid_chain + "', run grid_chain='" + exp.grid_chain + "'.";
            return false;
        }

        used[found_idx] = true;
        matched_slots[i] = rec.slot;
        matched_files[i] = rec.file;
    }

    if (used_fallback_footprint) {
        *used_fallback_footprint = std::move(fallback_flags);
    }
    return true;
}

}

#endif
