#ifndef ATMSIM_INFLOW_FLUCT_STRUCT_H_
#define ATMSIM_INFLOW_FLUCT_STRUCT_H_

#include <AtmSim_StateData.H>
#include "AtmSim_Constants.H"
#include <AMReX_MultiFabUtil.H>
#include <ATMSIM_HorizontalTiles.H>
#include <AtmSim_HashRNG.H>
#include <algorithm>
#include <vector>
#include <cstdint>
#include <limits>
#include <iterator>
#include <numeric>


AMREX_ENUM(InjectionMode,
    Source, Direct, CPM, BUOYANT_W, None
);

AMREX_ENUM(RefreshVerticalMode, K, Level);

struct FaceSampleSpec {
    amrex::Box region;
    int face = 0;
    amrex::Real u = zero;
    amrex::Real v = zero;
    amrex::Real Ug = zero;
    amrex::Real height = zero;

    bool inflow () const {
        const amrex::Real normal = (face % 2 == 0) ? u : v;
        return height > zero && ((face < 2) ? normal > zero : normal < zero);
    }
};

struct InflowFluctuation {

  public:

    ~InflowFluctuation () {}

    void init_inflow_type (const int lev,
                        const InjectionMode& disturb_type,
                        const int max_level)
    {
        if (fluct_type.size() < max_level + 1) {
            fluct_type.resize(max_level + 1, -1);
        }

        // Code stored per level for each mode, in InjectionMode order; None maps to -1
        constexpr int mode_codes[] = {0, 1, 2, 3, -1};
        const int mode = static_cast<int>(disturb_type);
        fluct_type[lev] = (mode >= 0 && mode < static_cast<int>(std::size(mode_codes)))
                        ? mode_codes[mode] : -1;
    }

    void init_inflow (const int lev,
                   const amrex::Vector<amrex::BoxArray>& subdomains_of_level,
                   const amrex::GpuArray<amrex::Real,3> dx,
                   const amrex::BoxArray& ba,
                   const amrex::DistributionMapping& dm,
                   const int ngrow_cons,
                   std::string input_namespace,
                   const amrex::Vector<amrex::IntVect> refRatio,
                   const int max_level,
                   const bool automatic = false)

    {
        ref_ratio = refRatio;
        face_sampling_enabled = automatic;

        amrex::ParmParse pp(input_namespace);

        horizontal_refresh = true;
        pp.queryAdd("perturbation_uniform_refresh", horizontal_refresh);
        vertical_refresh_kind = RefreshVerticalMode::K;
        pp.query_enum_case_insensitive("perturbation_refresh_vertical_mode", vertical_refresh_kind);
        probe_height_agl = amrex::Real(20);
        pp.queryAdd("perturbation_refresh_height", probe_height_agl);
        probe_period_s = amrex::Real(600);
        pp.queryAdd("perturbation_refresh_wind_period", probe_period_s);
        if (horizontal_refresh_enabled(lev) &&
            (!(probe_height_agl > zero) || !std::isfinite(probe_height_agl) ||
             !(probe_period_s > zero) || !std::isfinite(probe_period_s))) {
            amrex::Abort("Uniform CPM refresh requires positive, finite "
                         "perturbation_refresh_height and perturbation_refresh_wind_period");
        }

        pp.getarr("perturbation_box_dims",inflow_box_dims);
        if (face_sampling_enabled) {
            tpi_face_mask = {1, 1, 0, 1, 1, 0};
        } else {
            pp.getarr("perturbation_direction",tpi_face_mask);
        }
        if (inflow_box_dims.size() != 3) {
            amrex::Abort("perturbation_box_dims must have 3 entries (Nx Ny Nz)");
        }
        if (tpi_face_mask.size() != 6) {
            amrex::Abort("perturbation_direction must have 6 entries (x_low y_low bottom u_drift v_drift top)");
        }
        pp.get("perturbation_layers",inflow_layers);
        pp.get("perturbation_offset",inflow_offset);

        inflow_nondim_amp = zero;
        pp.queryAdd("perturbation_nondimensional",inflow_nondim_amp);

        tpi_T_free = amrex::Real(300.);
        pp.queryAdd("perturbation_T_infinity",tpi_T_free);

        inflow_intensity = zero;
        pp.queryAdd("perturbation_T_intensity",inflow_intensity);

        input_ref_speed = zero;
        pp.queryAdd("perturbation_Ug",input_ref_speed);

        input_eckert_num = amrex::Real(0.2);
        pp.queryAdd("perturbation_Ec", input_eckert_num);

        input_w_amplitude = zero;
        pp.queryAdd("perturbation_w_amp",input_w_amplitude);

        {
            int seed_is_pinned = 0;
            long random_seed = -1;
            amrex::ParmParse pp_atmsim("sim");
            pp_atmsim.query("seed_is_pinned", seed_is_pinned);
            pp_atmsim.query("random_seed", random_seed);
            inflow_seed = seed_is_pinned ? std::uint64_t(1024)
                     : ((random_seed >= 0) ? static_cast<std::uint64_t>(random_seed) : std::uint64_t(0));
        }

        fluct_k_lo = -1;
        pp.queryAdd("fluct_k_lo", fluct_k_lo);
        const bool has_k_lo = (fluct_k_lo >= 0);

        fluct_k_hi = -1;
        pp.queryAdd("fluct_k_hi", fluct_k_hi);
        const bool has_k_hi = (fluct_k_hi >= 0);

        const amrex::Real z_sentinel_val = -std::numeric_limits<amrex::Real>::max();
        fluct_z_lo = z_sentinel_val;
        pp.queryAdd("fluct_z_lo", fluct_z_lo);
        fluct_z_hi = z_sentinel_val;
        pp.queryAdd("fluct_z_hi", fluct_z_hi);
        const bool has_z_lo = fluct_z_lo != z_sentinel_val;
        const bool has_z_hi = fluct_z_hi != z_sentinel_val;
        if (has_z_lo != has_z_hi) {
            amrex::Abort("fluct_z_lo and fluct_z_hi must be specified together");
        }
        if ((has_k_lo || has_k_hi) && has_z_lo) {
            amrex::Abort("Specify either fluct_k_lo/fluct_k_hi or fluct_z_lo/fluct_z_hi, not both");
        }
        if (has_z_lo) {
            if (fluct_type[lev] != 2 && fluct_type[lev] != 3) {
                amrex::Abort("fluct_z_lo and fluct_z_hi are supported only for CPM and BUOYANT_W");
            }
            if (fluct_z_lo < zero || fluct_z_hi < zero ||
                !(fluct_z_hi > fluct_z_lo) ||
                !std::isfinite(fluct_z_lo) || !std::isfinite(fluct_z_hi)) {
                amrex::Abort("fluct_z_lo and fluct_z_hi must be finite AGL heights with 0 <= zlo < zhi");
            }
        }

        if (inflow_offset < 0) { amrex::Abort("Please provide a valid inflow cell offset value for perturbation region (ie. 0-5)"); }
        if (inflow_layers < 0) { amrex::Abort("Please provide a valid perturbation layer value (ie. 3-5)"); }
        if ((face_sampling_enabled || horizontal_refresh_enabled(lev)) && inflow_layers == 0) {
            amrex::Abort("Automatic perturbations and uniform CPM refresh require perturbation_layers > 0");
        }
        if (inflow_nondim_amp < zero) { amrex::Abort("Please provide a valid nondimensional number (ie. Ri = amrex::Real(0.042))"); }
        for (int i = 0; i < inflow_box_dims.size(); i++) {
            if (inflow_box_dims[i] < 3) { amrex::Abort("Please provide valid dimensions for perturbation boxes."); }
        }
        if (input_ref_speed   < zero) { amrex::Abort("Please provide a valid geostrophic wind speed (ie. Ug = amrex::Real(10.0) m/s)"); }
        if (fluct_type[lev] == 2 && (!(input_eckert_num > zero) || !std::isfinite(input_eckert_num))) {
            amrex::Abort("perturbation_Ec must be finite and greater than zero for CPM");
        }
        if (tpi_T_free   < zero) { amrex::Abort("Please provide a valid ambient temperature value (ie. T_0 = T_infty)"); }
        if (inflow_intensity     < zero) { amrex::Abort("Please provide a valid temperature intensity value (ie. 0-one)"); }

        amrex::BoxList candidate_box_list;

        amrex::IntVect maxBoxSize(inflow_box_dims[0],inflow_box_dims[1],inflow_box_dims[2]);

        if (tpi_face_mask[2] || tpi_face_mask[5]) { amrex::Abort("Currently not supporting z-direction flow perturbation"); }

        for (int isub = 0; isub < subdomains_of_level.size(); ++isub) {
            const amrex::BoxArray& subdomain = subdomains_of_level[isub];
            amrex::Box subdomain_bbox(subdomain.minimalBox());

            if (subdomain_bbox.numPts() != subdomain.numPts()) {
                amrex::Abort("Turbulent perturbations require rectangular subdomains. "
                             "Level " + std::to_string(lev) +
                             ", subdomain " + std::to_string(isub) +
                             " is not a rectangular region fully covered by grids.");
            }

            const amrex::IntVect& valid_lo_corner = subdomain_bbox.smallEnd();
            const amrex::IntVect& box_hi_idx = subdomain_bbox.bigEnd();

            if (face_sampling_enabled) {
                for (int face = 0; face < 4; ++face) {
                    const amrex::Box region = face_sample_box(subdomain_bbox, face);
                    if (region.ok()) { candidate_box_list.push_back(region); }
                }
                continue;
            }

            if (!has_k_lo) { fluct_k_lo = valid_lo_corner[2]; }
            if (!has_k_hi) { fluct_k_hi = box_hi_idx[2]; }

            amrex::Box west_box(amrex::IntVect(0), amrex::IntVect(1), amrex::IntVect(0));
            amrex::Box east_box(amrex::IntVect(0), amrex::IntVect(1), amrex::IntVect(0));
            amrex::Box south_box(amrex::IntVect(0), amrex::IntVect(1), amrex::IntVect(0));
            amrex::Box north_box(amrex::IntVect(0), amrex::IntVect(1), amrex::IntVect(0));

            if (tpi_face_mask[0]) {
                west_box.setSmall(amrex::IntVect(valid_lo_corner[0]+inflow_offset, valid_lo_corner[1]+tpi_face_mask[1]*inflow_offset, fluct_k_lo));
                west_box.setBig  (amrex::IntVect(valid_lo_corner[0]+(inflow_layers*inflow_box_dims[0]-1)+inflow_offset, box_hi_idx[1]-(tpi_face_mask[4]*inflow_offset), fluct_k_hi));
                amrex::PrintToFile("BoxPerturbationOutput") << " West face";
            }

            if (tpi_face_mask[3]) {
                east_box.setSmall(amrex::IntVect(box_hi_idx[0]-((inflow_layers*inflow_box_dims[0]-1)+inflow_offset), valid_lo_corner[1]+tpi_face_mask[1]*inflow_offset, fluct_k_lo));
                east_box.setBig(amrex::IntVect(box_hi_idx[0]-inflow_offset, box_hi_idx[1]-(tpi_face_mask[4]*inflow_offset), fluct_k_hi));
                amrex::PrintToFile("BoxPerturbationOutput") << " East face";
            }

            if (tpi_face_mask[1]) {
                south_box.setSmall(amrex::IntVect(valid_lo_corner[0]+tpi_face_mask[0]*inflow_offset, valid_lo_corner[1]+inflow_offset, fluct_k_lo));
                south_box.setBig(amrex::IntVect(box_hi_idx[0]-tpi_face_mask[3]*inflow_offset, valid_lo_corner[1]+((inflow_layers*inflow_box_dims[1])-1)+inflow_offset, fluct_k_hi));
                amrex::PrintToFile("BoxPerturbationOutput") << " North face";
            }

            if (tpi_face_mask[4]) {
                north_box.setSmall(amrex::IntVect(valid_lo_corner[0]+tpi_face_mask[0]*inflow_offset, box_hi_idx[1]-((inflow_layers*inflow_box_dims[1]-1)+inflow_offset), fluct_k_lo));
                north_box.setBig(amrex::IntVect(box_hi_idx[0]-tpi_face_mask[3]*inflow_offset, box_hi_idx[1]-inflow_offset, fluct_k_hi));
                amrex::PrintToFile("BoxPerturbationOutput") << " South face";
            }

            if (tpi_face_mask[0] && tpi_face_mask[1]) {
                amrex::Box west_south_overlap = west_box & south_box;
                south_box.setSmall(amrex::IntVect(west_south_overlap.bigEnd(0)+1, west_south_overlap.smallEnd(1), west_south_overlap.smallEnd(2)));
            }

            if (tpi_face_mask[3] && tpi_face_mask[1]) {
                 amrex::Box east_south_overlap = east_box & south_box;
                 south_box.setBig(amrex::IntVect(east_south_overlap.smallEnd(0)-1, east_south_overlap.bigEnd(1), east_south_overlap.bigEnd(2)));
            }

            if (tpi_face_mask[0] && tpi_face_mask[4]) {
                amrex::Box west_north_overlap = west_box & north_box;
                north_box.setSmall(amrex::IntVect(west_north_overlap.bigEnd(0)+1, west_north_overlap.smallEnd(1), west_north_overlap.smallEnd(2)));
            }

            if (tpi_face_mask[3] && tpi_face_mask[4]) {
                 amrex::Box east_north_overlap = east_box & north_box;
                 north_box.setBig(amrex::IntVect(east_north_overlap.smallEnd(0)-1, east_north_overlap.bigEnd(1), east_north_overlap.bigEnd(2)));
            }

            if (tpi_face_mask[0]) { candidate_box_list.push_back(west_box); }
            if (tpi_face_mask[1]) { candidate_box_list.push_back(south_box); }
            if (tpi_face_mask[3]) { candidate_box_list.push_back(east_box); }
            if (tpi_face_mask[4]) { candidate_box_list.push_back(north_box); }
        }

        amrex::BoxArray candidate_boxes(candidate_box_list);
        if (face_sampling_enabled) { candidate_boxes.removeOverlap(); }
        candidate_boxes.maxSize(maxBoxSize);
        if (face_sampling_enabled && candidate_boxes.empty()) {
            amrex::Abort("Automatic perturbation strips are empty; reduce perturbation_offset");
        }

        const int num_levels = max_level + 1;
        if (fluct_boxes.size() < num_levels) {
            fluct_boxes.resize(num_levels);
            fluct_wind_mag.resize(num_levels);
            fluct_ref_speed.resize(num_levels);
            fluct_wind_dir.resize(num_levels);
            fluct_net_zero.resize(num_levels);
            fluct_interval.resize(num_levels);
            fluct_elapsed.resize(num_levels);
            fluct_amp.resize(num_levels);
            fluct_update_count.resize(num_levels);
            fluct_layer_updates.resize(num_levels);
            fluct_cells.resize(num_levels);
            fluct_last.resize(num_levels);
            inflow_box_length.resize(num_levels);
            inflow_box_width.resize(num_levels);
            inflow_box_height.resize(num_levels);
            inflow_ref_length.resize(num_levels);
            face_sample_mask.resize(num_levels);
            face_next_update.resize(num_levels, -1.0);
            face_ready.resize(num_levels, 0);
            horizontal_timer.resize(num_levels);
            layer_timers.resize(num_levels);
            region_k_lo.resize(num_levels);
            region_k_hi.resize(num_levels);
            active_k_lo.resize(num_levels);
            active_k_hi.resize(num_levels);
            z_bounds_wait.resize(num_levels, 0);
            z_bounds_on.resize(num_levels, 0);
            z_lo_request.resize(num_levels, -one);
            z_hi_request.resize(num_levels, -one);
        }
        horizontal_timer[lev] = RefreshTimer{};

        fluct_boxes[lev] = candidate_boxes;

        fluct_wind_mag[lev].resize(fluct_boxes[lev].size(), zero);
        fluct_ref_speed[lev].resize(fluct_boxes[lev].size(), zero);
        fluct_wind_dir[lev].resize(fluct_boxes[lev].size(), zero);
        fluct_net_zero[lev].resize(fluct_boxes[lev].size(), zero);

        fluct_interval[lev].resize(fluct_boxes[lev].size(), -one);
        fluct_elapsed[lev].resize(fluct_boxes[lev].size(), zero);
        fluct_amp[lev].resize(fluct_boxes[lev].size(), zero);
        fluct_update_count[lev].resize(fluct_boxes[lev].size(), 0);

        if (fluct_type[lev] == 3) {
            fluct_cells[lev].define(convert(ba, amrex::IntVect(0,0,1)), dm, 1, ngrow_cons);
        } else {
            fluct_cells[lev].define(ba, dm, 1, ngrow_cons);
        }
        fluct_cells[lev].setVal(0.);
        if (fluct_type[lev] == 2 || fluct_type[lev] == 3) {
            fluct_last[lev].define(fluct_cells[lev].boxArray(), dm, 1, 0);
            fluct_last[lev].setVal(zero);
        }
        region_k_lo[lev] = fluct_cells[lev].boxArray().minimalBox().smallEnd(2);
        region_k_hi[lev] = fluct_cells[lev].boxArray().minimalBox().bigEnd(2);
        active_k_lo[lev] = region_k_lo[lev];
        active_k_hi[lev] = fluct_type[lev] == 3 ? fluct_boxes[lev].minimalBox().bigEnd(2) : region_k_hi[lev];
        z_bounds_wait[lev] = has_z_lo;
        z_bounds_on[lev] = 0;
        z_lo_request[lev] = fluct_z_lo;
        z_hi_request[lev] = fluct_z_hi;
        layer_timers[lev].assign(region_k_hi[lev] - region_k_lo[lev] + 1, RefreshTimer{});
        fluct_layer_updates[lev].assign(fluct_boxes[lev].size(),
                                  amrex::Vector<int>(region_k_count(lev), 0));
        if (face_sampling_enabled) {
            face_sample_mask[lev].define(fluct_cells[lev].boxArray(), dm, 1, 0);
            face_sample_mask[lev].setVal(zero);
            face_next_update[lev] = -1.0;
            face_ready[lev] = 0;
            fluct_interval[lev].assign(fluct_boxes[lev].size(), -one);
            fluct_elapsed[lev].assign(fluct_boxes[lev].size(), zero);
            fluct_update_count[lev].assign(fluct_boxes[lev].size(), 0);
        }

        inflow_box_length[lev] = inflow_box_dims[0]*dx[0];
        inflow_box_width[lev] = inflow_box_dims[1]*dx[1];
        inflow_box_height[lev] = inflow_box_dims[2]*dx[2];
        inflow_ref_length[lev] = std::sqrt(inflow_box_length[lev]*inflow_box_length[lev] + inflow_box_width[lev]*inflow_box_width[lev]);

        inflow_mean_adjust = zero;
        inflow_net_buoyancy = zero;

    }


    amrex::Box face_sample_box (const amrex::Box& subdomain, int face) const
    {
        amrex::Box region = subdomain;
        region.grow(0, -inflow_offset);
        region.grow(1, -inflow_offset);
        const int dir = face % 2;
        const int width = inflow_layers * inflow_box_dims[dir];
        if (face < 2) {
            region.setBig(dir, std::min(region.bigEnd(dir), region.smallEnd(dir)+width-1));
        } else {
            region.setSmall(dir, std::max(region.smallEnd(dir), region.bigEnd(dir)-width+1));
        }
        return region;
    }

    bool face_update_due (int lev, double time) const
    {
        return !face_ready[lev] || time >= face_next_update[lev];
    }

    bool horizontal_refresh_enabled (int lev) const
    {
        return horizontal_refresh && (fluct_type[lev] == 2 || fluct_type[lev] == 3);
    }

    bool layer_refresh_enabled (int lev) const
    {
        return horizontal_refresh_enabled(lev) &&
               vertical_refresh_kind == RefreshVerticalMode::K;
    }

    RefreshVerticalMode horizontal_refresh_mode () const
    {
        return vertical_refresh_kind;
    }

    int region_k_lo_index (int lev) const { return region_k_lo[lev]; }
    int region_k_hi_index (int lev) const { return region_k_hi[lev]; }
    int region_k_count (int lev) const { return region_k_hi[lev] - region_k_lo[lev] + 1; }
    int layer_bottom_index (int lev, int k) const
    {
        const int layer = (k - region_k_lo[lev]) / inflow_box_dims[2];
        return region_k_lo[lev] + layer * inflow_box_dims[2];
    }
    int layer_top_index (int lev, int k) const
    {
        return std::min(layer_bottom_index(lev, k) + inflow_box_dims[2] - 1,
                        region_k_hi[lev]);
    }
    bool k_is_layer_sample (int lev, int k) const
    {
        return k == layer_top_index(lev, k);
    }
    bool k_layer_is_active (int lev, int k, int& layer_k_lo, int& layer_k_hi) const
    {
        if (!k_is_layer_sample(lev, k)) { return false; }
        layer_k_lo = std::max(layer_bottom_index(lev, k),
                            has_active_z_bounds(lev) ? active_k_lo[lev] : region_k_lo[lev]);
        layer_k_hi = std::min(k, has_active_z_bounds(lev) ? active_k_hi[lev] : region_k_hi[lev]);
        return layer_k_lo <= layer_k_hi;
    }
    int active_k_lo_index (int lev) const { return active_k_lo[lev]; }
    int active_k_hi_index (int lev) const { return active_k_hi[lev]; }
    bool has_pending_z_bounds (int lev) const { return z_bounds_wait[lev] != 0; }
    bool has_active_z_bounds (int lev) const { return z_bounds_on[lev] != 0; }

    void resolve_z_bounds (int lev, const amrex::Vector<amrex::Real>& heights)
    {
        if (!has_pending_z_bounds(lev)) { return; }
        AMREX_ALWAYS_ASSERT(static_cast<int>(heights.size()) == region_k_count(lev));
        auto nearest = [&] (amrex::Real target) {
            int best = active_k_lo[lev];
            amrex::Real distance = std::abs(heights[best-region_k_lo[lev]] - target);
            for (int k = active_k_lo[lev] + 1; k <= active_k_hi[lev]; ++k) {
                const amrex::Real candidate = std::abs(heights[k-region_k_lo[lev]] - target);
                if (candidate < distance) { best = k; distance = candidate; }
            }
            return best;
        };
        active_k_lo[lev] = nearest(z_lo_request[lev]);
        active_k_hi[lev] = nearest(z_hi_request[lev]);
        if (active_k_lo[lev] > active_k_hi[lev]) { std::swap(active_k_lo[lev], active_k_hi[lev]); }
        z_bounds_wait[lev] = 0;
        z_bounds_on[lev] = 1;
    }

    bool horizontal_update_due (int lev, double time) const
    {
        if (layer_refresh_enabled(lev)) {
            return layer_timers[lev].empty() || time >= layer_timers[lev].front().next_probe_time;
        }
        return time >= horizontal_timer[lev].next_probe_time;
    }

    amrex::Real probe_height () const { return probe_height_agl; }
    amrex::Real probe_period () const { return probe_period_s; }

    bool probe_face_enabled (int face) const
    {
        return tpi_face_mask[face < 2 ? face : face+1] != 0;
    }

    void set_horizontal_advection (int lev, double time, amrex::Real speed, double sweep_period_s)
    {
        AMREX_ALWAYS_ASSERT(horizontal_refresh_enabled(lev));
        AMREX_ALWAYS_ASSERT(!layer_refresh_enabled(lev));
        AMREX_ALWAYS_ASSERT(speed >= zero && std::isfinite(speed));
        auto& clock = horizontal_timer[lev];
        clock.interval = speed > zero
            ? double(inflow_layers) * double(std::min(inflow_box_length[lev], inflow_box_width[lev])) / double(speed)
            : 0.0;
        clock.next_refresh_time = time;
        clock.next_probe_time = time + sweep_period_s;
        clock.apply = false;
    }

    void set_layer_advection (int lev, double time,
                                  const amrex::Vector<amrex::Real>& speeds,
                                  double sweep_period_s)
    {
        AMREX_ALWAYS_ASSERT(layer_refresh_enabled(lev));
        AMREX_ALWAYS_ASSERT(speeds.size() == region_k_count(lev));
        for (int n = 0; n < speeds.size(); ++n) {
            const int k = region_k_lo[lev] + n;
            const auto speed = speeds[layer_top_index(lev, k) - region_k_lo[lev]];
            AMREX_ALWAYS_ASSERT(speed >= zero && std::isfinite(speed));
            auto& clock = layer_timers[lev][n];
            clock.interval = speed > zero
                ? double(inflow_layers) * double(std::min(inflow_box_length[lev], inflow_box_width[lev])) / double(speed)
                : 0.0;
            clock.next_refresh_time = time;
            clock.next_probe_time = time + sweep_period_s;
            clock.apply = false;
        }
    }

    double horizontal_interval (int lev) const { return horizontal_timer[lev].interval; }

    double layer_interval (int lev, int k) const
    {
        return layer_timers[lev][k-region_k_lo[lev]].interval;
    }

    bool calc_inflow_horizontal_update (int lev, double time)
    {
        AMREX_ALWAYS_ASSERT(horizontal_refresh_enabled(lev));
        if (layer_refresh_enabled(lev)) {
            bool any = false;
            const auto m_ixtype = fluct_cells[lev].ixType();
            for (auto& clock : layer_timers[lev]) { clock.apply = false; }
            for (int n = 0; n < layer_timers[lev].size(); ++n) {
                const int k = region_k_lo[lev] + n;
                int layer_k_lo, layer_k_hi;
                if (!k_layer_is_active(lev, k, layer_k_lo, layer_k_hi)) { continue; }
                auto& clock = layer_timers[lev][n];
                if ((face_sampling_enabled && !face_ready[lev]) || clock.interval <= 0.0 ||
                    time < clock.next_refresh_time || fluct_boxes[lev].empty()) { continue; }
                clock.next_refresh_time = time + clock.interval;
                for (int kk = layer_k_lo; kk <= layer_k_hi; ++kk) {
                    auto& layer_timer = layer_timers[lev][kk-region_k_lo[lev]];
                    layer_timer.next_refresh_time = clock.next_refresh_time;
                    layer_timer.apply = true;
                }
                any = true;
                for (int b = 0; b < fluct_boxes[lev].size(); ++b) {
                    calc_inflow_amp(lev, b, clock.interval / double(inflow_layers));
                    fillSeededFluct(b, lev, m_ixtype, layer_k_lo, layer_k_hi, k);
                    ++fluct_layer_updates[lev][b][n];
                }
            }
            return any;
        }
        auto& clock = horizontal_timer[lev];
        clock.apply = false;
        if ((face_sampling_enabled && !face_ready[lev]) || clock.interval <= 0.0 ||
            time < clock.next_refresh_time || fluct_boxes[lev].empty()) { return false; }

        clock.next_refresh_time = time + clock.interval;
        clock.apply = true;
        fluct_cells[lev].setVal(zero);
        const auto m_ixtype = fluct_cells[lev].ixType();
        for (int b = 0; b < fluct_boxes[lev].size(); ++b) {
            fluct_interval[lev][b] = clock.interval / double(inflow_layers);
            fluct_elapsed[lev][b] = zero;
            calc_inflow_amp(lev, b, fluct_interval[lev][b]);
            fillSeededFluct(b, lev, m_ixtype);
            ++fluct_update_count[lev][b];
        }
        return true;
    }

    void configure_face_sampling (int lev, double time, double period,
                              const amrex::Vector<FaceSampleSpec>& faces,
                              const amrex::Geometry& geom,
                              const amrex::MultiFab* z_cc_field,
                              const amrex::MultiFab* z_node_heights,
                              const amrex::MultiFab* z_ground_mf)
    {
        face_sample_mask[lev].setVal(zero);
        fluct_cells[lev].setVal(zero);
        if (fluct_type[lev] == 2 || fluct_type[lev] == 3) { fluct_last[lev].setVal(zero); }
        fluct_wind_mag[lev].assign(fluct_boxes[lev].size(), zero);
        fluct_ref_speed[lev].assign(fluct_boxes[lev].size(), zero);
        fluct_wind_dir[lev].assign(fluct_boxes[lev].size(), zero);
        const bool w_staggered = (fluct_type[lev] == 3);
        const bool terrain = (z_cc_field != nullptr);
        AMREX_ALWAYS_ASSERT(!terrain || (z_node_heights && z_ground_mf));
        const int klo = geom.Domain().smallEnd(2);
        const auto dx = geom.CellSizeArray();
        const auto problo = geom.ProbLoArray();
        for (const auto& face : faces) {
            if (!face.inflow()) { continue; }
            const amrex::Real speed = std::hypot(face.u, face.v);
            for (const auto& isect : fluct_boxes[lev].intersections(face.region)) {
                const int b = isect.first;
                fluct_ref_speed[lev][b] = std::max(fluct_ref_speed[lev][b], face.Ug);
                if (speed > fluct_wind_mag[lev][b]) {
                    fluct_wind_mag[lev][b] = speed;
                    fluct_wind_dir[lev][b] = std::atan2(std::abs(face.u), std::abs(face.v));
                }
            }
            const amrex::Real height = face.height;
            const amrex::Box region = amrex::convert(face.region, face_sample_mask[lev].ixType());
            for (amrex::MFIter mfi(face_sample_mask[lev]); mfi.isValid(); ++mfi) {
                const amrex::Box bx = mfi.validbox() & region;
                if (!bx.ok()) { continue; }
                const auto mask = face_sample_mask[lev].array(mfi);
                const auto cc = terrain ? z_cc_field->const_array(mfi) : amrex::Array4<const amrex::Real>{};
                const auto nd = terrain ? z_node_heights->const_array(mfi) : amrex::Array4<const amrex::Real>{};
                const auto ground = terrain ? z_ground_mf->const_array(mfi) : amrex::Array4<const amrex::Real>{};
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    amrex::Real z = problo[2] + (k-klo + (w_staggered ? zero : half_value))*dx[2];
                    amrex::Real zs = problo[2];
                    if (terrain) {
                        zs = fourth*(ground(i,j,klo) + ground(i+1,j,klo) +
                                     ground(i,j+1,klo) + ground(i+1,j+1,klo));
                        z = w_staggered ? fourth*(nd(i,j,k) + nd(i+1,j,k) +
                                                 nd(i,j+1,k) + nd(i+1,j+1,k))
                                       : cc(i,j,k);
                    }
                    if (z > zs && z-zs <= height) { mask(i,j,k) = one; }
                });
            }
        }
        fluct_interval[lev].assign(fluct_boxes[lev].size(), -one);
        fluct_elapsed[lev].assign(fluct_boxes[lev].size(), zero);
        face_ready[lev] = 1;
        face_next_update[lev] = time + period;
    }

    void calc_inflow_update (const int lev,
                          const double dt,
                          amrex::MultiFab& mf_x_wind,
                          amrex::MultiFab& mf_y_wind,
                          amrex::MultiFab& mf_conserved)
    {
        auto m_ixtype = mf_conserved.boxArray().ixType();
        if (fluct_type[lev] == 3) { m_ixtype = amrex::IndexType(amrex::IntVect(0,0,1)); }

        const int nboxes = fluct_boxes[lev].size();
        if (nboxes == 0 || (face_sampling_enabled && !face_ready[lev])) { return; }

        amrex::Vector<int> box_update_flags(nboxes, 0);
        for (int pertBoxOrdinal = 0; pertBoxOrdinal < nboxes; pertBoxOrdinal++) {
            if (fluct_type[lev] == 2 || fluct_type[lev] == 3) {
                box_update_flags[pertBoxOrdinal] = ((fluct_elapsed[lev][pertBoxOrdinal] >= fluct_interval[lev][pertBoxOrdinal]*inflow_layers) && fluct_elapsed[lev][pertBoxOrdinal] != -one);
            } else {
                box_update_flags[pertBoxOrdinal] = ( fluct_elapsed[lev][pertBoxOrdinal] >= fluct_interval[lev][pertBoxOrdinal] && fluct_elapsed[lev][pertBoxOrdinal] != -one );
            }
        }

        if (!face_sampling_enabled) { calc_inflow_wind_means(lev, box_update_flags, mf_conserved, mf_x_wind, mf_y_wind); }

        for (int pertBoxOrdinal = 0; pertBoxOrdinal < nboxes; pertBoxOrdinal++) {
            if ( box_update_flags[pertBoxOrdinal] ) {

                if (fluct_wind_mag[lev][pertBoxOrdinal] !=zero) {
                    double interval = 0.0;
                    if (fluct_type[lev] == 2 || fluct_type[lev] == 3) {
                        amrex::Real wind_bear_rad = fluct_wind_dir[lev][pertBoxOrdinal];
                        if (wind_bear_rad > PI / 4) { wind_bear_rad = PI / 2 - wind_bear_rad; }
                        interval = one / std::cos(wind_bear_rad) * std::min(inflow_box_length[lev], inflow_box_width[lev]) / fluct_wind_mag[lev][pertBoxOrdinal];
                    } else {
                        interval = inflow_ref_length[lev] / fluct_wind_mag[lev][pertBoxOrdinal];
                    }
                    const amrex::Real r = atmsim_hash_rng::hash_unit_interval(pertBoxOrdinal, fluct_update_count[lev][pertBoxOrdinal], 0,
                                                                     hash_stream_interval, lev, inflow_seed);
                    fluct_interval[lev][pertBoxOrdinal] = (amrex::Real(0.9) + amrex::Real(0.2)*r) * interval;

                    fluct_elapsed[lev][pertBoxOrdinal] = zero;
                } else {
                    fluct_elapsed[lev][pertBoxOrdinal] = -one;
                }

                calc_inflow_amp(lev, pertBoxOrdinal, fluct_interval[lev][pertBoxOrdinal]);

                fillSeededFluct(pertBoxOrdinal, lev, m_ixtype);

                fluct_update_count[lev][pertBoxOrdinal]++;

            } else {
                if (fluct_type[lev] == 2 || fluct_type[lev] == 3) { clear_amp(pertBoxOrdinal, lev, m_ixtype); }

                if (fluct_elapsed[lev][pertBoxOrdinal] != -one) { fluct_elapsed[lev][pertBoxOrdinal] += dt; }
            }
        }

        if (fluct_type[lev] < 2) {
            zeroNetBuoyancy(lev);
        }
    }

    void apply_inflow (const int& lev,
                    const amrex::Box& vbx,
                    const int& comp,
                    const amrex::IndexType& m_ixtype,
                    const amrex::Array4<amrex::Real>& src_cell_view,
                    const amrex::Array4<amrex::Real const>& fluct_cell_arr,
                    const amrex::Real scale = one)
    {
        if (horizontal_refresh_enabled(lev) && !layer_refresh_enabled(lev) && !horizontal_timer[lev].apply) { return; }
        if (layer_refresh_enabled(lev)) {
            bool any = false;
            for (const auto& clock : layer_timers[lev]) { any = any || clock.apply; }
            if (!any) { return; }
        }
        amrex::Box cc_valid_box = amrex::convert(vbx, amrex::IndexType::TheCellType());
        cc_valid_box.grow(1);
        std::vector<int> candidates;
        for (const auto& isect : fluct_boxes[lev].intersections(cc_valid_box)) {
            candidates.push_back(isect.first);
        }
        std::sort(candidates.begin(), candidates.end());
        for (const int pertBoxOrdinal : candidates) {
            amrex::Box pbx = amrex::convert(fluct_boxes[lev][pertBoxOrdinal], m_ixtype);
            if (fluct_type[lev] == 3) { pbx.setBig(2, pbx.bigEnd(2) - 1); }
            amrex::Box ubx = pbx & vbx;
            if (ubx.ok()) {
                const bool layer_refresh_on = layer_refresh_enabled(lev);
                int klo = ubx.smallEnd(2);
                int khi = ubx.bigEnd(2);
                if (layer_refresh_on) {
                    klo = std::max(klo, region_k_lo[lev]);
                    khi = std::min(khi, region_k_hi[lev]);
                }
                if (has_active_z_bounds(lev)) {
                    klo = std::max(klo, active_k_lo[lev]);
                    khi = std::min(khi, active_k_hi[lev]);
                }
                auto applies = [&] (int k) {
                    return !layer_refresh_on || layer_timers[lev][k-region_k_lo[lev]].apply;
                };
                for (int k = klo; k <= khi; ++k) {
                    if (!applies(k)) { continue; }
                    int run_last_k = k;
                    while (run_last_k < khi && applies(run_last_k+1)) { ++run_last_k; }
                    amrex::Box kb = ubx;
                    kb.setRange(2, k, run_last_k-k+1);
                    k = run_last_k;
                    if (comp == -1) {
                        ParallelFor(kb, [=] AMREX_GPU_DEVICE (int i, int j, int kk) noexcept {
                            src_cell_view(i,j,kk) += scale * fluct_cell_arr(i,j,kk);
                        });
                    } else {
                        ParallelFor(kb, [=] AMREX_GPU_DEVICE (int i, int j, int kk) noexcept {
                            src_cell_view(i,j,kk,comp) += scale * fluct_cell_arr(i,j,kk);

                            #ifdef DEBUG_FLUCT_INDEX
                            src_cell_view(i,j,kk,comp) = (amrex::Real) (pertBoxOrdinal + 5.);
                            #endif
                        });
                    }
                }
            }
        }
    }

    void calc_inflow_amp (const int& lev,
                       const int& pertBoxOrdinal,
                       const double& interval)
    {
        fluct_amp[lev][pertBoxOrdinal] = zero;
        if (fluct_type[lev] == 2) {
            constexpr amrex::Real cp = amrex::Real(1004);
            const amrex::Real Ug = face_sampling_enabled ? fluct_ref_speed[lev][pertBoxOrdinal] : input_ref_speed;
            fluct_amp[lev][pertBoxOrdinal] = (Ug * Ug) / (input_eckert_num * cp);
        } else if (fluct_type[lev] == 3) {
            fluct_amp[lev][pertBoxOrdinal] = input_w_amplitude;
        } else {
            amrex::Real Um = fluct_wind_mag[lev][pertBoxOrdinal];

            if (Um == zero) { return; }

            amrex::Real beta = one/tpi_T_free;

            amrex::Real g = GRAVITY_ACCEL;
            int ratio_to_base = 1;
            for (int level = lev; level >= 1; level--) {
                ratio_to_base *= ref_ratio[level-1][2];
            }
            if (inflow_intensity > zero) g = (inflow_nondim_amp * Um * Um) / (inflow_intensity * inflow_box_height[lev]) * 1 / ratio_to_base;

            fluct_amp[lev][pertBoxOrdinal] = (inflow_nondim_amp * Um * Um) / (g * beta * inflow_box_height[lev]) * 1 / ratio_to_base;

            fluct_amp[lev][pertBoxOrdinal] /= static_cast<amrex::Real>(interval);
        }
    }

    void fillSeededFluct (const int& pertBoxOrdinal,
                           const int& lev,
                           const amrex::IndexType& m_ixtype,
                           const int layer_bound_lo = std::numeric_limits<int>::min(),
                           const int layer_bound_hi = std::numeric_limits<int>::min(),
                           const int layer_seed_index = std::numeric_limits<int>::min())
    {
        for (amrex::MFIter mfi(fluct_cells[lev],TileXYOnly()); mfi.isValid(); ++mfi) {
            amrex::Box vbx = mfi.tilebox();
            amrex::Box pbx = amrex::convert(fluct_boxes[lev][pertBoxOrdinal], m_ixtype);
            if (fluct_type[lev] == 3) { pbx.setBig(2, pbx.bigEnd(2) - 1); }
            amrex::Box ubx = pbx & vbx;
            if (ubx.ok() && layer_bound_lo != std::numeric_limits<int>::min()) {
                ubx.setSmall(2, std::max(ubx.smallEnd(2), layer_bound_lo));
                ubx.setBig(2, std::min(ubx.bigEnd(2), layer_bound_hi));
            }
            if (ubx.ok() && has_active_z_bounds(lev)) {
                ubx.setSmall(2, std::max(ubx.smallEnd(2), active_k_lo[lev]));
                ubx.setBig(2, std::min(ubx.bigEnd(2), active_k_hi[lev]));
            }
            if (ubx.ok()) {
                amrex::Real local_amp = fluct_amp[lev][pertBoxOrdinal];
                const amrex::Array4<amrex::Real>& fluct_cell_arr = fluct_cells[lev].array(mfi);
                const bool use_mask = face_sampling_enabled;
                const auto mask = use_mask ? face_sample_mask[lev].const_array(mfi)
                                           : amrex::Array4<const amrex::Real>{};

                if (fluct_type[lev] == 2  || fluct_type[lev] == 3) {
                    const auto last = fluct_last[lev].array(mfi);
                    const int refresh_tally = layer_seed_index == std::numeric_limits<int>::min()
                        ? fluct_update_count[lev][pertBoxOrdinal]
                        : fluct_layer_updates[lev][pertBoxOrdinal][layer_seed_index-region_k_lo[lev]];
                    const amrex::Real shared_draw = atmsim_hash_rng::hash_signed_unit(
                        pertBoxOrdinal, refresh_tally, layer_seed_index == std::numeric_limits<int>::min() ? 0 : layer_seed_index,
                        hash_stream_cpm, lev, inflow_seed);
                    ParallelFor(ubx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                        fluct_cell_arr(i,j,k) = (use_mask && mask(i,j,k) == zero) ? zero : shared_draw * local_amp;
                        last(i,j,k) = fluct_cell_arr(i,j,k);
                    });
                } else {
                    const std::uint64_t cell_rng_seed = atmsim_hash_rng::splitmix64(
                        inflow_seed ^ atmsim_hash_rng::splitmix64(static_cast<std::uint64_t>(fluct_update_count[lev][pertBoxOrdinal])));
                    ParallelFor(ubx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                        fluct_cell_arr(i,j,k) = (use_mask && mask(i,j,k) == zero) ? zero
                            : atmsim_hash_rng::hash_signed_unit(i, j, k, hash_stream_cell, lev, cell_rng_seed) * local_amp;
                    });
                }
            }
        }
    }

    void clear_amp (const int& pertBoxOrdinal,
                   const int& lev,
                   const amrex::IndexType& m_ixtype)
    {

        for (amrex::MFIter mfi(fluct_cells[lev],TileXYOnly()); mfi.isValid(); ++mfi) {
            amrex::Box vbx = mfi.tilebox();
            amrex::Box pbx = amrex::convert(fluct_boxes[lev][pertBoxOrdinal], m_ixtype);
            if (fluct_type[lev] == 3) { pbx.setBig(2, pbx.bigEnd(2) - 1); }
            amrex::Box ubx = pbx & vbx;
            if (ubx.ok()) {
                const amrex::Array4<amrex::Real>& fluct_cell_arr = fluct_cells[lev].array(mfi);
                ParallelFor(ubx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                    fluct_cell_arr(i,j,k) = zero;
                });
            }
        }
    }

    void zeroNetBuoyancy (const int& lev)
    {
        const int nboxes = fluct_boxes[lev].size();
        if (nboxes == 0) { return; }

        amrex::Vector<amrex::Real> sums(2*nboxes, zero);
        for (amrex::MFIter mfi(fluct_cells[lev]); mfi.isValid(); ++mfi) {
            const amrex::Box& vbx = mfi.validbox();
            const amrex::Array4<const amrex::Real>& fluct_cell_arr = fluct_cells[lev].const_array(mfi);
            for (const auto& isect : fluct_boxes[lev].intersections(vbx)) {
                sums[2*isect.first  ] += sum_over_box(fluct_cell_arr, isect.second);
                sums[2*isect.first+1] += face_sampling_enabled
                    ? sum_over_box(face_sample_mask[lev].const_array(mfi), isect.second)
                    : static_cast<amrex::Real>(isect.second.numPts());
            }
        }
        amrex::ParallelAllReduce::Sum(sums.data(), static_cast<int>(sums.size()),
                                      amrex::ParallelContext::CommunicatorSub());

        for (int pertBoxOrdinal = 0; pertBoxOrdinal < nboxes; pertBoxOrdinal++) {
            fluct_net_zero[lev][pertBoxOrdinal] = (sums[2*pertBoxOrdinal+1] > zero) ? sums[2*pertBoxOrdinal] / sums[2*pertBoxOrdinal+1] : zero;
        }
        inflow_net_buoyancy = std::accumulate(fluct_net_zero[lev].begin(),
                                              fluct_net_zero[lev].begin() + nboxes, zero);
        inflow_mean_adjust = inflow_net_buoyancy / static_cast<amrex::Real>(nboxes);
        if (face_sampling_enabled) {
            amrex::Real sum = zero, count = zero;
            for (int b = 0; b < nboxes; ++b) { sum += sums[2*b]; count += sums[2*b+1]; }
            inflow_mean_adjust = count > zero ? sum / count : zero;
        }

        const amrex::Real adjust = inflow_mean_adjust;
        for (amrex::MFIter mfi(fluct_cells[lev]); mfi.isValid(); ++mfi) {
            const amrex::Box& vbx = mfi.validbox();
            const amrex::Array4<amrex::Real>& fluct_cell_arr = fluct_cells[lev].array(mfi);
            const bool use_mask = face_sampling_enabled;
            const auto mask = use_mask ? face_sample_mask[lev].const_array(mfi)
                                       : amrex::Array4<const amrex::Real>{};
            for (const auto& isect : fluct_boxes[lev].intersections(vbx)) {
                ParallelFor(isect.second, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                    if (!use_mask || mask(i,j,k) > zero) { fluct_cell_arr(i,j,k) -= adjust; }
                });
            }
        }
    }

    void calc_inflow_wind_means (const int& lev,
                           const amrex::Vector<int>& box_update_flags,
                           amrex::MultiFab& mf_conserved,
                           amrex::MultiFab& mf_x_wind,
                           amrex::MultiFab& mf_y_wind)
    {
        const amrex::BoxArray& m_fluct_boxes = fluct_boxes[lev];
        const int nboxes = m_fluct_boxes.size();

        amrex::Vector<amrex::Real> sums(4*nboxes, zero);
        for (amrex::MFIter mfi(mf_conserved); mfi.isValid(); ++mfi) {
            const amrex::Box& vbx = mfi.validbox();
            const amrex::Array4<const amrex::Real>& xvel_arr_view = mf_x_wind.const_array(mfi);
            const amrex::Array4<const amrex::Real>& yvel_arr_view = mf_y_wind.const_array(mfi);
            for (const auto& isect : m_fluct_boxes.intersections(vbx)) {
                const int pertBoxOrdinal = isect.first;
                if (!box_update_flags[pertBoxOrdinal]) { continue; }
                const amrex::Box& pbx = m_fluct_boxes[pertBoxOrdinal];

                amrex::Box u_face_box = amrex::surroundingNodes(isect.second, 0);
                if (isect.second.bigEnd(0) < pbx.bigEnd(0)) { u_face_box.growHi(0, -1); }
                amrex::Box v_face_box = amrex::surroundingNodes(isect.second, 1);
                if (isect.second.bigEnd(1) < pbx.bigEnd(1)) { v_face_box.growHi(1, -1); }

                sums[4*pertBoxOrdinal  ] += sum_over_box(xvel_arr_view, u_face_box);
                sums[4*pertBoxOrdinal+1] += static_cast<amrex::Real>(u_face_box.numPts());
                sums[4*pertBoxOrdinal+2] += sum_over_box(yvel_arr_view, v_face_box);
                sums[4*pertBoxOrdinal+3] += static_cast<amrex::Real>(v_face_box.numPts());
            }
        }
        amrex::ParallelAllReduce::Sum(sums.data(), static_cast<int>(sums.size()),
                                      amrex::ParallelContext::CommunicatorSub());

        for (int pertBoxOrdinal = 0; pertBoxOrdinal < nboxes; pertBoxOrdinal++) {
            if (!box_update_flags[pertBoxOrdinal]) { continue; }
            const amrex::Real u_boxavg = (sums[4*pertBoxOrdinal+1] > zero) ? sums[4*pertBoxOrdinal  ] / sums[4*pertBoxOrdinal+1] : zero;
            const amrex::Real v_boxavg = (sums[4*pertBoxOrdinal+3] > zero) ? sums[4*pertBoxOrdinal+2] / sums[4*pertBoxOrdinal+3] : zero;
            fluct_wind_mag[lev][pertBoxOrdinal] = std::sqrt(u_boxavg*u_boxavg + v_boxavg*v_boxavg);
            fluct_wind_dir[lev][pertBoxOrdinal] = std::atan(std::abs(u_boxavg) / std::abs(v_boxavg+std::numeric_limits<amrex::Real>::epsilon()));
        }
    }

    static amrex::Real sum_over_box (const amrex::Array4<const amrex::Real>& arr, const amrex::Box& bx)
    {
        amrex::ReduceOps<amrex::ReduceOpSum> reduce_op;
        amrex::ReduceData<amrex::Real> reduce_data(reduce_op);
        using ReduceTuple = typename decltype(reduce_data)::Type;
        reduce_op.eval(bx, reduce_data, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept -> ReduceTuple
        {
            return {arr(i,j,k)};
        });
        return amrex::get<0>(reduce_data.value(reduce_op));
    }

    void debug (double  )
    {
    }

    amrex::Vector<int> fluct_type;

    amrex::Vector<amrex::BoxArray>                 fluct_boxes;
    amrex::Vector<amrex::Vector<amrex::Real>>      fluct_wind_mag;
    amrex::Vector<amrex::Vector<amrex::Real>>      fluct_wind_dir;

    amrex::Vector<amrex::MultiFab>  fluct_cells;
    amrex::Vector<amrex::MultiFab>  fluct_last;

    amrex::Real fluct_amplitude (int lev, int pert_box_slot) const
    {
        return fluct_amp[lev][pert_box_slot];
    }

  private:

    struct RefreshTimer {
        double interval = 0.0;
        double next_refresh_time = -1.0;
        double next_probe_time = -1.0;
        bool apply = false;
    };
    bool horizontal_refresh{true};
    RefreshVerticalMode vertical_refresh_kind{RefreshVerticalMode::K};
    amrex::Real probe_height_agl{amrex::Real(20)};
    amrex::Real probe_period_s{amrex::Real(600)};
    amrex::Vector<RefreshTimer> horizontal_timer;
    amrex::Vector<amrex::Vector<RefreshTimer>> layer_timers;
    amrex::Vector<int> region_k_lo;
    amrex::Vector<int> region_k_hi;
    amrex::Vector<int> active_k_lo;
    amrex::Vector<int> active_k_hi;
    amrex::Vector<int> z_bounds_wait;
    amrex::Vector<int> z_bounds_on;
    amrex::Vector<amrex::Real> z_lo_request;
    amrex::Vector<amrex::Real> z_hi_request;

    bool face_sampling_enabled{false};
    amrex::Vector<amrex::Vector<amrex::Real>> fluct_ref_speed;
    amrex::Vector<amrex::MultiFab> face_sample_mask;
    amrex::Vector<double> face_next_update;
    amrex::Vector<int> face_ready;

    int inflow_layers;
    int inflow_offset;

    amrex::Vector<int> inflow_box_dims;
    amrex::Vector<int> tpi_face_mask;

    amrex::Real inflow_nondim_amp;
    amrex::Real inflow_intensity;
    amrex::Real tpi_T_free;

    amrex::Vector<amrex::Real> inflow_box_height;
    amrex::Vector<amrex::Real> inflow_box_length;
    amrex::Vector<amrex::Real> inflow_box_width;
    amrex::Vector<amrex::Real> inflow_ref_length;

    amrex::Real inflow_net_buoyancy;
    amrex::Real inflow_mean_adjust;

    amrex::Vector<amrex::IntVect> ref_ratio;
    amrex::Real input_ref_speed;
    amrex::Real input_eckert_num;
    amrex::Real input_w_amplitude;
    int         fluct_k_lo;
    int         fluct_k_hi;
    amrex::Real fluct_z_lo = -one;
    amrex::Real fluct_z_hi = -one;

    amrex::Vector<amrex::Vector<double>> fluct_interval;
    amrex::Vector<amrex::Vector<double>> fluct_elapsed;
    amrex::Vector<amrex::Vector<amrex::Real>> fluct_amp;
    amrex::Vector<amrex::Vector<amrex::Real>> fluct_net_zero;
    amrex::Vector<amrex::Vector<int>>         fluct_update_count;
    amrex::Vector<amrex::Vector<amrex::Vector<int>>> fluct_layer_updates;

    std::uint64_t inflow_seed = 0;
    static constexpr int hash_stream_cell     = 0;
    static constexpr int hash_stream_cpm      = 1;
    static constexpr int hash_stream_interval = 2;

};

#endif
