#include <ATMSIM.H>
#include <ATMSIM_GroundLayerSlab.H>
#include <AtmSim_PerturbationWind.H>
#include <AMReX_MultiFabUtil.H>
#include <ATMSIM_HorizontalTiles.H>
#include <AtmSim_ProbCommon.H>

using namespace amrex;

namespace {

WindSampleResult
average_wind_on_cell_plane (const MultiFab& state, const MultiFab& xvel, const MultiFab& yvel,
                        const Box& region, int k)
{
    Real sums[3] = {zero, zero, zero};
    for (MFIter mfi(state); mfi.isValid(); ++mfi) {
        Box bx = mfi.validbox() & region;
        if (!bx.ok() || k < bx.smallEnd(2) || k > bx.bigEnd(2)) { continue; }
        bx.setRange(2, k);
        const auto ua = xvel.const_array(mfi);
        const auto va = yvel.const_array(mfi);
        ReduceOps<ReduceOpSum, ReduceOpSum, ReduceOpSum> op;
        ReduceData<Real, Real, Real> data(op);
        using Tuple = typename decltype(data)::Type;
        op.eval(bx, data, [=,one_dev=one] AMREX_GPU_DEVICE (int i, int j, int kk) noexcept -> Tuple {
            return {half_value*(ua(i,j,kk) + ua(i+1,j,kk)),
                    half_value*(va(i,j,kk) + va(i,j+1,kk)), one_dev};
        });
        const auto values = data.value(op);
        sums[0] += get<0>(values);
        sums[1] += get<1>(values);
        sums[2] += get<2>(values);
    }
    ParallelAllReduce::Sum(sums, 3, ParallelContext::CommunicatorSub());
    Box footprint = region;
    footprint.setRange(2, k);
    if (sums[2] != Real(footprint.numPts()) || sums[2] == zero) { return {}; }
    return {sums[0]/sums[2], sums[1]/sums[2], true};
}

WindSampleResult
wind_on_plane_impl (const MultiFab& state, const MultiFab& xvel, const MultiFab& yvel,
                                const Geometry& geometry,
                                const Box& region, int sample_plane_index, bool w_staggered)
{
    const int domain_klo = geometry.Domain().smallEnd(2);
    const int domain_khi = geometry.Domain().bigEnd(2);
    const int clamped_plane_k = std::min(sample_plane_index, domain_khi);
    const int lower_sample_k = w_staggered && sample_plane_index > domain_klo ? sample_plane_index-1 : clamped_plane_k;
    const int upper_sample_k = w_staggered && sample_plane_index > domain_klo && sample_plane_index <= domain_khi
        ? sample_plane_index : lower_sample_k;
    const auto wind_lower = average_wind_on_cell_plane(state, xvel, yvel, region, lower_sample_k);
    const auto wind_upper = upper_sample_k == lower_sample_k
        ? wind_lower : average_wind_on_cell_plane(state, xvel, yvel, region, upper_sample_k);
    if (!wind_lower.complete || !wind_upper.complete) { return {}; }
    const Real u = half_value*(wind_lower.u + wind_upper.u);
    const Real v = half_value*(wind_lower.v + wind_upper.v);
    if (!std::isfinite(u) || !std::isfinite(v)) {
        Abort("CPM k-plane sampling produced a non-finite wind");
    }
    return {u, v, true};
}

std::unique_ptr<MultiFab>
ground_elevation_slab (const MultiFab* z_node_heights, const MultiFab& state, const Geometry& geom)
{
    if (!z_node_heights) { return nullptr; }
    BoxArray ba = lowest_node_layer(state.boxArray(), geom);
    auto ground = std::make_unique<MultiFab>(ba, state.DistributionMap(), 1, 0);
    ground->setVal(sentinel_large_value);
    ground->ParallelCopy(*z_node_heights, 0, 0, 1, 0, 0, geom.periodicity());
    return ground;
}

}

WindSampleResult
sample_plane_wind (const Box& region, int sample_plane_index, bool w_staggered,
                           const Geometry& geometry, const MultiFab& state,
                           const MultiFab& xvel, const MultiFab& yvel)
{
    return wind_on_plane_impl(state, xvel, yvel, geometry,
                                          region, sample_plane_index, w_staggered);
}

namespace {

Vector<Real>
planar_altitudes_above_ground (const MultiFab& state, const MultiFab& zcc, const MultiFab& znd,
                    const Geometry& geom, int klo, int khi, bool w_staggered)
{
    Vector<Real> sums(2*(khi-klo+1), zero);
    const int surface_k_index = geom.Domain().smallEnd(2);
    const int top_k_index = state.boxArray().minimalBox().bigEnd(2);
    auto ground = ground_elevation_slab(&znd, state, geom);
    for (MFIter mfi(state); mfi.isValid(); ++mfi) {
        const auto cc = zcc.const_array(mfi);
        const auto nd = znd.const_array(mfi);
        const auto ga = ground->const_array(mfi);
        for (int k = klo; k <= khi; ++k) {
            const int vertical_cell_index = w_staggered ? std::min(k, top_k_index) : k;
            Box bx = mfi.validbox();
            if (vertical_cell_index < bx.smallEnd(2) || vertical_cell_index > bx.bigEnd(2)) { continue; }
            bx.setRange(2, vertical_cell_index);
            ReduceOps<ReduceOpSum, ReduceOpSum> op;
            ReduceData<Real, Real> data(op);
            using Tuple = typename decltype(data)::Type;
            op.eval(bx, data, [=,one_dev=one] AMREX_GPU_DEVICE (int i, int j, int kk) noexcept -> Tuple {
                const Real ground = fourth*(ga(i,j,surface_k_index) + ga(i+1,j,surface_k_index) +
                                            ga(i,j+1,surface_k_index) + ga(i+1,j+1,surface_k_index));
                const Real height = w_staggered
                    ? fourth*(nd(i,j,k) + nd(i+1,j,k) + nd(i,j+1,k) + nd(i+1,j+1,k)) - ground
                    : cc(i,j,kk) - ground;
                return {height, one_dev};
            });
            const auto values = data.value(op);
            sums[2*(k-klo)] += get<0>(values);
            sums[2*(k-klo)+1] += get<1>(values);
        }
    }
    ParallelAllReduce::Sum(sums.data(), static_cast<int>(sums.size()), ParallelContext::CommunicatorSub());
    Vector<Real> heights(khi-klo+1);
    for (int n = 0; n < heights.size(); ++n) {
        if (sums[2*n+1] == zero) { Abort("CPM physical vertical bounds found an uncovered k plane"); }
        heights[n] = sums[2*n] / sums[2*n+1];
    }
    return heights;
}

}

void
ATMSIM::turb_pert_fit_height_range (int lev)
{
    if (!turb_pert_obj.has_pending_z_bounds(lev)) { return; }
    const int klo = turb_pert_obj.region_k_lo_index(lev);
    const int khi = turb_pert_obj.region_k_hi_index(lev);
    const auto heights = planar_altitudes_above_ground(vars_prev[lev][Vars::cons], *z_phys_center[lev], *z_phys_nd[lev],
                                            geom[lev], klo, khi,
                                            solveConfig.wvel_perturb_active(lev));
    turb_pert_obj.resolve_z_bounds(lev, heights);
}

WindSampleResult
sample_height_wind (const Box& region, Real altitude_above_ground,
                         const Geometry& geometry, const MultiFab& state,
                         const MultiFab& xvel, const MultiFab& yvel,
                         const MultiFab* z_cc_field, const MultiFab* z_node_heights)
{
    BoxList boxes;
    Vector<int> src_idxs, owners;
    const auto& forcing_grid_ba = state.boxArray();
    const auto& source_rank_map = state.DistributionMap().ProcessorMap();
    for (int b = 0; b < forcing_grid_ba.size(); ++b) {
        const Box bx = forcing_grid_ba[b] & region;
        if (!bx.ok()) { continue; }
        boxes.push_back(bx);
        src_idxs.push_back(b);
        owners.push_back(source_rank_map[b]);
    }
    if (boxes.isEmpty()) { return {}; }
    const BoxArray ba(boxes);
    const DistributionMapping dm(owners);
    MultiFab samples(ba, dm, 5, IntVect(0,0,1));
    samples.setVal(sentinel_large_value);
    const int klo = geometry.Domain().smallEnd(2);
    const auto dx = geometry.CellSizeArray();
    auto ground = ground_elevation_slab(z_node_heights, samples, geometry);
    for (MFIter mfi(samples); mfi.isValid(); ++mfi) {
        const int src = src_idxs[mfi.index()];
        const auto ua = xvel.const_array(src);
        const auto va = yvel.const_array(src);
        const auto cc = z_cc_field ? z_cc_field->const_array(src) : Array4<const Real>{};
        const auto nd = z_node_heights ? z_node_heights->const_array(src) : Array4<const Real>{};
        const auto ga = ground ? ground->const_array(mfi) : Array4<const Real>{};
        const auto a = samples.array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real zlo = (k-klo)*dx[2];
            Real zhi = zlo + dx[2];
            Real z = half_value*(zlo+zhi);
            if (nd) {
                const Real zs = fourth*(ga(i,j,klo) + ga(i+1,j,klo) +
                                        ga(i,j+1,klo) + ga(i+1,j+1,klo));
                zlo = fourth*(nd(i,j,k) + nd(i+1,j,k) +
                              nd(i,j+1,k) + nd(i+1,j+1,k)) - zs;
                zhi = fourth*(nd(i,j,k+1) + nd(i+1,j,k+1) +
                              nd(i,j+1,k+1) + nd(i+1,j+1,k+1)) - zs;
                z = cc ? cc(i,j,k) - zs : half_value*(zlo+zhi);
            }
            a(i,j,k,0) = half_value*(ua(i,j,k)+ua(i+1,j,k));
            a(i,j,k,1) = half_value*(va(i,j,k)+va(i,j+1,k));
            a(i,j,k,2) = z;
            a(i,j,k,3) = zlo;
            a(i,j,k,4) = zhi;
        });
    }
    samples.FillBoundary(geometry.periodicity());

    Real sums[3] = {zero, zero, zero};
    for (MFIter mfi(samples); mfi.isValid(); ++mfi) {
        const auto a = samples.const_array(mfi);
        ReduceOps<ReduceOpSum, ReduceOpSum, ReduceOpSum> op;
        ReduceData<Real, Real, Real> data(op);
        using Tuple = typename decltype(data)::Type;
        op.eval(mfi.validbox(), data, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept -> Tuple {
            const Real z = a(i,j,k,2);
            const Real z_next_val = a(i,j,k+1,2);
            Real u = a(i,j,k,0);
            Real v = a(i,j,k,1);
            if (z_next_val != sentinel_large_value && z_next_val > z && altitude_above_ground >= z && altitude_above_ground < z_next_val) {
                const Real weight = (altitude_above_ground-z)/(z_next_val-z);
                u += weight*(a(i,j,k+1,0)-u);
                v += weight*(a(i,j,k+1,1)-v);
            } else if ((k == klo && altitude_above_ground >= a(i,j,k,3) && altitude_above_ground < z) ||
                       (z_next_val == sentinel_large_value && altitude_above_ground >= z && altitude_above_ground <= a(i,j,k,4))) {
            } else {
                return {Real(zero), Real(zero), Real(zero)};
            }
            return {u, v, Real(one)};
        });
        const auto values = data.value(op);
        sums[0] += amrex::get<0>(values);
        sums[1] += amrex::get<1>(values);
        sums[2] += amrex::get<2>(values);
    }
    ParallelAllReduce::Sum(sums, 3, ParallelContext::CommunicatorSub());
    Box footprint = region;
    footprint.setRange(2, klo);
    if (sums[2] != Real(footprint.numPts()) || sums[2] == zero) {
        const Real lowest_sample_z = samples.min(2);
        const Real highest_sample_z = samples.max(2);
        Print() << "Automatic perturbation wind sampling: region=" << region
                << " target_height_agl=" << altitude_above_ground << " m"
                << " samples=" << sums[2]
                << " expected_columns=" << footprint.numPts()
                << " cell_height_agl_min=" << lowest_sample_z << " m"
                << " cell_height_agl_max=" << highest_sample_z << " m"
                << " source_boxes=" << ba.size() << "\n";
        return {};
    }
    const Real u = sums[0]/sums[2];
    const Real v = sums[1]/sums[2];
    if (!std::isfinite(u) || !std::isfinite(v)) {
        Abort("Automatic perturbations: non-finite wind at the CPM sampling height");
    }
    return {u, v, true};
}

void
ATMSIM::turb_pert_auto_refresh (int lev, double time)
{
    if (!turb_pert_obj.face_update_due(lev, time)) { return; }
    BL_PROFILE("ATMSIM::turb_pert_auto_refresh()");
    AMREX_ALWAYS_ASSERT(lev > 0 && solveConfig.perturb_auto);

    const int parent = lev-1;
    const auto& coarser_conserved_state = vars_next[parent][Vars::cons];
    const auto& coarser_x_velocity = vars_next[parent][Vars::xvel];
    const auto& coarser_y_velocity = vars_next[parent][Vars::yvel];
    const Box& coarser_domain = geom[parent].Domain();
    const Box& domain = geom[lev].Domain();
    const Real fraction = solveConfig.perturb_auto_pbl_fraction;

    const int boundary_layer_level = solveConfig.perturb_pbl_level_of(lev);
    if (boundary_layer_level < 0) {
        Abort("sim.perturb_auto requires a coarser level with a PBL scheme or 3D LES closure "
              "to supply the PBL height for level " + std::to_string(lev));
    }
    const bool no_boundary_layer_scheme = solveConfig.turbSettings[boundary_layer_level].pbl_scheme == LayerScheme::None;

    const MultiFab* bl_height = nullptr;
    if (solveConfig.turbSettings[boundary_layer_level].uses_native_closure() && shoc_level_drivers[boundary_layer_level] &&
        shoc_level_drivers[boundary_layer_level]->provides_diag_fields()) {
        bl_height = &shoc_level_drivers[boundary_layer_level]->bl_height_diag();
    } else if (m_SurfaceLayer[Orientation::zlo()]) {
        bl_height = m_SurfaceLayer[Orientation::zlo()]->find_pbl_depth(boundary_layer_level);
    }
    if (!bl_height) {
        Abort("sim.perturb_auto requires a PBL-height diagnostic on ancestor level " +
              std::to_string(boundary_layer_level) + ": use a zlo sfc_layer with "
              "sim.most.pblh_calc = TWOHALF for LES, or a diagnostic from the ancestor's PBL scheme");
    }

    IntVect cumulative_refine_ratio(1);
    for (int level = boundary_layer_level; level < parent; ++level) {
        cumulative_refine_ratio[0] *= refRatio(level)[0];
        cumulative_refine_ratio[1] *= refRatio(level)[1];
    }
    const int boundary_layer_base_k = geom[boundary_layer_level].Domain().smallEnd(2);
    BoxArray layer_depth_boxes = amrex::coarsen(coarser_conserved_state.boxArray(), cumulative_refine_ratio);
    layer_depth_boxes.uniqify();
    for (int b = 0; b < layer_depth_boxes.size(); ++b) {
        Box slab = layer_depth_boxes[b];
        slab.setRange(2, boundary_layer_base_k);
        layer_depth_boxes.set(b, slab);
    }
    MultiFab sampled_layer_depth(layer_depth_boxes, coarser_conserved_state.DistributionMap(), 1, 0);
    sampled_layer_depth.setVal(sentinel_large_value);
    sampled_layer_depth.ParallelCopy(*bl_height, 0, 0, 1, 0, 0, geom[boundary_layer_level].periodicity());
    const int hrx = cumulative_refine_ratio[0];
    const int hry = cumulative_refine_ratio[1];

    Vector<FaceSampleSpec> faces;
    Vector<Box> subdomain_sample_boxes;
    Vector<int> subdomain_index_per_face;
    for (int isub = 0; isub < subdomains[lev].size(); ++isub) {
        const Box nest = subdomains[lev][isub].minimalBox();
        if (nest.smallEnd(2) != domain.smallEnd(2)) {
            Abort("Automatic perturbations require nests that reach the ground (level " +
                  std::to_string(lev) + ", subdomain " + std::to_string(isub) + ")");
        }
        for (int face = 0; face < 4; ++face) {
            const int dir = face % 2;
            const bool low = face < 2;
            const bool touches_domain_boundary = low ? nest.smallEnd(dir) == domain.smallEnd(dir)
                                            : nest.bigEnd(dir) == domain.bigEnd(dir);
            if (touches_domain_boundary) {
                const auto bc = physical_bc_kind[Orientation(dir, low ? Orientation::low : Orientation::high)];
                if (geom[lev].isPeriodic(dir) || bc == ATMSIM_BC::inviscid_wall ||
                    bc == ATMSIM_BC::viscous_wall || bc == ATMSIM_BC::symmetry ||
                    bc == ATMSIM_BC::sfc_layer) { continue; }
            }
            FaceSampleSpec control;
            control.region = turb_pert_obj.face_sample_box(nest, face);
            control.face = face;
            if (!control.region.ok()) { continue; }
            faces.push_back(control);
            subdomain_index_per_face.push_back(isub);

            Box sample = amrex::coarsen(nest, refRatio(parent));
            sample.setRange(dir, low ? sample.smallEnd(dir) : sample.bigEnd(dir));
            sample.setSmall(2, coarser_domain.smallEnd(2));
            sample.setBig(2, coarser_domain.bigEnd(2));
            subdomain_sample_boxes.push_back(sample);
        }
    }

    auto coarser_terrain_elevation = ground_elevation_slab(z_phys_nd[parent].get(), coarser_conserved_state, geom[parent]);
    const bool terrain = (z_phys_nd[parent] != nullptr);
    const auto pdx = geom[parent].CellSizeArray();
    const int coarser_base_k = coarser_domain.smallEnd(2);
    constexpr int accum_field_count = 6;
    Vector<Real> sums(accum_field_count*faces.size(), zero);
    for (MFIter mfi(coarser_conserved_state); mfi.isValid(); ++mfi) {
        const auto ua = coarser_x_velocity.const_array(mfi);
        const auto va = coarser_y_velocity.const_array(mfi);
        const auto ha = sampled_layer_depth.const_array(mfi);
        const auto nd = terrain ? z_phys_nd[parent]->const_array(mfi) : Array4<const Real>{};
        const auto ground = terrain ? coarser_terrain_elevation->const_array(mfi) : Array4<const Real>{};
        for (int f = 0; f < faces.size(); ++f) {
            const Box bx = subdomain_sample_boxes[f] & mfi.validbox();
            if (!bx.ok()) { continue; }
            ReduceOps<ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum> op;
            ReduceData<Real, Real, Real, Real, Real, Real> data(op);
            using Tuple = typename decltype(data)::Type;
            op.eval(bx, data, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept -> Tuple {
                const Real h = ha(amrex::coarsen(i,hrx), amrex::coarsen(j,hry), boundary_layer_base_k);
                const bool valid = h >= zero && h < amrex::Real(1.e10);
                const Real bottom = (k == coarser_base_k) ? one : zero;
                if (!valid) { return {Real(zero), Real(zero), Real(zero), Real(zero), bottom, Real(one)}; }
                Real zlo = (k-coarser_base_k)*pdx[2];
                Real zhi = zlo + pdx[2];
                if (terrain) {
                    const Real zs = fourth*(ground(i,j,coarser_base_k) + ground(i+1,j,coarser_base_k) +
                                            ground(i,j+1,coarser_base_k) + ground(i+1,j+1,coarser_base_k));
                    zlo = fourth*(nd(i,j,k) + nd(i+1,j,k) + nd(i,j+1,k) + nd(i+1,j+1,k)) - zs;
                    zhi = fourth*(nd(i,j,k+1) + nd(i+1,j,k+1) + nd(i,j+1,k+1) + nd(i+1,j+1,k+1)) - zs;
                }
                const Real weight = amrex::max(Real(zero), amrex::min(zhi, fraction*h) - amrex::max(Real(zero), zlo));
                const Real u = half_value*(ua(i,j,k) + ua(i+1,j,k));
                const Real v = half_value*(va(i,j,k) + va(i,j+1,k));
                return {u*weight, v*weight, weight, bottom*h, bottom, Real(zero)};
            });
            const auto r = data.value(op);
            sums[accum_field_count*f  ] += amrex::get<0>(r);
            sums[accum_field_count*f+1] += amrex::get<1>(r);
            sums[accum_field_count*f+2] += amrex::get<2>(r);
            sums[accum_field_count*f+3] += amrex::get<3>(r);
            sums[accum_field_count*f+4] += amrex::get<4>(r);
            sums[accum_field_count*f+5] += amrex::get<5>(r);
        }
    }
    if (!sums.empty()) {
        ParallelAllReduce::Sum(sums.data(), static_cast<int>(sums.size()), ParallelContext::CommunicatorSub());
    }
    static constexpr const char* names[] = {"xlo", "ylo", "xhi", "yhi"};
    const bool refresh_is_uniform = turb_pert_obj.horizontal_refresh_enabled(lev);
    const bool per_plane_refresh = turb_pert_obj.layer_refresh_enabled(lev);
    const bool sample_geostrophic = solveConfig.disturb_type[lev] == InjectionMode::CPM;
    Real uniform_advection_speed = zero;
    for (int f = 0; f < faces.size(); ++f) {
        Box footprint = subdomain_sample_boxes[f];
        footprint.setRange(2, coarser_base_k);
        const Real count = sums[accum_field_count*f+4];
        if (sums[accum_field_count*f+5] > zero || count != Real(footprint.numPts())) {
            Abort("Automatic perturbations: missing/invalid PBL height from ancestor level " +
                  std::to_string(boundary_layer_level) + " on parent level " + std::to_string(parent) +
                  " along " + names[faces[f].face] + ". Check ancestor coverage and "
                  "sim.most.pblh_calc (use TWOHALF for LES); the height must be diagnosed before the nest advances.");
        }
        const Real depth = sums[accum_field_count*f+2];
        faces[f].u = depth > zero ? sums[accum_field_count*f] / depth : zero;
        faces[f].v = depth > zero ? sums[accum_field_count*f+1] / depth : zero;
        faces[f].height = fraction * sums[accum_field_count*f+3] / count;
        int geostrophic_source_level = -1;
        const Real geostrophic_sample_height = Real(1.1) * sums[accum_field_count*f+3] / count;
        int refresh_source_level = -1;
        const Real refresh_target_height = Real(0.05) * sums[accum_field_count*f+3] / count;
        WindSampleResult refresh_sample_wind;
        if ((sample_geostrophic || (refresh_is_uniform && !per_plane_refresh)) && faces[f].inflow()) {
            const Box nest = subdomains[lev][subdomain_index_per_face[f]].minimalBox();
            IntVect ratio(1);
            for (int source = parent; source >= 0; --source) {
                ratio *= refRatio(source);
                Box sample = amrex::coarsen(nest, ratio);
                const int dir = faces[f].face % 2;
                sample.setRange(dir, faces[f].face < 2 ? sample.smallEnd(dir) : sample.bigEnd(dir));
                sample.setSmall(2, geom[source].Domain().smallEnd(2));
                sample.setBig(2, geom[source].Domain().bigEnd(2));
                if (sample_geostrophic && geostrophic_source_level < 0) {
                    const auto wind = sample_height_wind(sample, geostrophic_sample_height, geom[source],
                        vars_next[source][Vars::cons], vars_next[source][Vars::xvel], vars_next[source][Vars::yvel],
                        z_phys_center[source].get(), z_phys_nd[source].get());
                    if (wind.complete) {
                        faces[f].Ug = std::hypot(wind.u, wind.v);
                        geostrophic_source_level = source;
                    }
                }
                if (refresh_is_uniform && !per_plane_refresh && refresh_source_level < 0) {
                    refresh_sample_wind = sample_height_wind(sample, refresh_target_height, geom[source],
                        vars_next[source][Vars::cons], vars_next[source][Vars::xvel], vars_next[source][Vars::yvel],
                        z_phys_center[source].get(), z_phys_nd[source].get());
                    if (refresh_sample_wind.complete) { refresh_source_level = source; }
                }
                if ((!sample_geostrophic || geostrophic_source_level >= 0) && (!refresh_is_uniform || per_plane_refresh || refresh_source_level >= 0)) { break; }
            }
            if (sample_geostrophic && geostrophic_source_level < 0) {
                Abort("Automatic CPM perturbations: no coarser level supplied complete wind samples "
                      "at 1.1 * mean BL_HEIGHT (" +
                      std::to_string(geostrophic_sample_height) + " m AGL) along " + names[faces[f].face] +
                      " of level " + std::to_string(lev) +
                      ". Check sampling coverage and terrain heights; "
                      "this does not necessarily mean the domain is too shallow.");
            }
            if (refresh_is_uniform && !per_plane_refresh) {
                if (refresh_source_level < 0) {
                    Abort("Uniform CPM refresh: no coarser level supplied complete wind samples "
                          "at 0.05 * mean BL_HEIGHT (" + std::to_string(refresh_target_height) +
                          " m AGL) along " + names[faces[f].face] + " of level " + std::to_string(lev));
                }
                uniform_advection_speed = std::max(uniform_advection_speed,
                    std::max(std::abs(refresh_sample_wind.u), std::abs(refresh_sample_wind.v)));
            }
        }
        if (verbose > 0) {
            Print() << "Automatic perturbations: time=" << time << " level=" << lev
                    << " parent=" << parent << " boundary_layer_level=" << boundary_layer_level
                    << " pbl_height_source=" << (no_boundary_layer_scheme ? "LES" : "PBL")
                    << " subdomain=" << subdomain_index_per_face[f]
                    << " edge=" << names[faces[f].face] << " inflow=" << faces[f].inflow()
                    << " u=" << faces[f].u << " v=" << faces[f].v
                    << " altitude_above_ground=" << faces[f].height << " m";
            if (solveConfig.disturb_type[lev] == InjectionMode::CPM) {
                Print() << " geostrophic_source_level=" << geostrophic_source_level << " Ug_height_agl=" << geostrophic_sample_height
                        << " m Ug=" << faces[f].Ug << " m/s";
            }
            if (refresh_is_uniform && !per_plane_refresh) {
                Print() << " refresh_wind_level=" << refresh_source_level
                        << " refresh_height_agl=" << refresh_target_height << " m"
                        << " refresh_u=" << refresh_sample_wind.u << " refresh_v=" << refresh_sample_wind.v << " m/s";
            }
            Print() << "\n";
        }
    }

    auto fine_terrain_elevation = ground_elevation_slab(z_phys_nd[lev].get(), vars_prev[lev][Vars::cons], geom[lev]);
    turb_pert_obj.configure_face_sampling(lev, time, solveConfig.perturb_auto_period, faces, geom[lev],
                                 z_phys_center[lev].get(), z_phys_nd[lev].get(), fine_terrain_elevation.get());
    if (refresh_is_uniform) {
        if (per_plane_refresh) {
            const int klo = turb_pert_obj.region_k_lo_index(lev);
            const int nk = turb_pert_obj.region_k_count(lev);
            Vector<Real> speeds(nk, zero);
            const bool w_staggered = solveConfig.wvel_perturb_active(lev);
            for (int f = 0; f < faces.size(); ++f) {
                if (!faces[f].inflow()) { continue; }
                const Box nest = subdomains[lev][subdomain_index_per_face[f]].minimalBox();
                Box fine_edge_slab = nest;
                const int fine_normal_dir = faces[f].face % 2;
                fine_edge_slab.setRange(fine_normal_dir, faces[f].face < 2
                    ? fine_edge_slab.smallEnd(fine_normal_dir) : fine_edge_slab.bigEnd(fine_normal_dir));
                for (int n = 0; n < nk; ++n) {
                    const int k = klo + n;
                    int layer_k_lo, layer_k_hi;
                    if (!turb_pert_obj.k_layer_is_active(lev, k, layer_k_lo, layer_k_hi)) { continue; }
                    const auto wind = sample_plane_wind(
                        fine_edge_slab, k, w_staggered, geom[lev], vars_prev[lev][Vars::cons],
                        vars_prev[lev][Vars::xvel], vars_prev[lev][Vars::yvel]);
                    if (!wind.complete) {
                        Abort("Automatic CPM k refresh: receiving level has incomplete sampling "
                              "coverage on " + std::string(names[f]) + " edge at k = " +
                              std::to_string(k));
                    }
                    const Real speed = std::max(std::abs(wind.u), std::abs(wind.v));
                    speeds[n] = std::max(speeds[n], speed);
                }
            }
            turb_pert_obj.set_layer_advection(lev, time, speeds, solveConfig.perturb_auto_period);
        } else {
            turb_pert_obj.set_horizontal_advection(lev, time, uniform_advection_speed, solveConfig.perturb_auto_period);
        }
        if (verbose > 0) {
            if (per_plane_refresh) {
                Print() << "Uniform CPM refresh: time=" << time << " level=" << lev
                        << " vertical_mode=k\n";
            } else {
                Print() << "Uniform CPM refresh: time=" << time << " level=" << lev
                        << " advection_speed=" << uniform_advection_speed << " m/s"
                        << " interval=" << turb_pert_obj.horizontal_interval(lev) << " s"
                        << " active=" << (uniform_advection_speed > zero) << "\n";
            }
        }
    }
    Gpu::streamSynchronize();
}

void
ATMSIM::turb_pert_uniform_wind_refresh (int lev, double time)
{
    if (!turb_pert_obj.horizontal_update_due(lev, time)) { return; }
    BL_PROFILE("ATMSIM::turb_pert_uniform_wind_refresh()");
    if (turb_pert_obj.layer_refresh_enabled(lev)) {
        const int klo = turb_pert_obj.region_k_lo_index(lev);
        const int nk = turb_pert_obj.region_k_count(lev);
        const int domain_klo = geom[lev].Domain().smallEnd(2);
        const bool w_staggered = solveConfig.wvel_perturb_active(lev);
        Vector<Real> speeds(nk, zero);
        for (const auto& subdomain : subdomains[lev]) {
            const Box nest = subdomain.minimalBox();
            if (nest.smallEnd(2) != domain_klo) {
                Abort("Uniform CPM refresh requires nests that reach the ground");
            }
            for (int face = 0; face < 4; ++face) {
                if (!turb_pert_obj.probe_face_enabled(face)) { continue; }
                Box edge = turb_pert_obj.face_sample_box(nest, face);
                if (!edge.ok()) { continue; }
                const int dir = face % 2;
                edge.setRange(dir, face < 2 ? edge.smallEnd(dir) : edge.bigEnd(dir));
                for (int n = 0; n < nk; ++n) {
                    const int k = klo + n;
                    int layer_k_lo, layer_k_hi;
                    if (!turb_pert_obj.k_layer_is_active(lev, k, layer_k_lo, layer_k_hi)) { continue; }
                    const auto wind = sample_plane_wind(edge, k, w_staggered, geom[lev],
                        vars_prev[lev][Vars::cons], vars_prev[lev][Vars::xvel], vars_prev[lev][Vars::yvel]);
                    if (!wind.complete) {
                        Abort("Uniform CPM k refresh: level " + std::to_string(lev) +
                              " cannot sample every edge column at k = " + std::to_string(k));
                    }
                    const Real speed = std::max(std::abs(wind.u), std::abs(wind.v));
                    speeds[n] = std::max(speeds[n], speed);
                }
            }
        }
        turb_pert_obj.set_layer_advection(lev, time, speeds, turb_pert_obj.probe_period());
        if (verbose > 0) {
            Print() << "Uniform CPM refresh: time=" << time << " level=" << lev
                    << " vertical_mode=k active_levels=" << nk << "\n";
        }
        return;
    }
    const Real height = turb_pert_obj.probe_height();
    Real speed = zero;
    for (const auto& subdomain : subdomains[lev]) {
        const Box nest = subdomain.minimalBox();
        if (nest.smallEnd(2) != geom[lev].Domain().smallEnd(2)) {
            Abort("Uniform CPM refresh requires nests that reach the ground");
        }
        for (int face = 0; face < 4; ++face) {
            if (!turb_pert_obj.probe_face_enabled(face)) { continue; }
            Box edge = turb_pert_obj.face_sample_box(nest, face);
            if (!edge.ok()) { continue; }
            const int dir = face % 2;
            edge.setRange(dir, face < 2 ? edge.smallEnd(dir) : edge.bigEnd(dir));
            const auto wind = sample_height_wind(edge, height, geom[lev],
                vars_prev[lev][Vars::cons], vars_prev[lev][Vars::xvel], vars_prev[lev][Vars::yvel],
                z_phys_center[lev].get(), z_phys_nd[lev].get());
            if (!wind.complete) {
                Abort("Uniform CPM refresh: level " + std::to_string(lev) +
                      " cannot sample every edge column at perturbation_refresh_height = " +
                      std::to_string(height) + " m AGL");
            }
            speed = std::max(speed, std::max(std::abs(wind.u), std::abs(wind.v)));
        }
    }
    turb_pert_obj.set_horizontal_advection(lev, time, speed, turb_pert_obj.probe_period());
    if (verbose > 0) {
        Print() << "Uniform CPM refresh: time=" << time << " level=" << lev
                << " altitude_above_ground=" << height << " m advection_speed=" << speed << " m/s"
                << " interval=" << turb_pert_obj.horizontal_interval(lev) << " s"
                << " active=" << (speed > zero) << "\n";
    }
}

void
ATMSIM::turb_pert_refresh (const int lev, const double redist_dt)
{
    auto& state_vec_new = vars_next[lev];

    int ncons = state_vec_new[Vars::cons].nComp();
    MultiFab conserved_state_alias(state_vec_new[Vars::cons], make_alias, 0, ncons);
    MultiFab x_velocity_alias(state_vec_new[Vars::xvel], make_alias, 0, 1);
    MultiFab y_velocity_alias(state_vec_new[Vars::yvel], make_alias, 0, 1);

    turb_pert_obj.calc_inflow_update(lev, redist_dt, x_velocity_alias, y_velocity_alias, conserved_state_alias);

    Print() << "Successfully initialized turbulent perturbation update time and bump_magnitude at level "
            << lev << " with type: " << turb_pert_obj.fluct_type[lev] << "\n";
}

void
ATMSIM::turb_pert_strength (int lev)
{
    auto& state_vec_new = vars_next[lev];

    int ncons = state_vec_new[Vars::cons].nComp();
    MultiFab conserved_state_alias(state_vec_new[Vars::cons], make_alias, 0, ncons);

    auto m_ixtype = conserved_state_alias.boxArray().ixType();

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(state_vec_new[Vars::cons], TileXYOnly()); mfi.isValid(); ++mfi) {
        const Box &bx  = mfi.tilebox();
        const auto &conserved_offset_arr = conserved_state_alias.array(mfi);
        const amrex::Array4<const amrex::Real> &fluct_cell_arr = turb_pert_obj.fluct_cells[lev].array(mfi);

        turb_pert_obj.apply_inflow(lev, bx, RhoPotTemp_comp, m_ixtype, conserved_offset_arr, fluct_cell_arr);
    }
}

void
ATMSIM::turb_pert_strength_w (int lev)
{
    auto& state_vec_new = vars_next[lev];

    int ncomps = state_vec_new[Vars::zvel].nComp();
    MultiFab vertical_velocity_alias(state_vec_new[Vars::zvel], make_alias, 0, ncomps);

    auto m_ixtype = vertical_velocity_alias.boxArray().ixType();

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(state_vec_new[Vars::zvel], TileXYOnly()); mfi.isValid(); ++mfi) {
        const Box &bx  = mfi.tilebox();
        const auto &vertical_velocity_pert_arr = vertical_velocity_alias.array(mfi);
        const amrex::Array4<const amrex::Real> &fluct_cell_arr = turb_pert_obj.fluct_cells[lev].array(mfi);

        turb_pert_obj.apply_inflow(lev, bx, -1, m_ixtype, vertical_velocity_pert_arr, fluct_cell_arr);
    }
}
