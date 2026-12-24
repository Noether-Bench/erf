#include <ATMSIM_TerrainGeometry.H>
#include <ATMSIM_Utils.H>
#include <AMReX_ParmParse.H>
#include <AtmSim_Constants.H>
#include <AtmSim_Interpolation_1D.H>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <utility>
#include <vector>

using namespace amrex;

void
check_no_relief (int lev,
                       const MultiFab& z_phys_nd,
                       const Vector<Real>& height_levels_h)
{
    const Real scale = std::max({Real(1.0), std::abs(height_levels_h.front()), std::abs(height_levels_h.back())});
    const Real rel_tol = std::max(Real(1.0e-10), Real(100.0) * std::numeric_limits<Real>::epsilon());
    const Real tolerance = rel_tol * scale;

    MultiFab expected(z_phys_nd.boxArray(), z_phys_nd.DistributionMap(), 1, 0);
    Gpu::DeviceVector<Real> level_heights_dev(height_levels_h.size());
    Gpu::copy(Gpu::hostToDevice, height_levels_h.begin(), height_levels_h.end(), level_heights_dev.begin());
    const Real* zlev_arr = level_heights_dev.data();

    for (MFIter mfi(expected); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        auto const& reference_view = expected.array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            reference_view(i,j,k) = zlev_arr[k];
        });
    }

    MultiFab error(expected.boxArray(), expected.DistributionMap(), 1, 0);
    MultiFab::Copy(error, expected, 0, 0, 1, 0);
    MultiFab::Subtract(error, z_phys_nd, 0, 0, 1, 0);
    const Real max_error = error.norminf(0, 0, false);

    if (max_error > tolerance) {
        Abort("sim.terrain_is_flat = true, but z_phys_nd is not horizontally "
              "flat or does not match the configured vertical spacing at "
              "level " + std::to_string(lev) + ".");
    }
}

void
check_top_planar (int lev,
                   const Geometry& geom,
                   const MultiFab& z_phys_nd)
{
    const int top_face_k = geom.Domain().bigEnd(2) + 1;

    ReduceOps<ReduceOpMin, ReduceOpMax> reduce_op;
    ReduceData<Real, Real> reduce_data(reduce_op);
    using ReduceTuple = typename decltype(reduce_data)::Type;

    for (MFIter mfi(z_phys_nd); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        if (bx.bigEnd(2) < top_face_k) { continue; }
        auto const& z_field_view = z_phys_nd.const_array(mfi);
        reduce_op.eval(makeSlab(bx,2,top_face_k), reduce_data,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) -> ReduceTuple {
            return {z_field_view(i,j,k), z_field_view(i,j,k)};
        });
    }

    ReduceTuple hv = reduce_data.value(reduce_op);
    Real top_height_min = amrex::get<0>(hv);
    Real top_height_max = amrex::get<1>(hv);
    ParallelDescriptor::ReduceRealMin(top_height_min);
    ParallelDescriptor::ReduceRealMax(top_height_max);

    if (top_height_min > top_height_max) { return; }

    const Real scale = std::max({Real(1.0), std::abs(top_height_min), std::abs(top_height_max)});
    const Real rel_tol = std::max(Real(1.0e-10), Real(100.0) * std::numeric_limits<Real>::epsilon());

    if (top_height_max - top_height_min > rel_tol * scale) {
        Print() << "Top of the domain at level " << lev << " ranges from "
                << top_height_min << " to " << top_height_max << std::endl;
        Abort("The top of the domain must be flat: z_phys_nd varies along the top boundary at level "
              + std::to_string(lev) + ".");
    }
}

void
fill_base_heights (int  ,
                    const Geometry& geom,
                    MultiFab& z_phys_nd,
                    MultiFab& z_phys_center,
                    Real height_shift)
{
    const auto& dx = geom.CellSize();
    Real dz = dx[2];
    Real z_domain_bottom = geom.ProbLo(2) - height_shift;

    for (MFIter mfi(z_phys_nd,true); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.growntilebox();
        const Array4< Real> z_node_arr = z_phys_nd.array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            z_node_arr(i,j,k) = z_domain_bottom + k * dz;
        });
    }

    for (MFIter mfi(z_phys_center,true); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.growntilebox();
        const Array4< Real> center_height_arr = z_phys_center.array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            center_height_arr(i,j,k) = z_domain_bottom + (k + half_value) * dz;
        });
    }
}

BoxArray
merge_boxes_vertical (const BoxArray& ba)
{
    AMREX_ALWAYS_ASSERT(ba.ixType().cellCentered());

    const int nboxes = static_cast<int>(ba.size());

    std::vector<int> stack_parent(nboxes);
    std::iota(stack_parent.begin(), stack_parent.end(), 0);
    auto stack_root = [&stack_parent] (int i) {
        while (stack_parent[i] != i) {
            stack_parent[i] = stack_parent[stack_parent[i]];
            i = stack_parent[i];
        }
        return i;
    };

    bool has_stacked_boxes = false;
    for (int i = 0; i < nboxes; ++i) {
        Box above(ba[i]);
        above.setRange(2, ba[i].bigEnd(2)+1);
        for (const auto& isect : ba.intersections(above)) {
            stack_parent[stack_root(isect.first)] = stack_root(i);
            has_stacked_boxes = true;
        }
    }
    if (!has_stacked_boxes) { return ba; }

    std::map<int, std::vector<Box>> stacks;
    for (int i = 0; i < nboxes; ++i) {
        stacks[stack_root(i)].push_back(ba[i]);
    }

    BoxList joined_box_list;
    for (const auto& stack : stacks)
    {
        const std::vector<Box>& boxes = stack.second;
        if (boxes.size() == 1) {
            joined_box_list.push_back(boxes[0]);
            continue;
        }

        std::array<std::vector<int>,2> cuts;
        IntVect max_size(1);
        for (const auto& b : boxes) {
            for (int idim = 0; idim < 2; ++idim) {
                cuts[idim].push_back(b.smallEnd(idim));
                cuts[idim].push_back(b.bigEnd(idim)+1);
                max_size[idim] = std::max(max_size[idim], b.length(idim));
            }
        }
        for (auto& c : cuts) {
            std::sort(c.begin(), c.end());
            c.erase(std::unique(c.begin(), c.end()), c.end());
        }
        auto cut_cell_index = [&cuts] (int idim, int coord) {
            return static_cast<int>(std::lower_bound(cuts[idim].begin(), cuts[idim].end(), coord)
                                    - cuts[idim].begin());
        };

        std::map<std::pair<int,int>, std::vector<std::pair<int,int>>> z_runs_by_column;
        for (const auto& b : boxes) {
            for (int ix = cut_cell_index(0, b.smallEnd(0)); ix < cut_cell_index(0, b.bigEnd(0)+1); ++ix) {
                for (int iy = cut_cell_index(1, b.smallEnd(1)); iy < cut_cell_index(1, b.bigEnd(1)+1); ++iy) {
                    z_runs_by_column[std::make_pair(ix,iy)].emplace_back(b.smallEnd(2), b.bigEnd(2));
                }
            }
        }

        BoxList stack_box_list;
        for (auto& piece : z_runs_by_column) {
            const int ix = piece.first.first;
            const int iy = piece.first.second;
            auto& z_segments = piece.second;
            std::sort(z_segments.begin(), z_segments.end());
            std::size_t first_run_start = 0;
            for (std::size_t n = 1; n <= z_segments.size(); ++n) {
                if (n == z_segments.size() || z_segments[n].first != z_segments[n-1].second+1) {
                    stack_box_list.push_back(Box(IntVect(cuts[0][ix],     cuts[1][iy],     z_segments[first_run_start].first),
                                           IntVect(cuts[0][ix+1]-1, cuts[1][iy+1]-1, z_segments[n-1].second)));
                    first_run_start = n;
                }
            }
        }

        stack_box_list.simplify();
        max_size[2] = stack_box_list.minimalBox().length(2);
        stack_box_list.maxSize(max_size);
        joined_box_list.join(stack_box_list);
    }

    return BoxArray(std::move(joined_box_list));
}

namespace {

struct ColumnLayout
{
    Box domain;
    BoxArray ba_center;
    bool stacked = false;
    BoxArray column_node_boxes;
    DistributionMapping dm_profile;
    MultiFab placeholder_bd_mf;
};

ColumnLayout const&
cached_column_layout (int lev, const Geometry& geom, const BoxArray& ba_center)
{
    static std::map<int, ColumnLayout> cache;
    static bool finalize_hook_registered = false;
    if (!finalize_hook_registered) {
        ExecOnFinalize([] () { cache.clear(); finalize_hook_registered = false; });
        finalize_hook_registered = true;
    }

    ColumnLayout& cg = cache[lev];
    if (cg.ba_center.empty() || cg.domain != geom.Domain() || cg.ba_center != ba_center)
    {
        cg.domain = geom.Domain();
        cg.ba_center  = ba_center;

        BoxArray ba_profile = merge_boxes_vertical(ba_center);
        cg.stacked = (ba_profile != ba_center);

        if (cg.stacked) {
            SplitBoxes2D(ba_profile, cg.domain, ParallelDescriptor::NProcs());
            cg.dm_profile = DistributionMapping(ba_profile);
            ba_profile.surroundingNodes();
            cg.column_node_boxes = ba_profile;
            cg.placeholder_bd_mf.define(cg.column_node_boxes, cg.dm_profile, 1, 0, MFInfo().SetAlloc(false));
        } else {
            cg.column_node_boxes = BoxArray();
            cg.dm_profile    = DistributionMapping();
            cg.placeholder_bd_mf.clear();
        }
    }
    return cg;
}

}


void
build_fitted_heights (int lev,
                            const Geometry& geom,
                            MultiFab& z_phys_nd,
                            Vector<Real> const& height_levels_h,
                            GpuArray<ATMSIM_BC, AMREX_SPACEDIM*2>& physical_bc_kind,
                            FineGridMode refine_mode,
                            MultiFab const* heights_interp,
                            bool is_moving_grid)
{
    const Box& domain = geom.Domain();

    int domlo_z = domain.smallEnd(2);
    int domhi_z = domain.bigEnd(2) + 1;

    z_phys_nd.setDomainBndry(sentinel_large_value,0,1,geom);


    if (lev == 0) {
        BoxArray ba(z_phys_nd.boxArray());
        bool all_boxes_at_bottom = true;
        for (int i = 0; i < ba.size(); i++) {
            if (ba[i].smallEnd(2) != domlo_z) {
                all_boxes_at_bottom = false;
            }
        }

        if (all_boxes_at_bottom) {
            build_level_terrain_grid(lev, geom, z_phys_nd, height_levels_h, refine_mode, heights_interp);
        } else {

            BoxArray regrid_boxes(domain);
            SplitBoxes2D(regrid_boxes, domain, ParallelDescriptor::NProcs());

            DistributionMapping regrid_distmap(regrid_boxes);
            regrid_boxes.surroundingNodes();

            MultiFab z_node_new_mf(regrid_boxes, regrid_distmap, 1, z_phys_nd.nGrowVect());

            z_node_new_mf.ParallelCopy(z_phys_nd,0,0,1,z_phys_nd.nGrowVect(),z_phys_nd.nGrowVect());

            build_level_terrain_grid(lev, geom, z_node_new_mf, height_levels_h, refine_mode, heights_interp);

            z_phys_nd.ParallelCopy(z_node_new_mf,0,0,1,z_phys_nd.nGrowVect(),z_phys_nd.nGrowVect());
        }
    } else {
        ParmParse pp("sim");
        int smooth_flag = 0;
        pp.query("smooth_flag", smooth_flag);

        const ColumnLayout* cg = (smooth_flag == 0)
            ? &cached_column_layout(lev, geom, amrex::convert(z_phys_nd.boxArray(), IntVect::TheCellVector()))
            : nullptr;

        if (cg == nullptr || !cg->stacked) {
            build_level_terrain_grid(lev, geom, z_phys_nd, height_levels_h, refine_mode, heights_interp);
        } else {
            const IntVect& ng = z_phys_nd.nGrowVect();
            MultiFab z_nodes_col(cg->column_node_boxes, cg->dm_profile, 1, ng);

            z_nodes_col.ParallelCopy(z_phys_nd,0,0,1,ng,ng);

            build_level_terrain_grid(lev, geom, z_nodes_col, height_levels_h, refine_mode, heights_interp);

            z_phys_nd.ParallelCopy(z_nodes_col,0,0,1,ng,ng);
            z_phys_nd.ParallelCopy(z_nodes_col,0,0,1,IntVect(0),ng);
        }
    }

    if (geom.isPeriodic(0) || geom.isPeriodic(1)) {
        const Box& dom = geom.Domain();
        const Periodicity horiz_periodicity(IntVect(AMREX_D_DECL(geom.isPeriodic(0) ? dom.length(0) : 0,
                                                              geom.isPeriodic(1) ? dom.length(1) : 0,
                                                              0)));
        z_phys_nd.OverrideSync(horiz_periodicity);
    }

    z_phys_nd.FillBoundary(geom.periodicity());

    if (physical_bc_kind[Orientation(0,Orientation::low )] == ATMSIM_BC::symmetry ||
        physical_bc_kind[Orientation(0,Orientation::high)] == ATMSIM_BC::symmetry ||
        physical_bc_kind[Orientation(1,Orientation::low )] == ATMSIM_BC::symmetry ||
        physical_bc_kind[Orientation(1,Orientation::high)] == ATMSIM_BC::symmetry) {

        const auto& dom_lo = lbound(convert(domain,IntVect(1,1,1)));
        const auto& dom_hi = ubound(convert(domain,IntVect(1,1,1)));

        const IntVect& ngv = z_phys_nd.nGrowVect();

        for (MFIter mfi(z_phys_nd,true); mfi.isValid(); ++mfi) {
            const Box& vbx = mfi.tilebox();
            const Box& bx  = mfi.growntilebox();
            const Array4< Real> z_node_arr = z_phys_nd.array(mfi);
            if (physical_bc_kind[Orientation(0,Orientation::low)] == ATMSIM_BC::symmetry && vbx.smallEnd(0) == dom_lo.x) {
                const int ng = ngv[0];
                ParallelFor(makeSlab(bx,0,1), [=] AMREX_GPU_DEVICE (int , int j, int k)
                {
                    for (int n = 1; n <= ng; ++n) {
                        z_node_arr(dom_lo.x-n,j,k) = z_node_arr(dom_lo.x+n,j,k);
                    }
                });
            }
            if (physical_bc_kind[Orientation(0,Orientation::high)] == ATMSIM_BC::symmetry && vbx.bigEnd(0) == dom_hi.x) {
                const int ng = ngv[0];
                ParallelFor(makeSlab(bx,0,1), [=] AMREX_GPU_DEVICE (int , int j, int k)
                {
                    for (int n = 1; n <= ng; ++n) {
                        z_node_arr(dom_hi.x+n,j,k) = z_node_arr(dom_hi.x-n,j,k);
                    }
                });
            }
            if (physical_bc_kind[Orientation(1,Orientation::low)] == ATMSIM_BC::symmetry && vbx.smallEnd(1) == dom_lo.y) {
                const int ng = ngv[1];
                ParallelFor(makeSlab(bx,1,1), [=] AMREX_GPU_DEVICE (int i, int  , int k)
                {
                    for (int n = 1; n <= ng; ++n) {
                        z_node_arr(i,dom_lo.y-n,k) = z_node_arr(i,dom_lo.y+n,k);
                    }
                });
            }
            if (physical_bc_kind[Orientation(1,Orientation::high)] == ATMSIM_BC::symmetry && vbx.bigEnd(1) == dom_hi.y) {
                const int ng = ngv[1];
                ParallelFor(makeSlab(bx,1,1), [=] AMREX_GPU_DEVICE (int i, int  , int k)
                {
                    for (int n = 1; n <= ng; ++n) {
                        z_node_arr(i,dom_hi.y+n,k) = z_node_arr(i,dom_hi.y-n,k);
                    }
                });
            }
        }
    }

    int ngrow = z_phys_nd.nGrow();

    for ( MFIter mfi(z_phys_nd, TilingIfNotGPU()); mfi.isValid(); ++mfi )
    {
        Box node_tile_box = mfi.tilebox();

        if (node_tile_box.bigEnd(2) >= domhi_z) {
            Box z_hi_ghost_box = mfi.growntilebox(ngrow);
            z_hi_ghost_box.setSmall(2,domhi_z+1);
            Array4<Real> const& z_field_view = z_phys_nd.array(mfi);

            ParallelFor(z_hi_ghost_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                z_field_view(i,j,k) = z_field_view(i,j,domhi_z)
                             + (k-domhi_z) * (z_field_view(i,j,domhi_z) - z_field_view(i,j,domhi_z-1));
            });
        }

        if (is_moving_grid && node_tile_box.smallEnd(2) <= domlo_z) {
            Box z_lo_ghost_box = mfi.growntilebox(ngrow);
            z_lo_ghost_box.setBig(2,domlo_z-1);
            Array4<Real> const& z_field_view = z_phys_nd.array(mfi);

            for (int kk = domlo_z-1; kk >= z_lo_ghost_box.smallEnd(2); --kk) {
                ParallelFor(makeSlab(z_lo_ghost_box,2,kk), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    z_field_view(i,j,k) = two*z_field_view(i,j,k+1) - z_field_view(i,j,k+2);
                });
            }
        }
    }
}

FineGridMode
pick_refine_mode ()
{
    ParmParse pp("sim");
    std::string fine_terrain_option = "interpolate";
    pp.query("fine_terrain_option", fine_terrain_option);

    if (fine_terrain_option == "interpolate") {
        return FineGridMode::Interpolate;
    } else if (fine_terrain_option == "transform") {
        return FineGridMode::Transform;
    }

    Abort("sim.fine_terrain_option = " + fine_terrain_option +
          " is not recognized; it must be \"interpolate\" or \"transform\"");
    return FineGridMode::Interpolate;
}

void
build_fine_terrain_grid (int lev,
                        Geometry const& geom,
                        MultiFab& z_phys_nd,
                        Vector<Real> const& height_levels_h,
                        FineGridMode refine_mode,
                        MultiFab const* heights_interp)
{
    AMREX_ALWAYS_ASSERT(lev > 0);
    AMREX_ALWAYS_ASSERT(refine_mode != FineGridMode::None);

    const Box& domain = geom.Domain();
    int domlo_x = domain.smallEnd(0); int domhi_x = domain.bigEnd(0) + 1;
    int domlo_y = domain.smallEnd(1); int domhi_y = domain.bigEnd(1) + 1;
    int domlo_z = domain.smallEnd(2);

    IntVect nodeGhostExtent = z_phys_nd.nGrowVect();

    if (refine_mode == FineGridMode::Transform) {
        AMREX_ALWAYS_ASSERT(heights_interp != nullptr);

        const BoxArray& ba = z_phys_nd.boxArray();

        for (int i = 0; i < ba.size(); i++) {
            if (ba[i].smallEnd(2) != domlo_z) {
                Abort("sim.fine_terrain_option = transform requires that every box on a fine level reach the surface: increase amr.max_grid_size_z or use sim.fine_terrain_option = interpolate");
            }
        }

        int k_upper_lim = ba.minimalBox().bigEnd(2);
        Real level_z_ceiling = height_levels_h[k_upper_lim];
        Real level_z_floor = height_levels_h[domlo_z];
        AMREX_ALWAYS_ASSERT(level_z_ceiling > level_z_floor);

        Gpu::DeviceVector<Real> level_heights_dev(height_levels_h.size());
        Gpu::copy(Gpu::hostToDevice, height_levels_h.begin(), height_levels_h.end(), level_heights_dev.begin());
        auto const& level_z_gpu = level_heights_dev.data();

        const Box domain_nodal_box = convert(domain, IntVect(1,1,1));

        for (MFIter mfi(z_phys_nd, TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box bx = mfi.growntilebox(nodeGhostExtent) & domain_nodal_box;

            Array4<Real      > const& z_field_view    = z_phys_nd.array(mfi);
            Array4<Real const> const& z_clamped = heights_interp->const_array(mfi);

            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                if (k > domlo_z && k <= k_upper_lim) {
                    Real surface_height_offset = z_field_view(i,j,domlo_z) - z_clamped(i,j,domlo_z);

                    Real decay = (level_z_ceiling - level_z_gpu[k]) / (level_z_ceiling - level_z_floor);
                    decay = amrex::max(Real(0.0), amrex::min(Real(1.0), decay));

                    z_field_view(i,j,k) = z_clamped(i,j,k) + decay * surface_height_offset;
                }
            });
        }

        z_phys_nd.FillBoundary(geom.periodicity());
    }

    int imin = domlo_x; int imax = domhi_x;
    int jmin = domlo_y; int jmax = domhi_y;

    for (MFIter mfi(z_phys_nd, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        Box gbx = mfi.growntilebox(nodeGhostExtent);
        Array4<Real> const& z_field_view = z_phys_nd.array(mfi);

        ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            int ii = amrex::max(amrex::min(i,imax),imin);
            int jj = amrex::max(amrex::min(j,jmax),jmin);
            if (ii != i || jj != j) {
                z_field_view(i,j,k) = z_field_view(ii,jj,k);
            }
        });
    }

    z_phys_nd.FillBoundary(geom.periodicity());

    for (MFIter mfi(z_phys_nd, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.validbox();
        Box gbx = mfi.growntilebox(nodeGhostExtent);

        if (bx.smallEnd(2) == domlo_z)
        {
            Array4<Real> const& z_field_view = z_phys_nd.array(mfi);

            ParallelFor(makeSlab(gbx,2,domlo_z), [=] AMREX_GPU_DEVICE (int i, int j, int)
            {
                z_field_view(i,j,domlo_z-1) = two*z_field_view(i,j,domlo_z) - z_field_view(i,j,domlo_z+1);
            });
        }
    }
}

void
build_level_terrain_grid (int lev,
                         Geometry const& geom,
                         MultiFab& z_phys_nd,
                         Vector<Real> const& height_levels_h,
                         FineGridMode refine_mode,
                         MultiFab const* heights_interp)
{
    ParmParse pp("sim");
    int smooth_flag = 0;
    pp.queryAdd("smooth_flag", smooth_flag);

    if (lev > 0 && smooth_flag != 0) {
        if (refine_mode == FineGridMode::None) {
            Abort("smooth_flag = " + std::to_string(smooth_flag) +
                  " on level > 0 requires setting sim.fine_terrain_option (transform or interpolate)");
        }
        build_fine_terrain_grid(lev, geom, z_phys_nd, height_levels_h, refine_mode, heights_interp);
        return;
    }

    int ngrow = z_phys_nd.nGrow();
    IntVect nodeGhostExtent = z_phys_nd.nGrowVect();

    const Box& domain = geom.Domain();
    int domlo_x = domain.smallEnd(0); int domhi_x = domain.bigEnd(0) + 1;
    int domlo_y = domain.smallEnd(1); int domhi_y = domain.bigEnd(1) + 1;
    int domlo_z = domain.smallEnd(2); int domhi_z = domain.bigEnd(2) + 1;

    int imin = domlo_x;
    int jmin = domlo_y;

    int imax = domhi_x;
    int jmax = domhi_y;

    int nz = static_cast<int>(height_levels_h.size());
    Real z_top_val = height_levels_h[nz-1];

    Real z_domain_bottom = height_levels_h[0];
    Real depth = z_top_val - z_domain_bottom;

    Gpu::DeviceVector<Real> level_heights_dev;
    level_heights_dev.resize(nz);
    Gpu::copy(Gpu::hostToDevice, height_levels_h.begin(), height_levels_h.end(), level_heights_dev.begin());

    switch(smooth_flag) {
    case 0:
    {
        for ( MFIter mfi(z_phys_nd, TilingIfNotGPU()); mfi.isValid(); ++mfi )
        {
            const Box&  bx = mfi.validbox();

            int k0 = bx.smallEnd()[2];

            Box gbx = mfi.growntilebox(nodeGhostExtent);

            if (bx.smallEnd(2) == domlo_z) {
                gbx.setSmall(2,domlo_z);
            } else {
                gbx.growLo(2,-1);
            }

            if (bx.bigEnd(2) == domhi_z) {
                gbx.setBig(2,domhi_z);
            } else {
                gbx.growHi(2,-1);
                if (gbx.bigEnd(2) > domhi_z) {
                    gbx.setBig(2,domhi_z);
                }
            }

            Array4<Real> const& z_field_view = z_phys_nd.array(mfi);
            auto const&         level_z_gpu = level_heights_dev.data();

            ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                int ii = amrex::max(amrex::min(i,imax),imin);
                int jj = amrex::max(amrex::min(j,jmax),jmin);

                Real z         = (k >= domlo_z) ? level_z_gpu[k] : two*level_z_gpu[domlo_z] - level_z_gpu[2*domlo_z-k];
                Real z_sfc_val     = z_field_view(ii,jj,k0);
                Real level_z_surface = level_z_gpu[k0];

                z_field_view(i,j,k) = z + (z_sfc_val - level_z_surface) * (z_top_val - z) / (z_top_val - level_z_surface);
            });
        }

        z_phys_nd.FillBoundary(geom.periodicity());

        for ( MFIter mfi(z_phys_nd, TilingIfNotGPU()); mfi.isValid(); ++mfi )
        {
            const Box&  bx = mfi.validbox();
            Box gbx = mfi.growntilebox(nodeGhostExtent);

            int k0 = bx.smallEnd()[2];

            if (k0 == 0)
            {
                Array4<Real> const& z_field_view = z_phys_nd.array(mfi);

                ParallelFor(makeSlab(gbx,2,0), [=] AMREX_GPU_DEVICE (int i, int j, int)
                {
                    z_field_view(i,j,-1) = two*z_field_view(i,j,0) - z_field_view(i,j,1);
                });
            }
        }
        break;
    }

    case 1:
    {
        MultiFab surface_height_mf(    z_phys_nd.boxArray(), z_phys_nd.DistributionMap(), 1, ngrow+1);
        MultiFab surface_height_mf_old(z_phys_nd.boxArray(), z_phys_nd.DistributionMap(), 1, ngrow+1);

        Real h_m;

        MultiFab mf2d;
        {
            BoxList bl2d = surface_height_mf.boxArray().boxList();
            for (auto& b : bl2d) { b.setRange(2,b.smallEnd(2)); }
            BoxArray ba2d(std::move(bl2d));
            mf2d = MultiFab(ba2d, surface_height_mf.DistributionMap(), 1, ngrow, MFInfo().SetAlloc(false));
        }

        MultiArray4<Real> const& surface_height_views     = surface_height_mf.arrays();
        MultiArray4<Real> const& surface_height_views_old = surface_height_mf_old.arrays();
        MultiArray4<Real> const& node_z_views  = z_phys_nd.arrays();

        int k0 = domlo_z;

        h_m = ParReduce(TypeList<ReduceOpMax>{}, TypeList<Real>{}, mf2d, IntVect(ngrow,ngrow,0),
                    [=] AMREX_GPU_DEVICE (int box_no, int i, int j, int) noexcept
                        -> GpuTuple<Real>
                {
                  const auto & h     = surface_height_views[box_no];
                  const auto & z_field_view = node_z_views[box_no];

                  int ii = amrex::max(amrex::min(i,imax),imin);
                  int jj = amrex::max(amrex::min(j,jmax),jmin);

                  z_field_view(i,j,k0) = z_field_view(ii,jj,k0);

                  h(i,j,k0) = z_field_view(i,j,k0) - z_domain_bottom;

                  return { h(i,j,k0) };
                });
        amrex::ParallelDescriptor::ReduceRealMax(h_m);

        if (h_m < std::numeric_limits<Real>::epsilon()) h_m = Real(1e-16);

        surface_height_mf.FillBoundary(geom.periodicity());

        MultiFab::Copy(surface_height_mf_old, surface_height_mf,0,0,1,surface_height_mf_old.nGrow());

        Real unstable_coef_mom = half_value;
        pp.queryAdd("terrain_gamma_m", unstable_coef_mom);
        Real z_H     = Real(2.44)*h_m/(1-unstable_coef_mom);

        int capped_count = 0;

        for (int k = domlo_z+1; k <= domhi_z; k++)
        {
            auto const& level_z_host = height_levels_h.data();

            Real zz       = level_z_host[k]   - z_domain_bottom;
            Real zz_below = level_z_host[k-1] - z_domain_bottom;

            Real A;
            Real foo = std::cos((PI/2)*(zz/z_H));
            if(zz < z_H) { A = foo*foo*foo*foo*foo*foo; }
            else         { A = 0; }
            Real cos_phase_below = std::cos((PI/2)*(zz_below/z_H));
            Real decay_coef_below;
            if(zz_below < z_H) { decay_coef_below = cos_phase_below*cos_phase_below*cos_phase_below*cos_phase_below*cos_phase_below*cos_phase_below; }
            else               { decay_coef_below = 0; }

            unsigned iterationLimit = 50;
            unsigned iter    = 0;
            Real threshold   = unstable_coef_mom;
            Real diff        = sentinel_large_value;
            while (iter < iterationLimit)
            {

                diff = ParReduce(TypeList<ReduceOpMin>{}, TypeList<Real>{}, mf2d, IntVect(ngrow,ngrow,0),
                    [=] AMREX_GPU_DEVICE (int box_no, int i, int j, int) noexcept
                        -> GpuTuple<Real>
                {
                    const auto & h_s     = surface_height_views[box_no];
                    const auto & surface_height_view_old = surface_height_views_old[box_no];

                    Real smooth_weight = Real(0.2)*std::min(zz/(2*h_m),Real(1.0));

                    int ii = amrex::min(amrex::max(i,domlo_x),domhi_x);
                    int jj = amrex::min(amrex::max(j,domlo_y),domhi_y);

                    if (iter == 0) {
                        h_s(i,j,k) = surface_height_view_old(i,j,k-1) + smooth_weight*(surface_height_view_old(ii+1,jj  ,k-1)
                                                              + surface_height_view_old(ii-1,jj  ,k-1)
                                                              + surface_height_view_old(ii  ,jj+1,k-1)
                                                              + surface_height_view_old(ii  ,jj-1,k-1) - 4*surface_height_view_old(ii,jj,k-1));
                    }
                    else {
                        h_s(i,j,k) = surface_height_view_old(i,j,k  ) + smooth_weight*(surface_height_view_old(ii+1,jj  ,k  )
                                                              + surface_height_view_old(ii-1,jj  ,k  )
                                                              + surface_height_view_old(ii  ,jj+1,k  )
                                                              + surface_height_view_old(ii  ,jj-1,k  ) - 4*surface_height_view_old(ii,jj,k  ));
                    }

                    return { (zz + A * h_s(i,j,k) - (zz_below + decay_coef_below * h_s(i,j,k-1))) / (zz - zz_below) };

                });

                ParallelDescriptor::ReduceRealMin(diff);

                if (diff < threshold) {
                    ++capped_count;
                    if (iter == 0) {
                        for ( MFIter mfi(surface_height_mf, TilingIfNotGPU()); mfi.isValid(); ++mfi )
                        {
                            Box column_region = mfi.growntilebox(ngrow);
                            column_region.setRange(2,0);
                            Array4<Real> const& h_s = surface_height_mf.array(mfi);
                            ParallelFor(column_region, [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept
                            {
                                h_s(i,j,k) = h_s(i,j,k-1);
                            });
                        }
                        MultiFab::Copy(surface_height_mf_old, surface_height_mf,0,0,1,surface_height_mf_old.nGrow());
                        surface_height_mf_old.FillBoundary(geom.periodicity());
                    } else {
                        MultiFab::Copy(surface_height_mf, surface_height_mf_old,0,0,1,surface_height_mf.nGrow());
                    }
                    break;
                }

                MultiFab::Copy(surface_height_mf_old, surface_height_mf,0,0,1,surface_height_mf_old.nGrow());

                iter++;

                surface_height_mf_old.FillBoundary(geom.periodicity());

            }

            auto const& level_z_device = level_heights_dev.data();

            for ( MFIter mfi(z_phys_nd, TilingIfNotGPU()); mfi.isValid(); ++mfi )
            {
                Box column_region = mfi.growntilebox(ngrow);
                column_region.setRange(2,0);

                Array4<Real> const& h_s   = surface_height_mf_old.array(mfi);
                Array4<Real> const& z_field_view = z_phys_nd.array(mfi);

                ParallelFor(column_region, [=] AMREX_GPU_DEVICE (int i, int j, int) {

                    Real z = level_z_device[k];

                    z_field_view(i,j,k) = z + A*h_s(i,j,k);

                    if (k == 1) {
                        z_field_view(i,j,k0-1) = two*z_field_view(i,j,k0) - z_field_view(i,j,k);
                    }
                });
            }
        }

            if (capped_count > 0) {
                amrex::Print() << "NOTE: the smoothed terrain-following grid at level " << lev
                               << " hit its minimum layer-slab_depth floor (sim.terrain_gamma_m = "
                               << unstable_coef_mom << ") at " << capped_count << " of "
                               << (domhi_z - domlo_z) << " levels, so the terrain smoothing was "
                               << "capped there.  Raising sim.terrain_gamma_m, coarsening the "
                               << "vertical grid or using sim.smooth_flag = 0 would give "
                               << "this terrain more room.\n";
            }

            Gpu::streamSynchronize();

            break;
        }

        case 2:
        {
            int k0    = 0;

            for ( MFIter mfi(z_phys_nd, TilingIfNotGPU()); mfi.isValid(); ++mfi )
            {
                Box gbx = mfi.growntilebox(ngrow);
                gbx.setRange(2,domlo_z,domhi_z+1);

                Array4<Real> const& z_field_view = z_phys_nd.array(mfi);
                auto const&         level_z_gpu = level_heights_dev.data();

                ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    Real z =  level_z_gpu[k];

                    int ii = amrex::max(amrex::min(i,imax),imin);
                    int jj = amrex::max(amrex::min(j,jmax),jmin);

                    int omega = 3;
                    z_field_view(i,j,k) = z + static_cast<Real>(std::pow((one - (z - z_domain_bottom)/depth),omega) * (z_field_view(ii,jj,k0) - z_domain_bottom));

                    if (k == k0) {
                        z_field_view(i,j,k0  ) = z_field_view(ii,jj,k0);
                    }
                    if (k == 1) {
                        z_field_view(i,j,k0-1) = two*z_field_view(ii,jj,k0) - z_field_view(i,j,k);
                    }
                });
            }
            break;
        }

        case 3:
        {
            int k0    = 0;

            for ( MFIter mfi(z_phys_nd, TilingIfNotGPU()); mfi.isValid(); ++mfi )
            {
                Box gbx = mfi.growntilebox(ngrow);
                gbx.setRange(2,domlo_z,domhi_z+1);

                Array4<Real> const& z_field_view = z_phys_nd.array(mfi);
                auto const&         level_z_gpu = level_heights_dev.data();

                ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    Real z =  level_z_gpu[k];

                    int ii = amrex::max(amrex::min(i,imax),imin);
                    int jj = amrex::max(amrex::min(j,jmax),jmin);

                    if (k == k0+1) {
                        z_field_view(i,j,k) = z + (z_field_view(ii,jj,k0) - z_domain_bottom);
                    } else {
                        int omega = 3;
                        z_field_view(i,j,k) = z + static_cast<Real>(std::pow((one - (z - z_domain_bottom)/depth),omega) * (z_field_view(ii,jj,k0) - z_domain_bottom));
                    }
                });
                gbx.setBig(2,0);
                ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    z_field_view(i,j,k  ) = z_domain_bottom;
                    z_field_view(i,j,k-1) = two*z_domain_bottom - z_field_view(i,j,k+1);
                });
            }
            break;
        }
    }
}

void
build_jacobian (const Geometry& geom,
        MultiFab& z_phys_nd,
        MultiFab& jacobian_cc)
{
    const auto *dx = geom.CellSize();
    Real invSpacingZ = one/dx[2];

    const Box& domain = geom.Domain();
    int domlo_z = domain.smallEnd(2);

    int ngrow= jacobian_cc.nGrow();

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(jacobian_cc, TilingIfNotGPU()); mfi.isValid(); ++mfi )
    {
        Box gbx = mfi.growntilebox(ngrow);
        if (gbx.smallEnd(2) < domlo_z) {
            gbx.setSmall(2,domlo_z);
        }
        Array4<Real const> z_node_heights = z_phys_nd.const_array(mfi);
        Array4<Real      > detJ = jacobian_cc.array(mfi);
        ParallelFor(gbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
           detJ(i, j, k) = Real(.25) * invSpacingZ * (
                   z_node_heights(i,j,k+1) + z_node_heights(i+1,j,k+1) + z_node_heights(i,j+1,k+1) + z_node_heights(i+1,j+1,k+1)
                  -z_node_heights(i,j,k  ) - z_node_heights(i+1,j,k  ) - z_node_heights(i,j+1,k  ) - z_node_heights(i+1,j+1,k  ) );
        });
    }
    jacobian_cc.FillBoundary(geom.periodicity());
}

void
build_face_areas (const Geometry& geom,
            MultiFab& z_phys_nd,
            MultiFab& ax,
            MultiFab& ay,
            MultiFab& az)
{
    const auto* dx = geom.CellSize();
    Real invSpacingZ = one/dx[2];

    const Box& domain = geom.Domain();
    int domlo_z = domain.smallEnd(2);

    az.setVal(1.0);

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(ax, TilingIfNotGPU()); mfi.isValid(); ++mfi )
    {
        Box gbx = mfi.growntilebox(ax.nGrow());
        if (gbx.smallEnd(2) < domlo_z) {
            gbx.setSmall(2,domlo_z);
        }

        Array4<Real const> z_node_heights = z_phys_nd.const_array(mfi);
        Array4<Real      > x_metric_arr = ax.array(mfi);
        ParallelFor(gbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
               x_metric_arr(i, j, k) = Real(.5) * invSpacingZ * (
                       z_node_heights(i,j,k+1) + z_node_heights(i,j+1,k+1) - z_node_heights(i,j,k) - z_node_heights(i,j+1,k));
        });
    }

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(ay, TilingIfNotGPU()); mfi.isValid(); ++mfi )
    {
        Box gbx = mfi.growntilebox(ay.nGrow());
        if (gbx.smallEnd(2) < domlo_z) {
            gbx.setSmall(2,domlo_z);
        }

        Array4<Real const> z_node_heights = z_phys_nd.const_array(mfi);
        Array4<Real      > y_metric_arr = ay.array(mfi);
        ParallelFor(gbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
               y_metric_arr(i, j, k) = Real(.5) * invSpacingZ * (
                       z_node_heights(i,j,k+1) + z_node_heights(i+1,j,k+1) - z_node_heights(i,j,k) - z_node_heights(i+1,j,k));
        });
    }

    ax.FillBoundary(geom.periodicity());
    ay.FillBoundary(geom.periodicity());
    az.FillBoundary(geom.periodicity());
}

void
build_cell_z (const Geometry& geom,
          MultiFab& z_phys_nd,
          MultiFab& z_phys_center)
{
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(z_phys_center, TilingIfNotGPU()); mfi.isValid(); ++mfi )
    {
        Box gbx = mfi.growntilebox();
        Array4<Real const> z_node_heights = z_phys_nd.const_array(mfi);
        Array4<Real      > z_cc_field = z_phys_center.array(mfi);
        ParallelFor(gbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
           z_cc_field(i, j, k) = Real(.125) * ( z_node_heights(i,j,k  ) + z_node_heights(i+1,j,k  ) + z_node_heights(i,j+1,k  ) + z_node_heights(i+1,j+1,k  )
                                         +z_node_heights(i,j,k+1) + z_node_heights(i+1,j,k+1) + z_node_heights(i,j+1,k+1) + z_node_heights(i+1,j+1,k+1) );
       });
    }
    z_phys_center.FillBoundary(geom.periodicity());
}

void
build_surface_z_nodes (const Geometry& geom,
              const MultiFab& z_phys_nd,
              MultiFab& z_surface_node,
              const MultiFab* coarse_surface_mf,
              const IntVect& ref_ratio)
{
    AMREX_ALWAYS_ASSERT(z_surface_node.size() == z_phys_nd.size() &&
                        z_surface_node.DistributionMap() == z_phys_nd.DistributionMap());

    const IntVect ng(z_surface_node.nGrowVect()[0], z_surface_node.nGrowVect()[1], 0);
    AMREX_ALWAYS_ASSERT(ng[0] <= z_phys_nd.nGrowVect()[0] && ng[1] <= z_phys_nd.nGrowVect()[1]);

    const int klo = geom.Domain().smallEnd(2);
    const BoxArray& ba_nodal = z_phys_nd.boxArray();

    BoxList bottom_box_list(z_surface_node.ixType());
    Vector<int> bottom_proc_map, bottom_fab_indices;
    for (int i = 0; i < ba_nodal.size(); ++i) {
        if (ba_nodal[i].smallEnd(2) == klo) {
            bottom_box_list.push_back(z_surface_node.boxArray()[i]);
            bottom_proc_map.push_back(z_phys_nd.DistributionMap()[i]);
            bottom_fab_indices.push_back(i);
        }
    }

    if (static_cast<int>(bottom_fab_indices.size()) == ba_nodal.size()) {
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(z_surface_node, TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box& bx = mfi.growntilebox(ng);
            const Array4<      Real>& surface_z_view = z_surface_node.array(mfi);
            const Array4<const Real>& z_node_heights   = z_phys_nd.const_array(mfi);
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept
            {
                surface_z_view(i,j,0) = z_node_heights(i,j,klo);
            });
        }
        return;
    }

    z_surface_node.setVal(zero);

    if (coarse_surface_mf != nullptr) {
        const IntVect rr(ref_ratio[0], ref_ratio[1], 1);
        BoxArray ba_parent(z_surface_node.boxArray());
        ba_parent.grow(ng);
        ba_parent.enclosedCells(0); ba_parent.enclosedCells(1);
        ba_parent.coarsen(rr);
        ba_parent.surroundingNodes(0); ba_parent.surroundingNodes(1);
        MultiFab tmp(ba_parent, z_surface_node.DistributionMap(), 1, 0);
        tmp.ParallelCopy(*coarse_surface_mf, 0, 0, 1, coarse_surface_mf->nGrowVect(), IntVect(0));

        const Real inv_ratio_x = one / Real(rr[0]);
        const Real inv_ratio_y = one / Real(rr[1]);

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(z_surface_node, TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box& bx = mfi.growntilebox(ng);
            const Array4<      Real>& surface_z_view  = z_surface_node.array(mfi);
            const Array4<const Real>& coarse_surface_view = tmp.const_array(mfi);
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept
            {
                const int ic = amrex::coarsen(i,rr[0]);
                const int jc = amrex::coarsen(j,rr[1]);
                const Real fx = Real(i - ic*rr[0]) * inv_ratio_x;
                const Real fy = Real(j - jc*rr[1]) * inv_ratio_y;
                Real z = (one-fx)*(one-fy) * coarse_surface_view(ic,jc,0);
                if (fx > zero)              { z += fx       *(one-fy) * coarse_surface_view(ic+1,jc  ,0); }
                if (fy > zero)              { z += (one-fx) *fy       * coarse_surface_view(ic  ,jc+1,0); }
                if (fx > zero && fy > zero) { z += fx       *fy       * coarse_surface_view(ic+1,jc+1,0); }
                surface_z_view(i,j,0) = z;
            });
        }
    } else {
        BoxArray bottom_boxes(bottom_box_list);
        for (int i = 0; i < z_surface_node.boxArray().size(); ++i) {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(bottom_boxes.contains(z_surface_node.boxArray()[i]),
                "build_surface_z_nodes: a column whose box does not reach the bottom needs the coarser level's z_surface_node");
        }
    }

    if (bottom_box_list.isEmpty()) { return; }

    MultiFab bottom_surface_mf(BoxArray(std::move(bottom_box_list)), DistributionMapping(std::move(bottom_proc_map)), 1, ng);
    for (MFIter mfi(bottom_surface_mf); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.fabbox();
        const Array4<      Real>& surface_z_view = bottom_surface_mf.array(mfi);
        const Array4<const Real>& z_node_heights   = z_phys_nd.const_array(bottom_fab_indices[mfi.index()]);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept
        {
            surface_z_view(i,j,0) = z_node_heights(i,j,klo);
        });
    }
    z_surface_node.ParallelCopy(bottom_surface_mf, 0, 0, 1, ng, ng);
}


Real
find_terrain_min_dz (MultiFab& z_phys_nd)
{
    auto const& node_z_const_views = z_phys_nd.const_arrays();
    GpuTuple<Real> min = ParReduce(TypeList<ReduceOpMin>{},
                                   TypeList<Real>{},
                                   z_phys_nd, IntVect(0),
                                   [=] AMREX_GPU_DEVICE (int box_no, int i, int j, int k) noexcept
                                   -> GpuTuple<Real>
                                   {
                                       amrex::Real dz = Compute_Height_OnFace(i,j,k+1,node_z_const_views[box_no]) -
                                                        Compute_Height_OnFace(i,j,k  ,node_z_const_views[box_no]);
                                       return { dz };
                                   });
    Real r = (get<0>(min) + std::numeric_limits<amrex::Real>::epsilon());
    ParallelDescriptor::ReduceRealMin(r);
    return r;
}
