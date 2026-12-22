
#include "ATMSIM.H"

#include "AMReX_EB2_IF_Box.H"
#include "AMReX_EB2_IF_AllRegular.H"
#include "AMReX_EB2_IF_Sphere.H"
#include "AMReX_EB2_IF_Plane.H"
#include "AMReX_EB2_IF_Union.H"

#include "AtmSim_EmbBoundIFTerrain.H"
#include "ATMSIM_EBStlSdf.H"

#include <AMReX_ParallelDescriptor.H>

#include <limits>

using namespace amrex;

namespace {

std::pair<int,int>
table_index_range (const Vector<Real>& coordinates, Real lo, Real spacing,
                      int fallback_lo, int fallback_hi)
{
    if (coordinates.size() == 1) { return {fallback_lo, fallback_hi}; }
    const int small = static_cast<int>(std::floor((coordinates.front()-lo)/spacing))-1;
    const int big   = static_cast<int>(std::ceil ((coordinates.back ()-lo)/spacing))+1;
    return {amrex::max(small,fallback_lo), amrex::min(big,fallback_hi)};
}

std::unique_ptr<MultiFab>
refine_surface_field (const MultiFab& coarse, int src_level_idx, int lev,
                       const BoxArray& fine_ba, const DistributionMapping& fine_dm,
                       const Vector<IntVect>& ratios)
{
    IntVect ratio(1);
    for (int l = src_level_idx; l < lev; ++l) { ratio *= ratios[l]; }
    BoxArray fine_planar_ba(fine_ba);
    for (int ib = 0; ib < fine_planar_ba.size(); ++ib) {
        fine_planar_ba.set(ib, makeSlab(fine_planar_ba[ib], 2, coarse.boxArray().minimalBox().smallEnd(2)));
    }
    auto fine = std::make_unique<MultiFab>(fine_planar_ba, fine_dm, 1, 1);
    BoxArray cba(fine_planar_ba); cba.coarsen(IntVect(ratio[0], ratio[1], 1));
    MultiFab ctmp(cba, fine_dm, 1, 1);
    ctmp.ParallelCopy(coarse, 0, 0, 1, IntVect(1,1,0), IntVect(1,1,0));
    for (MFIter mfi(*fine); mfi.isValid(); ++mfi) {
        const auto f = fine->array(mfi);
        const auto c = ctmp.const_array(mfi);
        ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            f(i,j,k) = c(amrex::coarsen(i,ratio[0]), amrex::coarsen(j,ratio[1]), k);
        });
    }
    return fine;
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
Real
meso_building_node_height (const Array4<const Real>& h, const Dim3& hlo, const Dim3& hhi,
                          int hk, int i, int j) noexcept
{
    const int i0 = amrex::min(amrex::max(i-1,hlo.x),hhi.x);
    const int i1 = amrex::min(amrex::max(i,  hlo.x),hhi.x);
    const int j0 = amrex::min(amrex::max(j-1,hlo.y),hhi.y);
    const int j1 = amrex::min(amrex::max(j,  hlo.y),hhi.y);
    return Real(0.25) * (h(i0,j0,hk) + h(i1,j0,hk) + h(i0,j1,hk) + h(i1,j1,hk));
}

}

void
ATMSIM::reindex_fitted_bldg_fill ()
{
    if (!is_fitted_building_eb_postponed()) { return; }

    if (building_fit_index_space != nullptr) {
        EB2::IndexSpace::erase(
            const_cast<EB2::IndexSpace*>(building_fit_index_space));
        building_fit_index_space = nullptr;
    }

    auto shop = EB2::makeShop(EB2::AllRegularIF());
    EB2::Build(shop, this->Geom(), 0);
    building_fit_index_space = &EB2::IndexSpace::top();
}

void
ATMSIM::build_immersed_obstacle_heights (int lev)
{
    if (lev >= static_cast<int>(obstacle_top_heights.size())) {
        obstacle_top_heights.resize(lev+1);
    }
    auto& out = obstacle_top_heights[lev];
    out = std::make_unique<MultiFab>(ba2d[lev], dmap[lev], 1, 0);
    out->setVal(zero);

    ParmParse eb2_pp("eb2");
    std::string geometry = "terrain";
    eb2_pp.query("geometry", geometry);
    if (!obstacle_forcing_active(lev) || geometry != "terrain") { return; }

    ParmParse pp_atmsim("sim");
    std::string bldg_text_file;
    const bool has_text_file = pp_atmsim.query("buildings_file_name", bldg_text_file);
    const bool use_meso_height = solveConfig.startup_mode == InitialSource::MESOInput && !has_text_file;
    if (use_meso_height) {
        const MultiFab* meso_height = nullptr;
        int src_level_idx = lev;
        for (int l = lev; l >= 0 && meso_height == nullptr; --l) {
            meso_height = meso_surface_fields.get(l, MesoSurfaceFields::Field::ObstacleHeights);
            if (meso_height != nullptr) { src_level_idx = l; }
        }
        if (meso_height == nullptr) { return; }
        std::unique_ptr<MultiFab> prolong_count;
        if (src_level_idx < lev) {
            prolong_count = refine_surface_field(*meso_height, src_level_idx, lev,
                                              grids[lev], dmap[lev], refRatio());
            meso_height = prolong_count.get();
        }
        for (MFIter mfi(*out); mfi.isValid(); ++mfi) {
            const auto dst = out->array(mfi);
            const auto h = meso_height->const_array(mfi);
            const Dim3 hlo = lbound((*meso_height)[mfi].box());
            const Dim3 hhi = ubound((*meso_height)[mfi].box());
            const int hk = (*meso_height)[mfi].box().smallEnd(2);
            const Real zero_const = zero;
            ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                dst(i,j,k) = amrex::max(zero_const, Real(0.25) *
                    (meso_building_node_height(h,hlo,hhi,hk,i,j) +
                     meso_building_node_height(h,hlo,hhi,hk,i+1,j) +
                     meso_building_node_height(h,hlo,hhi,hk,i,j+1) +
                     meso_building_node_height(h,hlo,hhi,hk,i+1,j+1)));
            });
        }
        return;
    }

    const int k0 = geom[lev].Domain().smallEnd(2);
    BoxArray nodal_boxes = ba2d[lev];
    nodal_boxes.convert(IntVect(1,1,0));
    MultiFab node_surface_height(nodal_boxes, dmap[lev], 1, 0);
    node_surface_height.setVal(zero);
    for (MFIter mfi(node_surface_height); mfi.isValid(); ++mfi) {
        prob->fill_building_surface(geom[lev], node_surface_height[mfi], 0.0,
                                      false);
    }
    node_surface_height.OverrideSync(geom[lev].periodicity());
    const Real zero_const = zero;
    for (MFIter mfi(*out); mfi.isValid(); ++mfi) {
        const auto h = node_surface_height.const_array(mfi);
        const auto dst = out->array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            dst(i,j,k) = amrex::max(zero_const, Real(0.25) *
                (h(i,j,k0) + h(i+1,j,k0) + h(i,j+1,k0) + h(i+1,j+1,k0)));
        });
    }
}

void
ATMSIM::initializeEB ()
{
    std::string geometry ="terrain";
    ParmParse eb2_pp("eb2");
    eb2_pp.queryAdd("geometry", geometry);
#if !USE_FACE_CENTERED_FACTORY
    if (solveConfig.buildings_face_factories_set &&
        solveConfig.buildings_face_factories &&
        solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing &&
        (solveConfig.terrain_mode == TerrainKind::StaticConforming ||
         solveConfig.terrain_mode == TerrainKind::None)) {
        Abort("sim.buildings_face_factories=true requires USE_FACE_CENTERED_FACTORY=1");
    }
#endif
    if ( solveConfig.terrain_mode == TerrainKind::EB ||
         solveConfig.terrain_mode == TerrainKind::BodyForcing)
    {
        constexpr int eb_ghost_cells = 4;
        const bool eb_mg_coarsening_enabled = (solveConfig.terrain_mode == TerrainKind::EB &&
                                            ((solveConfig.enforce_initial_divergence_free[0] == 1) ||
                                            solveConfig.compressibility_mode[0] != CompressionMode::DensityEvolving));
        const int max_coarsening_level = (eb_mg_coarsening_enabled) ? 100 : 0;
        const bool build_coarse_level_by_coarsening(false);

        if (geometry == "terrain") {
            ParmParse pp_atmsim("sim");
            std::string obstacle_stl_path;
            bool has_obstacle_stl = pp_atmsim.query("obstacle_stl_path", obstacle_stl_path);

            Real stl_scale = 1.0;
            Array<Real,3> stl_center = {zero, zero, zero};
            int stl_reverse_normal = 0;

            if (has_obstacle_stl) {
                pp_atmsim.query("buildings_stl_scale", stl_scale);
                pp_atmsim.query("buildings_stl_center", stl_center);
                pp_atmsim.query("buildings_stl_reverse_normal", stl_reverse_normal);
            }

            bool obstacle_only = (has_obstacle_stl && !prob->has_user_terrain());

            bool obstacle_only_input = false;
            if (pp_atmsim.query("obstacle_only", obstacle_only_input)) {
                if (obstacle_only_input && !has_obstacle_stl) {
                    Abort("sim.obstacle_only is true but no sim.obstacle_stl_path was given");
                }
                obstacle_only = obstacle_only_input;
            }

            std::string mode_label;
            if (obstacle_only) {
                mode_label = "Building_mask-only mode (no terrain)";
            } else if (has_obstacle_stl) {
                mode_label = "Terrain + 3D building_mask";
            } else {
                mode_label = "Terrain-only mode (no building_mask)";
            }

            Print() << "Building EB geometry: " << mode_label << "\n";
            if (has_obstacle_stl) {
                Print() << "  STL file: " << obstacle_stl_path << "\n";
                Print() << "  STL scale: " << stl_scale << "\n";
                Print() << "  STL center: " << stl_center[0] << " " << stl_center[1] << " " << stl_center[2] << "\n";
                Print() << "  Reverse normals: " << stl_reverse_normal << "\n";
            }

            auto make_eb_geom = [&](auto const& gshop) {
                if (eb_mg_coarsening_enabled) {
                    EB2::Build(gshop, geom[max_level], max_level, max_coarsening_level,
                                eb_ghost_cells, build_coarse_level_by_coarsening);
                } else {
                    EB2::Build(gshop, this->Geom(), eb_ghost_cells);
                }
#if USE_FACE_CENTERED_FACTORY
                if (native_fc_factories_on()) { EB2::BuildFC(); }
#endif
            };

            if (obstacle_only) {
                StlSdfBuilder stl_obstacle_if(obstacle_stl_path, stl_scale, stl_center,
                                        stl_reverse_normal, geom[max_level]);
                auto gshop = EB2::makeShop(stl_obstacle_if.getEvaluator());
                make_eb_geom(gshop);

            } else {
                Box terrain_extent_box(surroundingNodes(geom[max_level].Domain()));
                terrain_extent_box.grow(3);
                FArrayBox terrain_height_fab(makeSlab(terrain_extent_box,2,0),1);
                double placeholder_time = 0.0;
                prob->set_terrain_height(geom[max_level], terrain_height_fab, placeholder_time);
                TerrainSdf terrain_surface_if(terrain_height_fab, geom[max_level], stretch_dz_dev[max_level],
                                      true);

                if (has_obstacle_stl) {
                    StlSdfBuilder stl_obstacle_if(obstacle_stl_path, stl_scale, stl_center,
                                            stl_reverse_normal, geom[max_level]);
                    auto terrain_obstacle_if = EB2::makeUnion(terrain_surface_if, stl_obstacle_if.getEvaluator());
                    auto gshop = EB2::makeShop(terrain_obstacle_if);
                    make_eb_geom(gshop);
                } else {
                    auto gshop = EB2::makeShop(terrain_surface_if);
                    make_eb_geom(gshop);
                }
            }

            Print() << "EB geometry built successfully: " << mode_label << ".\n";
        } else if (geometry == "plane") {
            RealArray plane_point{zero, zero, zero};
            RealArray plane_normal{zero, zero, -one};
            eb2_pp.queryAdd("plane_point", plane_point);
            eb2_pp.queryAdd("plane_normal", plane_normal);
            EB2::PlaneIF shape_implicit_fn(plane_point, plane_normal, true);
            auto gshop = EB2::makeShop(shape_implicit_fn);
            if (eb_mg_coarsening_enabled) {
                EB2::Build(gshop, geom[max_level], max_level, max_coarsening_level,
                            eb_ghost_cells, build_coarse_level_by_coarsening);
            } else {
                EB2::Build(gshop, this->Geom(), eb_ghost_cells);
            }
#if USE_FACE_CENTERED_FACTORY
            if (native_fc_factories_on()) { EB2::BuildFC(); }
#endif
        } else if (geometry == "box") {
            RealArray box_lo{zero, zero, zero};
            RealArray box_hi{zero, zero, zero};
            eb2_pp.queryAdd("box_lo", box_lo);
            eb2_pp.queryAdd("box_hi", box_hi);
            EB2::BoxIF shape_implicit_fn(box_lo, box_hi, false);
            auto gshop = EB2::makeShop(shape_implicit_fn);
            if (eb_mg_coarsening_enabled) {
                EB2::Build(gshop, geom[max_level], max_level, max_coarsening_level,
                            eb_ghost_cells, build_coarse_level_by_coarsening);
            } else {
                EB2::Build(gshop, this->Geom(), eb_ghost_cells);
            }
#if USE_FACE_CENTERED_FACTORY
            if (native_fc_factories_on()) { EB2::BuildFC(); }
#endif
        } else if (geometry == "sphere") {
            auto domain_origin = geom[max_level].ProbLoArray();
            auto DomainHighCoords = geom[max_level].ProbHiArray();
            const Real xcen = half_value * (domain_origin[0] + DomainHighCoords[0]);
            const Real ctr_y_val = half_value * (domain_origin[1] + DomainHighCoords[1]);
            RealArray sphere_center = {xcen, ctr_y_val, zero};
            EB2::SphereIF shape_implicit_fn(half_value, sphere_center, false);
            auto gshop = EB2::makeShop(shape_implicit_fn);
            if (eb_mg_coarsening_enabled) {
                EB2::Build(gshop, geom[max_level], max_level, max_coarsening_level,
                            eb_ghost_cells, build_coarse_level_by_coarsening);
            } else {
                EB2::Build(gshop, this->Geom(), eb_ghost_cells);
            }
#if USE_FACE_CENTERED_FACTORY
            if (native_fc_factories_on()) { EB2::BuildFC(); }
#endif
        }
    }

    if ( solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing) {
        constexpr int eb_ghost_cells = 4;
        Print() << "Building EB factories: "
                << (native_fc_factories_on() ? "native face-centered" : "cell-centered")
                << "\n";
        if (geometry == "terrain") {
            if (is_fitted_building_eb_postponed()) {
                Print() << "Building EB geometry: deferred until level z_phys_mf is available\n";
                return;
            }
            Box full_obstacle_box(surroundingNodes(geom[max_level].Domain()));
            full_obstacle_box.grow(3);
            FArrayBox building_surface_fab(makeSlab(full_obstacle_box,2,0),1);
            double placeholder_time = 0.0;
            prob->fill_building_surface(geom[max_level], building_surface_fab, placeholder_time);
            TerrainSdf shape_implicit_fn(building_surface_fab, geom[max_level], stretch_dz_dev[max_level],
                                    false,
                                    false,
                                    false,
                                    false);
            auto gshop = EB2::makeShop(shape_implicit_fn);
            EB2::Build(gshop, this->Geom(), eb_ghost_cells);
#if USE_FACE_CENTERED_FACTORY
            if (native_fc_factories_on()) { EB2::BuildFC(); }
#endif
        } else if (geometry == "plane") {
            amrex::Abort("plane geometry is not supported with BodyForcing for building_mask");
        } else if (geometry == "box") {
            RealArray box_lo{zero, zero, zero};
            RealArray box_hi{zero, zero, zero};
            eb2_pp.queryAdd("box_lo", box_lo);
            eb2_pp.queryAdd("box_hi", box_hi);
            EB2::BoxIF shape_implicit_fn(box_lo, box_hi, false);
            auto gshop = EB2::makeShop(shape_implicit_fn);
            EB2::Build(gshop, this->Geom(), eb_ghost_cells);
#if USE_FACE_CENTERED_FACTORY
            if (native_fc_factories_on()) { EB2::BuildFC(); }
#endif
        } else if (geometry == "sphere") {
            amrex::Abort("sphere geometry is not supported with BodyForcing for building_mask");
        }
    }

    if (!EB2::IndexSpace::empty()) {
        for (int lev = 0; lev <= max_level; ++lev) {
            eb_index_space[lev] = &EB2::IndexSpace::top();
        }
    }
}

void
ATMSIM::build_fitted_obstacle_eb (int lev)
{
    if (!is_fitted_building_eb_postponed()) { return; }
    AMREX_ALWAYS_ASSERT(z_phys_nd[lev] != nullptr);

    eb[lev]->reset_factories();
    if (eb_index_space[lev] != nullptr) {
        EB2::IndexSpace::erase(const_cast<EB2::IndexSpace*>(eb_index_space[lev]));
        eb_index_space[lev] = nullptr;
        building_roof_fields[lev].reset();
    }

    constexpr int eb_ghost_cells = 4;
    const bool active = obstacle_forcing_active(lev);

    ParmParse pp_atmsim("sim");
    std::string bldg_text_file;
    const bool has_text_file = pp_atmsim.query("buildings_file_name", bldg_text_file);

    const bool use_meso_height = solveConfig.startup_mode == InitialSource::MESOInput && !has_text_file;
    const MultiFab* meso_height = nullptr;
    int src_level_idx = lev;
    std::unique_ptr<MultiFab> refined_height;
    if (use_meso_height) {
        for (int l = lev; l >= 0 && meso_height == nullptr; --l) {
            meso_height = meso_surface_fields.get(l, MesoSurfaceFields::Field::ObstacleHeights);
            if (meso_height != nullptr) { src_level_idx = l; }
        }
        if (meso_height != nullptr && src_level_idx < lev) {
            refined_height = refine_surface_field(*meso_height, src_level_idx, lev,
                                                      grids[lev], dmap[lev], refRatio());
            meso_height = refined_height.get();
        }
    }

    if (!active || (use_meso_height && meso_height == nullptr)) {
        if (active) {
            Abort("Immersed building_mask are active at level " + std::to_string(lev) +
                  ", but neither sim.buildings_file_name nor building_heights in this or a "
                  "coarser eligible mesoinput file supplies their heights");
        }
        auto shop = EB2::makeShop(EB2::AllRegularIF());
        EB2::Build(shop, geom[lev], 0, 0, eb_ghost_cells, false);
#if USE_FACE_CENTERED_FACTORY
        if (native_fc_factories_on()) { EB2::BuildFC(); }
#endif
        eb_index_space[lev] = &EB2::IndexSpace::top();
    } else {
        Box top_surface_box = surroundingNodes(grids[lev].minimalBox());
        top_surface_box.grow(1);
        Box allowed = surroundingNodes(geom[lev].Domain()); allowed.grow(3);
        top_surface_box &= allowed;
        top_surface_box.makeSlab(2, geom[lev].Domain().smallEnd(2));

        if (has_text_file) {
            const auto& table = atmsim_terrain_file::load_height_table(
                bldg_text_file, false, geom[lev].ProbLoArray(), geom[lev].ProbHiArray(),
                 false);
            const auto prob_lo = geom[lev].ProbLoArray();
            const auto dx = geom[lev].CellSizeArray();
            const auto xr = table_index_range(table.x, prob_lo[0], dx[0],
                                                 top_surface_box.smallEnd(0), top_surface_box.bigEnd(0));
            const auto yr = table_index_range(table.y, prob_lo[1], dx[1],
                                                 top_surface_box.smallEnd(1), top_surface_box.bigEnd(1));
            if (xr.first <= xr.second && yr.first <= yr.second) {
                top_surface_box.setSmall(0, xr.first); top_surface_box.setBig(0, xr.second);
                top_surface_box.setSmall(1, yr.first); top_surface_box.setBig(1, yr.second);
            } else {
                const IntVect p(grids[lev].minimalBox().smallEnd(0),
                                grids[lev].minimalBox().smallEnd(1),
                                geom[lev].Domain().smallEnd(2));
                top_surface_box = Box(p, p);
            }
        } else if (use_meso_height) {
            const int int_lo_sentinel = std::numeric_limits<int>::max();
            const int int_hi_sentinel = std::numeric_limits<int>::lowest();
            Gpu::DeviceScalar<int> dev_i_min(int_lo_sentinel), dev_i_max(int_hi_sentinel);
            Gpu::DeviceScalar<int> dev_j_min(int_lo_sentinel), dev_j_max(int_hi_sentinel);
            int* const ilo = dev_i_min.dataPtr();
            int* const ihi = dev_i_max.dataPtr();
            int* const jlo = dev_j_min.dataPtr();
            int* const jhi = dev_j_max.dataPtr();
            for (MFIter mfi(*meso_height); mfi.isValid(); ++mfi) {
                const auto h = meso_height->const_array(mfi);
                ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    if (h(i,j,k) > zero) {
                        Gpu::Atomic::Min(ilo, i); Gpu::Atomic::Max(ihi, i);
                        Gpu::Atomic::Min(jlo, j); Gpu::Atomic::Max(jhi, j);
                    }
                });
            }
            Gpu::streamSynchronize();
            int i_lower = dev_i_min.dataValue(), i_upper = dev_i_max.dataValue();
            int j_lower = dev_j_min.dataValue(), j_upper = dev_j_max.dataValue();
            ParallelDescriptor::ReduceIntMin(i_lower); ParallelDescriptor::ReduceIntMax(i_upper);
            ParallelDescriptor::ReduceIntMin(j_lower); ParallelDescriptor::ReduceIntMax(j_upper);
            if (i_lower <= i_upper && j_lower <= j_upper) {
                top_surface_box.setSmall(0, amrex::max(top_surface_box.smallEnd(0), i_lower-1));
                top_surface_box.setBig  (0, amrex::min(top_surface_box.bigEnd(0),   i_upper+2));
                top_surface_box.setSmall(1, amrex::max(top_surface_box.smallEnd(1), j_lower-1));
                top_surface_box.setBig  (1, amrex::min(top_surface_box.bigEnd(1),   j_upper+2));
            } else {
                const IntVect p(grids[lev].minimalBox().smallEnd(0),
                                grids[lev].minimalBox().smallEnd(1),
                                geom[lev].Domain().smallEnd(2));
                top_surface_box = Box(p, p);
            }
        }

        std::unique_ptr<FArrayBox> prescribed_height;
        if (!use_meso_height) {
            prescribed_height = std::make_unique<FArrayBox>(top_surface_box, 1);
            prob->fill_building_surface(geom[lev], *prescribed_height, 0.0);
        }

        building_roof_fields[lev] =
            std::make_unique<FArrayBox>(top_surface_box, 1, The_Managed_Arena());
        const Real missing = -std::numeric_limits<Real>::max();
        building_roof_fields[lev]->setVal<RunOn::Device>(missing);
        FArrayBox top_target_fab(top_surface_box, 2, The_Managed_Arena());
        top_target_fab.setVal<RunOn::Device>(missing);
        const auto roof = building_roof_fields[lev]->array();
        const auto top_target_view = top_target_fab.array();
        const auto prescribed_h_view = prescribed_height ? prescribed_height->const_array() : Array4<const Real>{};
        const Box height_box = meso_height ? meso_height->boxArray().minimalBox() : Box();
        const int h_k = meso_height ? height_box.smallEnd(2) : 0;
        const int domain_vert_lo = geom[lev].Domain().smallEnd(2);
        const Real z_domain_lo = geom[lev].ProbLo(2);
        const Real cell_dz = geom[lev].CellSize(2);

        for (MFIter mfi(*z_phys_nd[lev]); mfi.isValid(); ++mfi) {
            Box nbx = mfi.validbox() & surroundingNodes(grids[lev].minimalBox()) & top_surface_box;
            if (nbx.isEmpty() || !mfi.validbox().contains(IntVect(nbx.smallEnd(0),
                                                                  nbx.smallEnd(1),domain_vert_lo))) {
                continue;
            }
            nbx.makeSlab(2, domain_vert_lo);
            const auto z = z_phys_nd[lev]->const_array(mfi);
            const auto h = meso_height ? meso_height->const_array(mfi) : Array4<const Real>{};
            const Dim3 hlo = meso_height ? lbound((*meso_height)[mfi].box()) : Dim3{};
            const Dim3 hhi = meso_height ? ubound((*meso_height)[mfi].box()) : Dim3{};

            ParallelFor(nbx, [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept {
                Real bh = zero;
                if (!use_meso_height) {
                    bh = prescribed_h_view(i,j,domain_vert_lo);
                } else {
                    const int i0 = amrex::min(amrex::max(i-1,hlo.x),hhi.x);
                    const int i1 = amrex::min(amrex::max(i,  hlo.x),hhi.x);
                    const int j0 = amrex::min(amrex::max(j-1,hlo.y),hhi.y);
                    const int j1 = amrex::min(amrex::max(j,  hlo.y),hhi.y);
                    bh = Real(0.25) * (h(i0,j0,h_k) + h(i1,j0,h_k) +
                                       h(i0,j1,h_k) + h(i1,j1,h_k));
                }
                if (bh > zero) { top_target_view(i,j,domain_vert_lo,0) = z(i,j,domain_vert_lo) + bh; }
            });
        }
        Gpu::streamSynchronize();
        ParallelAllReduce::Max(top_target_fab.dataPtr(), top_target_fab.size(),
                               ParallelContext::CommunicatorAll());

        for (MFIter mfi(*z_phys_nd[lev]); mfi.isValid(); ++mfi) {
            Box column_search_box = top_surface_box;
            column_search_box.setSmall(2, mfi.validbox().smallEnd(2));
            column_search_box.setBig  (2, mfi.validbox().bigEnd(2));
            Box nbx = mfi.validbox() & column_search_box;
            if (nbx.isEmpty()) { continue; }
            const int zbox_lo = nbx.smallEnd(2);
            const int zbox_hi = nbx.bigEnd(2);
            if (zbox_lo >= zbox_hi) { continue; }
            nbx.makeSlab(2, zbox_lo);
            const auto z = z_phys_nd[lev]->const_array(mfi);
            ParallelFor(nbx, [=,zero_dev=zero,one_dev=one] AMREX_GPU_DEVICE (int i, int j, int) noexcept {
                const Real target = top_target_view(i,j,domain_vert_lo,0);
                if (target == missing) { return; }
                const Real column_top_height = z_domain_lo + Real(zbox_hi-domain_vert_lo)*cell_dz;
                top_target_view(i,j,domain_vert_lo,1) =
                    amrex::max(top_target_view(i,j,domain_vert_lo,1), column_top_height);
                for (int k = zbox_lo; k < zbox_hi; ++k) {
                    const Real z0 = z(i,j,k);
                    const Real z1 = z(i,j,k+1);
                    if (target >= z0 && target <= z1) {
                        const Real f = (z1 > z0) ?
                            amrex::Clamp((target-z0)/(z1-z0),zero_dev,one_dev) : zero_dev;
                        roof(i,j,domain_vert_lo) =
                            z_domain_lo + (Real(k-domain_vert_lo)+f)*cell_dz;
                        break;
                    }
                }
            });
        }
        Gpu::streamSynchronize();
        ParallelAllReduce::Max(top_target_fab.dataPtr(), top_target_fab.size(),
                               ParallelContext::CommunicatorAll());
        ParallelAllReduce::Max(building_roof_fields[lev]->dataPtr(),
                               building_roof_fields[lev]->size(),
                               ParallelContext::CommunicatorAll());
        ParallelFor(top_surface_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            if (roof(i,j,k) == missing) {
                roof(i,j,k) = top_target_view(i,j,k,0) == missing ? z_domain_lo :
                              top_target_view(i,j,k,1);
            }
        });
        Gpu::streamSynchronize();

        TerrainSdf mapped_roof_if(*building_roof_fields[lev], geom[lev], stretch_dz_dev[lev],
                            geom[lev].isAnyPeriodic(), true, true, true);
        auto shop = EB2::makeShop(mapped_roof_if);
        EB2::Build(shop, geom[lev], 0, 0, eb_ghost_cells, false);
#if USE_FACE_CENTERED_FACTORY
        if (native_fc_factories_on()) { EB2::BuildFC(); }
#endif
        eb_index_space[lev] = &EB2::IndexSpace::top();
        Print() << "Mapped building roof at level " << lev << " from "
                << (!use_meso_height ?
                    (has_text_file ? "sim.buildings_file_name" : "the problem building initializer") :
                    (src_level_idx == lev ? "this level's building_heights" :
                     "level " + std::to_string(src_level_idx) + " building_heights"))
                << " through z_phys_mf on " << top_surface_box.length(0) << " x "
                << top_surface_box.length(1) << " nodes\n";
    }

    const EB2::Level& eb_level = eb_index_space[lev]->getLevel(geom[lev]);
    if (native_fc_factories_on()) {
        eb[lev]->create_all_factories(lev, geom[lev], grids[lev], dmap[lev], eb_level);
    } else {
        eb[lev]->create_cell_factory(lev, geom[lev], grids[lev], dmap[lev], eb_level);
    }

    reindex_fitted_bldg_fill();
}
