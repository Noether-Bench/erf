
#include <algorithm>
#include <limits>
#include <utility>
#include "AtmSim_Constants.H"

#include "ATMSIM_SurfaceRefAverager.H"
#include "ATMSIM_HorizontalTiles.H"
#include "AtmSim_LengthScaleCellSize.H"

using namespace amrex;

namespace {

Periodicity
tangent_periodicity (const Geometry& geom, const int dir)
{
    IntVect period = geom.periodicity().intVect();
    period[dir] = 0;
    return Periodicity(period);
}

}

SurfaceRefAverager::SurfaceRefAverager (Orientation face,
                          Vector<Geometry> geom,
                          const bool& has_physical_z,
                          std::string a_input_scope,
                          const MeshType& grid_kind,
                          const TerrainKind& terrain_mode,
                          const Vector<Vector<Real>>& level_heights_stag,
                          const Vector<const eb_*>& eb_objects)
  : m_face(face),
    m_geom(std::move(geom)),
    m_param_prefix(a_input_scope),
    m_grid_kind(grid_kind),
    m_terrain_kind(terrain_mode),
    physical_z_levels(level_heights_stag),
    m_eb_objects(eb_objects)
{
    ParmParse pp(m_param_prefix);
    pp.queryAdd("most.radius",m_radius);
    pp.queryAdd("most.time_average",m_time_mean_on);
    pp.queryAdd("most.terrain_rotate",m_use_frame);
    pp.queryAdd("most.use_interpolation",m_interp);
    pp.queryAdd("most.use_normal_vector",m_use_normal_vec);

    pp.queryAdd("most.time_window", m_time_scale);

    pp.queryAdd("most.use_subgrid_vel", use_subgrid_vel);

    m_mean_policy = -1;
    pp.queryAdd("most.average_policy",m_mean_policy);
    const bool policy_given = (m_mean_policy >= 0);
    if (!policy_given) { m_mean_policy = 0; }
    if ((m_grid_kind == MeshType::VaryingSpacing) && (m_mean_policy == 0)) {
        if (policy_given) {
            if (m_face.coordDir() != 2) {
                Warning("SIMILARITY lateral planar averaging requested with variable dz; "
                        "the x/y-wall average is cell-count weighted rather than "
                        "physically area-weighted in the stretched vertical direction.");
            } else {
                Warning("SIMILARITY planar averaging requested with variable dz -- proceed with caution");
            }
        } else {
            Print() << "Note: Switching to local averaging for SIMILARITY with defaults"
                    << std::endl;
            m_mean_policy = 1;
            m_use_normal_vec = true;
            m_interp = true;
        }
    }

    if ((m_terrain_kind == TerrainKind::EB) && (m_mean_policy == 0)) {
        m_mean_policy = 2;
    }

    const int nlev = static_cast<int>(m_geom.size());
    if ((nlev > 1) && (m_mean_policy != 1)) {
        if (m_terrain_kind == TerrainKind::EB) {
            Warning("SIMILARITY EB averaging requested with amr.max_level > 0 -- proceed with caution");
        } else {
            Print() << "Note: amr.max_level > 0 -- switching SIMILARITY to local averaging"
                    << " (sim.most.average_policy = 1) since a plane average over a"
                    << " fine patch does not span the domain" << std::endl;
            m_mean_policy = 1;
        }
    }

    amrex::ignore_unused(has_physical_z);

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_radius<=2, "Radius must be less than nGhost=3!");
    if (m_interp) AMREX_ALWAYS_ASSERT_WITH_MESSAGE(has_physical_z, "Interpolation only implemented with terrain!");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !(m_face.coordDir() != 2 && m_interp),
        "SIMILARITY interpolation is only supported on z faces.");
    if (m_use_frame) AMREX_ALWAYS_ASSERT_WITH_MESSAGE(has_physical_z, "Stress rotations are only valid with terrain!");
    if (m_use_normal_vec) AMREX_ALWAYS_ASSERT_WITH_MESSAGE(has_physical_z, "Normal vector is only valid with terrain!");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !(m_face.coordDir() != 2 && m_use_normal_vec),
        "SIMILARITY normal-vector terrain handling is only supported on z faces.");
    if (m_interp || m_use_normal_vec) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            m_face.coordDir() == 2 && m_face.isLow(),
            "SIMILARITY terrain interpolation and normal-vector handling are supported only on the z-low face.");
    }

    m_hierarchy_depth = static_cast<int>(m_geom.size());

    m_input_fields.resize(m_hierarchy_depth);
    m_frame_fields.resize(m_hierarchy_depth);
    m_mean_fields.resize(m_hierarchy_depth);
    m_height_nodes.resize(m_hierarchy_depth);
    m_mapfac.resize(m_hierarchy_depth);
    m_ref_height.resize(m_hierarchy_depth);

    m_user_k_list.resize(m_hierarchy_depth);

    m_x_coords.resize(m_hierarchy_depth);
    m_y_coords.resize(m_hierarchy_depth);
    m_z_coords.resize(m_hierarchy_depth);

    m_i_index_map.resize(m_hierarchy_depth);
    m_j_index_map.resize(m_hierarchy_depth);
    m_k_index_map.resize(m_hierarchy_depth);

    m_plane_edges.resize(m_hierarchy_depth);

    m_subgrid_vel.resize(m_hierarchy_depth, zero);
}

void
SurfaceRefAverager::build_means_at_level (const int& lev,
                                        const Vector<MultiFab*>& vars_prev,
                                        std::unique_ptr<MultiFab>& pot_temp_prim,
                                        std::unique_ptr<MultiFab>& vapor_mix_prim,
                                        std::unique_ptr<MultiFab>& rain_mix_prim,
                                        std::unique_ptr<MultiFab>& z_phys_nd,
                                        const Vector<std::unique_ptr<MultiFab>>* mapfac)
{
    m_input_fields[lev].resize(m_num_fields);
    m_frame_fields[lev].resize(m_num_fields-1);
    m_mean_fields[lev].resize(m_num_means);
    m_height_nodes[lev] = z_phys_nd.get();

    m_mapfac[lev].clear();
    if (mapfac) {
        m_mapfac[lev].resize(mapfac->size());
        std::transform(mapfac->begin(), mapfac->end(), m_mapfac[lev].begin(),
                       [](const std::unique_ptr<MultiFab>& mf) { return mf.get(); });
    }

    bool on_fitted_terrain = ( (m_terrain_kind == TerrainKind::StaticConforming) ||
                                       (m_terrain_kind == TerrainKind::DeformingMesh) );

    const int dir = m_face.coordDir();

    bool use_eb = (m_terrain_kind == TerrainKind::EB);

    {
        auto& mf = *vars_prev[Vars::xvel];
        int sm_index;
        const BoxArray& ba = mf.boxArray();
        const Box domain_staggered_box = convert(m_geom[lev].Domain(), ba.ixType());
        if (m_face.isLow()) {
            sm_index = domain_staggered_box.smallEnd(dir);
        } else {
            sm_index = domain_staggered_box.bigEnd(dir);
        }

        BoxList bl2d = ba.boxList();
        for (auto& b : bl2d) { b.setRange(dir, sm_index); }
        BoxArray ba2d(std::move(bl2d));
        const DistributionMapping& dm = mf.DistributionMap();
        const int ncomp = 1;
        IntVect ng = mf.nGrowVect();
        ng[dir] = 0;

        m_input_fields[lev][0] = vars_prev[Vars::xvel];
        m_mean_fields[lev][0] = std::make_unique<MultiFab>(ba2d,dm,ncomp,ng);
        m_mean_fields[lev][0]->setVal(sentinel_large_value);
        if (m_use_frame) {
            m_frame_fields[lev][0] = std::make_unique<MultiFab>(ba,dm,ncomp,ng);
            MultiFab::Copy(*m_frame_fields[lev][0],mf,0,0,1,ng);
        } else {
            m_frame_fields[lev][0] = nullptr;
        }
    }
    {
        auto& mf  = *vars_prev[Vars::yvel];
        int sm_index;
        const BoxArray& ba = mf.boxArray();
        const Box domain_staggered_box = convert(m_geom[lev].Domain(), ba.ixType());

        if (m_face.isLow()) {
            sm_index = domain_staggered_box.smallEnd(dir);
        } else {
            sm_index = domain_staggered_box.bigEnd(dir);
        }

        BoxList bl2d = ba.boxList();
        for (auto& b : bl2d) { b.setRange(dir, sm_index); }
        BoxArray ba2d(std::move(bl2d));
        const DistributionMapping& dm = mf.DistributionMap();
        const int ncomp = 1;
        IntVect ng = mf.nGrowVect();
        ng[dir] = 0;

        m_input_fields[lev][1] = vars_prev[Vars::yvel];
        m_mean_fields[lev][1] = std::make_unique<MultiFab>(ba2d,dm,ncomp,ng);
        m_mean_fields[lev][1]->setVal(sentinel_large_value);
        if (m_use_frame) {
            m_frame_fields[lev][1] = std::make_unique<MultiFab>(ba,dm,ncomp,ng);
            MultiFab::Copy(*m_frame_fields[lev][1],mf,0,0,1,ng);
        } else {
            m_frame_fields[lev][1] = nullptr;
        }
    }
    {
        auto& mf  = *vars_prev[Vars::zvel];
        int sm_index;
        const BoxArray& ba = mf.boxArray();
        const Box domain_staggered_box = convert(m_geom[lev].Domain(), ba.ixType());

        if (m_face.isLow()) {
            sm_index = domain_staggered_box.smallEnd(dir);
        } else {
            sm_index = domain_staggered_box.bigEnd(dir);
        }

        BoxList bl2d = ba.boxList();
        for (auto& b : bl2d) b.setRange(dir, sm_index);
        BoxArray ba2d(std::move(bl2d));
        const DistributionMapping& dm = mf.DistributionMap();
        const int ncomp = 1;
        IntVect ng = mf.nGrowVect();
        ng[dir] = 0;

        m_input_fields[lev][2] = vars_prev[Vars::zvel];
        m_mean_fields[lev][2] = std::make_unique<MultiFab>(ba2d,dm,ncomp,ng);
        m_mean_fields[lev][2]->setVal(1.E34);
    }
    {
        auto& mf  = *pot_temp_prim;
        int sm_index;
        if (m_face.isLow()) {
            sm_index = m_geom[lev].Domain().smallEnd(dir);
        } else {
            sm_index = m_geom[lev].Domain().bigEnd(dir);
        }

        const BoxArray& ba = mf.boxArray();
        BoxList bl2d = ba.boxList();
        for (auto& b : bl2d) { b.setRange(dir, sm_index); }
        BoxArray ba2d(std::move(bl2d));
        const DistributionMapping& dm = mf.DistributionMap();
        const int ncomp  = 1;
        const int incomp = 1;
        IntVect ng = mf.nGrowVect();
        ng[dir] = 0;

        m_input_fields[lev][3] = pot_temp_prim.get();
        m_input_fields[lev][4] = vapor_mix_prim.get();
        m_input_fields[lev][5] = rain_mix_prim.get();

        if (!use_eb) {
            const int surface_plane_index = m_face.isLow()
                ? m_geom[lev].Domain().smallEnd(dir)
                : m_geom[lev].Domain().bigEnd(dir);
            m_plane_edges[lev].define(ba, ba2d, dm, surface_plane_index, m_face.isLow(), dir);
        }

        for (int mean_idx(3); mean_idx < m_num_means; ++mean_idx) {
            m_mean_fields[lev][mean_idx] = std::make_unique<MultiFab>(ba2d,dm,ncomp,ng);
            m_mean_fields[lev][mean_idx]->setVal(sentinel_large_value);
        }

        m_mean_fields[lev][4]->setVal(0.0);

        if (m_use_frame) {
            m_frame_fields[lev][3] = std::make_unique<MultiFab>(ba,dm,ncomp,ng);
            m_frame_fields[lev][4] = std::make_unique<MultiFab>(ba,dm,ncomp,ng);
            MultiFab::Copy(*m_frame_fields[lev][3],*pot_temp_prim,0,0,1,ng);
            if (vapor_mix_prim) MultiFab::Copy(*m_frame_fields[lev][4],*vapor_mix_prim,0,0,1,ng);
        } else {
            m_frame_fields[lev][3] = nullptr;
            m_frame_fields[lev][4] = nullptr;
        }

        m_ref_height[lev] = std::make_unique<MultiFab>(ba2d,dm,1,ng);
        m_ref_height[lev]->setVal(ref_height_unset);

        if (on_fitted_terrain && m_use_normal_vec && m_interp) {
            m_x_coords[lev] = std::make_unique<MultiFab>(ba2d,dm,ncomp,ng);
            m_y_coords[lev] = std::make_unique<MultiFab>(ba2d,dm,ncomp,ng);
            m_z_coords[lev] = std::make_unique<MultiFab>(ba2d,dm,ncomp,ng);
        } else if (on_fitted_terrain && m_interp) {
            m_x_coords[lev] = std::make_unique<MultiFab>(ba2d,dm,ncomp,ng);
            m_y_coords[lev] = std::make_unique<MultiFab>(ba2d,dm,ncomp,ng);
            m_z_coords[lev] = std::make_unique<MultiFab>(ba2d,dm,ncomp,ng);
        } else if (on_fitted_terrain && m_use_normal_vec) {
            m_i_index_map[lev] = std::make_unique<iMultiFab>(ba2d,dm,incomp,ng);
            m_j_index_map[lev] = std::make_unique<iMultiFab>(ba2d,dm,incomp,ng);
            m_k_index_map[lev] = std::make_unique<iMultiFab>(ba2d,dm,incomp,ng);
        } else {
            if (!use_eb) {
                m_k_index_map[lev] = std::make_unique<iMultiFab>(ba2d,dm,incomp,ng);
            }
        }
    }

    if (on_fitted_terrain && m_use_normal_vec && m_interp) {
        set_normal_coords_T(lev);
    } else if (on_fitted_terrain && m_interp) {
        set_z_coords_T(lev);
    } else if (on_fitted_terrain && m_use_normal_vec) {
        set_normal_map_T(lev);
    } else if (on_fitted_terrain) {
        set_k_index_map_T(lev);
    } else if (use_eb) {
        set_z_coords_EB(lev);
    } else {
        set_k_index_map_N(lev);
    }

    check_lateral_footprint(lev);
    {
        const Real ref_height_min = m_ref_height[lev]->min(0);
        const Real ref_dist_max = m_ref_height[lev]->max(0);
        Print() << "SIMILARITY reference height at level " << lev << ": " << ref_height_min;
        if (ref_dist_max > ref_height_min) { Print() << " to " << ref_dist_max; }
        Print() << std::endl;
    }

    switch(m_mean_policy) {
    case 0:
        set_plane_scaling(lev);
        break;
    case 1:
        set_region_scaling(lev);
        break;
    case 2:
        set_eb_scaling(lev);
        break;
    default:
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(false, "Unknown policy for SurfaceRefAverager!");
    }

    if (m_time_mean_on) {
        m_blend_old = static_cast<amrex::Real>(std::exp(-1.0 / m_time_scale));

        m_blend_new = one - m_blend_old;

        m_time_mean_init.resize(m_hierarchy_depth,0);

        m_time_mean_init[lev] = 0;
    }

    m_subgrid_vel[lev] = zero;
    if (use_subgrid_vel) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(dir == 2, "Partial_cell velocity correction only for Z faces!");
        Print() << "Partial_cell velocity scale correction at level : " << lev << ' ';
        const auto spacing_arr = CellSpacingArray(m_geom[lev]);
        Real dx = std::sqrt(spacing_arr[0]*spacing_arr[1]);

        if (!m_mapfac[lev].empty()) {
            const MultiFab& mf_scale_x = *m_mapfac[lev][MapFactorField::m_x];
            const MultiFab& mf_scale_y = *m_mapfac[lev][MapFactorField::m_y];
            Real area_recip_sum = ReduceSum(mf_scale_x, mf_scale_y, 0,
                [=] AMREX_GPU_HOST_DEVICE (Box const& bx, Array4<Real const> const& mx,
                                                          Array4<Real const> const& my) -> Real
                {
                    Real r = zero;
                    amrex::Loop(bx, [=,&r] (int i, int j, int k) noexcept
                    {
                        r += one / (mx(i,j,k) * my(i,j,k));
                    });
                    return r;
                });
            ParallelDescriptor::ReduceRealSum(area_recip_sum);
            dx *= std::sqrt(area_recip_sum / static_cast<Real>(mf_scale_x.boxArray().numPts()));
        }
        if (dx > Real(5000.)) {
            m_subgrid_vel[lev] = Real(0.32) * std::pow(dx/Real(5000.)-1, Real(0.33));
        }
        Print() << m_subgrid_vel[lev] << std::endl;
    }
}


void
SurfaceRefAverager::refresh_field_ptrs (const int& lev,
                                Vector<Vector<MultiFab>>& vars_prev,
                                Vector<std::unique_ptr<MultiFab>>& pot_temp_prim,
                                Vector<std::unique_ptr<MultiFab>>& vapor_mix_prim,
                                Vector<std::unique_ptr<MultiFab>>& rain_mix_prim)
{
    m_input_fields[lev][0] = &vars_prev[lev][Vars::xvel];
    m_input_fields[lev][1] = &vars_prev[lev][Vars::yvel];
    m_input_fields[lev][2] = &vars_prev[lev][Vars::zvel];
    m_input_fields[lev][3] = pot_temp_prim[lev].get();
    m_input_fields[lev][4] = vapor_mix_prim[lev].get();
    m_input_fields[lev][5] = rain_mix_prim[lev].get();
}

IntVect
SurfaceRefAverager::get_fill_ghosts (const int& lev) const
{
    IntVect ghost_min = m_mean_fields[lev][0]->nGrowVect();
    for (int mean_idx(0); mean_idx < m_num_means; ++mean_idx) {
        const IntVect ng = m_mean_fields[lev][mean_idx]->nGrowVect();
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
            ghost_min[idim] = min(ghost_min[idim], ng[idim]);
        }
    }

    for (int imf(0); imf < m_num_fields; ++imf) {
        if (!m_input_fields[lev][imf]) { continue; }
        const IntVect ng = m_input_fields[lev][imf]->nGrowVect();
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
            ghost_min[idim] = min(ghost_min[idim], ng[idim]);
        }
    }

    IntVect ghost_fill(0);
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        if (idim == m_face.coordDir()) { continue; }
        ghost_fill[idim] = max(0, ghost_min[idim] - (m_radius + 1));
    }
    return ghost_fill;
}

SurfaceRefAverager::InterpFootprint
SurfaceRefAverager::compute_footprint (const int& lev, const MFIter& mfi) const
{
    InterpFootprint bounds;

    const IntVect ghost_read = get_fill_ghosts(lev) + IntVect(m_radius,m_radius,0);
    const Box& vbx = m_input_fields[lev][3]->boxArray()[mfi.index()];

    for (int imf(0); imf < 5; ++imf) {
        if (!m_input_fields[lev][imf]) { continue; }
        const MultiFab* mf = (m_use_frame && imf != 2 && m_frame_fields[lev][imf])
                           ? m_frame_fields[lev][imf].get() : m_input_fields[lev][imf];
        const IndexType ixt = m_input_fields[lev][imf]->ixType();
        bounds.reach[bounds.active_field_count] = amrex::grow(amrex::convert(vbx, ixt), ghost_read);
        bounds.held [bounds.active_field_count] = mf->fabbox(mfi.index());
        ++bounds.active_field_count;
    }
    return bounds;
}

int
SurfaceRefAverager::max_k_needed (const int& lev) const
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_face.coordDir() == 2 && m_face.isLow(),
        "SurfaceRefAverager::max_k_needed is only defined on the z-low face.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_mean_policy != 2, "SurfaceRefAverager::max_k_needed does not cover EB averages.");

    const int klo = m_geom[lev].Domain().smallEnd(2);
    const bool terrain_conforming =
        (m_terrain_kind == TerrainKind::StaticConforming) ||
        (m_terrain_kind == TerrainKind::DeformingMesh);
    const bool spatial_lookup = m_use_normal_vec || terrain_conforming;
    const int stencil_radius = m_radius;

    if (!m_interp && !spatial_lookup) {
        return m_k_index_map[lev]->max(0) + stencil_radius;
    }

    const IntVect ghost_fill = get_fill_ghosts(lev);
    const auto plo   = m_geom[lev].ProbLoArray();
    const auto dx    = m_geom[lev].CellSizeArray();
    const auto dxInv = m_geom[lev].InvCellSizeArray();

    ReduceOps<ReduceOpMax> reduce_op;
    ReduceData<int> reduce_data(reduce_op);
    using ReduceTuple = typename decltype(reduce_data)::Type;

    for (MFIter mfi(*m_input_fields[lev][3]); mfi.isValid(); ++mfi) {
        const Box& vbx = mfi.validbox();
        if (vbx.smallEnd(2) != klo) { continue; }

        Box bx = grow(convert(vbx, IntVect(1,1,0)), ghost_fill);
        bx.makeSlab(2, klo);

        if (m_interp) {
            const auto z_nodal_arr = m_height_nodes[lev]->const_array(mfi);
            const auto x_coord_arr  = m_x_coords[lev]->const_array(mfi);
            const auto y_coord_arr  = m_y_coords[lev]->const_array(mfi);
            const auto z_coord_arr  = m_z_coords[lev]->const_array(mfi);
            reduce_op.eval(bx, reduce_data, [=] AMREX_GPU_DEVICE (int i, int j, int k) -> ReduceTuple
            {
                const Real metric_zeta = Evaluate_Metric_zeta_AtCellCenter(i,j,k,dxInv,z_nodal_arr);
                int kmax = klo;
                for (int lj(-stencil_radius); lj <= stencil_radius; ++lj) {
                    for (int li(-stencil_radius); li <= stencil_radius; ++li) {
                        const Real zp = z_coord_arr(i+li,j+lj,k) + metric_zeta*stencil_radius*dx[2];
                        Real i_frac, j_frac, k_frac;
                        if (locate_point_index_T(x_coord_arr(i+li,j+lj,k), y_coord_arr(i+li,j+lj,k), zp,
                                                 z_nodal_arr, plo, dxInv, i_frac, j_frac, k_frac)) {
                            kmax = amrex::max(kmax, static_cast<int>(std::floor(k_frac)));
                        }
                    }
                }
                return {kmax};
            });
        } else {
            const auto k_index_arr = m_k_index_map[lev]->const_array(mfi);
            const Box k_index_box  = m_k_index_map[lev]->fabbox(mfi.index());
            reduce_op.eval(bx, reduce_data, [=] AMREX_GPU_DEVICE (int i, int j, int k) -> ReduceTuple
            {
                const int ki = amrex::max(k_index_box.smallEnd(0), amrex::min(k_index_box.bigEnd(0), i));
                const int kj = amrex::max(k_index_box.smallEnd(1), amrex::min(k_index_box.bigEnd(1), j));
                const int kk = amrex::max(k_index_box.smallEnd(2), amrex::min(k_index_box.bigEnd(2), k));
                return {k_index_arr(ki,kj,kk) + stencil_radius};
            });
        }
    }

    int kmax = amrex::max(klo, amrex::get<0>(reduce_data.value(reduce_op)));
    ParallelDescriptor::ReduceIntMax(kmax);
    return kmax;
}

void
SurfaceRefAverager::set_frame_fields (const int& lev)
{
    auto& fields     = m_input_fields[lev];
    auto& rotated_fields = m_frame_fields[lev];
    auto  z_phys_nd  = m_height_nodes[lev];

    const auto dxInv = m_geom[lev].InvCellSizeArray();

    int cc_field_slot = 3;

    IntVect ngu = max(rotated_fields[0]->nGrowVect() - IntVect(1,1,1), IntVect(0));
    IntVect ngv = max(rotated_fields[1]->nGrowVect() - IntVect(1,1,1), IntVect(0));

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(*fields[cc_field_slot], TileXYOnly()); mfi.isValid(); ++mfi) {
        Box ubx = mfi.tilebox(IntVect(1,0,0),ngu);
        Box vbx = mfi.tilebox(IntVect(0,1,0),ngv);

        const Array4<const Real>& z_nodal_arr = z_phys_nd->const_array(mfi);

        const bool has_mapfac = !m_mapfac[lev].empty();
        Array4<const Real> mapfac_ux, mapfac_vy;
        if (has_mapfac) {
            mapfac_ux = m_mapfac[lev][MapFactorField::u_x]->const_array(mfi);
            mapfac_vy = m_mapfac[lev][MapFactorField::v_y]->const_array(mfi);
        }

        const Array4<const Real>& u_comp_view = fields[0]->const_array(mfi);
        const Array4<const Real>& v_comp_view = fields[1]->const_array(mfi);
        const Array4<const Real>& w_comp_view = fields[2]->const_array(mfi);

        ubx.setBig(2, amrex::min(ubx.bigEnd(2), amrex::ubound(u_comp_view).z));
        vbx.setBig(2, amrex::min(vbx.bigEnd(2), amrex::ubound(v_comp_view).z));

        const Array4<Real>& x_vel_rot_arr = rotated_fields[0]->array(mfi);
        const Array4<Real>& y_vel_rot_arr = rotated_fields[1]->array(mfi);

        ParallelFor(ubx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            Real mfx = one;
            if (has_mapfac) {
                mfx = mapfac_ux(amrex::Clamp(i, mapfac_ux.begin[0], mapfac_ux.end[0]-1),
                            amrex::Clamp(j, mapfac_ux.begin[1], mapfac_ux.end[1]-1), 0);
            }
            Real slope_x     = mfx * Evaluate_Metric_xi_AtIface(i,j,k,dxInv,z_nodal_arr);
            x_vel_rot_arr(i,j,k) = (u_comp_view(i,j,k) + slope_x*w_comp_view(i,j,k))
                             / std::sqrt(slope_x*slope_x + one);
        });

        ParallelFor(vbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            Real mfy = one;
            if (has_mapfac) {
                mfy = mapfac_vy(amrex::Clamp(i, mapfac_vy.begin[0], mapfac_vy.end[0]-1),
                            amrex::Clamp(j, mapfac_vy.begin[1], mapfac_vy.end[1]-1), 0);
            }
            Real slope_y     = mfy * Evaluate_Metric_eta_AtJface(i,j,k,dxInv,z_nodal_arr);
            y_vel_rot_arr(i,j,k) = (v_comp_view(i,j,k) + slope_y*w_comp_view(i,j,k))
                             / std::sqrt(slope_y*slope_y + one);
        });
    }

    MultiFab::Copy(*rotated_fields[3],*fields[3],0,0,1,rotated_fields[3]->nGrowVect());
    if (fields[4]) MultiFab::Copy(*rotated_fields[4],*fields[4],0,0,1,rotated_fields[4]->nGrowVect());
}

void
SurfaceRefAverager::set_plane_scaling (const int& lev)
{
    m_plane_cell_count.resize(m_hierarchy_depth);
    m_plane_mean.resize(m_hierarchy_depth);

    Box domain = m_geom[lev].Domain();


    Box bnd_bx = (m_input_fields[lev][3]->boxArray()).minimalBox();


    Array<int,AMREX_SPACEDIM> is_per = {0,0,0};
    for (int idim(0); idim < AMREX_SPACEDIM; ++idim) {
        if ( m_geom[lev].isPeriodic(idim) &&
             bnd_bx.bigEnd(idim)==domain.bigEnd(idim) &&
             bnd_bx.smallEnd(idim)==domain.smallEnd(idim) ) { is_per[idim] = 1; }
    }

    m_plane_cell_count[lev].resize(m_num_means);
    m_plane_mean[lev].resize(m_num_means);
    for (int mean_idx(0); mean_idx < m_num_means; ++mean_idx) {
        IndexType ixt = m_mean_fields[lev][mean_idx]->boxArray().ixType();
        bnd_bx.convert(ixt);
        IntVect boundary_lower(bnd_bx.loVect());
        IntVect boundary_upper(bnd_bx.hiVect());

        m_plane_mean[lev][mean_idx] = zero;

        m_plane_cell_count[lev][mean_idx] = 1;
        for (int idim(0); idim < AMREX_SPACEDIM; ++idim) {
            if (idim == m_face.coordDir()) { continue; }
            if (ixt.nodeCentered(idim) && is_per[idim]) {
                m_plane_cell_count[lev][mean_idx] *= (boundary_upper[idim] - boundary_lower[idim]);
            } else {
                m_plane_cell_count[lev][mean_idx] *= (boundary_upper[idim] - boundary_lower[idim] + 1);
            }
        }
    }
}

void
SurfaceRefAverager::set_eb_scaling (const int& lev)
{
    AMREX_ALWAYS_ASSERT(m_eb_objects[lev] != nullptr);

    const auto& cc_cell_flags = m_eb_objects[lev]->get_readonly_eb_factory()->getMultiEBCellFlagFab();

    auto cc_open_area = m_eb_objects[lev]->get_readonly_eb_factory()->getAreaFrac();

    m_total_edge_area.resize(m_hierarchy_depth);
    m_total_edge_area[lev].resize(m_num_means, zero);
    m_plane_mean.resize(m_hierarchy_depth);
    m_plane_mean[lev].resize(m_num_means, zero);


    auto const& dx_arr = m_geom[lev].CellSizeArray();
    Real dx = dx_arr[0];
    Real dy = dx_arr[1];
    Real dz = dx_arr[2];

    Gpu::DeviceVector<Real> face_areas(m_num_means, zero);
    Real* area_sums_ptr = face_areas.data();

    Real summed_area = zero;
    for (MFIter mfi(cc_cell_flags); mfi.isValid(); ++mfi) {
        const auto& flag = cc_cell_flags[mfi];

        if (flag.getType() != FabType::singlevalued) continue;

        Box bx = mfi.tilebox();
        auto const flag_arr = flag.const_array();
        auto const open_area_x = cc_open_area[0]->const_array(mfi);
        auto const open_area_y = cc_open_area[1]->const_array(mfi);
        auto const open_area_z = cc_open_area[2]->const_array(mfi);

        ParallelFor(Gpu::KernelInfo().setReduction(true), bx, [=]
        AMREX_GPU_DEVICE(int i, int j, int k, Gpu::Handler const& handler) noexcept
        {
            Real area = zero;
            if (flag_arr(i,j,k).isSingleValued()) {
                Real axm = open_area_x(i  ,j  ,k  );
                Real axp = open_area_x(i+1,j  ,k  );
                Real aym = open_area_y(i  ,j  ,k  );
                Real ayp = open_area_y(i  ,j+1,k  );
                Real azm = open_area_z(i  ,j  ,k  );
                Real azp = open_area_z(i  ,j  ,k+1);

                Real adx = (axm - axp) * dy * dz;
                Real ady = (aym - ayp) * dx * dz;
                Real adz = (azm - azp) * dx * dy;

                area = std::sqrt(adx*adx + ady*ady + adz*adz);
            }
            Gpu::deviceReduceSum(&area_sums_ptr[0], area, handler);
        });
    }

    Gpu::copy(Gpu::deviceToHost, face_areas.begin(), face_areas.begin() + 1, &summed_area);
    ParallelDescriptor::ReduceRealSum(&summed_area, 1);

    for (int mean_idx = 0; mean_idx < m_num_means; ++mean_idx) {
        m_total_edge_area[lev][mean_idx] = summed_area;
    }

    Print() << "EB surface area on cell-centerd grid at level " << lev << ": " << summed_area << std::endl;
}

void
SurfaceRefAverager::set_k_index_map_N (const int& lev)
{
    ParmParse pp(m_param_prefix);
    Real ref_height_input = ref_height_unset;
    pp.queryAdd("most.ref_height",ref_height_input);
    bool height_given = (ref_height_input > Real(0));
    auto k_input = pp.queryarr("most.k_arr_in",m_user_k_list);

    const int dir = m_face.coordDir();
    const bool is_lower_face = m_face.isLow();
    const bool zlo = (dir == 2 && is_lower_face);

    const bool stretched = (dir == 2 && m_grid_kind != MeshType::UniformSpacing);
    if (stretched) {
        for (int ilev : {0, lev}) {
            const int nz = m_geom[ilev].Domain().length(2);
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                ilev < static_cast<int>(physical_z_levels.size()) &&
                static_cast<int>(physical_z_levels[ilev].size()) == nz + 1,
                "SurfaceRefAverager: z levels are needed for a stretched mesh without terrain!");
        }
    }

    Real lower_z_default_height = -one;

    if (!height_given && !k_input) {
        if (stretched) {
            const auto& zlev_vec = physical_z_levels[0];
            ref_height_input = zlo ? cell_mid_altitude(zlev_vec, 0)
                           : column_extent(zlev_vec) - cell_mid_altitude(zlev_vec, zlev_vec.size()-2);
        } else {
            const Real dz = m_geom[0].CellSize(dir);
            ref_height_input = zlo ? m_geom[0].ProbLo(dir) + half_value * dz : half_value * dz;
            if (zlo) { lower_z_default_height = half_value * dz; }
        }
        if (zlo && !stretched) {
            Print() << "Reference height for SIMILARITY set to " << ref_height_input - m_geom[0].ProbLo(dir)
                    << " (z = " << ref_height_input << ")" << std::endl;
        } else {
            Print() << "Reference height for SIMILARITY set to " << ref_height_input << std::endl;
        }
        height_given = true;
    }

    if (height_given && stretched) {
        const auto& zlev_vec = physical_z_levels[lev];
        const int nz = static_cast<int>(zlev_vec.size()) - 1;
        const Real ztop_val = column_extent(zlev_vec);
        const Real target = zlo ? ref_height_input : ztop_val - ref_height_input;
        const Real bottom_center_height = cell_mid_altitude(zlev_vec, 0);
        const Real top_center_height = cell_mid_altitude(zlev_vec, nz - 1);
        const Real target_lower = zlo ? bottom_center_height : ztop_val - top_center_height;
        const Real target_upper = zlo ? top_center_height : ztop_val - bottom_center_height;
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ref_height_input >= target_lower && ref_height_input <= target_upper,
                                         "Query point must remain inside the stretched mesh!");
        const int lk = k_floor_index(zlev_vec, target);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE((zlo ? lk : nz - 1 - lk) >= m_radius,
                                         "K index must be larger than averaging radius!");
        m_k_index_map[lev]->setVal(lk);
        m_ref_height[lev]->setVal(zlo ? cell_mid_altitude(zlev_vec, lk)
                                : ztop_val - cell_mid_altitude(zlev_vec, lk));
    } else if (height_given) {
        const Real lower_z = m_geom[lev].ProbLo(dir);
        const Real upper_z = m_geom[lev].ProbHi(dir);
        const Real m_dz  = m_geom[lev].CellSize(dir);

        const int dom_lo = m_geom[lev].Domain().smallEnd(dir);
        const int dom_hi = m_geom[lev].Domain().bigEnd(dir);

        if (zlo) {
            const Real height = (lower_z_default_height >= zero) ? lower_z_default_height
                                                             : ref_height_input - lower_z;
            const Real slack = Real(8) * std::numeric_limits<Real>::epsilon()
                             * ((std::abs(ref_height_input) + std::abs(lower_z)) / m_dz + one);
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(height / m_dz + slack >= half_value,
                "sim.most.ref_height on the low z face of a constant-dz mesh is an absolute z: it must be "
                "at least geometry.prob_lo[2] + dz/2");
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE((upper_z - lower_z - height) / m_dz + slack >= half_value,
                "sim.most.ref_height on the low z face of a constant-dz mesh is an absolute z: it must be "
                "at most geometry.prob_hi[2] - dz/2");

            const int wall_gap_cells =
                static_cast<int>(floor(height / m_dz - half_value + slack));

            AMREX_ALWAYS_ASSERT(wall_gap_cells >= m_radius);

            m_k_index_map[lev]->setVal(dom_lo + wall_gap_cells);
            m_ref_height[lev]->setVal((static_cast<Real>(wall_gap_cells) + half_value) * m_dz);
        } else {
            const Real domain_span = upper_z - lower_z;

            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ref_height_input >= half_value * m_dz,
                                             "Query distance must reach the first cell center!");
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ref_height_input <= domain_span - half_value * m_dz,
                                             "Query distance must remain inside the domain!");

            const int wall_gap_cells = static_cast<int>(floor(ref_height_input / m_dz - half_value));
            const int lk = is_lower_face ? dom_lo + wall_gap_cells : dom_hi - wall_gap_cells;

            AMREX_ALWAYS_ASSERT(wall_gap_cells >= m_radius);

            const Real ref_abs_height = is_lower_face
                ? lower_z + (static_cast<Real>(wall_gap_cells) + half_value) * m_dz
                : upper_z - (static_cast<Real>(wall_gap_cells) + half_value) * m_dz;
            const Real ref_above_wall = is_lower_face
                ? ref_abs_height - lower_z
                : upper_z - ref_abs_height;

            m_k_index_map[lev]->setVal(lk);
            m_ref_height[lev]->setVal(ref_above_wall);
        }
    } else if (k_input) {
        const int dom_lo = m_geom[lev].Domain().smallEnd(dir);
        const int dom_hi = m_geom[lev].Domain().bigEnd(dir);
        const int ncell  = m_geom[lev].Domain().length(dir);

        const int wall_gap_cells = zlo
            ? m_user_k_list[lev] - dom_lo
            : m_user_k_list[lev];
        if (zlo) {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                m_user_k_list[lev] >= dom_lo && m_user_k_list[lev] <= dom_hi,
                "SIMILARITY zlo reference index must lie inside the domain!");
        } else {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                wall_gap_cells >= 0 && wall_gap_cells < ncell,
                "SIMILARITY wall-relative reference offset must lie inside the domain!");
        }
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(wall_gap_cells >= m_radius,
                                  "K index must be larger than averaging radius!");
        const int ref_k_index = zlo
            ? m_user_k_list[lev]
            : (is_lower_face ? dom_lo + wall_gap_cells : dom_hi - wall_gap_cells);
        m_k_index_map[lev]->setVal(ref_k_index);

        if (dir == 2) {
            const int domain_lower0 = m_geom[0].Domain().smallEnd(2);
            const int domain_upper0 = m_geom[0].Domain().bigEnd(2);
            const int wall_gap_cells0 = zlo ? m_user_k_list[0] - domain_lower0 : m_user_k_list[0];
            const int ref_k_index0 = zlo ? m_user_k_list[0] : domain_upper0 - wall_gap_cells0;
            const int k0 = ref_k_index0 - domain_lower0;
            AMREX_ALWAYS_ASSERT(wall_gap_cells0 >= m_radius);

            if (stretched) {
                const auto& zlev_vec = physical_z_levels[0];
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                    k0 >= 0 && k0 < m_geom[0].Domain().length(2),
                    "SIMILARITY reference index must lie inside the stretched domain!");
                const Real center_z0 = cell_mid_altitude(zlev_vec, k0);
                m_ref_height[lev]->setVal(zlo ? center_z0 : column_extent(zlev_vec) - center_z0);
            } else {
                const Real dz0 = m_geom[0].CellSize(2);
                const Real lower_z0 = m_geom[0].ProbLo(2);
                const Real upper_z0 = m_geom[0].ProbHi(2);
                const Real ref_abs_height = is_lower_face
                    ? lower_z0 + (static_cast<Real>(wall_gap_cells0) + half_value) * dz0
                    : upper_z0 - (static_cast<Real>(wall_gap_cells0) + half_value) * dz0;
                m_ref_height[lev]->setVal(is_lower_face ? ref_abs_height - lower_z0 : upper_z0 - ref_abs_height);
            }
        } else {
            const Real m_dz = m_geom[lev].CellSize(dir);
            const Real lower_z = m_geom[lev].ProbLo(dir);
            const Real upper_z = m_geom[lev].ProbHi(dir);
            const Real ref_abs_height = is_lower_face
                ? lower_z + (static_cast<Real>(wall_gap_cells) + half_value) * m_dz
                : upper_z - (static_cast<Real>(wall_gap_cells) + half_value) * m_dz;

            m_ref_height[lev]->setVal(is_lower_face ? ref_abs_height - lower_z : upper_z - ref_abs_height);
        }
    }
}

void
SurfaceRefAverager::check_lateral_footprint (const int& lev)
{
    const int dir = m_face.coordDir();
    if (dir == 2 || m_interp || m_use_normal_vec || !m_k_index_map[lev]) { return; }

    const MultiFab& source = *m_input_fields[lev][3];
    const int boundary_plane_index = m_face.isLow()
        ? m_geom[lev].Domain().smallEnd(dir)
        : m_geom[lev].Domain().bigEnd(dir);
    const int reference = m_k_index_map[lev]->min(0);

    for (MFIter mfi(source, false); mfi.isValid(); ++mfi) {
        const Box& interior_box = mfi.validbox();
        const bool face_owned_here = m_face.isLow()
            ? interior_box.smallEnd(dir) == boundary_plane_index
            : interior_box.bigEnd(dir) == boundary_plane_index;
        if (!face_owned_here) { continue; }

        Box required = interior_box;
        required.setSmall(dir, reference - m_radius);
        required.setBig(dir, reference + m_radius);
        required.growHi(0, 1);
        required.growHi(1, 1);
        required.growHi(2, 1);

        Box available = interior_box;
        available.grow(source.nGrowVect());
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            available.contains(required),
            "SIMILARITY lateral reference plus averaging radius is outside the face-owned FAB.");
    }
}

void
SurfaceRefAverager::set_z_coords_EB (const int& lev)
{
    Real ref_height_input = ref_height_unset;
    ParmParse pp(m_param_prefix);
    pp.queryAdd("most.ref_height",ref_height_input);
    bool height_given = (ref_height_input > Real(0));

    if (height_given) {
        m_ref_height[lev]->setVal( ref_height_input );
    } else {
        Real m_dz  = m_geom[0].CellSize(2);
        ref_height_input = half_value * m_dz;
        m_ref_height[lev]->setVal( ref_height_input );
        Print() << "Reference height for SIMILARITY set to " << ref_height_input << std::endl;
    }
}

void
SurfaceRefAverager::set_k_index_map_T (const int& lev)
{
    if (m_face.coordDir() != 2) {
        set_k_index_map_N(lev);
        return;
    }

    ParmParse pp(m_param_prefix);
    Real ref_height_input = ref_height_unset;
    pp.queryAdd("most.ref_height",ref_height_input);
    const bool zref_user_given = (ref_height_input > Real(0));
    auto k_input = pp.queryarr("most.k_arr_in",m_user_k_list);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!(zref_user_given && k_input),
                                     "Specify sim.most.ref_height or sim.most.k_arr_in for SIMILARITY, not both");

    const bool height_given = zref_user_given || !k_input;
    if (!zref_user_given && !k_input) {
        Print() << "sim.most.ref_height not set: the SIMILARITY reference is the center of the first cell above the surface"
                << std::endl;
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_radius == 0,
            "sim.most.radius > 0 needs sim.most.ref_height placing the reference at least radius cells "
            "above the surface; without it the reference is the first cell");
    }

    Real zref_dist   = ref_height_input;
    Real stencil_radius = static_cast<Real>(m_radius);
    const bool zref_user_flag = zref_user_given;
    const bool is_lower_face = m_face.isLow();
    const int ng = m_k_index_map[lev]->nGrow() - 1;

    const IntVect ghost_index = max(get_fill_ghosts(lev), IntVect(ng,ng,0));

    if (height_given) {
        const Box domain = m_geom[lev].Domain();
        const int zlo = domain.smallEnd(2);
        const int zhi = domain.bigEnd(2);
        const int upper_node = zhi + 1;

        for (MFIter mfi(*m_input_fields[lev][3], TileXYOnly()); mfi.isValid(); ++mfi) {
            Box node_box = mfi.tilebox(IntVect(1,1,0),ghost_index);
            const Box vbx = mfi.validbox();

            if (is_lower_face) {
                if (vbx.smallEnd(2) != zlo) { continue; }
                node_box.makeSlab(2,zlo);
            } else {
                if (vbx.bigEnd(2) != zhi) { continue; }
                node_box.makeSlab(2,zhi);
            }

            const Box& z_nodal_box = m_height_nodes[lev]->fabbox(mfi.index());
            if (!is_lower_face) {
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                    z_nodal_box.bigEnd(2) >= upper_node,
                    "Terrain FAB does not contain the top nodal plane.");
            }
            const int search_end_cell = is_lower_face
                ? min(zhi, z_nodal_box.bigEnd(2) - 1)
                : max(zlo, z_nodal_box.smallEnd(2));
            const int search_start_cell = is_lower_face ? zlo : zhi;
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                (is_lower_face && search_end_cell >= search_start_cell) ||
                (!is_lower_face && search_end_cell <= search_start_cell),
                "Terrain FAB does not contain a complete search interval.");
            const auto z_nodal_arr = m_height_nodes[lev]->const_array(mfi);
            auto k_index_arr = m_k_index_map[lev]->array(mfi);
            auto ref_dist_arr = m_ref_height[lev]->array(mfi);
            auto height_at = [=] AMREX_GPU_DEVICE (int i, int j, int node_plane) noexcept -> Real
            {
                return fourth * ( z_nodal_arr(i  ,j  ,node_plane) + z_nodal_arr(i+1,j  ,node_plane)
                                + z_nodal_arr(i  ,j+1,node_plane) + z_nodal_arr(i+1,j+1,node_plane) );
            };

            ParallelFor(node_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                const int boundary_node = is_lower_face ? zlo : upper_node;
                const Real z_face = height_at(i, j, boundary_node);
                const Real z_query = z_face + (is_lower_face ? zref_dist : -zref_dist);
                const int start_cell = is_lower_face ? zlo : zhi;
                const int cell_stride = is_lower_face ? 1 : -1;
                k_index_arr(i,j,k) = start_cell;

                if (!zref_user_flag) {
                    ref_dist_arr(i,j,k) = half_value * (height_at(i, j, start_cell + 1) - height_at(i, j, start_cell));
                    return;
                }

                bool found = false;
                for (int cell = start_cell; ; cell += cell_stride) {
                    const Real lower_height = height_at(i, j, cell);
                    const Real upper_height = height_at(i, j, cell + 1);
                    const bool inside_cell = (z_query >= lower_height && z_query <= upper_height);
                    if (inside_cell) {
                        const int wall_gap_cells = is_lower_face ? cell - zlo : zhi - cell;
                        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(wall_gap_cells >= stencil_radius,
                                                         "K index must be larger than averaging radius!");
                        k_index_arr(i,j,k) = cell;
                        const Real cell_height = half_value * (upper_height + lower_height);
                        ref_dist_arr(i,j,k) = is_lower_face ? cell_height - z_face : z_face - cell_height;
                        found = true;
                        break;
                    }
                    if (cell == search_end_cell) { break; }
                }

                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(found,
                                                 "ref_height not found with terrain!");
            });
        }

        const Periodicity period = tangent_periodicity(m_geom[lev], 2);
        m_k_index_map[lev]->FillBoundary(m_k_index_map[lev]->nGrowVect(), period);
        fill_zref_plane(lev);

    } else if (k_input) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(false, "Specified k-indx with terrain not implemented!");
    }
}


void
SurfaceRefAverager::set_normal_map_T (const int& lev)
{
    auto& fields = m_input_fields[lev];

    int cc_field_slot = 3;

    ParmParse pp(m_param_prefix);
    Real ref_height_input = ref_height_unset;
    pp.queryAdd("most.ref_height",ref_height_input);
    const bool zref_user_given = (ref_height_input > Real(0));
    if (!zref_user_given) {
        Print() << "sim.most.ref_height not set: the SIMILARITY reference is the center of the first cell above the surface"
                << std::endl;
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_radius == 0,
            "sim.most.radius > 0 needs sim.most.ref_height placing the reference at least radius cells "
            "above the surface; without it the reference is the first cell");
    }

    AMREX_ALWAYS_ASSERT(m_face.coordDir() == 2);
    int klo = m_geom[lev].Domain().smallEnd(2);

    Real zref_dist   = ref_height_input;
    Real stencil_radius = static_cast<Real>(m_radius);
    const bool zref_user_flag = zref_user_given;

    const auto dxInv  = m_geom[lev].InvCellSizeArray();

    const IntVect ghost_index = max(get_fill_ghosts(lev), IntVect(1,1,0));

    for (MFIter mfi(*fields[cc_field_slot], TileXYOnly()); mfi.isValid(); ++mfi) {
        Box node_box  = mfi.tilebox(IntVect(1,1,0),IntVect(1,1,0));
        const Box vbx = mfi.validbox();
        node_box = mfi.tilebox(IntVect(1,1,0),ghost_index);

        if (vbx.smallEnd(2) != klo) { continue; }

        int kmax = node_box.bigEnd(2);

        node_box.makeSlab(2,klo);

        const auto z_nodal_arr = m_height_nodes[lev]->const_array(mfi);
        auto i_index_arr = m_i_index_map[lev]->array(mfi);
        auto j_index_arr = m_j_index_map[lev]->array(mfi);
        auto k_index_arr = m_k_index_map[lev]->array(mfi);
        auto ref_dist_arr = m_ref_height[lev]->array(mfi);

        const bool has_mapfac = !m_mapfac[lev].empty();
        Array4<const Real> mf_scale_x, mf_scale_y;
        if (has_mapfac) {
            mf_scale_x = m_mapfac[lev][MapFactorField::m_x]->const_array(mfi);
            mf_scale_y = m_mapfac[lev][MapFactorField::m_y]->const_array(mfi);
        }

        const auto zphys_lower = lbound(z_nodal_arr), zphys_upper = ubound(z_nodal_arr);
        const auto cc_lower = lbound(fields[cc_field_slot]->const_array(mfi));
        const auto cc_upper = ubound(fields[cc_field_slot]->const_array(mfi));
        const int i_new_lower = amrex::max(zphys_lower.x, cc_lower.x), i_new_upper = amrex::min(zphys_upper.x - 1, cc_upper.x);
        const int j_new_lower = amrex::max(zphys_lower.y, cc_lower.y), j_new_upper = amrex::min(zphys_upper.y - 1, cc_upper.y);

        ParallelFor(node_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            Real z_lower_face  = fourth * ( z_nodal_arr(i  ,j  ,k) + z_nodal_arr(i+1,j  ,k)
                                          + z_nodal_arr(i  ,j+1,k) + z_nodal_arr(i+1,j+1,k) );
            Real z_top_face_val  = fourth * ( z_nodal_arr(i  ,j  ,k+1) + z_nodal_arr(i+1,j  ,k+1)
                                          + z_nodal_arr(i  ,j+1,k+1) + z_nodal_arr(i+1,j+1,k+1) );

            if (!zref_user_flag) {
                i_index_arr(i,j,0)    = i;
                j_index_arr(i,j,0)    = j;
                k_index_arr(i,j,0)    = klo;
                ref_dist_arr(i,j,0) = half_value * (z_top_face_val - z_lower_face);
                return;
            }

            Real mfx = one, mfy = one;
            if (has_mapfac) {
                const int im = amrex::Clamp(i, mf_scale_x.begin[0], mf_scale_x.end[0]-1);
                const int jm = amrex::Clamp(j, mf_scale_x.begin[1], mf_scale_x.end[1]-1);
                mfx = mf_scale_x(im,jm,0);
                mfy = mf_scale_y(im,jm,0);
            }
            Real slope_x = mfx * Evaluate_Metric_xi_AtCellCenter (i,j,k,dxInv,z_nodal_arr);
            Real slope_y = mfy * Evaluate_Metric_eta_AtCellCenter(i,j,k,dxInv,z_nodal_arr);
            Real mag = std::sqrt(slope_x*slope_x + slope_y*slope_y + one);

            Real delta_x = -slope_x/mag  * zref_dist;
            Real delta_y = -slope_y/mag * zref_dist;
            Real delta_z = one/mag * zref_dist;

            int ghost_dist_i  = static_cast<int>(std::round(delta_x*mfx*dxInv[0]));
            int ghost_dist_j  = static_cast<int>(std::round(delta_y*mfy*dxInv[1]));
            int i_base    = amrex::Clamp(i + ghost_dist_i, i_new_lower, i_new_upper);
            int j_base    = amrex::Clamp(j + ghost_dist_j, j_new_lower, j_new_upper);
            i_index_arr(i,j,0) = i_base;
            j_index_arr(i,j,0) = j_base;

            Real z_query    = z_lower_face + delta_z;
            k_index_arr(i,j,0)     = klo;
            ref_dist_arr(i,j,0)  = half_value * (z_top_face_val - z_lower_face);
            for (int lk(klo); lk<=kmax; ++lk) {
                Real lower_height = fourth * ( z_nodal_arr(i_base,j_base  ,lk  ) + z_nodal_arr(i_base+1,j_base  ,lk  )
                                     + z_nodal_arr(i_base,j_base+1,lk  ) + z_nodal_arr(i_base+1,j_base+1,lk  ) );
                Real upper_height = fourth * ( z_nodal_arr(i_base,j_base  ,lk+1) + z_nodal_arr(i_base+1,j_base  ,lk+1)
                                     + z_nodal_arr(i_base,j_base+1,lk+1) + z_nodal_arr(i_base+1,j_base+1,lk+1) );
                if (z_within_cell(z_query, lower_height, upper_height)) {
                    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(lk >= stencil_radius,
                                                     "K index must be larger than averaging radius!");
                    amrex::ignore_unused(stencil_radius);
                    k_index_arr(i,j,0) = lk;
                    ref_dist_arr(i,j,0) = half_value * (upper_height + lower_height) - z_lower_face;
                    break;
                }
            }
        });
    }
    fill_zref_plane(lev);
}


void
SurfaceRefAverager::set_z_coords_T (const int& lev)
{
    AMREX_ALWAYS_ASSERT(m_face.coordDir() == 2);

    auto& fields = m_input_fields[lev];

    int cc_field_slot = 3;

    ParmParse pp(m_param_prefix);
    Real ref_height_input = ref_height_unset;
    pp.queryAdd("most.ref_height",ref_height_input);
    const bool zref_user_given = (ref_height_input > Real(0));
    if (!zref_user_given) {
        Print() << "sim.most.ref_height not set: the SIMILARITY reference is the center of the first cell above the surface"
                << std::endl;
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_radius == 0,
            "sim.most.radius > 0 needs sim.most.ref_height placing the reference at least radius cells "
            "above the surface; without it the reference is the first cell");
    }
    int klo = m_geom[lev].Domain().smallEnd(2);

    Real zref_dist = ref_height_input;
    const bool zref_user_flag = zref_user_given;
    const auto plo = m_geom[lev].ProbLoArray();

    const auto dx = m_geom[lev].CellSizeArray();
    const int position_ghost_min = (m_radius > 1) ? m_radius : 1;

    const IntVect ghost_pos = max(get_fill_ghosts(lev) + IntVect(m_radius,m_radius,0),
                               IntVect(position_ghost_min,position_ghost_min,0));

    for (MFIter mfi(*fields[cc_field_slot], TileXYOnly()); mfi.isValid(); ++mfi) {
        Box node_box = mfi.tilebox(IntVect(1,1,0),ghost_pos);
        Box vbx  = mfi.validbox();

        if (vbx.smallEnd(2) != klo) { continue; }

        node_box.makeSlab(2,klo);

        const auto z_nodal_arr = m_height_nodes[lev]->const_array(mfi);
        auto x_coord_arr = m_x_coords[lev]->array(mfi);
        auto y_coord_arr = m_y_coords[lev]->array(mfi);
        auto z_coord_arr = m_z_coords[lev]->array(mfi);
        auto ref_dist_arr  = m_ref_height[lev]->array(mfi);
        ParallelFor(node_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            x_coord_arr(i,j,k) = plo[0] + ((Real) i + half_value) * dx[0];
            y_coord_arr(i,j,k) = plo[1] + ((Real) j + half_value) * dx[1];
            Real z_lower_face  = fourth * ( z_nodal_arr(i  ,j  ,k  ) + z_nodal_arr(i+1,j  ,k  )
                                        + z_nodal_arr(i  ,j+1,k  ) + z_nodal_arr(i+1,j+1,k  ) );
            Real z_top_face_val  = fourth * ( z_nodal_arr(i  ,j  ,k+1) + z_nodal_arr(i+1,j  ,k+1)
                                        + z_nodal_arr(i  ,j+1,k+1) + z_nodal_arr(i+1,j+1,k+1) );
            const Real zq = zref_user_flag ? zref_dist : half_value * (z_top_face_val - z_lower_face);
            ref_dist_arr(i,j,k)  = zq;
            z_coord_arr(i,j,k) = z_lower_face + zq;
        });
    }
    fill_zref_plane(lev);
}


void
SurfaceRefAverager::set_normal_coords_T (const int& lev)
{
    AMREX_ALWAYS_ASSERT(m_face.coordDir() == 2);

    auto& fields = m_input_fields[lev];

    int cc_field_slot = 3;

    ParmParse pp(m_param_prefix);
    Real ref_height_input = ref_height_unset;
    pp.queryAdd("most.ref_height",ref_height_input);
    const bool zref_user_given = (ref_height_input > Real(0));
    if (!zref_user_given) {
        Print() << "sim.most.ref_height not set: the SIMILARITY reference is the center of the first cell above the surface"
                << std::endl;
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_radius == 0,
            "sim.most.radius > 0 needs sim.most.ref_height placing the reference at least radius cells "
            "above the surface; without it the reference is the first cell");
    }
    int klo = m_geom[lev].Domain().smallEnd(2);

    Real zref_dist = ref_height_input;
    const bool zref_user_flag = zref_user_given;
    const auto plo = m_geom[lev].ProbLoArray();

    const auto dx = m_geom[lev].CellSizeArray();
    const auto dxInv  = m_geom[lev].InvCellSizeArray();
    const int position_ghost_min = (m_radius > 1) ? m_radius : 1;

    const IntVect ghost_pos = max(get_fill_ghosts(lev) + IntVect(m_radius,m_radius,0),
                               IntVect(position_ghost_min,position_ghost_min,0));

    for (MFIter mfi(*fields[cc_field_slot], TileXYOnly()); mfi.isValid(); ++mfi) {
        Box node_box = mfi.tilebox(IntVect(1,1,0),ghost_pos);
        Box vbx  = mfi.validbox();

        if (vbx.smallEnd(2) != klo) { continue; }

        node_box.makeSlab(2,klo);

        const auto bounds = compute_footprint(lev, mfi);

        const auto z_nodal_arr = m_height_nodes[lev]->const_array(mfi);
        auto x_coord_arr   = m_x_coords[lev]->array(mfi);
        auto y_coord_arr   = m_y_coords[lev]->array(mfi);
        auto z_coord_arr   = m_z_coords[lev]->array(mfi);
        auto ref_dist_arr    = m_ref_height[lev]->array(mfi);

        const bool has_mapfac = !m_mapfac[lev].empty();
        Array4<const Real> mf_scale_x, mf_scale_y;
        if (has_mapfac) {
            mf_scale_x = m_mapfac[lev][MapFactorField::m_x]->const_array(mfi);
            mf_scale_y = m_mapfac[lev][MapFactorField::m_y]->const_array(mfi);
        }

        ParallelFor(node_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            Real x0 = plo[0] + ((Real) i + half_value) * dx[0];
            Real y0 = plo[1] + ((Real) j + half_value) * dx[1];
            Real z_lower_face  = fourth * ( z_nodal_arr(i  ,j  ,k) + z_nodal_arr(i+1,j  ,k)
                                        + z_nodal_arr(i  ,j+1,k) + z_nodal_arr(i+1,j+1,k) );

            if (!zref_user_flag) {
                Real z_top_face_val = fourth * ( z_nodal_arr(i  ,j  ,k+1) + z_nodal_arr(i+1,j  ,k+1)
                                           + z_nodal_arr(i  ,j+1,k+1) + z_nodal_arr(i+1,j+1,k+1) );
                x_coord_arr(i,j,0) = x0;
                y_coord_arr(i,j,0) = y0;
                z_coord_arr(i,j,0) = half_value * (z_lower_face + z_top_face_val);
                ref_dist_arr(i,j,0)  = half_value * (z_top_face_val - z_lower_face);
                return;
            }

            Real mfx = one, mfy = one;
            if (has_mapfac) {
                const int im = amrex::Clamp(i, mf_scale_x.begin[0], mf_scale_x.end[0]-1);
                const int jm = amrex::Clamp(j, mf_scale_x.begin[1], mf_scale_x.end[1]-1);
                mfx = mf_scale_x(im,jm,0);
                mfy = mf_scale_y(im,jm,0);
            }
            Real slope_x = mfx * Evaluate_Metric_xi_AtCellCenter (i,j,k,dxInv,z_nodal_arr);
            Real slope_y = mfy * Evaluate_Metric_eta_AtCellCenter(i,j,k,dxInv,z_nodal_arr);
            Real imag = one / std::sqrt(slope_x*slope_x + slope_y*slope_y + one);

            Real delta_x = -slope_x * imag * zref_dist;
            Real delta_y = -slope_y * imag * zref_dist;
            Real delta_z =            imag * zref_dist;

            x_coord_arr(i,j,0) = x0 + mfx * delta_x;
            y_coord_arr(i,j,0) = y0 + mfy * delta_y;
            z_coord_arr(i,j,0) = z_lower_face + delta_z;

            bounds.clamp_point_inside(i, j, x_coord_arr(i,j,0), y_coord_arr(i,j,0), plo, dxInv);

            int i_base = (int) ((x_coord_arr(i,j,0) - plo[0]) / dx[0] - half_value);
            int j_base = (int) ((y_coord_arr(i,j,0) - plo[1]) / dx[1] - half_value);
            Real z_new_lower_face = fourth * ( z_nodal_arr(i_base,j_base  ,k) + z_nodal_arr(i_base+1,j_base  ,k)
                                           + z_nodal_arr(i_base,j_base+1,k) + z_nodal_arr(i_base+1,j_base+1,k) );
            if (z_coord_arr(i,j,0) < z_new_lower_face) {
                z_coord_arr(i,j,0) = z_new_lower_face + delta_z;
            }

            ref_dist_arr(i,j,0) = delta_z;
        });
    }
    fill_zref_plane(lev);
}


void
SurfaceRefAverager::do_plane_averages (const int& lev)
{
    if (m_use_frame) set_frame_fields(lev);

    switch(m_mean_policy) {
    case 0:
        compute_plane_means(lev);
        break;
    case 1:
        compute_region_means(lev);
        break;
    case 2:
        compute_eb_means(lev);
        break;
    default:
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(false, "Unknown policy for SurfaceRefAverager!");
    }

    if (m_time_mean_on) m_time_mean_init[lev] = 1;
}


void
SurfaceRefAverager::compute_plane_means (const int& lev)
{
    auto& fields      = m_input_fields[lev];
    auto& rotated_fields  = m_frame_fields[lev];
    auto& averages    = m_mean_fields[lev];
    const auto & geom = m_geom[lev];

    auto& z_phys_mf   = m_height_nodes[lev];
    auto& x_coord_mf    = m_x_coords[lev];
    auto& y_coord_mf    = m_y_coords[lev];
    auto& z_coord_mf    = m_z_coords[lev];

    auto& i_index_mf   = m_i_index_map[lev];
    auto& j_index_mf   = m_j_index_map[lev];
    auto& k_index_mf   = m_k_index_map[lev];

    auto& plane_cell_count   = m_plane_cell_count[lev];
    auto& plane_avg_vals = m_plane_mean[lev];

    Real avg_weight_new, avg_weight_old;
    if (m_time_mean_on && m_time_mean_init[lev]) {
        avg_weight_new = m_blend_new;
        avg_weight_old = m_blend_old;
    } else {
        avg_weight_new = one;
        avg_weight_old = zero;
    }


    Gpu::DeviceVector<Real> plane_mean_vals(plane_avg_vals.size(), zero);
    Real* plane_accum_ptr = plane_mean_vals.data();

    Vector<Real> denom(plane_avg_vals.size(),zero);
    Vector<Real> weighted_old(plane_avg_vals.size(),zero);

    Box domain = geom.Domain();

    Array<int,AMREX_SPACEDIM> is_per = {0,0,0};
    for (int idim(0); idim < AMREX_SPACEDIM; ++idim) {
        if (geom.isPeriodic(idim)) is_per[idim] = 1;
    }

    const int dir = m_face.coordDir();
    const bool terrain_conforming =
        (m_terrain_kind == TerrainKind::StaticConforming) ||
        (m_terrain_kind == TerrainKind::DeformingMesh);
    const bool spatial_lookup =
        m_use_normal_vec || (dir == 2 && terrain_conforming);
    if (!spatial_lookup) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            m_k_index_map[lev] != nullptr,
            "Plane averaging requires a reference-index field.");
    }
    const int normal_ref_index = spatial_lookup ? 0 : m_k_index_map[lev]->min(0);
    for (int imf(0); imf < 5; ++imf) {

        int sm_index = 0;
        if (m_face.isLow()) {
            sm_index = m_geom[lev].Domain().smallEnd(dir);
        } else {
            sm_index = m_geom[lev].Domain().bigEnd(dir);
            if (imf < 3 && imf == dir) {
                sm_index += 1;
            }
        }

        const int normal_face_shift =
            (!m_face.isLow() && imf < 3 && imf == dir) ? 1 : 0;

        if (!fields[imf]) continue;

        denom[imf]   = one / (Real)plane_cell_count[imf];
        weighted_old[imf] = plane_avg_vals[imf]*avg_weight_old;

        for (MFIter mfi(*fields[imf]); mfi.isValid(); ++mfi) {
            Box vbx = mfi.validbox();
            Box pbx = mfi.tilebox();

            if (spatial_lookup) {
                if (m_face.isLow()) {
                    if (vbx.smallEnd(dir) != sm_index ||
                        pbx.smallEnd(dir) != sm_index) {
                        continue;
                    }
                } else {
                    if (vbx.bigEnd(dir) != sm_index ||
                        pbx.bigEnd(dir) != sm_index) {
                        continue;
                    }
                }
            } else {
                Box reference_slab = pbx;
                reference_slab.setRange(dir, normal_ref_index);
                if (!pbx.contains(reference_slab)) {
                    continue;
                }
            }

            pbx.setRange(dir, spatial_lookup ? sm_index : normal_ref_index);

            IndexType ixt = averages[imf]->boxArray().ixType();
            for (int idim(0); idim < AMREX_SPACEDIM; ++idim) {
                if (idim != dir && ixt.nodeCentered(idim) &&
                    pbx.bigEnd(idim) == vbx.bigEnd(idim)) {
                    int dom_hi = domain.bigEnd(idim) + 1;
                    if (pbx.bigEnd(idim) < dom_hi || is_per[idim]) {
                        pbx.growHi(idim,-1);
                    }
                }
            }

            auto src_field_arr = (m_use_frame && imf != 2) ? rotated_fields[imf]->const_array(mfi) :
                                                       fields[imf]->const_array(mfi);

            if (m_interp) {
                const auto plo   = geom.ProbLoArray();
                const auto dxInv = geom.InvCellSizeArray();
                const auto z_nodal_arr = z_phys_mf->const_array(mfi);
                auto x_coord_arr = x_coord_mf->array(mfi);
                auto y_coord_arr = y_coord_mf->array(mfi);
                auto z_coord_arr = z_coord_mf->array(mfi);
                ParallelFor(Gpu::KernelInfo().setReduction(true), pbx, [=]
                AMREX_GPU_DEVICE(int i, int j, int k, Gpu::Handler const& handler) noexcept
                {
                    Real interp{0};
                    trilinear_sample_T(x_coord_arr(i,j,k), y_coord_arr(i,j,k), z_coord_arr(i,j,k),
                                       &interp, src_field_arr, z_nodal_arr, plo, dxInv, 1);
                    Real val = interp;
                    Gpu::deviceReduceSum(&plane_accum_ptr[imf], val, handler);
                });
            } else {
                auto k_index_arr  = spatial_lookup
                    ? k_index_mf->const_array(mfi) : Array4<const int>{};
                auto j_index_arr  = j_index_mf ? j_index_mf->const_array(mfi) : Array4<const int> {};
                auto i_index_arr  = i_index_mf ? i_index_mf->const_array(mfi) : Array4<const int> {};
                const Box k_index_box = spatial_lookup
                    ? k_index_mf->fabbox(mfi.index()) : Box{};
                ParallelFor(Gpu::KernelInfo().setReduction(true), pbx, [=]
                AMREX_GPU_DEVICE(int i, int j, int k, Gpu::Handler const& handler) noexcept
                {
                    const int ki = spatial_lookup
                        ? max(k_index_box.smallEnd(0), min(k_index_box.bigEnd(0), i)) : i;
                    const int kj = spatial_lookup
                        ? max(k_index_box.smallEnd(1), min(k_index_box.bigEnd(1), j)) : j;
                    const int kk = spatial_lookup
                        ? max(k_index_box.smallEnd(2), min(k_index_box.bigEnd(2), k)) : k;
                    const int ref = (spatial_lookup
                        ? k_index_arr(ki,kj,kk) : normal_ref_index) + normal_face_shift;
                    int mi = i_index_arr ? i_index_arr(ki,kj,k) : i;
                    int mj = j_index_arr ? j_index_arr(ki,kj,k) : j;
                    int mk = k;
                    if (dir == 0) {
                        mi = ref;
                    } else if (dir == 1) {
                        mj = ref;
                    } else {
                        mk = ref;
                    }
                    Real val = src_field_arr(mi,mj,mk);
                    Gpu::deviceReduceSum(&plane_accum_ptr[imf], val, handler);
                });
            }
        }
    }

    if (fields[4])
    {
        int sm_index = 0;
        if (m_face.isLow()) {
            sm_index = m_geom[lev].Domain().smallEnd(dir);
        } else {
            sm_index = m_geom[lev].Domain().bigEnd(dir);
        }

        int mean_idx = 5;
        denom[mean_idx]   = one / (Real)plane_cell_count[mean_idx];
        weighted_old[mean_idx] = plane_avg_vals[mean_idx]*avg_weight_old;

        const auto plo   = m_geom[lev].ProbLoArray();
        const auto dxInv = m_geom[lev].InvCellSizeArray();
        for (MFIter mfi(*fields[4]); mfi.isValid(); ++mfi)
        {
            Box pbx = mfi.tilebox();
            const Box vbx = mfi.validbox();

            if (spatial_lookup) {
                if (m_face.isLow()) {
                    if (vbx.smallEnd(dir) != sm_index ||
                        pbx.smallEnd(dir) != sm_index) {
                        continue;
                    }
                } else {
                    if (vbx.bigEnd(dir) != sm_index ||
                        pbx.bigEnd(dir) != sm_index) {
                        continue;
                    }
                }
            } else {
                Box reference_slab = pbx;
                reference_slab.setRange(dir, normal_ref_index);
                if (!pbx.contains(reference_slab)) {
                    continue;
                }
            }

            pbx.setRange(dir, spatial_lookup ? sm_index : normal_ref_index);

            const Array4<Real const>& temp_mf_arr = fields[3]->const_array(mfi);
            const Array4<Real const>& vapor_mf_arr = (fields[4])? fields[4]->const_array(mfi) : Array4<const Real>{};
            const Array4<Real const>& rain_mf_arr = (fields[5])? fields[5]->const_array(mfi) : Array4<const Real>{};

            if (m_interp) {
                const auto z_nodal_arr = z_phys_mf->const_array(mfi);
                auto x_coord_arr = x_coord_mf->array(mfi);
                auto y_coord_arr = y_coord_mf->array(mfi);
                auto z_coord_arr = z_coord_mf->array(mfi);
                ParallelFor(Gpu::KernelInfo().setReduction(true), pbx, [=]
                AMREX_GPU_DEVICE(int i, int j, int k, Gpu::Handler const& handler) noexcept
                {
                    Real temp_interp{0};
                    Real vapor_interp{0};
                    trilinear_sample_T(x_coord_arr(i,j,k), y_coord_arr(i,j,k), z_coord_arr(i,j,k),
                                       &temp_interp, temp_mf_arr, z_nodal_arr, plo, dxInv, 1);
                    trilinear_sample_T(x_coord_arr(i,j,k), y_coord_arr(i,j,k), z_coord_arr(i,j,k),
                                       &vapor_interp, vapor_mf_arr, z_nodal_arr, plo, dxInv, 1);
                    Real virt_fac;
                    if (rain_mf_arr) {
                        Real rain_interp{0};
                        trilinear_sample_T(x_coord_arr(i,j,k), y_coord_arr(i,j,k), z_coord_arr(i,j,k),
                                           &rain_interp, rain_mf_arr, z_nodal_arr, plo, dxInv, 1);
                        virt_fac = one + virtual_temp_coef*vapor_interp - rain_interp;
                    } else {
                        virt_fac = one + virtual_temp_coef*vapor_interp;
                    }
                    const Real val = temp_interp * virt_fac;
                    Gpu::deviceReduceSum(&plane_accum_ptr[mean_idx], val, handler);
                });
            } else {
                auto k_index_arr = spatial_lookup
                    ? k_index_mf->const_array(mfi) : Array4<const int>{};
                auto j_index_arr = j_index_mf ? j_index_mf->const_array(mfi) : Array4<const int> {};
                auto i_index_arr = i_index_mf ? i_index_mf->const_array(mfi) : Array4<const int> {};
                const Box k_index_box = spatial_lookup
                    ? k_index_mf->fabbox(mfi.index()) : Box{};
                ParallelFor(Gpu::KernelInfo().setReduction(true), pbx, [=]
                AMREX_GPU_DEVICE(int i, int j, int k, Gpu::Handler const& handler) noexcept
                {
                    const int ki = spatial_lookup
                        ? max(k_index_box.smallEnd(0), min(k_index_box.bigEnd(0), i)) : i;
                    const int kj = spatial_lookup
                        ? max(k_index_box.smallEnd(1), min(k_index_box.bigEnd(1), j)) : j;
                    const int kk = spatial_lookup
                        ? max(k_index_box.smallEnd(2), min(k_index_box.bigEnd(2), k)) : k;
                    const int ref = spatial_lookup
                        ? k_index_arr(ki,kj,kk) : normal_ref_index;
                    int mi = i_index_arr ? i_index_arr(ki,kj,k) : i;
                    int mj = j_index_arr ? j_index_arr(ki,kj,k) : j;
                    int mk = k;
                    if (dir == 0) {
                        mi = ref;
                    } else if (dir == 1) {
                        mj = ref;
                    } else {
                        mk = ref;
                    }
                    Real virt_fac;
                    if (rain_mf_arr) {
                        virt_fac = one + virtual_temp_coef*vapor_mf_arr(mi,mj,mk) - rain_mf_arr(mi,mj,mk);
                    } else {
                        virt_fac = one + virtual_temp_coef*vapor_mf_arr(mi,mj,mk);
                    }
                    const Real val = temp_mf_arr(mi,mj,mk) * virt_fac;
                    Gpu::deviceReduceSum(&plane_accum_ptr[mean_idx], val, handler);
                });
            }
        }
    }
    else
    {
        int mean_idx    = m_num_means - 4;
        denom[mean_idx] = one / (Real)plane_cell_count[mean_idx];
        Gpu::copy(Gpu::deviceToDevice, plane_mean_vals.begin() + 3, plane_mean_vals.begin() + 4,
                  plane_mean_vals.begin() + mean_idx);
    }

    {
        int sm_index = 0;
        if (m_face.isLow()) {
            sm_index = m_geom[lev].Domain().smallEnd(dir);
        } else {
            sm_index = m_geom[lev].Domain().bigEnd(dir);
        }

        const int cc_field_slot  = 3;
        const int imf     = 0;
        const int mean_idx    = m_num_means - 3;
        const int xz_avg_slot = m_num_means - 2;
        const int yz_avg_slot = m_num_means - 1;
        denom[mean_idx]      = one / (Real)plane_cell_count[mean_idx];
        denom[xz_avg_slot]   = one / (Real)plane_cell_count[xz_avg_slot];
        denom[yz_avg_slot]   = one / (Real)plane_cell_count[yz_avg_slot];
        weighted_old[mean_idx]    = plane_avg_vals[mean_idx]*avg_weight_old;
        weighted_old[xz_avg_slot] = plane_avg_vals[xz_avg_slot]*avg_weight_old;
        weighted_old[yz_avg_slot] = plane_avg_vals[yz_avg_slot]*avg_weight_old;

        const Real Vsg = m_subgrid_vel[lev];
        const auto plo   = m_geom[lev].ProbLoArray();
        const auto dxInv = m_geom[lev].InvCellSizeArray();

        for (MFIter mfi(*fields[cc_field_slot]); mfi.isValid(); ++mfi)
        {
            Box pbx = mfi.tilebox();
            const Box vbx = mfi.validbox();

            if (spatial_lookup) {
                if (m_face.isLow()) {
                    if (vbx.smallEnd(dir) != sm_index ||
                        pbx.smallEnd(dir) != sm_index) {
                        continue;
                    }
                } else {
                    if (vbx.bigEnd(dir) != sm_index ||
                        pbx.bigEnd(dir) != sm_index) {
                        continue;
                    }
                }
            } else {
                Box reference_slab = pbx;
                reference_slab.setRange(dir, normal_ref_index);
                if (!pbx.contains(reference_slab)) {
                    continue;
                }
            }

            pbx.setRange(dir, spatial_lookup ? sm_index : normal_ref_index);

            auto x_vel_mf_arr = (m_use_frame) ? rotated_fields[imf  ]->const_array(mfi) :
                                             fields[imf  ]->const_array(mfi);
            auto y_vel_mf_arr = (m_use_frame) ? rotated_fields[imf+1]->const_array(mfi) :
                                             fields[imf+1]->const_array(mfi);
            auto z_vel_mf_arr = fields[imf+2]->const_array(mfi);

            if (m_interp) {
                const auto z_nodal_arr = z_phys_mf->const_array(mfi);
                auto x_coord_arr = x_coord_mf->array(mfi);
                auto y_coord_arr = y_coord_mf->array(mfi);
                auto z_coord_arr = z_coord_mf->array(mfi);
                ParallelFor(Gpu::KernelInfo().setReduction(true), pbx, [=]
                AMREX_GPU_DEVICE(int i, int j, int k, Gpu::Handler const& handler) noexcept
                {
                    Real x_vel_interp{0};
                    Real y_vel_interp{0};
                    trilinear_sample_T(x_coord_arr(i,j,k), y_coord_arr(i,j,k), z_coord_arr(i,j,k),
                                       &x_vel_interp, x_vel_mf_arr, z_nodal_arr, plo, dxInv, 1);
                    trilinear_sample_T(x_coord_arr(i,j,k), y_coord_arr(i,j,k), z_coord_arr(i,j,k),
                                       &y_vel_interp, y_vel_mf_arr, z_nodal_arr, plo, dxInv, 1);
                    const Real val = std::sqrt(x_vel_interp*x_vel_interp + y_vel_interp*y_vel_interp + Vsg*Vsg);
                    Gpu::deviceReduceSum(&plane_accum_ptr[mean_idx], val, handler);

                    if (dir < 2) {
                        Real z_vel_interp{0};
                        trilinear_sample_T(x_coord_arr(i,j,k), y_coord_arr(i,j,k), z_coord_arr(i,j,k),
                                            &z_vel_interp, z_vel_mf_arr, z_nodal_arr, plo, dxInv, 1);
                        const Real xz_speed = std::sqrt(x_vel_interp*x_vel_interp + z_vel_interp*z_vel_interp + Vsg*Vsg);
                        const Real yz_speed = std::sqrt(y_vel_interp*y_vel_interp + z_vel_interp*z_vel_interp + Vsg*Vsg);
                        Gpu::deviceReduceSum(&plane_accum_ptr[xz_avg_slot], xz_speed, handler);
                        Gpu::deviceReduceSum(&plane_accum_ptr[yz_avg_slot], yz_speed, handler);
                    }
                });
            } else {
                auto k_index_arr = spatial_lookup
                    ? k_index_mf->const_array(mfi) : Array4<const int>{};
                auto j_index_arr = j_index_mf ? j_index_mf->const_array(mfi) : Array4<const int> {};
                auto i_index_arr = i_index_mf ? i_index_mf->const_array(mfi) : Array4<const int> {};
                const Box k_index_box = spatial_lookup
                    ? k_index_mf->fabbox(mfi.index()) : Box{};
                ParallelFor(Gpu::KernelInfo().setReduction(true), pbx, [=]
                AMREX_GPU_DEVICE(int i, int j, int k, Gpu::Handler const& handler) noexcept
                {
                    const int ki = spatial_lookup
                        ? max(k_index_box.smallEnd(0), min(k_index_box.bigEnd(0), i)) : i;
                    const int kj = spatial_lookup
                        ? max(k_index_box.smallEnd(1), min(k_index_box.bigEnd(1), j)) : j;
                    const int kk = spatial_lookup
                        ? max(k_index_box.smallEnd(2), min(k_index_box.bigEnd(2), k)) : k;
                    const int ref = spatial_lookup
                        ? k_index_arr(ki,kj,kk) : normal_ref_index;
                    int mi = i_index_arr ? i_index_arr(ki,kj,k) : i;
                    int mj = j_index_arr ? j_index_arr(ki,kj,k) : j;
                    int mk = k;
                    if (dir == 0) {
                        mi = ref;
                    } else if (dir == 1) {
                        mj = ref;
                    } else {
                        mk = ref;
                    }
                    const Real x_vel_val = half_value * (x_vel_mf_arr(mi,mj,mk) + x_vel_mf_arr(mi+1,mj  ,mk));
                    const Real y_vel_val = half_value * (y_vel_mf_arr(mi,mj,mk) + y_vel_mf_arr(mi  ,mj+1,mk));
                    const Real val = std::sqrt(x_vel_val*x_vel_val + y_vel_val*y_vel_val + Vsg*Vsg);
                    Gpu::deviceReduceSum(&plane_accum_ptr[mean_idx], val, handler);

                     if (dir < 2) {
                        const Real z_vel_val = half_value * (z_vel_mf_arr(mi,mj,mk) + z_vel_mf_arr(mi,mj,mk+1));
                        const Real xz_speed = std::sqrt(x_vel_val*x_vel_val + z_vel_val*z_vel_val + Vsg*Vsg);
                        const Real yz_speed = std::sqrt(y_vel_val*y_vel_val + z_vel_val*z_vel_val + Vsg*Vsg);
                        Gpu::deviceReduceSum(&plane_accum_ptr[xz_avg_slot], xz_speed, handler);
                        Gpu::deviceReduceSum(&plane_accum_ptr[yz_avg_slot], yz_speed, handler);
                    }
                });
            }
        }
    }

    Gpu::copy(Gpu::deviceToHost, plane_mean_vals.begin(), plane_mean_vals.end(), plane_avg_vals.begin());
    ParallelDescriptor::ReduceRealSum(plane_avg_vals.data(), static_cast<int>(plane_avg_vals.size()));

    for (int mean_idx(0); mean_idx < m_num_means; ++mean_idx){
        plane_avg_vals[mean_idx] *= denom[mean_idx]*avg_weight_new;
        plane_avg_vals[mean_idx] += weighted_old[mean_idx];
        averages[mean_idx]->setVal(plane_avg_vals[mean_idx]);
    }
}


void
SurfaceRefAverager::extrapolate_ghost_zone (const int& lev,
                                 const int& mean_idx,
                                 const IntVect& ghost_fill)
{
    auto& averages = m_mean_fields[lev];


    IntVect ng = averages[mean_idx]->nGrowVect();
    ng[m_face.coordDir()] = 0;

    if (ng.allLE(ghost_fill)) { return; }

    IntVect ghost_compute_width = ghost_fill;
    ghost_compute_width[m_face.coordDir()] = 0;

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(*averages[mean_idx], false); mfi.isValid(); ++mfi) {
        const Box avg_box = averages[mean_idx]->fabbox(mfi.index());
        Box padded_avg_box = averages[mean_idx]->boxArray()[mfi.index()];
        padded_avg_box.grow(ng);
        padded_avg_box &= avg_box;

        Box cbx = averages[mean_idx]->boxArray()[mfi.index()];
        cbx.grow(ghost_compute_width);
        cbx &= avg_box;

        if (cbx.contains(padded_avg_box)) { continue; }

        auto avg_field_arr = averages[mean_idx]->array(mfi);

        int i_lower = cbx.smallEnd(0); int i_upper = cbx.bigEnd(0);
        int j_lower = cbx.smallEnd(1); int j_upper = cbx.bigEnd(1);
        int zbox_lo = cbx.smallEnd(2); int zbox_hi = cbx.bigEnd(2);
        ParallelFor(padded_avg_box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            int li, lj, lk;
            li = i  < i_lower ? i_lower : i;
            li = li > i_upper ? i_upper : li;
            lj = j  < j_lower ? j_lower : j;
            lj = lj > j_upper ? j_upper : lj;
            lk = k < zbox_lo ? zbox_lo : k;
            lk = lk > zbox_hi ? zbox_hi : lk;

            avg_field_arr(i,j,k) = avg_field_arr(li,lj,lk);
        });
    }
}

void
SurfaceRefAverager::fill_plane_edges (const int& lev, MultiFab& mf)
{
    const int dir = m_face.coordDir();
    const Periodicity period = tangent_periodicity(m_geom[lev], dir);

    if (m_terrain_kind == TerrainKind::EB) {
        mf.FillBoundary(mf.nGrowVect(), period);
    } else {
        m_plane_edges[lev].fill(mf, period);
    }
}

void
SurfaceRefAverager::fill_zref_plane (const int& lev)
{
    fill_plane_edges(lev, *m_ref_height[lev]);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_ref_height[lev]->min(0) > zero,
                                     "SurfaceRefAverager: a column has no reference height");
}

void
SurfaceRefAverager::compute_region_means (const int& lev)
{
    auto& fields      = m_input_fields[lev];
    auto& rotated_fields  = m_frame_fields[lev];
    auto& averages    = m_mean_fields[lev];
    const auto & geom = m_geom[lev];

    auto& z_phys_mf   = m_height_nodes[lev];
    auto& x_coord_mf    = m_x_coords[lev];
    auto& y_coord_mf    = m_y_coords[lev];
    auto& z_coord_mf    = m_z_coords[lev];

    auto& i_index_mf   = m_i_index_map[lev];
    auto& j_index_mf   = m_j_index_map[lev];
    auto& k_index_mf   = m_k_index_map[lev];

    const int dir = m_face.coordDir();
    const bool terrain_conforming =
        (m_terrain_kind == TerrainKind::StaticConforming) ||
        (m_terrain_kind == TerrainKind::DeformingMesh);
    const bool spatial_lookup =
        m_use_normal_vec || (dir == 2 && terrain_conforming);
    if (!spatial_lookup) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            m_k_index_map[lev] != nullptr,
            "Region averaging requires a reference-index field.");
    }
    const int normal_ref_index = spatial_lookup ? 0 : m_k_index_map[lev]->min(0);

    Real avg_weight_new, avg_weight_old;
    if (m_time_mean_on && m_time_mean_init[lev]) {
        avg_weight_new = m_blend_new;
        avg_weight_old = m_blend_old;
    } else {
        avg_weight_new = one;
        avg_weight_old = zero;
    }

    const Real denom = one / (Real) m_region_cell_count;

    int stencil_radius = m_radius;

    const IntVect ghost_fill = get_fill_ghosts(lev);

    for (int imf(0); imf < 5; ++imf) {

        int sm_index = 0;
        if (m_face.isLow()) {
            sm_index = m_geom[lev].Domain().smallEnd(dir);
        } else {
            sm_index = m_geom[lev].Domain().bigEnd(dir);
            if (imf < 3 && imf == dir) {
                sm_index += 1;
            }
        }

        const int normal_face_shift =
            (!m_face.isLow() && imf < 3 && imf == dir) ? 1 : 0;

        if (!fields[imf]) continue;

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(*fields[imf], TileXYOnly()); mfi.isValid(); ++mfi) {
            Box pbx = mfi.growntilebox(ghost_fill);

            if (m_face.isLow()) {
                if (mfi.validbox().smallEnd(dir) != sm_index ||
                    pbx.smallEnd(dir) != sm_index) {
                    continue;
                }
            } else {
                if (mfi.validbox().bigEnd(dir) != sm_index ||
                    pbx.bigEnd(dir) != sm_index) {
                    continue;
                }
            }

            pbx.setSmall(dir, sm_index); pbx.setBig(dir, sm_index);

            auto src_field_arr = (m_use_frame && imf != 2) ? rotated_fields[imf]->const_array(mfi) :
                                                       fields[imf]->const_array(mfi);
            auto avg_field_arr = averages[imf]->array(mfi);

            if (m_interp) {
                const auto plo   = geom.ProbLoArray();
                const auto dx    = geom.CellSizeArray();
                const auto dxInv = geom.InvCellSizeArray();
                const auto z_nodal_arr = z_phys_mf->const_array(mfi);
                auto x_coord_arr = x_coord_mf->array(mfi);
                auto y_coord_arr = y_coord_mf->array(mfi);
                auto z_coord_arr = z_coord_mf->array(mfi);
                ParallelFor(pbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                {
                    avg_field_arr(i,j,k) *= avg_weight_old;

                    Real metric_zeta = Evaluate_Metric_zeta_AtCellCenter(i,j,k,dxInv,z_nodal_arr);
                    for (int lk(-stencil_radius); lk <= (stencil_radius); ++lk) {
                      for (int lj(-stencil_radius); lj <= (stencil_radius); ++lj) {
                        for (int li(-stencil_radius); li <= (stencil_radius); ++li) {
                            Real interp{0};
                            Real xp = x_coord_arr(i+li,j+lj,k);
                            Real yp = y_coord_arr(i+li,j+lj,k);
                            Real zp = z_coord_arr(i+li,j+lj,k) + metric_zeta*lk*dx[2];
                            trilinear_sample_T(xp, yp, zp, &interp, src_field_arr, z_nodal_arr, plo, dxInv, 1);
                            Real val = denom * interp * avg_weight_new;
                            avg_field_arr(i,j,k) += val;
                        }
                      }
                    }
                });
            } else {
                auto k_index_arr = spatial_lookup
                    ? k_index_mf->const_array(mfi) : Array4<const int>{};
                auto j_index_arr = j_index_mf ? j_index_mf->const_array(mfi) : Array4<const int> {};
                auto i_index_arr = i_index_mf ? i_index_mf->const_array(mfi) : Array4<const int> {};
                const Box k_index_box = spatial_lookup
                    ? k_index_mf->fabbox(mfi.index()) : Box{};
                ParallelFor(pbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                {
                    const int ki = spatial_lookup
                        ? max(k_index_box.smallEnd(0), min(k_index_box.bigEnd(0), i)) : i;
                    const int kj = spatial_lookup
                        ? max(k_index_box.smallEnd(1), min(k_index_box.bigEnd(1), j)) : j;
                    const int kk = spatial_lookup
                        ? max(k_index_box.smallEnd(2), min(k_index_box.bigEnd(2), k)) : k;
                    const int ref = (spatial_lookup
                        ? k_index_arr(ki,kj,kk) : normal_ref_index) + normal_face_shift;
                    int mi = i_index_arr ? i_index_arr(ki,kj,k) : i;
                    int mj = j_index_arr ? j_index_arr(ki,kj,k) : j;
                    int mk = k;
                    if (dir == 0) {
                        mi = ref;
                    } else if (dir == 1) {
                        mj = ref;
                    } else {
                        mk = ref;
                    }

                    avg_field_arr(i,j,k) *= avg_weight_old;
                    for (int lk(mk-stencil_radius); lk <= (mk+stencil_radius); ++lk) {
                      for (int lj(mj-stencil_radius); lj <= (mj+stencil_radius); ++lj) {
                        for (int li(mi-stencil_radius); li <= (mi+stencil_radius); ++li) {
                            Real val = denom * src_field_arr(li, lj, lk) * avg_weight_new;
                            avg_field_arr(i,j,k) += val;
                        }
                      }
                    }
                });
            }
        }

        extrapolate_ghost_zone(lev,imf,ghost_fill);

        fill_plane_edges(lev, *averages[imf]);
    }

    if (fields[4])
    {
        int sm_index = 0;
        if (m_face.isLow()) {
            sm_index = m_geom[lev].Domain().smallEnd(dir);
        } else {
            sm_index = m_geom[lev].Domain().bigEnd(dir);
        }

        int mean_idx = 5;

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(*fields[4], TileXYOnly()); mfi.isValid(); ++mfi) {
            Box pbx = mfi.growntilebox(ghost_fill);

            if (m_face.isLow()) {
                if (mfi.validbox().smallEnd(dir) != sm_index ||
                    pbx.smallEnd(dir) != sm_index) {
                    continue;
                }
            } else {
                if (mfi.validbox().bigEnd(dir) != sm_index ||
                    pbx.bigEnd(dir) != sm_index) {
                    continue;
                }
            }

            pbx.setSmall(dir, sm_index); pbx.setBig(dir, sm_index);

            const Array4<Real const>& temp_mf_arr = fields[3]->const_array(mfi);
            const Array4<Real const>& vapor_mf_arr = (fields[4])? fields[4]->const_array(mfi) : Array4<const Real>{};
            const Array4<Real const>& rain_mf_arr = (fields[5])? fields[5]->const_array(mfi) : Array4<const Real>{};
            auto avg_field_arr   = averages[mean_idx]->array(mfi);

            if (m_interp) {
                const auto plo   = geom.ProbLoArray();
                const auto dx    = geom.CellSizeArray();
                const auto dxInv = geom.InvCellSizeArray();
                const auto z_nodal_arr = z_phys_mf->const_array(mfi);
                auto x_coord_arr = x_coord_mf->array(mfi);
                auto y_coord_arr = y_coord_mf->array(mfi);
                auto z_coord_arr = z_coord_mf->array(mfi);
                ParallelFor(pbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                {
                    avg_field_arr(i,j,k) *= avg_weight_old;

                    Real metric_zeta = Evaluate_Metric_zeta_AtCellCenter(i,j,k,dxInv,z_nodal_arr);
                    for (int lk(-stencil_radius); lk <= (stencil_radius); ++lk) {
                      for (int lj(-stencil_radius); lj <= (stencil_radius); ++lj) {
                        for (int li(-stencil_radius); li <= (stencil_radius); ++li) {
                            Real temp_interp{0};
                            Real vapor_interp{0};
                            Real xp = x_coord_arr(i+li,j+lj,k);
                            Real yp = y_coord_arr(i+li,j+lj,k);
                            Real zp = z_coord_arr(i+li,j+lj,k) + metric_zeta*lk*dx[2];
                            trilinear_sample_T(xp, yp, zp, &temp_interp,  temp_mf_arr,  z_nodal_arr, plo, dxInv, 1);
                            trilinear_sample_T(xp, yp, zp, &vapor_interp, vapor_mf_arr, z_nodal_arr, plo, dxInv, 1);
                            Real virt_fac;
                            if (rain_mf_arr) {
                                Real rain_interp{0};
                                trilinear_sample_T(x_coord_arr(i,j,k), y_coord_arr(i,j,k), z_coord_arr(i,j,k),
                                                   &rain_interp, rain_mf_arr, z_nodal_arr, plo, dxInv, 1);
                                virt_fac = one + virtual_temp_coef*vapor_interp - rain_interp;
                            } else {
                                virt_fac = one + virtual_temp_coef*vapor_interp;
                            }
                            const Real mag = temp_interp * virt_fac;
                            const Real val = denom * mag * avg_weight_new;
                            avg_field_arr(i,j,k) += val;
                        }
                      }
                    }
                });
            } else {
                auto k_index_arr = spatial_lookup
                    ? k_index_mf->const_array(mfi) : Array4<const int>{};
                auto j_index_arr = j_index_mf ? j_index_mf->const_array(mfi) : Array4<const int> {};
                auto i_index_arr = i_index_mf ? i_index_mf->const_array(mfi) : Array4<const int> {};
                const Box k_index_box = spatial_lookup
                    ? k_index_mf->fabbox(mfi.index()) : Box{};
                ParallelFor(pbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                {
                    const int ki = spatial_lookup
                        ? max(k_index_box.smallEnd(0), min(k_index_box.bigEnd(0), i)) : i;
                    const int kj = spatial_lookup
                        ? max(k_index_box.smallEnd(1), min(k_index_box.bigEnd(1), j)) : j;
                    const int kk = spatial_lookup
                        ? max(k_index_box.smallEnd(2), min(k_index_box.bigEnd(2), k)) : k;
                    const int ref = spatial_lookup
                        ? k_index_arr(ki,kj,kk) : normal_ref_index;
                    int mi = i_index_arr ? i_index_arr(ki,kj,k) : i;
                    int mj = j_index_arr ? j_index_arr(ki,kj,k) : j;
                    int mk = k;
                    if (dir == 0) {
                        mi = ref;
                    } else if (dir == 1) {
                        mj = ref;
                    } else {
                        mk = ref;
                    }

                    avg_field_arr(i,j,k) *= avg_weight_old;
                    for (int lk(mk-stencil_radius); lk <= (mk+stencil_radius); ++lk) {
                      for (int lj(mj-stencil_radius); lj <= (mj+stencil_radius); ++lj) {
                        for (int li(mi-stencil_radius); li <= (mi+stencil_radius); ++li) {
                            Real virt_fac;
                            if (rain_mf_arr) {
                                virt_fac = one + virtual_temp_coef*vapor_mf_arr(li,lj,lk) - rain_mf_arr(li,lj,lk);
                            } else {
                                virt_fac = one + virtual_temp_coef*vapor_mf_arr(li,lj,lk);
                            }
                            const Real mag = temp_mf_arr(li,lj,lk) * virt_fac;
                            const Real val = denom * mag * avg_weight_new;
                            avg_field_arr(i,j,k) += val;
                        }
                      }
                    }
                });
            }
        }

        extrapolate_ghost_zone(lev,mean_idx,ghost_fill);

        fill_plane_edges(lev, *averages[mean_idx]);

    }
    else
    {
        int mean_idx   = m_num_means - 4;
        IntVect ng = averages[mean_idx]->nGrowVect();
        MultiFab::Copy(*(averages[mean_idx]),*(averages[3]),0,0,1,ng);
    }

    {
        int sm_index = 0;
        if (m_face.isLow()) {
            sm_index = m_geom[lev].Domain().smallEnd(dir);
        } else {
            sm_index = m_geom[lev].Domain().bigEnd(dir);
        }

        const int cc_field_slot  = 3;
        const int imf     = 0;
        const int mean_idx    = m_num_means - 3;
        const int xz_avg_slot = m_num_means - 2;
        const int yz_avg_slot = m_num_means - 1;

        const Real Vsg = m_subgrid_vel[lev];

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(*fields[cc_field_slot], TileXYOnly()); mfi.isValid(); ++mfi) {
            Box pbx = mfi.growntilebox(ghost_fill);

            if (m_face.isLow()) {
                if (mfi.validbox().smallEnd(dir) != sm_index ||
                    pbx.smallEnd(dir) != sm_index) {
                    continue;
                }
            } else {
                if (mfi.validbox().bigEnd(dir) != sm_index ||
                    pbx.bigEnd(dir) != sm_index) {
                    continue;
                }
            }

            pbx.setSmall(dir, sm_index); pbx.setBig(dir, sm_index);

            auto x_vel_mf_arr = (m_use_frame) ? rotated_fields[imf  ]->const_array(mfi) :
                                             fields[imf  ]->const_array(mfi);
            auto y_vel_mf_arr = (m_use_frame) ? rotated_fields[imf+1]->const_array(mfi) :
                                             fields[imf+1]->const_array(mfi);
            auto z_vel_mf_arr = fields[imf+2]->const_array(mfi);
            auto avg_field_arr      = averages[mean_idx]->array(mfi);
            auto xz_avg_arr   = averages[xz_avg_slot]->array(mfi);
            auto yz_avg_arr   = averages[yz_avg_slot]->array(mfi);


            if (m_interp) {
                const auto plo   = geom.ProbLoArray();
                const auto dx    = geom.CellSizeArray();
                const auto dxInv = geom.InvCellSizeArray();
                const auto z_nodal_arr = z_phys_mf->const_array(mfi);
                auto x_coord_arr = x_coord_mf->array(mfi);
                auto y_coord_arr = y_coord_mf->array(mfi);
                auto z_coord_arr = z_coord_mf->array(mfi);
                ParallelFor(pbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                {
                    avg_field_arr(i,j,k) *= avg_weight_old;

                    Real metric_zeta = Evaluate_Metric_zeta_AtCellCenter(i,j,k,dxInv,z_nodal_arr);
                    for (int lk(-stencil_radius); lk <= (stencil_radius); ++lk) {
                      for (int lj(-stencil_radius); lj <= (stencil_radius); ++lj) {
                        for (int li(-stencil_radius); li <= (stencil_radius); ++li) {
                            Real x_vel_interp{0};
                            Real y_vel_interp{0};
                            Real xp = x_coord_arr(i+li,j+lj,k);
                            Real yp = y_coord_arr(i+li,j+lj,k);
                            Real zp = z_coord_arr(i+li,j+lj,k) + metric_zeta*lk*dx[2];
                            trilinear_sample_T(xp, yp, zp, &x_vel_interp, x_vel_mf_arr, z_nodal_arr, plo, dxInv, 1);
                            trilinear_sample_T(xp, yp, zp, &y_vel_interp, y_vel_mf_arr, z_nodal_arr, plo, dxInv, 1);
                            const Real mag = std::sqrt(x_vel_interp*x_vel_interp + y_vel_interp*y_vel_interp + Vsg*Vsg);
                            Real val = denom * mag * avg_weight_new;
                            avg_field_arr(i,j,k) += val;
                        }
                      }
                    }
                });
            } else {
                auto k_index_arr = spatial_lookup
                    ? k_index_mf->const_array(mfi) : Array4<const int>{};
                auto j_index_arr = j_index_mf ? j_index_mf->const_array(mfi) : Array4<const int> {};
                auto i_index_arr = i_index_mf ? i_index_mf->const_array(mfi) : Array4<const int> {};
                const Box k_index_box = spatial_lookup
                    ? k_index_mf->fabbox(mfi.index()) : Box{};
                ParallelFor(pbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                {
                    const int ki = spatial_lookup
                        ? max(k_index_box.smallEnd(0), min(k_index_box.bigEnd(0), i)) : i;
                    const int kj = spatial_lookup
                        ? max(k_index_box.smallEnd(1), min(k_index_box.bigEnd(1), j)) : j;
                    const int kk = spatial_lookup
                        ? max(k_index_box.smallEnd(2), min(k_index_box.bigEnd(2), k)) : k;
                    const int ref = spatial_lookup
                        ? k_index_arr(ki,kj,kk) : normal_ref_index;
                    int mi = i_index_arr ? i_index_arr(ki,kj,k) : i;
                    int mj = j_index_arr ? j_index_arr(ki,kj,k) : j;
                    int mk = k;
                    if (dir == 0) {
                        mi = ref;
                    } else if (dir == 1) {
                        mj = ref;
                    } else {
                        mk = ref;
                    }

                    avg_field_arr(i,j,k) *= avg_weight_old;

                    if (dir < 2) {
                        xz_avg_arr(i,j,k) *= avg_weight_old;
                        yz_avg_arr(i,j,k) *= avg_weight_old;
                    } else {
                        xz_avg_arr(i,j,k) = 0.0;
                        yz_avg_arr(i,j,k) = 0.0;
                    }
                    for (int lk(mk-stencil_radius); lk <= (mk+stencil_radius); ++lk) {
                      for (int lj(mj-stencil_radius); lj <= (mj+stencil_radius); ++lj) {
                        for (int li(mi-stencil_radius); li <= (mi+stencil_radius); ++li) {
                            const Real x_vel_val = half_value * (x_vel_mf_arr(li,lj,lk) + x_vel_mf_arr(li+1,lj  ,lk));
                            const Real y_vel_val = half_value * (y_vel_mf_arr(li,lj,lk) + y_vel_mf_arr(li  ,lj+1,lk));
                            const Real mag   = std::sqrt(x_vel_val*x_vel_val + y_vel_val*y_vel_val + Vsg*Vsg);
                            Real val = denom * mag * avg_weight_new;
                            avg_field_arr(i,j,k) += val;

                            if (dir < 2) {
                                const Real z_vel_val = half_value * (z_vel_mf_arr(li,lj,lk) + z_vel_mf_arr(li,lj,lk+1));
                                const Real xz_speed = std::sqrt(x_vel_val*x_vel_val + z_vel_val*z_vel_val + Vsg*Vsg);
                                const Real yz_speed = std::sqrt(y_vel_val*y_vel_val + z_vel_val*z_vel_val + Vsg*Vsg);

                                xz_avg_arr(i,j,k) += denom * xz_speed * avg_weight_new;
                                yz_avg_arr(i,j,k) += denom * yz_speed * avg_weight_new;
                             }
                        }
                      }
                    }
                });
            }
        }

        extrapolate_ghost_zone(lev,mean_idx,ghost_fill);

        fill_plane_edges(lev, *averages[mean_idx]);
        if (dir < 2) {
            fill_plane_edges(lev, *averages[xz_avg_slot]);
            fill_plane_edges(lev, *averages[yz_avg_slot]);
        }
    }


    bool nonperiodic_x = !(geom.periodicity().isPeriodic(0));
    bool nonperiodic_y = !(geom.periodicity().isPeriodic(1));
    const bool wrap_along_x = geom.periodicity().isPeriodic(0);
    const bool wrap_along_y = geom.periodicity().isPeriodic(1);
    const bool wrap_along_z = geom.periodicity().isPeriodic(2);
    Box cc_boundary_box  = (m_input_fields[lev][3]->boxArray()).minimalBox();
    Box domain     = geom.Domain();

    if (domain.contains(cc_boundary_box) || (nonperiodic_x || nonperiodic_y)) {
        for (int mean_idx(0); mean_idx < m_num_means; ++mean_idx) {
            IntVect ng = averages[mean_idx]->nGrowVect();



            int imf = min(mean_idx,3);

            Box bnd_bx = m_input_fields[lev][imf]->boxArray().minimalBox();

            Box domain_staggered_box = convert(domain, fields[imf]->boxArray().ixType());

            int sm_index = 0;
            if (m_face.isLow()) {
                sm_index = domain_staggered_box.smallEnd(dir);
            } else {
                sm_index = domain_staggered_box.bigEnd(dir);
            }
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
            for (MFIter mfi(*fields[imf], TileXYOnly()); mfi.isValid(); ++mfi) {
                Box vbx = mfi.validbox();
                Box pbx = mfi.tilebox();
                Box padded_avg_box = mfi.growntilebox(ng);

                if (domain_staggered_box.contains(padded_avg_box)) {
                    continue;
                }

                if (m_face.isLow()) {
                    if (vbx.smallEnd(dir) != sm_index ||
                        pbx.smallEnd(dir) != sm_index) {
                        continue;
                    }
                    padded_avg_box.setBig(dir, sm_index);
                } else {
                    if (vbx.bigEnd(dir) != sm_index ||
                        pbx.bigEnd(dir) != sm_index) {
                        continue;
                    }
                    padded_avg_box.setSmall(dir, sm_index);
                }

                auto avg_field_arr = averages[mean_idx]->array(mfi);

                if (dir == 0) {
                    int j_lower = domain_staggered_box.smallEnd(1); int j_upper = domain_staggered_box.bigEnd(1);
                    int zbox_lo = domain_staggered_box.smallEnd(2); int zbox_hi = domain_staggered_box.bigEnd(2);

                    ParallelFor(padded_avg_box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                    {
                        if ((wrap_along_y && (j < j_lower || j > j_upper)) ||
                            (wrap_along_z && (k < zbox_lo || k > zbox_hi))) {
                            return;
                        }

                        int lj, lk;
                        lj = j  < j_lower ? j_lower : j;
                        lj = lj > j_upper ? j_upper : lj;
                        lk = k  < zbox_lo ? zbox_lo : k;
                        lk = lk > zbox_hi ? zbox_hi : lk;

                        avg_field_arr(i,j,k) = avg_field_arr(sm_index,lj,lk);
                    });
                } else if (dir == 1) {
                    int i_lower = domain_staggered_box.smallEnd(0); int i_upper = domain_staggered_box.bigEnd(0);
                    int zbox_lo = domain_staggered_box.smallEnd(2); int zbox_hi = domain_staggered_box.bigEnd(2);
                    ParallelFor(padded_avg_box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                    {
                        if ((wrap_along_x && (i < i_lower || i > i_upper)) ||
                            (wrap_along_z && (k < zbox_lo || k > zbox_hi))) {
                            return;
                        }

                        int li, lk;
                        li = i  < i_lower ? i_lower : i;
                        li = li > i_upper ? i_upper : li;
                        lk = k  < zbox_lo ? zbox_lo : k;
                        lk = lk > zbox_hi ? zbox_hi : lk;

                        avg_field_arr(i,j,k) = avg_field_arr(li,sm_index,lk);
                    });
                } else {
                    int i_lower = bnd_bx.smallEnd(0); int i_upper = bnd_bx.bigEnd(0);
                    int j_lower = bnd_bx.smallEnd(1); int j_upper = bnd_bx.bigEnd(1);
                    ParallelFor(padded_avg_box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                    {
                        if ((wrap_along_x && (i < i_lower || i > i_upper)) ||
                            (wrap_along_y && (j < j_lower || j > j_upper))) {
                            return;
                        }

                        int li, lj;
                        li = i  < i_lower ? i_lower : i;
                        li = li > i_upper ? i_upper : li;
                        lj = j  < j_lower ? j_lower : j;
                        lj = lj > j_upper ? j_upper : lj;

                        avg_field_arr(i,j,k) = avg_field_arr(li,lj,sm_index);
                    });
                }
            }
        }
    }
}

void
SurfaceRefAverager::compute_eb_means (const int& lev)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        m_face.coordDir() == 2,
        "EB SIMILARITY averaging currently supports only z faces.");
    AMREX_ALWAYS_ASSERT(m_eb_objects[lev] != nullptr);

    auto& fields      = m_input_fields[lev];
    auto& averages    = m_mean_fields[lev];
    auto& plane_avg_vals = m_plane_mean[lev];

    const auto& cc_cell_flags = m_eb_objects[lev]->get_readonly_eb_factory()->getMultiEBCellFlagFab();
    auto cc_open_area = m_eb_objects[lev]->get_readonly_eb_factory()->getAreaFrac();
    const auto& cc_face_normal = m_eb_objects[lev]->get_readonly_eb_factory()->getBndryNormal();
    const auto& u_volume_fraction = m_eb_objects[lev]->get_xface_factory()->getVolFrac();
    const auto& v_volume_fraction = m_eb_objects[lev]->get_yface_factory()->getVolFrac();
    const auto& w_volume_fraction = m_eb_objects[lev]->fetch_w_face_factory()->getVolFrac();

    auto const& dx_arr = m_geom[lev].CellSizeArray();
    Real dx = dx_arr[0];
    Real dy = dx_arr[1];
    Real dz = dx_arr[2];

    Real avg_weight_new, avg_weight_old;
    if (m_time_mean_on && m_time_mean_init[lev]) {
        avg_weight_new = m_blend_new;
        avg_weight_old = m_blend_old;
    } else {
        avg_weight_new = one;
        avg_weight_old = zero;
    }

    Gpu::DeviceVector<Real> plane_mean_vals(plane_avg_vals.size(), zero);
    Real* plane_accum_ptr = plane_mean_vals.data();

    Vector<Real> denom(plane_avg_vals.size(),zero);
    Vector<Real> weighted_old(plane_avg_vals.size(),zero);

    {
        denom[0]   = one / m_total_edge_area[lev][0];
        weighted_old[0] = plane_avg_vals[0]*avg_weight_old;
        denom[1]   = one / m_total_edge_area[lev][1];
        weighted_old[1] = plane_avg_vals[1]*avg_weight_old;

        int mean_idx = m_num_means - 3;
        denom[mean_idx]   = one / m_total_edge_area[lev][mean_idx];
        weighted_old[mean_idx] = plane_avg_vals[mean_idx]*avg_weight_old;

        const Real Vsg = m_subgrid_vel[lev];

        for (MFIter mfi(*fields[3]); mfi.isValid(); ++mfi) {
            const auto& flag = cc_cell_flags[mfi];

            if (flag.getType() != FabType::singlevalued) continue;

            Box bx = mfi.tilebox();

            auto const flag_arr = flag.const_array();
            auto const open_area_x = cc_open_area[0]->const_array(mfi);
            auto const open_area_y = cc_open_area[1]->const_array(mfi);
            auto const open_area_z = cc_open_area[2]->const_array(mfi);
            auto const face_normal_arr = cc_face_normal.const_array(mfi);
            auto const u_vol_frac_arr = u_volume_fraction.const_array(mfi);
            auto const v_vol_frac_arr = v_volume_fraction.const_array(mfi);
            auto const w_vol_frac_arr = w_volume_fraction.const_array(mfi);

            auto const u_comp_view = fields[0]->const_array(mfi);
            auto const v_comp_view = fields[1]->const_array(mfi);
            auto const w_comp_view = fields[2]->const_array(mfi);

            ParallelFor(Gpu::KernelInfo().setReduction(true), bx, [=]
            AMREX_GPU_DEVICE(int i, int j, int k, Gpu::Handler const& handler) noexcept
            {
                Real u_area_flux = zero;
                Real v_area_flux = zero;
                Real mag_area_flux = zero;
                if (flag_arr(i,j,k).isSingleValued()) {
                    Real axm = open_area_x(i  ,j  ,k  );
                    Real axp = open_area_x(i+1,j  ,k  );
                    Real aym = open_area_y(i  ,j  ,k  );
                    Real ayp = open_area_y(i  ,j+1,k  );
                    Real azm = open_area_z(i  ,j  ,k  );
                    Real azp = open_area_z(i  ,j  ,k+1);

                    Real adx = (axm - axp) * dy * dz;
                    Real ady = (aym - ayp) * dx * dz;
                    Real adz = (azm - azp) * dx * dy;

                    Real area = std::sqrt(adx*adx + ady*ady + adz*adz);

                    Real u_vol_frac_lo = u_vol_frac_arr(i,j,k);
                    Real u_vol_frac_hi = u_vol_frac_arr(i+1,j,k);
                    Real u_vol_frac_total = u_vol_frac_lo + u_vol_frac_hi;
                    Real x_vel_cc = (u_vol_frac_total > zero) ? (u_comp_view(i,j,k)*u_vol_frac_lo + u_comp_view(i+1,j,k)*u_vol_frac_hi) / u_vol_frac_total : zero;

                    Real v_vol_frac_lo = v_vol_frac_arr(i,j,k);
                    Real v_vol_frac_hi = v_vol_frac_arr(i,j+1,k);
                    Real v_vol_frac_total = v_vol_frac_lo + v_vol_frac_hi;
                    Real y_vel_cc = (v_vol_frac_total > zero) ? (v_comp_view(i,j,k)*v_vol_frac_lo + v_comp_view(i,j+1,k)*v_vol_frac_hi) / v_vol_frac_total : zero;

                    Real w_vol_frac_lo = w_vol_frac_arr(i,j,k);
                    Real w_vol_frac_hi = w_vol_frac_arr(i,j,k+1);
                    Real w_vol_frac_total = w_vol_frac_lo + w_vol_frac_hi;
                    Real z_vel_cc = (w_vol_frac_total > zero) ? (w_comp_view(i,j,k)*w_vol_frac_lo + w_comp_view(i,j,k+1)*w_vol_frac_hi) / w_vol_frac_total : zero;

                    Real nx = face_normal_arr(i,j,k,0);
                    Real ny = face_normal_arr(i,j,k,1);
                    Real nz = face_normal_arr(i,j,k,2);

                    Real vel_normal_dot = x_vel_cc*nx + y_vel_cc*ny + z_vel_cc*nz;
                    Real x_vel_tangent = x_vel_cc - vel_normal_dot * nx;
                    Real y_vel_tangent = y_vel_cc - vel_normal_dot * ny;
                    Real mag = std::sqrt(x_vel_tangent*x_vel_tangent + y_vel_tangent*y_vel_tangent + Vsg*Vsg);

                    u_area_flux = x_vel_tangent * area;
                    v_area_flux = y_vel_tangent * area;
                    mag_area_flux = mag * area;
                }
                Gpu::deviceReduceSum(&plane_accum_ptr[0], u_area_flux, handler);
                Gpu::deviceReduceSum(&plane_accum_ptr[1], v_area_flux, handler);
                Gpu::deviceReduceSum(&plane_accum_ptr[mean_idx], mag_area_flux, handler);
            });
        }
    }

    for (int imf(3); imf < 5; ++imf) {

        if (!fields[imf]) continue;

        denom[imf]   = one / m_total_edge_area[lev][imf];
        weighted_old[imf] = plane_avg_vals[imf]*avg_weight_old;

        for (MFIter mfi(*fields[imf]); mfi.isValid(); ++mfi) {
            const auto& flag = cc_cell_flags[mfi];

            if (flag.getType() != FabType::singlevalued) continue;

            Box bx = mfi.tilebox();
            auto const flag_arr = flag.const_array();
            auto const open_area_x = cc_open_area[0]->const_array(mfi);
            auto const open_area_y = cc_open_area[1]->const_array(mfi);
            auto const open_area_z = cc_open_area[2]->const_array(mfi);
            auto const src_field_arr = fields[imf]->const_array(mfi);

            ParallelFor(Gpu::KernelInfo().setReduction(true), bx, [=]
            AMREX_GPU_DEVICE(int i, int j, int k, Gpu::Handler const& handler) noexcept
            {
                Real val = zero;
                if (flag_arr(i,j,k).isSingleValued()) {
                    Real axm = open_area_x(i  ,j  ,k  );
                    Real axp = open_area_x(i+1,j  ,k  );
                    Real aym = open_area_y(i  ,j  ,k  );
                    Real ayp = open_area_y(i  ,j+1,k  );
                    Real azm = open_area_z(i  ,j  ,k  );
                    Real azp = open_area_z(i  ,j  ,k+1);

                    Real adx = (axm - axp) * dy * dz;
                    Real ady = (aym - ayp) * dx * dz;
                    Real adz = (azm - azp) * dx * dy;

                    Real area = std::sqrt(adx*adx + ady*ady + adz*adz);

                    val = src_field_arr(i,j,k) * area;
                }
                Gpu::deviceReduceSum(&plane_accum_ptr[imf], val, handler);
            });
        }
    }

    if (fields[4])
    {
        int mean_idx = 5;
        denom[mean_idx]   = one / m_total_edge_area[lev][mean_idx];
        weighted_old[mean_idx] = plane_avg_vals[mean_idx]*avg_weight_old;

        for (MFIter mfi(*fields[4]); mfi.isValid(); ++mfi)
        {
            const auto& flag = cc_cell_flags[mfi];

            if (flag.getType() != FabType::singlevalued) continue;

            Box bx = mfi.tilebox();
            auto const flag_arr = flag.const_array();
            auto const open_area_x = cc_open_area[0]->const_array(mfi);
            auto const open_area_y = cc_open_area[1]->const_array(mfi);
            auto const open_area_z = cc_open_area[2]->const_array(mfi);

            const Array4<Real const> temp_mf_arr  = fields[3]->const_array(mfi);
            const Array4<Real const> vapor_mf_arr = fields[4]->const_array(mfi);
            const Array4<Real const> rain_mf_arr = (fields[5]) ? fields[5]->const_array(mfi) :
                                                                Array4<const Real> {};

            ParallelFor(Gpu::KernelInfo().setReduction(true), bx, [=]
            AMREX_GPU_DEVICE(int i, int j, int k, Gpu::Handler const& handler) noexcept
            {
                Real val = zero;
                if (flag_arr(i,j,k).isSingleValued()) {
                    Real axm = open_area_x(i  ,j  ,k  );
                    Real axp = open_area_x(i+1,j  ,k  );
                    Real aym = open_area_y(i  ,j  ,k  );
                    Real ayp = open_area_y(i  ,j+1,k  );
                    Real azm = open_area_z(i  ,j  ,k  );
                    Real azp = open_area_z(i  ,j  ,k+1);

                    Real adx = (axm - axp) * dy * dz;
                    Real ady = (aym - ayp) * dx * dz;
                    Real adz = (azm - azp) * dx * dy;

                    Real area = std::sqrt(adx*adx + ady*ady + adz*adz);

                    Real virt_fac;
                    if (rain_mf_arr) {
                        virt_fac = one + virtual_temp_coef*vapor_mf_arr(i,j,k) - rain_mf_arr(i,j,k);
                    } else {
                        virt_fac = one + virtual_temp_coef*vapor_mf_arr(i,j,k);
                    }
                    val = temp_mf_arr(i,j,k) * virt_fac * area;
                }
                Gpu::deviceReduceSum(&plane_accum_ptr[mean_idx], val, handler);
            });
        }
    }
    else
    {
        int mean_idx    = m_num_means - 4;
        denom[mean_idx] = one / m_total_edge_area[lev][mean_idx];
        weighted_old[mean_idx] = weighted_old[3];
        Gpu::copy(Gpu::deviceToDevice, plane_mean_vals.begin() + 3, plane_mean_vals.begin() + 4,
                  plane_mean_vals.begin() + mean_idx);
    }

    Gpu::copy(Gpu::deviceToHost, plane_mean_vals.begin(), plane_mean_vals.end(), plane_avg_vals.begin());
    ParallelDescriptor::ReduceRealSum(plane_avg_vals.data(), plane_avg_vals.size());

    for (int mean_idx(0); mean_idx < m_num_means; ++mean_idx){
        plane_avg_vals[mean_idx] *= denom[mean_idx]*avg_weight_new;
        plane_avg_vals[mean_idx] += weighted_old[mean_idx];
        averages[mean_idx]->setVal(plane_avg_vals[mean_idx]);
    }
}

void
SurfaceRefAverager::write_k_index_map (const int& lev)
{
    auto& fields   = m_input_fields[lev];
    auto& k_index_mf   = m_k_index_map[lev];

    int cc_field_slot = 3;

    std::ofstream ofile;
    ofile.open ("MOST_k_indices_" + std::to_string(m_face) + ".txt");
    ofile << "K indices used to compute averages via MOSTAverages class:\n";

    const int dir = m_face.coordDir();
    int sm_index;
    if (m_face.isLow()) {
        sm_index = m_geom[lev].Domain().smallEnd(dir);
    } else {
        sm_index = m_geom[lev].Domain().bigEnd(dir);
    }

    for (MFIter mfi(*fields[cc_field_slot], TileXYOnly()); mfi.isValid(); ++mfi) {
        Box pbx = mfi.tilebox();

        if (m_face.isLow()) {
            if (mfi.validbox().smallEnd(dir) != sm_index ||
                pbx.smallEnd(dir) != sm_index) {
                continue;
            }
        } else {
            if (mfi.validbox().bigEnd(dir) != sm_index ||
                pbx.bigEnd(dir) != sm_index) {
                continue;
            }
        }

        pbx.setSmall(dir, sm_index); pbx.setBig(dir, sm_index);

        int il = pbx.smallEnd(0); int iu = pbx.bigEnd(0);
        int jl = pbx.smallEnd(1); int ju = pbx.bigEnd(1);
        int kl = pbx.smallEnd(2); int ku = pbx.bigEnd(2);

        auto k_index_arr = k_index_mf->array(mfi);
        for (int k(kl); k <= ku; ++k) {
            for (int j(jl); j <= ju; ++j) {
                for (int i(il); i <= iu; ++i) {
                    if (dir == 0) {
                        ofile << "(J,K): " << "(" << j << "," << k << ")" << "\n";
                    } else if (dir == 1) {
                        ofile << "(I,K): " << "(" << i << "," << k << ")" << "\n";
                    } else {
                        ofile << "(I,J): " << "(" << i << "," << j << ")" << "\n";
                    }
                    ofile << "K_ind: "
                        << k_index_arr(i,j,k) << "\n";
                    ofile << "\n";
                }
            }
        }
    }
    ofile.close();
}


void
SurfaceRefAverager::write_normal_map (const int& lev)
{
    auto& fields   = m_input_fields[lev];
    auto& k_index_mf   = m_k_index_map[lev];
    auto& j_index_mf   = m_j_index_map[lev];
    auto& i_index_mf   = m_i_index_map[lev];

    int cc_field_slot = 3;

    std::ofstream ofile;
    ofile.open ("MOST_ijk_indices_" + std::to_string(m_face) + ".txt");
    ofile << "IJK indices used to compute averages via MOSTAverages class:\n";

    const int dir = m_face.coordDir();
    int sm_index;
    if (m_face.isLow()) {
        sm_index = m_geom[lev].Domain().smallEnd(dir);
    } else {
        sm_index = m_geom[lev].Domain().bigEnd(dir);
    }

    for (MFIter mfi(*fields[cc_field_slot], TileXYOnly()); mfi.isValid(); ++mfi) {
        Box pbx = mfi.tilebox();

        if (m_face.isLow()) {
            if (mfi.validbox().smallEnd(dir) != sm_index ||
                pbx.smallEnd(dir) != sm_index) {
                continue;
            }
        } else {
            if (mfi.validbox().bigEnd(dir) != sm_index ||
                pbx.bigEnd(dir) != sm_index) {
                continue;
            }
        }

        pbx.setSmall(dir, sm_index); pbx.setBig(dir, sm_index);

       int il = pbx.smallEnd(0); int iu = pbx.bigEnd(0);
       int jl = pbx.smallEnd(1); int ju = pbx.bigEnd(1);
       int kl = pbx.smallEnd(2); int ku = pbx.bigEnd(2);

        auto k_index_arr = k_index_mf->array(mfi);
        auto j_index_arr = j_index_mf ? j_index_mf->array(mfi) : Array4<int> {};
        auto i_index_arr = i_index_mf ? i_index_mf->array(mfi) : Array4<int> {};

        for (int k(kl); k <= ku; ++k) {
            for (int j(jl); j <= ju; ++j) {
                for (int i(il); i <= iu; ++i) {
                    ofile << "(I1,J1,K1): " << "(" << i << "," << j << "," << k << ")" << "\n";

                    const int ref = k_index_arr(i,j,k);
                    int im = i_index_arr ? i_index_arr(i,j,k) : i;
                    int jm = j_index_arr ? j_index_arr(i,j,k) : j;
                    int km = k;
                    if (dir == 0) {
                        im = ref;
                    } else if (dir == 1) {
                        jm = ref;
                    } else {
                        km = ref;
                    }

                    ofile << "(I2,J2,K2): "
                        << "(" << im << "," << jm << "," << km << ")" << "\n";
                    ofile << "\n";
                }
            }
        }
    }
    ofile.close();
}


void
SurfaceRefAverager::write_xz_coords (const int& lev,
                                 const int& j)
{
    auto& fields   = m_input_fields[lev];
    auto& x_coord_store = m_x_coords[lev];
    auto& z_coord_store = m_z_coords[lev];

    int cc_field_slot = 3;

    int klo = m_geom[lev].Domain().smallEnd(2);

    std::ofstream ofile;
    ofile.open ("MOST_xz_positions.txt");

    for (MFIter mfi(*fields[cc_field_slot], TileXYOnly()); mfi.isValid(); ++mfi) {
        Box pbx = mfi.tilebox();

        if(pbx.smallEnd(2) != klo) { continue; }

        pbx.makeSlab(2,klo);

        int il = pbx.smallEnd(0); int iu = pbx.bigEnd(0);

        auto x_coord_arr  = x_coord_store->array(mfi);
        auto z_coord_arr  = z_coord_store->array(mfi);

        int k = 0;
        for (int i(il); i <= iu; ++i)
            ofile << x_coord_arr(i,j,k) << ' ' << z_coord_arr(i,j,k) << "\n";
    }
    ofile.close();
}


void
SurfaceRefAverager::write_means (const int& lev)
{
    auto& fields   = m_input_fields[lev];
    auto& averages = m_mean_fields[lev];

    int cc_field_slot = 3;


    int navg = m_num_means - 1;

    std::ofstream ofile;
    ofile.open (std::string("MOST_averages_" + std::to_string(m_face) + ".txt"));
    ofile << "Averages computed via MOSTAverages class:\n";

    const int dir = m_face.coordDir();
    int sm_index;
    if (m_face.isLow()) {
        sm_index = m_geom[lev].Domain().smallEnd(dir);
    } else {
        sm_index = m_geom[lev].Domain().bigEnd(dir);
    }

    for (MFIter mfi(*fields[cc_field_slot], TileXYOnly()); mfi.isValid(); ++mfi) {
        Box pbx = mfi.tilebox();

        if (m_face.isLow()) {
        if (mfi.validbox().smallEnd(dir) != sm_index ||
            pbx.smallEnd(dir) != sm_index) {
                continue;
            }
        } else {
        if (mfi.validbox().bigEnd(dir) != sm_index ||
            pbx.bigEnd(dir) != sm_index) {
                continue;
            }
        }

        pbx.setSmall(dir, sm_index); pbx.setBig(dir, sm_index);

        int il = pbx.smallEnd(0); int iu = pbx.bigEnd(0);
        int jl = pbx.smallEnd(1); int ju = pbx.bigEnd(1);
        int kl = pbx.smallEnd(2); int ku = pbx.bigEnd(2);

        for (int k(kl); k <= ku; ++k) {
            for (int j(jl); j <= ju; ++j) {
                for (int i(il); i <= iu; ++i) {
                    if (dir == 0) {
                        ofile << "(J,K): " << "(" << j << "," << k << ")" << "\n";
                    } else if (dir == 1) {
                        ofile << "(I,K): " << "(" << i << "," << k << ")" << "\n";
                    } else {
                        ofile << "(I,J): " << "(" << i << "," << j << ")" << "\n";
                    }

                    for (int mean_idx(0); mean_idx <= navg; ++mean_idx) {
                        auto src_field_arr = averages[mean_idx]->array(mfi);
                        ofile << "mean_idx val: "
                            << mean_idx << ' '
                            << src_field_arr(i,j,k) << "\n";
                    }
                    ofile << "\n";
                }
            }
        }
    }
    ofile.close();
}
