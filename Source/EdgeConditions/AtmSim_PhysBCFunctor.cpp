#include "AMReX_PhysBCFunct.H"
#include "AtmSim_IndexMap.H"
#include <AtmSim_PhysBCFunctor.H>
#include "ATMSIM_HorizontalTiles.H"

using namespace amrex;

namespace {
    bool terrain_follows_grid (const TerrainKind& terrain_mode)
    {
        return (terrain_mode == TerrainKind::StaticConforming ||
                terrain_mode == TerrainKind::DeformingMesh);
    }
}

void
BelowGroundGhostFill::operator() (MultiFab& mf, int icomp, int ncomp,
                                  const IntVect& nghost, const Geometry& geom)
{
    if (nghost[2] <= 0 || geom.isPeriodic(2)) { return; }

    const IndexType typ = mf.ixType();
    const Box dom = amrex::convert(geom.Domain(), typ);
    const int klo = dom.smallEnd(2);

    if (!(m_src_boxes == mf.boxArray()) || !(m_src_distribution == mf.DistributionMap()) || m_nghost != nghost)
    {
        const BoxArray& ba = mf.boxArray();
        const DistributionMapping& dm = mf.DistributionMap();
        BoxList bl(typ);
        Vector<int> pmap;
        m_src_box_ids.clear();
        for (int n = 0; n < static_cast<int>(ba.size()); ++n) {
            Box b = ba[n];
            if (b.smallEnd(2) != klo) { continue; }
            for (int d = 0; d < 2; ++d) {
                if (geom.isPeriodic(d)) { continue; }
                if (b.smallEnd(d) == dom.smallEnd(d)) { b.growLo(d, nghost[d]); }
                if (b.bigEnd(d)   == dom.bigEnd(d))   { b.growHi(d, nghost[d]); }
            }
            b.setRange(2, klo - nghost[2], nghost[2]);
            bl.push_back(b);
            pmap.push_back(dm[n]);
            m_src_box_ids.push_back(n);
        }
        m_bc_region_grids = BoxArray(std::move(bl));
        m_slab_distribution = pmap.empty() ? DistributionMapping() : DistributionMapping(std::move(pmap));
        m_src_boxes  = mf.boxArray();
        m_src_distribution  = mf.DistributionMap();
        m_nghost  = nghost;
    }

    if (m_src_box_ids.empty()) { return; }

    MultiFab slab(m_bc_region_grids, m_slab_distribution, ncomp, 0);
    for (MFIter mfi(slab); mfi.isValid(); ++mfi) {
        const Box& sbx = mfi.validbox();
        slab[mfi].template copy<RunOn::Device>(mf[m_src_box_ids[mfi.index()]], sbx, icomp, sbx, 0, ncomp);
    }
    mf.ParallelCopy(slab, 0, icomp, ncomp, IntVect(0), nghost, geom.periodicity());
}


void AtmSimBoundaryFiller_cons::operator() (MultiFab& mf, MultiFab& xvel, MultiFab& yvel,
                                      int icomp, int ncomp,
                                      IntVect const& nghost, const double time, int  ,
                                      bool do_fill_bnd, bool apply_terrain_correction)
{
    BL_PROFILE("AtmSimBoundaryFiller_cons::()");

    if (do_fill_bnd) {
        mf.FillBoundary(icomp,ncomp,m_geom.periodicity());
    }

    if (m_geom.isAllPeriodic()) return;

    const auto& domain = m_geom.Domain();
    const auto dxInv   = m_geom.InvCellSizeArray();

    Box gdomain  = domain;
    for (int i = 0; i < AMREX_SPACEDIM; ++i) {
        if (m_geom.isPeriodic(i)) {
            gdomain.grow(i, nghost[i]);
        }
    }

    const bool perturb_extrap = m_reference_state && terrain_follows_grid(m_terrain_kind) &&
                             mf.boxArray()        == m_reference_state->boxArray() &&
                             mf.DistributionMap() == m_reference_state->DistributionMap();
    PerturbExtrapFaces perturb_faces;
    if (perturb_extrap) {
        AMREX_ALWAYS_ASSERT(mf.nComp() > ConsDensity_comp);
        perturb_faces = classify_extrap_faces(icomp, ncomp);
    }

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    {
        for (MFIter mfi(mf,false); mfi.isValid(); ++mfi)
        {
            Box bx  = mfi.validbox();

            Box cell_lateral_box = bx; cell_lateral_box.grow(IntVect(nghost[0],nghost[1],0));
            Box cell_vertical_box = bx; cell_vertical_box.grow(nghost);

            Array4<const Real> z_node_arr;
            if (m_height_nodes) {
                z_node_arr = m_height_nodes->const_array(mfi);
            }

            if (!gdomain.contains(cell_vertical_box)) {
                Array4<      Real> const& cell_state_arr = mf.array(mfi);
                Array4<const Real> const& wind_x_arr = xvel.const_array(mfi);
                Array4<const Real> const& wind_y_arr = yvel.const_array(mfi);

                if (!m_use_file_driven_bcs) {
                    fill_lateral_cons_bcs(cell_state_arr,wind_x_arr,wind_y_arr,cell_lateral_box,domain,icomp,ncomp,nghost,time);
                    if (perturb_extrap) {
                        fill_lateral_cons_perturb_extrap(cell_state_arr,m_reference_state->const_array(mfi),
                                                        wind_x_arr,wind_y_arr,
                                                        cell_lateral_box,domain,icomp,ncomp,nghost,perturb_faces);
                    }
                    apply_inflow_profile_cons(cell_state_arr,wind_x_arr,wind_y_arr,z_node_arr,cell_lateral_box,domain,icomp,ncomp);
                }
            }

        }
    }

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(mf,TileXYOnly()); mfi.isValid(); ++mfi)
    {
        Box cell_vertical_box = mfi.validbox(); cell_vertical_box.grow(nghost);
        if (gdomain.contains(cell_vertical_box)) { continue; }

        const Box work = mfi.growntilebox(nghost);

        Array4<const Real> z_node_arr;
        Array4<const Real> map_scale_x_arr;
        Array4<const Real> map_scale_y_arr;
        if (m_height_nodes) {
            z_node_arr = m_height_nodes->const_array(mfi);
        }
        if (m_map_scale_x) {
            map_scale_x_arr = m_map_scale_x->const_array(mfi);
        }
        if (m_map_scale_y) {
            map_scale_y_arr = m_map_scale_y->const_array(mfi);
        }

        fill_vertical_cons_bcs(mf.array(mfi),cell_vertical_box,work,domain,z_node_arr,map_scale_x_arr,map_scale_y_arr,dxInv,
                                 icomp,ncomp,time,apply_terrain_correction);
    }

    if (apply_terrain_correction && m_height_nodes && terrain_follows_grid(m_terrain_kind)) {
        m_below_ground_fill(mf, icomp, ncomp, nghost, m_geom);
    }
}

void AtmSimBoundaryFiller_u::operator() (MultiFab& mf, MultiFab& xvel, MultiFab& yvel,
                                   IntVect const& nghost, const double time, int bccomp,
                                   bool do_fill_bnd)
{
    BL_PROFILE("AtmSimBoundaryFiller_u::()");

    if (do_fill_bnd) {
        mf.FillBoundary(m_geom.periodicity());
    }

    if (m_geom.isAllPeriodic()) return;

    const auto& domain = m_geom.Domain();
    const auto dxInv   = m_geom.InvCellSizeArray();

    Box x_face_domain = surroundingNodes(domain,0);
    for (int i = 0; i < AMREX_SPACEDIM; ++i) {
        if (m_geom.isPeriodic(i)) {
            x_face_domain.grow(i, nghost[i]);
        }
    }

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    {
        for (MFIter mfi(mf,false); mfi.isValid(); ++mfi)
        {
            Box bx  = mfi.validbox();

            Box x_face_lateral_box = surroundingNodes(bx,0); x_face_lateral_box.grow(nghost);
            if(x_face_lateral_box.smallEnd(2) < domain.smallEnd(2)) x_face_lateral_box.setSmall(2,domain.smallEnd(2));
            if(x_face_lateral_box.bigEnd(2)   > domain.bigEnd(2))   x_face_lateral_box.setBig(2,domain.bigEnd(2));

            Box x_face_vertical_box = surroundingNodes(bx,0); x_face_vertical_box.grow(nghost);

            Array4<const Real> z_node_arr;
            Array4<const Real> map_scale_x_arr;
            Array4<const Real> map_scale_y_arr;
            if (m_height_nodes) {
                z_node_arr = m_height_nodes->const_array(mfi);
            }
            if (m_map_scale_x) {
                map_scale_x_arr = m_map_scale_x->const_array(mfi);
            }
            if (m_map_scale_y) {
                map_scale_y_arr = m_map_scale_y->const_array(mfi);
            }

            if (!x_face_domain.contains(x_face_vertical_box)) {
                Array4<      Real> const& dest_arr = mf.array(mfi);
                Array4<const Real> const& wind_x_arr = xvel.const_array(mfi);
                Array4<const Real> const& wind_y_arr = yvel.const_array(mfi);

                if (!x_face_domain.contains(x_face_lateral_box) && !m_use_file_driven_bcs) {
                    fill_lateral_wind_u(dest_arr,wind_x_arr,wind_y_arr,x_face_lateral_box,domain,bccomp,time);
                    apply_inflow_profile_xvel(dest_arr,wind_x_arr,wind_y_arr,z_node_arr,x_face_lateral_box,domain,bccomp);
                }

                fill_vertical_wind_u(dest_arr,x_face_vertical_box,domain,z_node_arr,map_scale_x_arr,map_scale_y_arr,dxInv,bccomp,time);
            }
        }
    }

    if (m_height_nodes && terrain_follows_grid(m_terrain_kind)) {
        m_below_ground_fill(mf, 0, 1, nghost, m_geom);
    }
}

void AtmSimBoundaryFiller_v::operator() (MultiFab& mf, MultiFab& xvel, MultiFab& yvel,
                                   IntVect const& nghost, const double time, int bccomp,
                                   bool do_fill_bnd)
{
    BL_PROFILE("AtmSimBoundaryFiller_v::()");

    if (do_fill_bnd) {
        mf.FillBoundary(m_geom.periodicity());
    }

    if (m_geom.isAllPeriodic()) return;

    const auto& domain = m_geom.Domain();
    const auto dxInv   = m_geom.InvCellSizeArray();

    Box y_face_domain = surroundingNodes(domain,1);
    for (int i = 0; i < AMREX_SPACEDIM; ++i) {
        if (m_geom.isPeriodic(i)) {
            y_face_domain.grow(i, nghost[i]);
        }
    }

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    {
        for (MFIter mfi(mf,false); mfi.isValid(); ++mfi)
        {
            Box bx  = mfi.validbox();

            Box y_face_lateral_box = surroundingNodes(bx,1); y_face_lateral_box.grow(nghost);
            if (y_face_lateral_box.smallEnd(2) < domain.smallEnd(2)) y_face_lateral_box.setSmall(2,domain.smallEnd(2));
            if (y_face_lateral_box.bigEnd(2)   > domain.bigEnd(2))   y_face_lateral_box.setBig(2,domain.bigEnd(2));

            Box y_face_vertical_box = surroundingNodes(bx,1); y_face_vertical_box.grow(nghost);

            Array4<const Real> z_node_arr;
            Array4<const Real> map_scale_x_arr;
            Array4<const Real> map_scale_y_arr;
            if (m_height_nodes) {
                z_node_arr = m_height_nodes->const_array(mfi);
            }
            if (m_map_scale_x) {
                map_scale_x_arr = m_map_scale_x->const_array(mfi);
            }
            if (m_map_scale_y) {
                map_scale_y_arr = m_map_scale_y->const_array(mfi);
            }

            if (!y_face_domain.contains(y_face_vertical_box)) {
                Array4<      Real> const& dest_arr = mf.array(mfi);
                Array4<const Real> const& wind_x_arr = xvel.const_array(mfi);
                Array4<const Real> const& wind_y_arr = yvel.const_array(mfi);

                if (!m_use_file_driven_bcs) {
                    fill_lateral_wind_v(dest_arr,wind_x_arr,wind_y_arr,y_face_lateral_box,domain,bccomp,time);
                    apply_inflow_profile_yvel(dest_arr,wind_x_arr,wind_y_arr,z_node_arr,y_face_lateral_box,domain,bccomp);
                }

                fill_vertical_wind_v(dest_arr,y_face_vertical_box,domain,z_node_arr,map_scale_x_arr,map_scale_y_arr,dxInv,bccomp,time);
            }

        }
    }

    if (m_height_nodes && terrain_follows_grid(m_terrain_kind)) {
        m_below_ground_fill(mf, 0, 1, nghost, m_geom);
    }
}

void AtmSimBoundaryFiller_w::operator() (MultiFab& mf, MultiFab& xvel, MultiFab& yvel,
                                   IntVect const& nghost, const double time,
                                   const int bc_index_w, bool do_fill_bnd)
{
    BL_PROFILE("AtmSimBoundaryFiller_w::()");

    if (do_fill_bnd) {
        mf.FillBoundary(m_geom.periodicity());
    }

    if (m_geom.isAllPeriodic()) return;

    int bc_index_u = BoundaryFieldIds::x_vel_bc;
    int bc_index_v = BoundaryFieldIds::y_vel_bc;

    const auto& domain = m_geom.Domain();
    const auto dxInv   = m_geom.InvCellSizeArray();

    Box z_face_domain = surroundingNodes(domain,2);
    for (int i = 0; i < AMREX_SPACEDIM; ++i) {
        if (m_geom.isPeriodic(i)) {
            z_face_domain.grow(i, nghost[i]);
        }
    }
    if (z_face_domain.smallEnd(2) == 0) z_face_domain.setSmall(2,1);
    if (z_face_domain.bigEnd(2) == domain.bigEnd(2)+1) z_face_domain.setBig(2,domain.bigEnd(2));

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!m_height_nodes || (m_map_scale_u && m_map_scale_v),
                                     "AtmSimBoundaryFiller_w: terrain needs the u and v map factors");

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    {
        for (MFIter mfi(mf,false); mfi.isValid(); ++mfi)
        {
            Box bx  = mfi.validbox();

            Box zbx = surroundingNodes(bx,2); zbx.grow(nghost);
            if (zbx.smallEnd(2) < domain.smallEnd(2)) zbx.setSmall(2,domain.smallEnd(2));
            if (zbx.bigEnd(2)   > domain.bigEnd(2))   {
                zbx.setBig(2,domain.bigEnd(2)+1);
            } else if (zbx.bigEnd(2) > xvel[mfi].box().bigEnd(2)) {
                zbx.setBig(2,xvel[mfi].box().bigEnd(2));
            }

            Array4<const Real> z_node_arr;
            Array4<const Real> map_scale_u_arr;
            Array4<const Real> map_scale_v_arr;
            if (m_height_nodes) {
                z_node_arr = m_height_nodes->const_array(mfi);
            }
            if (m_map_scale_u) {
                map_scale_u_arr = m_map_scale_u->const_array(mfi);
            }
            if (m_map_scale_v) {
                map_scale_v_arr = m_map_scale_v->const_array(mfi);
            }

            if (!z_face_domain.contains(zbx)) {
                Array4<const Real> const& wind_x_arr = xvel.const_array(mfi);
                Array4<const Real> const& wind_y_arr = yvel.const_array(mfi);
                Array4<      Real> const& wind_z_arr = mf.array(mfi);

                if (!z_face_domain.contains(zbx) && !m_use_file_driven_bcs) {
                    fill_lateral_wind_w(wind_z_arr,wind_x_arr,wind_y_arr,zbx,domain,
                                            map_scale_u_arr,map_scale_v_arr,z_node_arr,dxInv,m_terrain_kind,bc_index_w,time);
                }

                fill_vertical_wind_w(wind_z_arr,wind_x_arr,wind_y_arr,zbx,domain,map_scale_u_arr,map_scale_v_arr,
                                         z_node_arr,dxInv,bc_index_u, bc_index_v, bc_index_w, m_terrain_kind, time);
            }

            if (!m_geom.isPeriodic(2)) {
                Array4<Real> const& wind_z_arr = mf.array(mfi);
                Box gbx = mfi.fabbox() & surroundingNodes(bx,2).grow(nghost);
                const int klo = domain.smallEnd(2);
                const int khi = domain.bigEnd(2)+1;
                if (gbx.smallEnd(2) < klo) {
                    Box z_lo_ghost_box(gbx); z_lo_ghost_box.setBig(2,klo-1);
                    ParallelFor(z_lo_ghost_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                        wind_z_arr(i,j,k) = wind_z_arr(i,j,klo);
                    });
                }
                if (gbx.bigEnd(2) > khi) {
                    Box z_hi_ghost_box(gbx); z_hi_ghost_box.setSmall(2,khi+1);
                    ParallelFor(z_hi_ghost_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                        wind_z_arr(i,j,k) = wind_z_arr(i,j,khi);
                    });
                }
            }
        }
    }
}

void AtmSimBoundaryFiller_base::operator() (MultiFab& mf, int  , int ncomp, IntVect const& nghost)
{
    BL_PROFILE("AtmSimBoundaryFiller_base::()");

    if (m_geom.isAllPeriodic()) return;

    const auto& domain = m_geom.Domain();

    Box gdomain  = domain;
    for (int i = 0; i < AMREX_SPACEDIM; ++i) {
        if (m_geom.isPeriodic(i)) {
            gdomain.grow(i, nghost[i]);
        }
    }

    mf.FillBoundary(m_geom.periodicity());

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    {
        for (MFIter mfi(mf,false); mfi.isValid(); ++mfi)
        {
            Box bx  = mfi.validbox();

            Box cell_lateral_box = bx; cell_lateral_box.grow(IntVect(nghost[0],nghost[1],0));
            Box cell_vertical_box = bx; cell_vertical_box.grow(nghost);

            Array4<const Real> z_node_arr;

            if (m_height_nodes) {
                z_node_arr = m_height_nodes->const_array(mfi);
            }

            if (!gdomain.contains(cell_vertical_box)) {
                const Array4<Real> reference_state_arr = mf.array(mfi);

                fill_lateral_base_edges(reference_state_arr,z_node_arr,cell_lateral_box,domain,ncomp,nghost);
                if (!m_terrain_is_moving) {
                    fill_vertical_base_edges(reference_state_arr,z_node_arr,cell_vertical_box,domain,ncomp,nghost);
                }
            }

        }
    }
}
