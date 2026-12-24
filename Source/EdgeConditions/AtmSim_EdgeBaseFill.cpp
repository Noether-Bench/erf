#include "AMReX_PhysBCFunct.H"
#include "AtmSim_PhysBCFunctor.H"
#include "AtmSim_NumConst.H"
#include "ATMSIM_TerrainGeometry.H"
#include "ATMSIM_STATE_LAW.H"

using namespace amrex;


void AtmSimBoundaryFiller_base::fill_lateral_base_edges (const Array4<Real>& dest_arr,
                                                        const Array4<Real const>& z_node_heights,
                                                        const Box& bx, const Box& domain,
                                                        int ncomp, const IntVect& nghost)
{
    BL_PROFILE_VAR("fill_lateral_base()",fill_lateral_base);

    const int* bxlo = bx.loVect();
    const int* bxhi = bx.hiVect();

    const int* dlo  = domain.loVect();
    const int* dhi  = domain.hiVect();

    const auto& dom_lo = lbound(domain);
    const auto& dom_hi = ubound(domain);


    Vector<BCRec> bcrs(ncomp);

    int edge_comp = ReferenceBoundaryIds::ref_density_bc_comp;

    auto coerce_base_edge_kind = [] (int t) {
        return (t == AtmSimBCType::reflect_even || t == AtmSimBCType::reflect_odd ||
                t == AtmSimBCType::hoextrap     || t == AtmSimBCType::open        ||
                t == AtmSimBCType::int_dir) ? t : int(AtmSimBCType::foextrap);
    };

    for (int nc = 0; nc < ncomp; nc++)
    {
        for (int dir = 0; dir < AMREX_SPACEDIM; dir++)
        {
            int lo_base_kind = m_domain_bc_records[edge_comp].lo(dir);
            int hi_base_kind = m_domain_bc_records[edge_comp].hi(dir);
            if (dir < 2) { lo_base_kind = coerce_base_edge_kind(lo_base_kind); hi_base_kind = coerce_base_edge_kind(hi_base_kind); }
            bcrs[nc].setLo(dir, ( bxlo[dir]<=dlo[dir] ? lo_base_kind : BCType::int_dir ));
            bcrs[nc].setHi(dir, ( bxhi[dir]>=dhi[dir] ? hi_base_kind : BCType::int_dir ));
        }
    }

    Gpu::DeviceVector<BCRec> edge_recs_dev(ncomp);
    Gpu::copyAsync(Gpu::hostToDevice, bcrs.begin(), bcrs.end(), edge_recs_dev.begin());
    const BCRec* edge_rec_ptr = edge_recs_dev.data();

    GeometryData const& geomdata = m_geom.data();
    bool wraps_x = geomdata.isPeriodic(0);
    bool cyclic_in_y = geomdata.isPeriodic(1);

    if (!wraps_x)
    {
        Box box_xlo(bx);  box_xlo.setBig  (0,dom_lo.x-1);
        Box box_xhi(bx);  box_xhi.setSmall(0,dom_hi.x+1);

        ParallelFor(
            box_xlo, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
            {
                int dest_comp = n;
                int lo_edge_kind = edge_rec_ptr[n].lo(0);
                int mirror_i = 2*dom_lo.x - 1 - i;
                if (lo_edge_kind == AtmSimBCType::foextrap) {
                    dest_arr(i,j,k,dest_comp) =  dest_arr(dom_lo.x,j,k,dest_comp);
                } else if (lo_edge_kind == AtmSimBCType::open) {
                    dest_arr(i,j,k,dest_comp) =  dest_arr(dom_lo.x,j,k,dest_comp);
                } else if (lo_edge_kind == AtmSimBCType::reflect_even) {
                    dest_arr(i,j,k,dest_comp) =  dest_arr(mirror_i,j,k,dest_comp);
                }
            },
            box_xhi, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
            {
                int dest_comp = n;
                int hi_edge_kind = edge_rec_ptr[n].hi(0);
                int mirror_i =  2*dom_hi.x + 1 - i;
                if (hi_edge_kind == AtmSimBCType::foextrap) {
                    dest_arr(i,j,k,dest_comp) =  dest_arr(dom_hi.x,j,k,dest_comp);
                } else if (hi_edge_kind == AtmSimBCType::open) {
                    dest_arr(i,j,k,dest_comp) =  dest_arr(dom_hi.x,j,k,dest_comp);
                } else if (hi_edge_kind == AtmSimBCType::reflect_even) {
                    dest_arr(i,j,k,dest_comp) =  dest_arr(mirror_i,j,k,dest_comp);
                }
            }
        );
    }

    if (!cyclic_in_y)
    {
        Box box_ylo(bx);  box_ylo.setBig  (1,dom_lo.y-1);
        Box box_yhi(bx);  box_yhi.setSmall(1,dom_hi.y+1);
        if (box_ylo.smallEnd(2) != domain.smallEnd(2)) box_ylo.growLo(2,nghost[2]);
        if (box_ylo.bigEnd(2)   != domain.bigEnd(2))   box_ylo.growHi(2,nghost[2]);
        if (box_yhi.smallEnd(2) != domain.smallEnd(2)) box_yhi.growLo(2,nghost[2]);
        if (box_yhi.bigEnd(2)   != domain.bigEnd(2))   box_yhi.growHi(2,nghost[2]);
        ParallelFor(
            box_ylo, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
            {
                int dest_comp = n;
                int lo_edge_kind = edge_rec_ptr[n].lo(1);
                int mirror_j = 2*dom_lo.y - 1 - j;
                if (lo_edge_kind == AtmSimBCType::foextrap) {
                    dest_arr(i,j,k,dest_comp) =  dest_arr(i,dom_lo.y,k,dest_comp);
                } else if (lo_edge_kind == AtmSimBCType::open) {
                    dest_arr(i,j,k,dest_comp) =  dest_arr(i,dom_lo.y,k,dest_comp);
                } else if (lo_edge_kind == AtmSimBCType::reflect_even) {
                    dest_arr(i,j,k,dest_comp) =  dest_arr(i,mirror_j,k,dest_comp);
                }

            },
            box_yhi, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
            {
                int dest_comp = n;
                int hi_edge_kind = edge_rec_ptr[n].hi(1);
                int mirror_j =  2*dom_hi.y + 1 - j;
                if (hi_edge_kind == AtmSimBCType::foextrap) {
                    dest_arr(i,j,k,dest_comp) =  dest_arr(i,dom_hi.y,k,dest_comp);
                } else if (hi_edge_kind == AtmSimBCType::open) {
                    dest_arr(i,j,k,dest_comp) =  dest_arr(i,dom_hi.y,k,dest_comp);
                } else if (hi_edge_kind == AtmSimBCType::reflect_even) {
                    dest_arr(i,j,k,dest_comp) =  dest_arr(i,mirror_j,k,dest_comp);
                }
            }
        );
    }

    if (!wraps_x)
    {
        Box box_xlo(bx);  box_xlo.setBig  (0,dom_lo.x-1);
        Box box_xhi(bx);  box_xhi.setSmall(0,dom_hi.x+1);
        if (box_xlo.smallEnd(2) != domain.smallEnd(2)) box_xlo.growLo(2,nghost[2]);
        if (box_xlo.bigEnd(2)   != domain.bigEnd(2))   box_xlo.growHi(2,nghost[2]);
        if (box_xhi.smallEnd(2) != domain.smallEnd(2)) box_xhi.growLo(2,nghost[2]);
        if (box_xhi.bigEnd(2)   != domain.bigEnd(2))   box_xhi.growHi(2,nghost[2]);
        ParallelFor(
            box_xlo, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
            {
                int dest_comp = n;
                int lo_edge_kind = edge_rec_ptr[n].lo(0);
                int mirror_i = 2*dom_lo.x - 1 - i;
                if (lo_edge_kind == AtmSimBCType::foextrap) {
                    dest_arr(i,j,k,dest_comp) =  dest_arr(dom_lo.x,j,k,dest_comp);
                } else if (lo_edge_kind == AtmSimBCType::open) {
                    dest_arr(i,j,k,dest_comp) =  dest_arr(dom_lo.x,j,k,dest_comp);
                } else if (lo_edge_kind == AtmSimBCType::reflect_even) {
                    dest_arr(i,j,k,dest_comp) =  dest_arr(mirror_i,j,k,dest_comp);
                } else if (lo_edge_kind == AtmSimBCType::reflect_odd) {
                    dest_arr(i,j,k,dest_comp) = -dest_arr(mirror_i,j,k,dest_comp);
                } else if (lo_edge_kind == AtmSimBCType::hoextrap) {
                    Real ghost_dist_i = static_cast<Real>(dom_lo.x - i);
                    dest_arr(i,j,k,dest_comp) = (one + ghost_dist_i)*dest_arr(dom_lo.x,j,k,dest_comp) - ghost_dist_i*dest_arr(dom_lo.x+1,j,k,dest_comp) ;
                }
            },
            box_xhi, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
            {
                int dest_comp = n;
                int hi_edge_kind = edge_rec_ptr[n].hi(0);
                int mirror_i =  2*dom_hi.x + 1 - i;
                if (hi_edge_kind == AtmSimBCType::foextrap) {
                    dest_arr(i,j,k,dest_comp) =  dest_arr(dom_hi.x,j,k,dest_comp);
                } else if (hi_edge_kind == AtmSimBCType::open) {
                    dest_arr(i,j,k,dest_comp) =  dest_arr(dom_hi.x,j,k,dest_comp);
                } else if (hi_edge_kind == AtmSimBCType::reflect_even) {
                    dest_arr(i,j,k,dest_comp) =  dest_arr(mirror_i,j,k,dest_comp);
                } else if (hi_edge_kind == AtmSimBCType::reflect_odd) {
                    dest_arr(i,j,k,dest_comp) = -dest_arr(mirror_i,j,k,dest_comp);
                } else if (hi_edge_kind == AtmSimBCType::hoextrap) {
                    Real ghost_dist_i = static_cast<Real>(i - dom_hi.x);
                    dest_arr(i,j,k,dest_comp) = (one + ghost_dist_i)*dest_arr(dom_hi.x,j,k,dest_comp) - ghost_dist_i*dest_arr(dom_hi.x-1,j,k,dest_comp) ;
                }
            }
        );
    }

    if (!cyclic_in_y)
    {
        Box box_ylo(bx);  box_ylo.setBig  (1,dom_lo.y-1);
        Box box_yhi(bx);  box_yhi.setSmall(1,dom_hi.y+1);
        if (box_ylo.smallEnd(2) != domain.smallEnd(2)) box_ylo.growLo(2,nghost[2]);
        if (box_ylo.bigEnd(2)   != domain.bigEnd(2))   box_ylo.growHi(2,nghost[2]);
        if (box_yhi.smallEnd(2) != domain.smallEnd(2)) box_yhi.growLo(2,nghost[2]);
        if (box_yhi.bigEnd(2)   != domain.bigEnd(2))   box_yhi.growHi(2,nghost[2]);
        ParallelFor(
            box_ylo, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
            {
                int dest_comp = n;
                int lo_edge_kind = edge_rec_ptr[n].lo(1);
                int mirror_j = 2*dom_lo.y - 1 - j;
                if (lo_edge_kind == AtmSimBCType::foextrap) {
                    dest_arr(i,j,k,dest_comp) =  dest_arr(i,dom_lo.y,k,dest_comp);
                } else if (lo_edge_kind == AtmSimBCType::open) {
                    dest_arr(i,j,k,dest_comp) =  dest_arr(i,dom_lo.y,k,dest_comp);
                } else if (lo_edge_kind == AtmSimBCType::reflect_even) {
                    dest_arr(i,j,k,dest_comp) =  dest_arr(i,mirror_j,k,dest_comp);
                } else if (lo_edge_kind == AtmSimBCType::reflect_odd) {
                    dest_arr(i,j,k,dest_comp) = -dest_arr(i,mirror_j,k,dest_comp);
                } else if (lo_edge_kind == AtmSimBCType::hoextrap) {
                    Real ghost_dist_j = static_cast<Real>(dom_lo.y - j);
                    dest_arr(i,j,k,dest_comp) = (one + ghost_dist_j)*dest_arr(i,dom_lo.y,k,dest_comp) - ghost_dist_j*dest_arr(i,dom_lo.y+1,k,dest_comp) ;
                }

            },
            box_yhi, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
            {
                int dest_comp = n;
                int hi_edge_kind = edge_rec_ptr[n].hi(1);
                int mirror_j =  2*dom_hi.y + 1 - j;
                if (hi_edge_kind == AtmSimBCType::foextrap) {
                    dest_arr(i,j,k,dest_comp) =  dest_arr(i,dom_hi.y,k,dest_comp);
                } else if (hi_edge_kind == AtmSimBCType::open) {
                    dest_arr(i,j,k,dest_comp) =  dest_arr(i,dom_hi.y,k,dest_comp);
                } else if (hi_edge_kind == AtmSimBCType::reflect_even) {
                    dest_arr(i,j,k,dest_comp) =  dest_arr(i,mirror_j,k,dest_comp);
                } else if (hi_edge_kind == AtmSimBCType::reflect_odd) {
                    dest_arr(i,j,k,dest_comp) = -dest_arr(i,mirror_j,k,dest_comp);
                } else if (hi_edge_kind == AtmSimBCType::hoextrap) {
                    Real ghost_dist_j = static_cast<Real>(j - dom_hi.y);
                    dest_arr(i,j,k,dest_comp) = (one + ghost_dist_j)*dest_arr(i,dom_hi.y,k,dest_comp) - ghost_dist_j*dest_arr(i,dom_hi.y-1,k,dest_comp);
                }
            }
        );
    }

    if (m_terrain_enabled && z_node_heights && ncomp == ReferenceProfile::num_comps)
    {
        auto is_extrap_kind = [] (int bc_type) {
            return (bc_type == AtmSimBCType::foextrap || bc_type == AtmSimBCType::open ||
                    bc_type == AtmSimBCType::hoextrap);
        };

        const bool lo_x_extrap = !wraps_x && is_extrap_kind(bcrs[0].lo(0));
        const bool hi_x_extrap = !wraps_x && is_extrap_kind(bcrs[0].hi(0));
        const bool lo_y_extrap = !cyclic_in_y && is_extrap_kind(bcrs[0].lo(1));
        const bool hi_y_extrap = !cyclic_in_y && is_extrap_kind(bcrs[0].hi(1));

        if (lo_x_extrap || hi_x_extrap || lo_y_extrap || hi_y_extrap)
        {
            Box gbx(bx);
            if (gbx.smallEnd(2) != domain.smallEnd(2)) gbx.growLo(2,nghost[2]);
            if (gbx.bigEnd(2)   != domain.bigEnd(2))   gbx.growHi(2,nghost[2]);
            gbx.setSmall(2, amrex::max(gbx.smallEnd(2), dom_lo.z));
            gbx.setBig  (2, amrex::min(gbx.bigEnd(2)  , dom_hi.z));

            const Real rd_cp_ratio   = m_rdOverCp;
            const Real grav_accel = m_gravity_accel;

            ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                const bool beyond_lo_x = (i < dom_lo.x);
                const bool beyond_hi_x = (i > dom_hi.x);
                const bool beyond_lo_y = (j < dom_lo.y);
                const bool beyond_hi_y = (j > dom_hi.y);

                if (!(beyond_lo_x || beyond_hi_x || beyond_lo_y || beyond_hi_y)) { return; }

                if (beyond_lo_x && !lo_x_extrap) { return; }
                if (beyond_hi_x && !hi_x_extrap) { return; }
                if (beyond_lo_y && !lo_y_extrap) { return; }
                if (beyond_hi_y && !hi_y_extrap) { return; }

                const int ir = amrex::min(amrex::max(i,dom_lo.x),dom_hi.x);
                const int jr = amrex::min(amrex::max(j,dom_lo.y),dom_hi.y);

                auto zcc = [=] (int ii, int jj, int kk) {
                    return Real(0.125) * ( z_node_heights(ii,jj  ,kk  ) + z_node_heights(ii+1,jj  ,kk  )
                                         + z_node_heights(ii,jj+1,kk  ) + z_node_heights(ii+1,jj+1,kk  )
                                         + z_node_heights(ii,jj  ,kk+1) + z_node_heights(ii+1,jj  ,kk+1)
                                         + z_node_heights(ii,jj+1,kk+1) + z_node_heights(ii+1,jj+1,kk+1) );
                };

                const Real height_gap = zcc(i,j,k) - zcc(ir,jr,k);

                if (height_gap == Real(0.0)) { return; }

                const Real  base_dens_ref = dest_arr(ir,jr,k,ReferenceProfile::base_density_comp );
                const Real  base_pres_ref = dest_arr(ir,jr,k,ReferenceProfile::pbase_comp );
                const Real base_theta_ref = dest_arr(ir,jr,k,ReferenceProfile::base_theta_comp);
                const Real base_vapor_ref = dest_arr(ir,jr,k,ReferenceProfile::base_vapor_comp);

                if (!(base_pres_ref > Real(0.0)) || !(base_dens_ref > Real(0.0)) || !(base_theta_ref > Real(0.0))) { return; }

                const Real base_pres_new = base_pres_ref * std::exp(-grav_accel * height_gap * base_dens_ref / base_pres_ref);

                dest_arr(i,j,k,ReferenceProfile::pbase_comp ) = base_pres_new;
                dest_arr(i,j,k,ReferenceProfile::base_theta_comp) = base_theta_ref;
                dest_arr(i,j,k,ReferenceProfile::base_vapor_comp) = base_vapor_ref;
                dest_arr(i,j,k,ReferenceProfile::ref_exner_comp) = getExnerFromPressure(base_pres_new, rd_cp_ratio);
                dest_arr(i,j,k,ReferenceProfile::base_density_comp ) = getRhoFromThetaPressure(base_theta_ref, base_pres_new,
                                                                           rd_cp_ratio, base_vapor_ref);
            });
        }
    }

    Gpu::streamSynchronize();
}

void AtmSimBoundaryFiller_base::fill_vertical_base_edges (const Array4<Real>& dest_arr,
                                                         const Array4<Real const>&  ,
                                                         const Box& bx,
                                                         const Box& domain,
                                                         int ncomp,
                                                         const IntVect&  )
{
    BL_PROFILE_VAR("fill_vertical_base()",fill_vertical_base);

    const auto& dom_lo = lbound(domain);
    const auto& dom_hi = ubound(domain);

    Box z_lo_ghost_box(bx); z_lo_ghost_box.setBig(2,dom_lo.z-1);
    Box z_hi_ghost_box(bx); z_hi_ghost_box.setSmall(2,dom_hi.z+1);
    ParallelFor(
        z_lo_ghost_box, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
        {
            dest_arr(i,j,k,n) = dest_arr(i,j,dom_lo.z,n);
        },
        z_hi_ghost_box, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
        {
            dest_arr(i,j,k,n) = dest_arr(i,j,dom_hi.z,n);
        }
    );
}
