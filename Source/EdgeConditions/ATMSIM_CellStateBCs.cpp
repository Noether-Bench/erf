#include "AMReX_PhysBCFunct.H"
#include "AtmSim_PhysBCFunctor.H"
#include "ATMSIM_TerrainGeometry.H"

using namespace amrex;

namespace {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int bc_record_slot (int state_comp) noexcept
{
    int slot = (state_comp >= RhoTracer_comp && state_comp < RhoTracer_comp+NTRACERS) ?
               BoundaryFieldIds::RhoTracer_bc_comp : state_comp;
    if (slot > BoundaryFieldIds::RhoTracer_bc_comp) slot -= (NTRACERS-1);
    return slot;
}

}


void AtmSimBoundaryFiller_cons::fill_lateral_cons_bcs (const Array4<Real>& dest_arr,
                                                   const Array4<Real const>& wind_u_arr,
                                                   const Array4<Real const>& wind_v_arr,
                                                   const Box& bx, const Box& domain,
                                                   int icomp, int ncomp, IntVect ng,
                                                   const double  )
{
    BL_PROFILE_VAR("fill_lateral_cons_bcs()",fill_lateral_cons_bcs);
    const auto& dom_lo = lbound(domain);
    const auto& dom_hi = ubound(domain);

    const auto& wind_u_lo = lbound(wind_u_arr);
    const auto& wind_u_hi = ubound(wind_u_arr);
    const auto& wind_v_lo = lbound(wind_v_arr);
    const auto& wind_v_hi = ubound(wind_v_arr);


    Vector<BCRec> bcrs(ncomp);

    GpuArray<GpuArray<Real, AMREX_SPACEDIM*2>,NBOUNDARY_max> dirichlet_vals_d;

    const int* bxlo = bx.loVect();
    const int* bxhi = bx.hiVect();
    const int* dlo  = domain.loVect();
    const int* dhi  = domain.hiVect();

    for (int nc = 0; nc < ncomp; nc++)
    {
        int edge_comp = bc_record_slot(icomp+nc);
        for (int dir = 0; dir < AMREX_SPACEDIM; dir++)
        {
            bcrs[nc].setLo(dir, ( bxlo[dir]<=dlo[dir]
                                 ? m_domain_bc_records[edge_comp].lo(dir) : BCType::int_dir ));
            bcrs[nc].setHi(dir, ( bxhi[dir]>=dhi[dir]
                                 ? m_domain_bc_records[edge_comp].hi(dir) : BCType::int_dir ));
        }

        for (int ori = 0; ori < 2*AMREX_SPACEDIM; ori++) {
            dirichlet_vals_d[edge_comp][ori]  = m_bc_fixed_vals[edge_comp][ori];
        }
    }

    Gpu::DeviceVector<BCRec> edge_recs_dev(ncomp);
    Gpu::copyAsync(Gpu::hostToDevice, bcrs.begin(), bcrs.end(), edge_recs_dev.begin());
    const BCRec* edge_rec_ptr = edge_recs_dev.data();

    GeometryData const& geomdata = m_geom.data();
    bool wraps_x = geomdata.isPeriodic(0);
    bool cyclic_in_y = geomdata.isPeriodic(1);

    const GpuArray<int,AMREX_SPACEDIM*2> pot_temp_src = m_theta_from_file;
    GpuArray<int,6>  density_is_dirichlet;
    GpuArray<Real,6> density_dirichlet_val;
    for (OrientationIter oit; oit; ++oit) {
        const Orientation ori = oit();
        density_is_dirichlet[ori]  = face_rho_is_fixed_value(ori) ? 1 : 0;
        density_dirichlet_val[ori] = m_bc_fixed_vals[BoundaryFieldIds::ConsDensity_bc_comp][ori];
    }
    const GpuArray<int,AMREX_SPACEDIM*2>  pseudo_incomp_inflow_mode  = m_inflow_face_flags;
    const GpuArray<Real,AMREX_SPACEDIM*2> face_inflow_theta = m_inflow_theta_vals;
    const bool dest_has_theta_comp = (dest_arr.nComp() > RhoPotTemp_comp);


    if (!wraps_x)
    {
        Real* pot_temp_bc_ptr = m_theta_bc_data;
        Box box_xlo(bx);  box_xlo.setBig  (0,dom_lo.x-1);
        Box box_xhi(bx);  box_xhi.setSmall(0,dom_hi.x+1);
        box_xlo.grow(2,ng[2]);
        box_xhi.grow(2,ng[2]);
        ParallelFor(
            box_xlo, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
            {
                int dest_comp = icomp+n;
                int vert_profile_idx = amrex::min(amrex::max(k, dom_lo.z), dom_hi.z) - dom_lo.z;
                int edge_comp = bc_record_slot(dest_comp);
                int lo_edge_kind = edge_rec_ptr[n].lo(0);
                const Real density_ghost = (pseudo_incomp_inflow_mode[0] && dest_has_theta_comp)
                    ? dest_arr(dom_lo.x,j,k,RhoPotTemp_comp) /
                      ((pot_temp_src[0] == 2 && pot_temp_bc_ptr) ? pot_temp_bc_ptr[vert_profile_idx] : face_inflow_theta[0])
                    : dest_arr(dom_lo.x,j,k,ConsDensity_comp);

                if ( (lo_edge_kind == AtmSimBCType::ext_dir) ||
                     (lo_edge_kind == AtmSimBCType::ext_dir_flow_aware && wind_u_arr(dom_lo.x,Clamp(j,wind_u_lo.y,wind_u_hi.y),Clamp(k,wind_u_lo.z,wind_u_hi.z)) >= zero) )
                {
                    if ((dest_comp == ConsDensity_comp) && !density_is_dirichlet[0]) {
                        dest_arr(i,j,k,dest_comp) = density_ghost;
                    } else if ((dest_comp == RhoPotTemp_comp) && pot_temp_bc_ptr && pot_temp_src[0] != 0) {
                        const Real density_theta_fill = (pot_temp_src[0] == 2)
                                          ? (density_is_dirichlet[0] ? density_dirichlet_val[0] : density_ghost)
                                          : Real(1.0);
                        dest_arr(i,j,k,dest_comp) = density_theta_fill * pot_temp_bc_ptr[vert_profile_idx];
                    } else {
                        const Real y_momentum_arr = (lo_edge_kind == AtmSimBCType::ext_dir_flow_aware && !density_is_dirichlet[0])
                                         ? density_ghost : Real(1.0);
                        dest_arr(i,j,k,dest_comp) = y_momentum_arr * dirichlet_vals_d[edge_comp][0];
                    }
                } else if (lo_edge_kind == AtmSimBCType::ext_dir_primitive) {
                    Real rho = density_is_dirichlet[0] ? density_dirichlet_val[0] : density_ghost;
                    if ((dest_comp == RhoPotTemp_comp) && pot_temp_bc_ptr && pot_temp_src[0] == 2) {
                        dest_arr(i,j,k,dest_comp) = rho * pot_temp_bc_ptr[vert_profile_idx];
                    } else {
                        dest_arr(i,j,k,dest_comp) = rho * dirichlet_vals_d[edge_comp][0];
                    }
                } else if (lo_edge_kind == AtmSimBCType::ext_dir_flow_aware) {
                    dest_arr(i,j,k,dest_comp) = dest_arr(dom_lo.x,j,k,dest_comp);
                }
            },
            box_xhi, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
            {
                int dest_comp = icomp+n;
                int vert_profile_idx = amrex::min(amrex::max(k, dom_lo.z), dom_hi.z) - dom_lo.z;
                int edge_comp = bc_record_slot(dest_comp);
                int hi_edge_kind = edge_rec_ptr[n].hi(0);
                const Real density_ghost = (pseudo_incomp_inflow_mode[3] && dest_has_theta_comp)
                    ? dest_arr(dom_hi.x,j,k,RhoPotTemp_comp) /
                      ((pot_temp_src[3] == 2 && pot_temp_bc_ptr) ? pot_temp_bc_ptr[vert_profile_idx] : face_inflow_theta[3])
                    : dest_arr(dom_hi.x,j,k,ConsDensity_comp);

                if ( (hi_edge_kind == AtmSimBCType::ext_dir) ||
                     (hi_edge_kind == AtmSimBCType::ext_dir_flow_aware && wind_u_arr(dom_hi.x+1,Clamp(j,wind_u_lo.y,wind_u_hi.y),Clamp(k,wind_u_lo.z,wind_u_hi.z)) <= zero) )
                {
                    if ((dest_comp == ConsDensity_comp) && !density_is_dirichlet[3]) {
                        dest_arr(i,j,k,dest_comp) = density_ghost;
                    } else if ((dest_comp == RhoPotTemp_comp) && pot_temp_bc_ptr && pot_temp_src[3] != 0) {
                        const Real density_theta_fill = (pot_temp_src[3] == 2)
                                          ? (density_is_dirichlet[3] ? density_dirichlet_val[3] : density_ghost)
                                          : Real(1.0);
                        dest_arr(i,j,k,dest_comp) = density_theta_fill * pot_temp_bc_ptr[vert_profile_idx];
                    } else {
                        const Real y_momentum_arr = (hi_edge_kind == AtmSimBCType::ext_dir_flow_aware && !density_is_dirichlet[3])
                                         ? density_ghost : Real(1.0);
                        dest_arr(i,j,k,dest_comp) = y_momentum_arr * dirichlet_vals_d[edge_comp][3];
                    }
                } else if (hi_edge_kind == AtmSimBCType::ext_dir_primitive) {
                    Real rho = density_is_dirichlet[3] ? density_dirichlet_val[3] : density_ghost;
                    if ((dest_comp == RhoPotTemp_comp) && pot_temp_bc_ptr && pot_temp_src[3] == 2) {
                        dest_arr(i,j,k,dest_comp) = rho * pot_temp_bc_ptr[vert_profile_idx];
                    } else {
                        dest_arr(i,j,k,dest_comp) = rho * dirichlet_vals_d[edge_comp][3];
                    }
                } else if (hi_edge_kind == AtmSimBCType::ext_dir_flow_aware) {
                    dest_arr(i,j,k,dest_comp) = dest_arr(dom_hi.x,j,k,dest_comp);
                }
            }
        );
    }

    if (!cyclic_in_y)
    {
        Real* pot_temp_bc_ptr = m_theta_bc_data;
        Box box_ylo(bx);  box_ylo.setBig  (1,dom_lo.y-1);
        Box box_yhi(bx);  box_yhi.setSmall(1,dom_hi.y+1);
        box_ylo.grow(2,ng[2]);
        box_yhi.grow(2,ng[2]);

        ParallelFor(
            box_ylo, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
            {
                int dest_comp = icomp+n;
                int vert_profile_idx = amrex::min(amrex::max(k, dom_lo.z), dom_hi.z) - dom_lo.z;
                int edge_comp = bc_record_slot(dest_comp);
                int lo_edge_kind = edge_rec_ptr[n].lo(1);
                const Real density_ghost = (pseudo_incomp_inflow_mode[1] && dest_has_theta_comp)
                    ? dest_arr(i,dom_lo.y,k,RhoPotTemp_comp) /
                      ((pot_temp_src[1] == 2 && pot_temp_bc_ptr) ? pot_temp_bc_ptr[vert_profile_idx] : face_inflow_theta[1])
                    : dest_arr(i,dom_lo.y,k,ConsDensity_comp);
                if ( (lo_edge_kind == AtmSimBCType::ext_dir) ||
                     (lo_edge_kind == AtmSimBCType::ext_dir_flow_aware && wind_v_arr(Clamp(i,wind_v_lo.x,wind_v_hi.x),dom_lo.y,Clamp(k,wind_v_lo.z,wind_v_hi.z)) >= zero) )
                {
                    if ((dest_comp == ConsDensity_comp) && !density_is_dirichlet[1]) {
                        dest_arr(i,j,k,dest_comp) = density_ghost;
                    } else if ((dest_comp == RhoPotTemp_comp) && pot_temp_bc_ptr && pot_temp_src[1] != 0) {
                        const Real density_theta_fill = (pot_temp_src[1] == 2)
                                          ? (density_is_dirichlet[1] ? density_dirichlet_val[1] : density_ghost)
                                          : Real(1.0);
                        dest_arr(i,j,k,dest_comp) = density_theta_fill * pot_temp_bc_ptr[vert_profile_idx];
                    } else {
                        const Real y_momentum_arr = (lo_edge_kind == AtmSimBCType::ext_dir_flow_aware && !density_is_dirichlet[1])
                                         ? density_ghost : Real(1.0);
                        dest_arr(i,j,k,dest_comp) = y_momentum_arr * dirichlet_vals_d[edge_comp][1];
                    }
                } else if (lo_edge_kind == AtmSimBCType::ext_dir_primitive) {
                    Real rho = density_is_dirichlet[1] ? density_dirichlet_val[1] : density_ghost;
                    if ((dest_comp == RhoPotTemp_comp) && pot_temp_bc_ptr && pot_temp_src[1] == 2) {
                        dest_arr(i,j,k,dest_comp) = rho * pot_temp_bc_ptr[vert_profile_idx];
                    } else {
                        dest_arr(i,j,k,dest_comp) = rho * dirichlet_vals_d[edge_comp][1];
                    }
                } else if (lo_edge_kind == AtmSimBCType::ext_dir_flow_aware) {
                    dest_arr(i,j,k,dest_comp) = dest_arr(i,dom_lo.y,k,dest_comp);
                }
            },
            box_yhi, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
            {
                int dest_comp = icomp+n;
                int vert_profile_idx = amrex::min(amrex::max(k, dom_lo.z), dom_hi.z) - dom_lo.z;
                int edge_comp = bc_record_slot(dest_comp);
                int hi_edge_kind = edge_rec_ptr[n].hi(1);
                const Real density_ghost = (pseudo_incomp_inflow_mode[4] && dest_has_theta_comp)
                    ? dest_arr(i,dom_hi.y,k,RhoPotTemp_comp) /
                      ((pot_temp_src[4] == 2 && pot_temp_bc_ptr) ? pot_temp_bc_ptr[vert_profile_idx] : face_inflow_theta[4])
                    : dest_arr(i,dom_hi.y,k,ConsDensity_comp);
                if ( (hi_edge_kind == AtmSimBCType::ext_dir) ||
                     (hi_edge_kind == AtmSimBCType::ext_dir_flow_aware && wind_v_arr(Clamp(i,wind_v_lo.x,wind_v_hi.x),dom_hi.y+1,Clamp(k,wind_v_lo.z,wind_v_hi.z)) <= zero) )
                {
                    if ((dest_comp == ConsDensity_comp) && !density_is_dirichlet[4]) {
                        dest_arr(i,j,k,dest_comp) = density_ghost;
                    } else if ((dest_comp == RhoPotTemp_comp) && pot_temp_bc_ptr && pot_temp_src[4] != 0) {
                        const Real density_theta_fill = (pot_temp_src[4] == 2)
                                          ? (density_is_dirichlet[4] ? density_dirichlet_val[4] : density_ghost)
                                          : Real(1.0);
                        dest_arr(i,j,k,dest_comp) = density_theta_fill * pot_temp_bc_ptr[vert_profile_idx];
                    } else {
                        const Real y_momentum_arr = (hi_edge_kind == AtmSimBCType::ext_dir_flow_aware && !density_is_dirichlet[4])
                                         ? density_ghost : Real(1.0);
                        dest_arr(i,j,k,dest_comp) = y_momentum_arr * dirichlet_vals_d[edge_comp][4];
                    }
                } else if (hi_edge_kind == AtmSimBCType::ext_dir_primitive) {
                    Real rho = density_is_dirichlet[4] ? density_dirichlet_val[4] : density_ghost;
                    if ((dest_comp == RhoPotTemp_comp) && pot_temp_bc_ptr && pot_temp_src[4] == 2) {
                        dest_arr(i,j,k,dest_comp) = rho * pot_temp_bc_ptr[vert_profile_idx];
                    } else {
                        dest_arr(i,j,k,dest_comp) = rho * dirichlet_vals_d[edge_comp][4];
                    }
                } else if (hi_edge_kind == AtmSimBCType::ext_dir_flow_aware) {
                    dest_arr(i,j,k,dest_comp) = dest_arr(i,dom_hi.y,k,dest_comp);
                }
            }
        );
    }

    if (!wraps_x)
    {
        Box box_xlo(bx);  box_xlo.setBig  (0,dom_lo.x-1);
        Box box_xhi(bx);  box_xhi.setSmall(0,dom_hi.x+1);
        if (box_xlo.smallEnd(2) != domain.smallEnd(2)) box_xlo.growLo(2,ng[2]);
        if (box_xlo.bigEnd(2)   != domain.bigEnd(2))   box_xlo.growHi(2,ng[2]);
        if (box_xhi.smallEnd(2) != domain.smallEnd(2)) box_xhi.growLo(2,ng[2]);
        if (box_xhi.bigEnd(2)   != domain.bigEnd(2))   box_xhi.growHi(2,ng[2]);
        ParallelFor(
            box_xlo, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
            {
                int dest_comp = icomp+n;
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
                    dest_arr(i,j,k,dest_comp) = (one + ghost_dist_i)*dest_arr(dom_lo.x,j,k,dest_comp) - ghost_dist_i*dest_arr(dom_lo.x+1,j,k,dest_comp);
                }
            },
            box_xhi, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
            {
                int dest_comp = icomp+n;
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
                    dest_arr(i,j,k,dest_comp) = (one + ghost_dist_i)*dest_arr(dom_hi.x,j,k,dest_comp) - ghost_dist_i*dest_arr(dom_hi.x-1,j,k,dest_comp);
                }
            }
        );
    }

    if (!cyclic_in_y)
    {
        Box box_ylo(bx);  box_ylo.setBig  (1,dom_lo.y-1);
        Box box_yhi(bx);  box_yhi.setSmall(1,dom_hi.y+1);
        if (box_ylo.smallEnd(2) != domain.smallEnd(2)) box_ylo.growLo(2,ng[2]);
        if (box_ylo.bigEnd(2)   != domain.bigEnd(2))   box_ylo.growHi(2,ng[2]);
        if (box_yhi.smallEnd(2) != domain.smallEnd(2)) box_yhi.growLo(2,ng[2]);
        if (box_yhi.bigEnd(2)   != domain.bigEnd(2))   box_yhi.growHi(2,ng[2]);
        ParallelFor(
            box_ylo, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
            {
                int dest_comp = icomp+n;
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
                    dest_arr(i,j,k,dest_comp) = (one + ghost_dist_j)*dest_arr(i,dom_lo.y,k,dest_comp) - ghost_dist_j*dest_arr(i,dom_lo.y+1,k,dest_comp);
                }

            },
            box_yhi, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
            {
                int dest_comp = icomp+n;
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
    Gpu::streamSynchronize();
}

AtmSimBoundaryFiller_cons::PerturbExtrapFaces
AtmSimBoundaryFiller_cons::classify_extrap_faces (int icomp, int ncomp) const
{
    AMREX_ALWAYS_ASSERT(ncomp <= NCOMP_max);

    auto bc_kind_of_face = [&] (int edge_comp, int ori) {
        const int dir = ori % 3;
        return (ori < 3) ? m_domain_bc_records[edge_comp].lo(dir) : m_domain_bc_records[edge_comp].hi(dir);
    };

    PerturbExtrapFaces faces;
    for (int ori : {0, 1, 3, 4}) {
        if (m_geom.isPeriodic(ori % 3)) { continue; }
        const int t = bc_kind_of_face(BoundaryFieldIds::ConsDensity_bc_comp, ori);
        faces.density_bc_kind[ori] = t;
        faces.mode[ori] = (t == AtmSimBCType::foextrap || t == AtmSimBCType::open) ? PerturbExtrapFaces::zeroth_order
                        : (t == AtmSimBCType::hoextrap)                          ? PerturbExtrapFaces::linear
                        : (t == AtmSimBCType::ext_dir_flow_aware)                    ? PerturbExtrapFaces::upwind
                        :                                                       PerturbExtrapFaces::none;
        if (faces.mode[ori] == PerturbExtrapFaces::none) { continue; }
        for (int n = 0; n < ncomp; n++) {
            if (bc_kind_of_face(conserved_to_bc_comp(icomp+n), ori) == t) { faces.comp[n] |= (1 << ori); }
        }
    }
    return faces;
}

void AtmSimBoundaryFiller_cons::fill_lateral_cons_perturb_extrap (const Array4<Real>& dest_arr,
                                                           const Array4<Real const>& reference_state_arr,
                                                           const Array4<Real const>& wind_u_arr,
                                                           const Array4<Real const>& wind_v_arr,
                                                           const Box& bx, const Box& domain,
                                                           int icomp, int ncomp, IntVect ng,
                                                           const PerturbExtrapFaces& faces)
{
    BL_PROFILE("fill_lateral_cons_perturb_extrap()");

    bool any = false;
    for (int ori : {0, 1, 3, 4}) { any = any || (faces.mode[ori] != PerturbExtrapFaces::none); }
    if (!any) { return; }

    const auto density_bc_kind = faces.density_bc_kind;
    const auto mode     = faces.mode;
    const auto face_comp_mask = faces.comp;

    GeometryData const& geomdata = m_geom.data();
    const bool wraps_x = geomdata.isPeriodic(0);
    const bool cyclic_in_y = geomdata.isPeriodic(1);

    const auto& dom_lo = lbound(domain);
    const auto& dom_hi = ubound(domain);

    const auto& wind_u_lo = lbound(wind_u_arr);
    const auto& wind_u_hi = ubound(wind_u_arr);
    const auto& wind_v_lo = lbound(wind_v_arr);
    const auto& wind_v_hi = ubound(wind_v_arr);

    const int num_dest_comps = dest_arr.nComp();

    Box gbx(bx);
    if (gbx.smallEnd(2) != domain.smallEnd(2)) gbx.growLo(2,ng[2]);
    if (gbx.bigEnd(2)   != domain.bigEnd(2))   gbx.growHi(2,ng[2]);
    gbx.setSmall(2, amrex::max(gbx.smallEnd(2), dom_lo.z));
    gbx.setBig  (2, amrex::min(gbx.bigEnd(2)  , dom_hi.z));

    ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
    {
        const int ox = (wraps_x) ? -1 : (i < dom_lo.x) ? 0 : (i > dom_hi.x) ? 3 : -1;
        const int oy = (cyclic_in_y) ? -1 : (j < dom_lo.y) ? 1 : (j > dom_hi.y) ? 4 : -1;
        if (ox < 0 && oy < 0) { return; }

        auto is_dirichlet = [] (int t) {
            return (t == AtmSimBCType::ext_dir || t == AtmSimBCType::ext_dir_flow_aware || t == AtmSimBCType::ext_dir_primitive);
        };
        auto is_other = [] (int t) {
            return (t == AtmSimBCType::foextrap || t == AtmSimBCType::open || t == AtmSimBCType::hoextrap ||
                    t == AtmSimBCType::reflect_even || t == AtmSimBCType::reflect_odd);
        };
        int ori = -1;
        if      (oy >= 0 && is_other    (density_bc_kind[oy])) { ori = oy; }
        else if (ox >= 0 && is_other    (density_bc_kind[ox])) { ori = ox; }
        else if (oy >= 0 && is_dirichlet(density_bc_kind[oy])) { ori = oy; }
        else if (ox >= 0 && is_dirichlet(density_bc_kind[ox])) { ori = ox; }
        if (ori < 0 || mode[ori] == PerturbExtrapFaces::none) { return; }

        const int  dir = ori % 3;
        const bool lo  = (ori < 3);

        if (mode[ori] == PerturbExtrapFaces::upwind) {
            const Real vn = (dir == 0)
                ? wind_u_arr(lo ? dom_lo.x : dom_hi.x+1, Clamp(j,wind_u_lo.y,wind_u_hi.y), Clamp(k,wind_u_lo.z,wind_u_hi.z))
                : wind_v_arr(Clamp(i,wind_v_lo.x,wind_v_hi.x), lo ? dom_lo.y : dom_hi.y+1, Clamp(k,wind_v_lo.z,wind_v_hi.z));
            if (lo ? (vn >= Real(0.0)) : (vn <= Real(0.0))) { return; }
        }
        const bool lin = (mode[ori] == PerturbExtrapFaces::linear);

        int i1 = i, j1 = j, i2 = i, j2 = j;
        Real delta;
        if (dir == 0) {
            i1 = lo ? dom_lo.x : dom_hi.x;
            i2 = lo ? dom_lo.x+1 : dom_hi.x-1;
            delta = static_cast<Real>(lo ? dom_lo.x - i : i - dom_hi.x);
        } else {
            j1 = lo ? dom_lo.y : dom_hi.y;
            j2 = lo ? dom_lo.y+1 : dom_hi.y-1;
            delta = static_cast<Real>(lo ? dom_lo.y - j : j - dom_hi.y);
        }
        if (!reference_state_arr.contains(i,j,k) || !reference_state_arr.contains(i1,j1,k) ||
            (lin && !reference_state_arr.contains(i2,j2,k))) { return; }

        const Real ref_dens_g = reference_state_arr(i ,j ,k,ReferenceProfile::base_density_comp);
        const Real ref_dens_1 = reference_state_arr(i1,j1,k,ReferenceProfile::base_density_comp);
        const Real ref_dens_2 = (lin) ? reference_state_arr(i2,j2,k,ReferenceProfile::base_density_comp) : ref_dens_1;

        if (( lin && ref_dens_1 == ref_dens_2) || (!lin && ref_dens_g == ref_dens_1)) { return; }
        if (!(ref_dens_g > Real(0.0)) || !(ref_dens_1 > Real(0.0)) || !(ref_dens_2 > Real(0.0))) { return; }

        const Real rho_1 = dest_arr(i1,j1,k,ConsDensity_comp);
        const Real rho_2 = (lin) ? dest_arr(i2,j2,k,ConsDensity_comp) : rho_1;
        if (!(rho_1 > Real(0.0)) || !(rho_2 > Real(0.0))) { return; }

        auto extrap = [=] (Real f1, Real f2) {
            return (lin) ? (Real(1.0) + delta) * f1 - delta * f2 : f1;
        };

        const Real density_g = ref_dens_g + extrap(rho_1 - ref_dens_1, rho_2 - ref_dens_2);
        if (!(density_g > Real(0.0))) { return; }

        for (int n = 0; n < ncomp; n++) {
            if ((face_comp_mask[n] & (1 << ori)) == 0) { continue; }
            const int nc = icomp + n;
            if (nc == ConsDensity_comp) { dest_arr(i,j,k,nc) = density_g; continue; }

            int bcomp = -1;
            if (nc == RhoPotTemp_comp) { bcomp = ReferenceProfile::base_theta_comp; }
            else if (nc == RhoMoist1_comp && nc < num_dest_comps) { bcomp = ReferenceProfile::base_vapor_comp; }

            const Real specific_1 = dest_arr(i1,j1,k,nc) / rho_1;
            const Real specific_2 = (lin) ? dest_arr(i2,j2,k,nc) / rho_2 : specific_1;
            Real specific_g;
            if (bcomp >= 0) {
                const Real b_g = reference_state_arr(i ,j ,k,bcomp);
                const Real b_1 = reference_state_arr(i1,j1,k,bcomp);
                const Real b_2 = (lin) ? reference_state_arr(i2,j2,k,bcomp) : b_1;
                specific_g = b_g + extrap(specific_1 - b_1, specific_2 - b_2);
            } else {
                specific_g = extrap(specific_1, specific_2);
            }
            dest_arr(i,j,k,nc) = density_g * specific_g;
        }
    });
    Gpu::streamSynchronize();
}


void AtmSimBoundaryFiller_cons::fill_vertical_cons_bcs (const Array4<Real>& dest_arr, const Box& bx, const Box& work,
                                                    const Box& domain,
                                                    const Array4<Real const>& z_phys_nd,
                                                    const Array4<Real const>& mf_x,
                                                    const Array4<Real const>& mf_y,
                                                    const GpuArray<Real,AMREX_SPACEDIM> dxInv,
                                                    int icomp, int ncomp,
                                                    const double  ,
                                                    bool apply_terrain_correction)
{
    BL_PROFILE_VAR("fill_vertical_cons_bcs()",fill_vertical_cons_bcs);
    const auto& dom_lo = lbound(domain);
    const auto& dom_hi = ubound(domain);

    Box per_grown_domain(domain);
    int periodic_pad_x = (m_geom.isPeriodic(0)) ? 1 : 0;
    int periodic_pad_y = (m_geom.isPeriodic(1)) ? 1 : 0;
    per_grown_domain.grow(IntVect(periodic_pad_x,periodic_pad_y,0));
    const auto& periodic_domain_lo = lbound(per_grown_domain);
    const auto& periodic_domain_hi = ubound(per_grown_domain);

    GeometryData const& geomdata = m_geom.data();


    Vector<BCRec> bcrs(ncomp);
    GpuArray<GpuArray<Real, AMREX_SPACEDIM*2>,NBOUNDARY_max> dirichlet_vals_d;
    GpuArray<GpuArray<Real, AMREX_SPACEDIM*2>,NBOUNDARY_max> neumann_vals_d;

    const int* bxlo = bx.loVect();
    const int* bxhi = bx.hiVect();
    const int* dlo  = domain.loVect();
    const int* dhi  = domain.hiVect();

    for (int nc = 0; nc < ncomp; nc++)
    {
        int edge_comp = bc_record_slot(icomp+nc);
        for (int dir = 0; dir < AMREX_SPACEDIM; dir++)
        {
            bcrs[nc].setLo(dir, ( bxlo[dir]<=dlo[dir]
                                 ? m_domain_bc_records[edge_comp].lo(dir) : BCType::int_dir ));
            bcrs[nc].setHi(dir, ( bxhi[dir]>=dhi[dir]
                                 ? m_domain_bc_records[edge_comp].hi(dir) : BCType::int_dir ));
        }

        for (int ori = 0; ori < 2*AMREX_SPACEDIM; ori++) {
            dirichlet_vals_d[edge_comp][ori]  = m_bc_fixed_vals[edge_comp][ori];
            neumann_vals_d[edge_comp][ori] = m_bc_gradient_vals[edge_comp][ori];
        }
    }

    Gpu::DeviceVector<BCRec> edge_recs_dev(icomp+ncomp);
    Gpu::copyAsync(Gpu::hostToDevice, bcrs.begin(), bcrs.end(), edge_recs_dev.begin());
    const BCRec* edge_rec_ptr = edge_recs_dev.data();

    {
        Box z_lo_ghost_box(bx);  z_lo_ghost_box.setBig  (2,dom_lo.z-1);  z_lo_ghost_box &= work;
        Box z_hi_ghost_box(bx);  z_hi_ghost_box.setSmall(2,dom_hi.z+1);  z_hi_ghost_box &= work;
        ParallelFor(
            z_lo_ghost_box, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
            {
                int dest_comp = icomp+n;
                int edge_comp = bc_record_slot(dest_comp);
                int lo_edge_kind = edge_rec_ptr[n].lo(2);
                if (lo_edge_kind == AtmSimBCType::ext_dir) {
                    dest_arr(i,j,k,dest_comp) = dirichlet_vals_d[edge_comp][2];
                } else if (lo_edge_kind == AtmSimBCType::ext_dir_primitive) {
                    Real rho = dest_arr(i,j,dom_lo.z,ConsDensity_comp);
                    dest_arr(i,j,k,dest_comp) = rho * dirichlet_vals_d[edge_comp][2];
                }
            },
            z_hi_ghost_box, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
            {
                int dest_comp = icomp+n;
                int edge_comp = bc_record_slot(dest_comp);
                int hi_edge_kind = edge_rec_ptr[n].hi(2);
                if (hi_edge_kind == AtmSimBCType::ext_dir) {
                    dest_arr(i,j,k,dest_comp) = dirichlet_vals_d[edge_comp][5];
                } else if (hi_edge_kind == AtmSimBCType::ext_dir_primitive) {
                    Real rho = dest_arr(i,j,dom_hi.z,ConsDensity_comp);
                    dest_arr(i,j,k,dest_comp) = rho * dirichlet_vals_d[edge_comp][5];
                }

            }
        );
    }

    {
        Box z_lo_ghost_box(bx);  z_lo_ghost_box.setBig  (2,dom_lo.z-1);  z_lo_ghost_box &= work;
        Box z_hi_ghost_box(bx);  z_hi_ghost_box.setSmall(2,dom_hi.z+1);  z_hi_ghost_box &= work;
        ParallelFor(
            z_lo_ghost_box, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
            {
                int dest_comp = icomp+n;
                int edge_comp = bc_record_slot(dest_comp);
                int lo_edge_kind = edge_rec_ptr[n].lo(2);
                int k_mirror = 2*dom_lo.z - 1 - k;
                if (lo_edge_kind == AtmSimBCType::foextrap) {
                    dest_arr(i,j,k,dest_comp) =  dest_arr(i,j,dom_lo.z,dest_comp);
                } else if (lo_edge_kind == AtmSimBCType::open) {
                    dest_arr(i,j,k,dest_comp) =  dest_arr(i,j,dom_lo.z,dest_comp);
                } else if (lo_edge_kind == AtmSimBCType::reflect_even) {
                    dest_arr(i,j,k,dest_comp) =  dest_arr(i,j,k_mirror,dest_comp);
                } else if (lo_edge_kind == AtmSimBCType::reflect_odd) {
                    dest_arr(i,j,k,dest_comp) = -dest_arr(i,j,k_mirror,dest_comp);
                } else if (lo_edge_kind == AtmSimBCType::neumann) {
                    Real delta_z = Evaluate_Height_AtCellCenter(i,j,dom_lo.z,z_phys_nd)
                                 - Evaluate_Height_AtCellCenter(i,j,k       ,z_phys_nd);
                    if( (icomp+n) == ConsDensity_comp ) {
                        dest_arr(i,j,k,dest_comp) = dest_arr(i,j,dom_lo.z,dest_comp) -
                            delta_z*neumann_vals_d[edge_comp][2];
                    } else {
                        dest_arr(i,j,k,dest_comp) = dest_arr(i,j,dom_lo.z,dest_comp) -
                            delta_z*neumann_vals_d[edge_comp][2]*dest_arr(i,j,dom_lo.z,ConsDensity_comp);
                    }
                } else if (lo_edge_kind == AtmSimBCType::hoextrap) {
                    Real ghost_depth = static_cast<Real>(dom_lo.z - k);
                    dest_arr(i,j,k,dest_comp) = (one + ghost_depth) * dest_arr(i,j,dom_lo.z  ,dest_comp) -
                                                       ghost_depth  * dest_arr(i,j,dom_lo.z+1,dest_comp);
                }
            },
            z_hi_ghost_box, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
            {
                int dest_comp = icomp+n;
                int edge_comp = bc_record_slot(dest_comp);
                int hi_edge_kind = edge_rec_ptr[n].hi(2);
                int k_mirror =  2*dom_hi.z + 1 - k;
                if (hi_edge_kind == AtmSimBCType::foextrap) {
                    dest_arr(i,j,k,dest_comp) =  dest_arr(i,j,dom_hi.z,dest_comp);
                } else if (hi_edge_kind == AtmSimBCType::open) {
                    dest_arr(i,j,k,dest_comp) =  dest_arr(i,j,dom_hi.z,dest_comp);
                } else if (hi_edge_kind == AtmSimBCType::reflect_even) {
                    dest_arr(i,j,k,dest_comp) =  dest_arr(i,j,k_mirror,dest_comp);
                } else if (hi_edge_kind == AtmSimBCType::reflect_odd) {
                    dest_arr(i,j,k,dest_comp) = -dest_arr(i,j,k_mirror,dest_comp);
                } else if (hi_edge_kind == AtmSimBCType::neumann) {
                    Real delta_z = Evaluate_Height_AtCellCenter(i,j,k       ,z_phys_nd)
                                 - Evaluate_Height_AtCellCenter(i,j,dom_hi.z,z_phys_nd);
                    if( (icomp+n) == ConsDensity_comp ) {
                        dest_arr(i,j,k,dest_comp) = dest_arr(i,j,dom_hi.z,dest_comp) +
                            delta_z*neumann_vals_d[edge_comp][5];
                    } else {
                        dest_arr(i,j,k,dest_comp) = dest_arr(i,j,dom_hi.z,dest_comp) +
                            delta_z*neumann_vals_d[edge_comp][5]*dest_arr(i,j,dom_hi.z,ConsDensity_comp);
                    }
                } else if (hi_edge_kind == AtmSimBCType::hoextrap){
                    Real ghost_depth = static_cast<Real>(k - dom_hi.z);
                    dest_arr(i,j,k,dest_comp) = (one + ghost_depth)*dest_arr(i,j,dom_hi.z,dest_comp) - ghost_depth*dest_arr(i,j,dom_hi.z-1,dest_comp);
                }
            }
        );
    }

    if (apply_terrain_correction && m_height_nodes) {
        const auto&  region_lo = lbound(bx);
        const auto&  region_hi = ubound(bx);
        const BCRec* bc_host_ptr = bcrs.data();
        const auto& map_factor_lo = lbound(Box(mf_x));
        const auto& map_factor_hi = ubound(Box(mf_x));
        for (int n = 0; n < ncomp; n++) {
            int dest_comp = icomp+n;
            int lo_edge_kind = bc_host_ptr[n].lo(2);
            if(lo_edge_kind == AtmSimBCType::foextrap)
            {
                Box column_region = bx;

                int k0 = dom_lo.z;
                if (column_region.smallEnd(2) < dom_lo.z)
                {
                    column_region.setBig(2,dom_lo.z-1);
                    column_region.setSmall(2,bx.smallEnd(2));
                    column_region &= work;

                    Real dz = geomdata.CellSize(2);

                    ParallelFor(column_region, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                    {
                        int ii = amrex::min(amrex::max(i,periodic_domain_lo.x),periodic_domain_hi.x);
                        int jj = amrex::min(amrex::max(j,periodic_domain_lo.y),periodic_domain_hi.y);

                        Real metric_xi   = Evaluate_Metric_xi_AtCellCenter  (ii,jj,k0,dxInv,z_phys_nd);
                        Real metric_eta  = Evaluate_Metric_eta_AtCellCenter (ii,jj,k0,dxInv,z_phys_nd);
                        Real metric_zeta = Evaluate_Metric_zeta_AtCellCenter(ii,jj,k0,dxInv,z_phys_nd);

                        int im = amrex::min(amrex::max(ii,map_factor_lo.x),map_factor_hi.x);
                        int jm = amrex::min(amrex::max(jj,map_factor_lo.y),map_factor_hi.y);
                        Real mfx = (mf_x) ? mf_x(im,jm,0) : one;
                        Real mfy = (mf_y) ? mf_y(im,jm,0) : one;
                        Real slope_x = mfx * metric_xi;
                        Real slope_y = mfy * metric_eta;

                        Real CellDiffX, CellDiffY;
                        if (i < dom_lo.x-1 || i > dom_hi.x+1 || (i+1 > region_hi.x && i-1 < region_lo.x) ) {
                            CellDiffX = zero;
                        } else if (i+1 > region_hi.x) {
                            CellDiffX =       dxInv[0] * (dest_arr(i  ,j,k0,dest_comp) - dest_arr(i-1,j,k0,dest_comp));
                        } else if (i-1 < region_lo.x) {
                            CellDiffX =       dxInv[0] * (dest_arr(i+1,j,k0,dest_comp) - dest_arr(i  ,j,k0,dest_comp));
                        } else {
                            CellDiffX = half_value * dxInv[0] * (dest_arr(i+1,j,k0,dest_comp) - dest_arr(i-1,j,k0,dest_comp));
                        }

                        if (j < dom_lo.y-1 || j > dom_hi.y+1 || (j+1 > region_hi.y && j-1 < region_lo.y) ) {
                            CellDiffY = zero;
                        } else if (j+1 > region_hi.y) {
                            CellDiffY =       dxInv[1] * (dest_arr(i,j  ,k0,dest_comp) - dest_arr(i,j-1,k0,dest_comp));
                        } else if (j-1 < region_lo.y) {
                            CellDiffY =       dxInv[1] * (dest_arr(i,j+1,k0,dest_comp) - dest_arr(i,j  ,k0,dest_comp));
                        } else {
                            CellDiffY = half_value * dxInv[1] * (dest_arr(i,j+1,k0,dest_comp) - dest_arr(i,j-1,k0,dest_comp));
                        }

                        Real terrain_weight =  metric_zeta / ( slope_x*slope_x + slope_y*slope_y + one );

                        dest_arr(i,j,k,dest_comp) -= dz * terrain_weight * ( mfx * slope_x * CellDiffX + mfy * slope_y * CellDiffY );
                    });
                }
            }
        }
    }
    Gpu::streamSynchronize();
}
