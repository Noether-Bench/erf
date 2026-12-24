#include "ATMSIM.H"
#include "AtmSim_EdgePlaneSample.H"

using namespace amrex;



void
ATMSIM::populate_from_boundary_planes (int lev, const Vector<MultiFab*>& mfs, const double time, bool state_only)
{
    AMREX_ALWAYS_ASSERT(m_plane_reader);

    const auto& root_dom_lo = lbound(geom[0].Domain());
    const auto& root_dom_hi = ubound(geom[0].Domain());

    const auto& dom_lo = lbound(geom[lev].Domain());
    const auto& dom_hi = ubound(geom[lev].Domain());

    IntVect rr(1);
    for (int l = 0; l < lev; ++l) {
        rr *= refRatio(l);
    }
    const int rx = rr[0];
    const int ry = rr[1];
    const int rz = rr[2];

    Vector<std::unique_ptr<PlaneList>>& edge_planes = m_plane_reader->interp_in_time(time + start_time);

    const BCRec* edge_rec_ptr = domain_bc_records_d.data();

    const IndexWrap level_wraps_x = geom[lev].isPeriodic(0) ? IndexWrap::Periodic : IndexWrap::Clamp;
    const IndexWrap level_wraps_y = geom[lev].isPeriodic(1) ? IndexWrap::Periodic : IndexWrap::Clamp;

    const auto& edge_data_xlo = (*edge_planes[0])[0].const_array();
    const auto& edge_data_ylo = (*edge_planes[1])[0].const_array();
    const auto& edge_data_xhi = (*edge_planes[3])[0].const_array();
    const auto& edge_data_yhi = (*edge_planes[4])[0].const_array();

    int bccomp;

    for (int comp_var_idx = 0; comp_var_idx < Vars::NumTypes; ++comp_var_idx)
    {
        if (state_only && comp_var_idx != Vars::cons) { continue; }

        MultiFab& mf = *mfs[comp_var_idx];
        const int icomp = 0;
        const int ncomp = mf.nComp();
        const bool holds_conserved = (comp_var_idx == Vars::cons);

        if (comp_var_idx == Vars::xvel) {
           bccomp = BoundaryFieldIds::x_vel_bc;
        } else if (comp_var_idx == Vars::yvel) {
           bccomp = BoundaryFieldIds::y_vel_bc;
        } else if (comp_var_idx == Vars::zvel) {
           bccomp = BoundaryFieldIds::z_vel_bc;
        } else  if (comp_var_idx == Vars::cons) {
           bccomp = BoundaryFieldIds::state_bc;
        }

        const bool staggered_x = (comp_var_idx == Vars::xvel);
        const bool staggered_y = (comp_var_idx == Vars::yvel);
        const bool staggered_z = (comp_var_idx == Vars::zvel);

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(mf); mfi.isValid(); ++mfi)
        {
            const Array4<Real>& dest_arr = mf.array(mfi);
            Box bx = mfi.growntilebox();

            {
            Box box_xlo(bx); box_xlo.setBig(0,dom_lo.x-1);
            if (comp_var_idx == Vars::xvel) box_xlo.setBig(0,dom_lo.x);

            Box box_xhi(bx); box_xhi.setSmall(0,dom_hi.x+1);

            ParallelFor(
                box_xlo, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) {
                    const int edge_comp = holds_conserved ? conserved_to_bc_comp(icomp+n) : bccomp+n;
                    if (edge_rec_ptr[edge_comp].lo(0) == AtmSimBCType::ext_dir_from_input) {
                        const PlaneSample pj = locate_plane_sample(root_dom_lo.y, root_dom_hi.y, level_wraps_y, j, ry, staggered_y);
                        const PlaneSample pk = locate_plane_sample(root_dom_lo.z, root_dom_hi.z, IndexWrap::Clamp, k, rz, staggered_z);
                        const int ib = root_dom_lo.x-1;
                        const int c  = edge_comp;
                        dest_arr(i,j,k,icomp+n) =
                            (one-pk.w) * ((one-pj.w) * edge_data_xlo(ib,pj.lo,pk.lo,c) + pj.w * edge_data_xlo(ib,pj.hi,pk.lo,c))
                          +      pk.w  * ((one-pj.w) * edge_data_xlo(ib,pj.lo,pk.hi,c) + pj.w * edge_data_xlo(ib,pj.hi,pk.hi,c));
                    }
                },
                box_xhi, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) {
                    const int edge_comp = holds_conserved ? conserved_to_bc_comp(icomp+n) : bccomp+n;
                    if (edge_rec_ptr[edge_comp].hi(0) == AtmSimBCType::ext_dir_from_input) {
                        const PlaneSample pj = locate_plane_sample(root_dom_lo.y, root_dom_hi.y, level_wraps_y, j, ry, staggered_y);
                        const PlaneSample pk = locate_plane_sample(root_dom_lo.z, root_dom_hi.z, IndexWrap::Clamp, k, rz, staggered_z);
                        const int ib = root_dom_hi.x+1;
                        const int c  = edge_comp;
                        dest_arr(i,j,k,icomp+n) =
                            (one-pk.w) * ((one-pj.w) * edge_data_xhi(ib,pj.lo,pk.lo,c) + pj.w * edge_data_xhi(ib,pj.hi,pk.lo,c))
                          +      pk.w  * ((one-pj.w) * edge_data_xhi(ib,pj.lo,pk.hi,c) + pj.w * edge_data_xhi(ib,pj.hi,pk.hi,c));
                    }
                }
            );
            }

            {
            Box box_ylo(bx); box_ylo.setBig  (1,dom_lo.y-1);
            if (comp_var_idx == Vars::yvel) box_ylo.setBig(1,dom_lo.y);

            Box box_yhi(bx); box_yhi.setSmall(1,dom_hi.y+1);

            ParallelFor(
               box_ylo, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) {
                    const int edge_comp = holds_conserved ? conserved_to_bc_comp(icomp+n) : bccomp+n;
                    if (edge_rec_ptr[edge_comp].lo(1) == AtmSimBCType::ext_dir_from_input) {
                        const PlaneSample pi = locate_plane_sample(root_dom_lo.x, root_dom_hi.x, level_wraps_x, i, rx, staggered_x);
                        const PlaneSample pk = locate_plane_sample(root_dom_lo.z, root_dom_hi.z, IndexWrap::Clamp, k, rz, staggered_z);
                        const int jb = root_dom_lo.y-1;
                        const int c  = edge_comp;
                        dest_arr(i,j,k,icomp+n) =
                            (one-pk.w) * ((one-pi.w) * edge_data_ylo(pi.lo,jb,pk.lo,c) + pi.w * edge_data_ylo(pi.hi,jb,pk.lo,c))
                          +      pk.w  * ((one-pi.w) * edge_data_ylo(pi.lo,jb,pk.hi,c) + pi.w * edge_data_ylo(pi.hi,jb,pk.hi,c));
                    }
                },
                box_yhi, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) {
                    const int edge_comp = holds_conserved ? conserved_to_bc_comp(icomp+n) : bccomp+n;
                    if (edge_rec_ptr[edge_comp].hi(1) == AtmSimBCType::ext_dir_from_input) {
                        const PlaneSample pi = locate_plane_sample(root_dom_lo.x, root_dom_hi.x, level_wraps_x, i, rx, staggered_x);
                        const PlaneSample pk = locate_plane_sample(root_dom_lo.z, root_dom_hi.z, IndexWrap::Clamp, k, rz, staggered_z);
                        const int jb = root_dom_hi.y+1;
                        const int c  = edge_comp;
                        dest_arr(i,j,k,icomp+n) =
                            (one-pk.w) * ((one-pi.w) * edge_data_yhi(pi.lo,jb,pk.lo,c) + pi.w * edge_data_yhi(pi.hi,jb,pk.lo,c))
                          +      pk.w  * ((one-pi.w) * edge_data_yhi(pi.lo,jb,pk.hi,c) + pi.w * edge_data_yhi(pi.hi,jb,pk.hi,c));
                    }
                }
            );
            }
        }
    }
}
