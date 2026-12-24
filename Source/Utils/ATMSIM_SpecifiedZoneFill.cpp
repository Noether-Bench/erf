#include "ATMSIM_Utils.H"

using namespace amrex;

namespace {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real ghost_face_density (int i, int j, int k, int ivar, int xvel_idx, int yvel_idx,
                         int dom_lo_x, int dom_lo_y, bool use_meso_bdy_density,
                         const Array4<Real>& rho_bdy, const Array4<Real>& rho_interior)
{
    if (use_meso_bdy_density && ivar==xvel_idx) {
        int im = amrex::max(i-1, dom_lo_x);
        return half_value * (rho_bdy(im,j,k) + rho_bdy(amrex::max(i, dom_lo_x),j,k));
    } else if (use_meso_bdy_density && ivar==yvel_idx) {
        int jm = amrex::max(j-1, dom_lo_y);
        return half_value * (rho_bdy(i,jm,k) + rho_bdy(i,amrex::max(j, dom_lo_y),k));
    } else if (use_meso_bdy_density) {
        return rho_bdy(i,j,k);
    } else if (ivar==xvel_idx) {
        return half_value * ( rho_interior(i-1,j  ,k) + rho_interior(i,j,k) );
    } else if (ivar==yvel_idx) {
        return half_value * ( rho_interior(i  ,j-1,k) + rho_interior(i,j,k) );
    }
    return rho_interior(i,j,k);
}

}

PhysBCFunctNoOp null_phys_bc;

void
bdy_interior_boxes_xy (const Box& bx,
                         const Box& domain,
                         const int& width,
                         Box& box_xlo,
                         Box& box_xhi,
                         Box& box_ylo,
                         Box& box_yhi,
                         const IntVect& ng_vect,
                         const bool with_interior_ghosts)
{
    AMREX_ALWAYS_ASSERT(bx.ixType() == domain.ixType());


    const auto& dom_lo = lbound(domain);
    const auto& dom_hi = ubound(domain);

    Box ghost_zone_xlo(domain); Box ghost_zone_xhi(domain);
    Box ghost_zone_ylo(domain); Box ghost_zone_yhi(domain);

    ghost_zone_xlo.setBig(0,dom_lo.x+width-1); ghost_zone_xhi.setSmall(0,dom_hi.x-width+1);
    ghost_zone_ylo.setBig(1,dom_lo.y+width-1); ghost_zone_yhi.setSmall(1,dom_hi.y-width+1);

    ghost_zone_ylo.setSmall(0,ghost_zone_xlo.bigEnd(0)+1); ghost_zone_ylo.setBig(0,ghost_zone_xhi.smallEnd(0)-1);
    ghost_zone_yhi.setSmall(0,ghost_zone_xlo.bigEnd(0)+1); ghost_zone_yhi.setBig(0,ghost_zone_xhi.smallEnd(0)-1);

    ghost_zone_xlo.growLo(0,ng_vect[0]); ghost_zone_xhi.growHi(0,ng_vect[0]);
    ghost_zone_xlo.grow  (1,ng_vect[1]); ghost_zone_xhi.grow  (1,ng_vect[1]);
    ghost_zone_ylo.growLo(1,ng_vect[1]); ghost_zone_yhi.growHi(1,ng_vect[1]);

    if (with_interior_ghosts) {
        ghost_zone_xlo.growHi(0,ng_vect[0]); ghost_zone_xhi.growLo(0,ng_vect[0]);
        ghost_zone_ylo.grow  (0,ng_vect[0]); ghost_zone_yhi.grow  (0,ng_vect[0]);
        ghost_zone_ylo.growHi(1,ng_vect[1]); ghost_zone_yhi.growLo(1,ng_vect[1]);
    }

    box_xlo = (bx & ghost_zone_xlo);
    box_xhi = (bx & ghost_zone_xhi);
    box_ylo = (bx & ghost_zone_ylo);
    box_yhi = (bx & ghost_zone_yhi);
}


void
bdy_bc_boxes_xy (const Box& bx,
                   const Box& domain,
                   const int& fixed_width,
                   Box& box_xlo,
                   Box& box_xhi,
                   Box& box_ylo,
                   Box& box_yhi,
                   const IntVect& ng_vect)
{
    AMREX_ALWAYS_ASSERT(bx.ixType() == domain.ixType());

    const auto& dom_lo = lbound(domain);
    const auto& dom_hi = ubound(domain);

    Box ghost_zone_xlo(domain); Box ghost_zone_xhi(domain);
    Box ghost_zone_ylo(domain); Box ghost_zone_yhi(domain);

    IntVect stagger_vec = bx.ixType().toIntVect();
    int stagger_off_x = (stagger_vec[0]==1) ? 0 : -1;
    int offy = (stagger_vec[1]==1) ? 0 : -1;

    ghost_zone_xlo += IntVect(stagger_off_x,0,0); ghost_zone_xhi += IntVect(-stagger_off_x,0,0);
    ghost_zone_ylo += IntVect(0,offy,0); ghost_zone_yhi += IntVect(0,-offy,0);

    ghost_zone_xlo.setBig(0,dom_lo.x+fixed_width+stagger_off_x-1); ghost_zone_xhi.setSmall(0,dom_hi.x-fixed_width-stagger_off_x+1);
    ghost_zone_ylo.setBig(1,dom_lo.y+fixed_width+offy-1); ghost_zone_yhi.setSmall(1,dom_hi.y-fixed_width-offy+1);

    ghost_zone_ylo.setSmall(0,ghost_zone_xlo.bigEnd(0)+1); ghost_zone_ylo.setBig(0,ghost_zone_xhi.smallEnd(0)-1);
    ghost_zone_yhi.setSmall(0,ghost_zone_xlo.bigEnd(0)+1); ghost_zone_yhi.setBig(0,ghost_zone_xhi.smallEnd(0)-1);

    ghost_zone_xlo.growLo(0,ng_vect[0]+stagger_off_x); ghost_zone_xhi.growHi(0,ng_vect[0]+stagger_off_x);
    ghost_zone_xlo.grow  (1,ng_vect[1]     ); ghost_zone_xhi.grow  (1,ng_vect[1]     );
    ghost_zone_ylo.growLo(1,ng_vect[1]+offy); ghost_zone_yhi.growHi(1,ng_vect[1]+offy);

    box_xlo = (bx & ghost_zone_xlo);
    box_xhi = (bx & ghost_zone_xhi);
    box_ylo = (bx & ghost_zone_ylo);
    box_yhi = (bx & ghost_zone_yhi);
}


void
bdy_interior_ghost_rhs (const double& time_from_origin,
                                    const double& start_time,
                                    const double& nudge_timestep_d,
                                    const double& boundary_start_time,
                                    const double& final_lateral_time,
                                    const double& lateral_time_interval,
                                    const Real& coupling_rate,
                                    int width,
                                    const Geometry& geom,
                                    Vector<MultiFab>& S_rhs,
                                    Vector<MultiFab>& Current_data_vec,
                                    Vector<Vector<FArrayBox>>& face_data_xlo,
                                    Vector<Vector<FArrayBox>>& face_data_xhi,
                                    Vector<Vector<FArrayBox>>& face_data_ylo,
                                    Vector<Vector<FArrayBox>>& face_data_yhi,
                                    std::unique_ptr<BoundaryPlaneReader>& m_plane_reader,
                                    const Real& c_p,
                                    const Real& rdOverCp,
                                    const bool use_meso_bdy_density,
                                    const Real& boundary_density_nudge_weight)
{
    BL_PROFILE_REGION("realbdy_compute_interior_ghost_RHS()");

    Real nudge_timestep = static_cast<Real>(nudge_timestep_d);

    const double time = start_time + time_from_origin;

    Vector<int>  bc_comp_of_var = {BoundaryFieldIds::x_vel_bc, BoundaryFieldIds::y_vel_bc, BoundaryFieldIds::RhoPotTemp_bc_comp};
    Array4<Real> edge_data_xlo, edge_data_xhi, edge_data_ylo, edge_data_yhi;
    Array4<Real> bdy_tend_xlo, bdy_tend_xhi, bdy_tend_ylo, bdy_tend_yhi;
    if (m_plane_reader) {
        Vector<std::unique_ptr<PlaneList>>& edge_planes = m_plane_reader->interp_in_time(time);
        edge_data_xlo = (*edge_planes[0])[0].array();
        edge_data_ylo = (*edge_planes[1])[0].array();
        edge_data_xhi = (*edge_planes[3])[0].array();
        edge_data_yhi = (*edge_planes[4])[0].array();

        Vector<std::unique_ptr<PlaneList>>& bdy_tendency_vec = m_plane_reader->tendency_for_time(time);
        bdy_tend_xlo = (*bdy_tendency_vec[0])[0].array();
        bdy_tend_ylo = (*bdy_tendency_vec[1])[0].array();
        bdy_tend_xhi = (*bdy_tendency_vec[3])[0].array();
        bdy_tend_yhi = (*bdy_tendency_vec[4])[0].array();
    }

    Real F1 = one/(coupling_rate*nudge_timestep);
    Real rho_coupling_weight = one/((boundary_density_nudge_weight > zero ? boundary_density_nudge_weight : coupling_rate) * nudge_timestep);

    const BdyInterpWeights tw = bdy_interp_weights(time_from_origin + (start_time - boundary_start_time),
                                               final_lateral_time - boundary_start_time,
                                               lateral_time_interval);
    const int  bdy_idx_lo    = tw.lo_step;
    const int  bdy_idx_hi = tw.hi_step;
    const Real alpha     = tw.alpha;
    Real oma   = one - alpha;

    FArrayBox Xvel_bdy_xlo, Xvel_bdy_xhi, Xvel_bdy_ylo, Xvel_bdy_yhi;
    FArrayBox Yvel_bdy_xlo, Yvel_bdy_xhi, Yvel_bdy_ylo, Yvel_bdy_yhi;
    FArrayBox Theta_bdy_xlo, Theta_bdy_xhi, Theta_bdy_ylo, Theta_bdy_yhi;
    FArrayBox Rho_bdy_xlo, Rho_bdy_xhi, Rho_bdy_ylo, Rho_bdy_yhi;
    Array4<Real> rho_bdy_xlo_arr, rho_bdy_xhi_arr, rho_bdy_ylo_arr, rho_bdy_yhi_arr;

    Vector<int> state_index_of_var  = {Vars::xvel,    Vars::yvel,    Vars::cons   };
    Vector<int> intvar_index_of_var = {InteriorVarIds::xmom, InteriorVarIds::ymom, InteriorVarIds::cons};

    Vector<int> comp_index_of_var = {0, 0, RhoPotTemp_comp};

    int  bdy_xvel_idx = InputBdyVars::U;
    int  bdy_yvel_idx = InputBdyVars::V;
    int  bdy_theta_idx = InputBdyVars::T;
    int bdy_var_limit = InputBdyVars::T + 1;


    for (int ivar(bdy_xvel_idx); ivar < bdy_var_limit; ivar++) {
        int mapped_var_slot = state_index_of_var[ivar];
        Box domain   = geom.Domain();
        auto ixtype  = Current_data_vec[mapped_var_slot].boxArray().ixType();
        domain.convert(ixtype);

        IntVect ng_vect(0);
        Box gdom(domain); gdom.grow(ng_vect);
        Box box_xlo, box_xhi, box_ylo, box_yhi;
        bdy_interior_boxes_xy(gdom, domain, width,
                                box_xlo, box_xhi,
                                box_ylo, box_yhi,
                                ng_vect, true);

        if (ivar  == bdy_xvel_idx) {
            Xvel_bdy_xlo.resize(box_xlo,1,The_Async_Arena()); Xvel_bdy_xhi.resize(box_xhi,1,The_Async_Arena());
            Xvel_bdy_ylo.resize(box_ylo,1,The_Async_Arena()); Xvel_bdy_yhi.resize(box_yhi,1,The_Async_Arena());
        } else if (ivar  == bdy_yvel_idx) {
            Yvel_bdy_xlo.resize(box_xlo,1,The_Async_Arena()); Yvel_bdy_xhi.resize(box_xhi,1,The_Async_Arena());
            Yvel_bdy_ylo.resize(box_ylo,1,The_Async_Arena()); Yvel_bdy_yhi.resize(box_yhi,1,The_Async_Arena());
        } else if (ivar  == bdy_theta_idx){
            Theta_bdy_xlo.resize(box_xlo,1,The_Async_Arena()); Theta_bdy_xhi.resize(box_xhi,1,The_Async_Arena());
            Theta_bdy_ylo.resize(box_ylo,1,The_Async_Arena()); Theta_bdy_yhi.resize(box_yhi,1,The_Async_Arena());
        } else {
            continue;
        }
    }

    if (use_meso_bdy_density) {
        const IntVect ng_vect(1,1,0);
        Box domain = geom.Domain();
        Box gdom(domain); gdom.grow(ng_vect);
        Box box_xlo, box_xhi, box_ylo, box_yhi;
        bdy_interior_boxes_xy(gdom, domain, width,
                                box_xlo, box_xhi, box_ylo, box_yhi,
                                ng_vect, true);

        Rho_bdy_xlo.resize(box_xlo, 1, The_Async_Arena());
        Rho_bdy_xhi.resize(box_xhi, 1, The_Async_Arena());
        Rho_bdy_ylo.resize(box_ylo, 1, The_Async_Arena());
        Rho_bdy_yhi.resize(box_yhi, 1, The_Async_Arena());

        const auto& rho_bdy_xlo_n   = face_data_xlo[bdy_idx_lo   ][MesoBdyVars::R].const_array();
        const auto& rho_bdy_xlo_np1 = face_data_xlo[bdy_idx_hi][MesoBdyVars::R].const_array();
        const auto& rho_bdy_xhi_n   = face_data_xhi[bdy_idx_lo   ][MesoBdyVars::R].const_array();
        const auto& rho_bdy_xhi_np1 = face_data_xhi[bdy_idx_hi][MesoBdyVars::R].const_array();
        const auto& rho_bdy_ylo_n   = face_data_ylo[bdy_idx_lo   ][MesoBdyVars::R].const_array();
        const auto& rho_bdy_ylo_np1 = face_data_ylo[bdy_idx_hi][MesoBdyVars::R].const_array();
        const auto& rho_bdy_yhi_n   = face_data_yhi[bdy_idx_lo   ][MesoBdyVars::R].const_array();
        const auto& rho_bdy_yhi_np1 = face_data_yhi[bdy_idx_hi][MesoBdyVars::R].const_array();
        const auto& rbx = lbound(domain);
        const auto& rhi = ubound(domain);
        rho_bdy_xlo_arr = Rho_bdy_xlo.array();
        rho_bdy_xhi_arr = Rho_bdy_xhi.array();
        rho_bdy_ylo_arr = Rho_bdy_ylo.array();
        rho_bdy_yhi_arr = Rho_bdy_yhi.array();

        ParallelFor(box_xlo, box_xhi,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            int ii = amrex::max(i, rbx.x); ii = amrex::min(ii, rbx.x + width - 1);
            int jj = amrex::max(j, rbx.y); jj = amrex::min(jj, rhi.y);
            rho_bdy_xlo_arr(i,j,k) = oma*rho_bdy_xlo_n(ii,jj,k) + alpha*rho_bdy_xlo_np1(ii,jj,k);
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            int ii = amrex::max(i, rhi.x - width + 1); ii = amrex::min(ii, rhi.x);
            int jj = amrex::max(j, rbx.y); jj = amrex::min(jj, rhi.y);
            rho_bdy_xhi_arr(i,j,k) = oma*rho_bdy_xhi_n(ii,jj,k) + alpha*rho_bdy_xhi_np1(ii,jj,k);
        });
        ParallelFor(box_ylo, box_yhi,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            int ii = amrex::max(i, rbx.x); ii = amrex::min(ii, rhi.x);
            int jj = amrex::max(j, rbx.y); jj = amrex::min(jj, rbx.y + width - 1);
            rho_bdy_ylo_arr(i,j,k) = oma*rho_bdy_ylo_n(ii,jj,k) + alpha*rho_bdy_ylo_np1(ii,jj,k);
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            int ii = amrex::max(i, rbx.x); ii = amrex::min(ii, rhi.x);
            int jj = amrex::max(j, rhi.y - width + 1); jj = amrex::min(jj, rhi.y);
            rho_bdy_yhi_arr(i,j,k) = oma*rho_bdy_yhi_n(ii,jj,k) + alpha*rho_bdy_yhi_np1(ii,jj,k);
        });
    }



    for (int ivar(bdy_xvel_idx); ivar < bdy_var_limit; ivar++) {
        int mapped_var_slot = state_index_of_var[ivar];
        Box domain   = geom.Domain();
        auto ixtype  = Current_data_vec[mapped_var_slot].boxArray().ixType();
        domain.convert(ixtype);
        const auto& dom_lo = lbound(domain);
        const auto& dom_hi = ubound(domain);

        int bdy_data_comp = bc_comp_of_var[ivar];
        const auto& cell_dom_lo = lbound(geom.Domain());
        const auto& cell_dom_hi = ubound(geom.Domain());

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(Current_data_vec[mapped_var_slot],TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            IntVect ng_vect(0);
            Box gtbx = grow(mfi.tilebox(ixtype.toIntVect()),ng_vect);
            Box xmom_slab_xlo, xmom_slab_xhi, xmom_slab_ylo, xmom_slab_yhi;
            bdy_interior_boxes_xy(gtbx, domain, width,
                                    xmom_slab_xlo, xmom_slab_xhi,
                                    xmom_slab_ylo, xmom_slab_yhi,
                                    ng_vect, true);

            Array4<Real> ghost_arr_xlo;  Array4<Real> ghost_arr_xhi;
            Array4<Real> ghost_arr_ylo;  Array4<Real> ghost_arr_yhi;
            if (ivar  == bdy_xvel_idx) {
                ghost_arr_xlo = Xvel_bdy_xlo.array(); ghost_arr_xhi = Xvel_bdy_xhi.array();
                ghost_arr_ylo = Xvel_bdy_ylo.array(); ghost_arr_yhi = Xvel_bdy_yhi.array();
            } else if (ivar  == bdy_yvel_idx) {
                ghost_arr_xlo = Yvel_bdy_xlo.array(); ghost_arr_xhi = Yvel_bdy_xhi.array();
                ghost_arr_ylo = Yvel_bdy_ylo.array(); ghost_arr_yhi = Yvel_bdy_yhi.array();
            } else if (ivar  == bdy_theta_idx){
                ghost_arr_xlo = Theta_bdy_xlo.array(); ghost_arr_xhi = Theta_bdy_xhi.array();
                ghost_arr_ylo = Theta_bdy_ylo.array(); ghost_arr_yhi = Theta_bdy_yhi.array();
            } else {
                continue;
            }

            const auto& bdyval_xlo_n   = face_data_xlo[bdy_idx_lo   ][ivar].const_array();
            const auto& bdyval_xlo_np1 = face_data_xlo[bdy_idx_hi][ivar].const_array();
            const auto& bdyval_xhi_n   = face_data_xhi[bdy_idx_lo   ][ivar].const_array();
            const auto& bdyval_xhi_np1 = face_data_xhi[bdy_idx_hi][ivar].const_array();
            const auto& bdyval_ylo_n   = face_data_ylo[bdy_idx_lo   ][ivar].const_array();
            const auto& bdyval_ylo_np1 = face_data_ylo[bdy_idx_hi][ivar].const_array();
            const auto& bdyval_yhi_n   = face_data_yhi[bdy_idx_lo   ][ivar].const_array();
            const auto& bdyval_yhi_np1 = face_data_yhi[bdy_idx_hi][ivar].const_array();

            Array4<Real> rho_const_view = Current_data_vec[InteriorVarIds::cons].array(mfi);

            int offset = width - 1;

            const auto rhobdy_xlo = rho_bdy_xlo_arr;
            const auto rhobdy_xhi = rho_bdy_xhi_arr;
            const auto rhobdy_ylo = rho_bdy_ylo_arr;
            const auto rhobdy_yhi = rho_bdy_yhi_arr;
            ParallelFor(xmom_slab_xlo, xmom_slab_xhi,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                int ii = std::max(i , dom_lo.x); ii = std::min(ii, dom_lo.x+offset);
                int jj = std::max(j , dom_lo.y); jj = std::min(jj, dom_hi.y);

                const Real face_rho = ghost_face_density(i, j, k, ivar, bdy_xvel_idx, bdy_yvel_idx, dom_lo.x, dom_lo.y,
                                                         use_meso_bdy_density, rhobdy_xlo, rho_const_view);

                if (edge_data_xlo) {
                    int ii2 = std::min(std::max(i , cell_dom_lo.x), cell_dom_hi.x);
                    int jj2 = std::min(std::max(j , cell_dom_lo.y), cell_dom_hi.y);
                    ghost_arr_xlo(i,j,k) = face_rho * edge_data_xlo(ii2,jj2,k,bdy_data_comp);
                } else {
                    ghost_arr_xlo(i,j,k) = face_rho * ( oma   * bdyval_xlo_n  (ii,jj,k,0)
                                                  + alpha * bdyval_xlo_np1(ii,jj,k,0) );
                }
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                int ii = std::max(i , dom_hi.x-offset); ii = std::min(ii, dom_hi.x);
                int jj = std::max(j , dom_lo.y);        jj = std::min(jj, dom_hi.y);

                const Real face_rho = ghost_face_density(i, j, k, ivar, bdy_xvel_idx, bdy_yvel_idx, dom_lo.x, dom_lo.y,
                                                         use_meso_bdy_density, rhobdy_xhi, rho_const_view);

                if (edge_data_xhi) {
                    int ii2 = std::min(std::max(i , cell_dom_lo.x), cell_dom_hi.x);
                    int jj2 = std::min(std::max(j , cell_dom_lo.y), cell_dom_hi.y);
                    ghost_arr_xhi(i,j,k) = face_rho * edge_data_xhi(ii2,jj2,k,bdy_data_comp);
                } else {
                    ghost_arr_xhi(i,j,k) = face_rho * ( oma   * bdyval_xhi_n  (ii,jj,k,0)
                                                  + alpha * bdyval_xhi_np1(ii,jj,k,0) );
                }
            });

            ParallelFor(xmom_slab_ylo, xmom_slab_yhi,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                int ii = std::max(i , dom_lo.x); ii = std::min(ii, dom_hi.x);
                int jj = std::max(j , dom_lo.y); jj = std::min(jj, dom_lo.y+offset);

                const Real face_rho = ghost_face_density(i, j, k, ivar, bdy_xvel_idx, bdy_yvel_idx, dom_lo.x, dom_lo.y,
                                                         use_meso_bdy_density, rhobdy_ylo, rho_const_view);

                if (edge_data_ylo) {
                    int ii2 = std::min(std::max(i , cell_dom_lo.x), cell_dom_hi.x);
                    int jj2 = std::min(std::max(j , cell_dom_lo.y), cell_dom_hi.y);
                    ghost_arr_ylo(i,j,k) = face_rho * edge_data_ylo(ii2,jj2,k,bdy_data_comp);
                } else {
                    ghost_arr_ylo(i,j,k) = face_rho * ( oma  * bdyval_ylo_n  (ii,jj,k,0)
                                                  + alpha * bdyval_ylo_np1(ii,jj,k,0) );
                }
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                int ii = std::max(i , dom_lo.x);        ii = std::min(ii, dom_hi.x);
                int jj = std::max(j , dom_hi.y-offset); jj = std::min(jj, dom_hi.y);

                const Real face_rho = ghost_face_density(i, j, k, ivar, bdy_xvel_idx, bdy_yvel_idx, dom_lo.x, dom_lo.y,
                                                         use_meso_bdy_density, rhobdy_yhi, rho_const_view);

                if (edge_data_yhi) {
                    int ii2 = std::min(std::max(i , cell_dom_lo.x), cell_dom_hi.x);
                    int jj2 = std::min(std::max(j , cell_dom_lo.y), cell_dom_hi.y);
                    ghost_arr_yhi(i,j,k) = face_rho * edge_data_yhi(ii2,jj2,k,bdy_data_comp);
                } else {
                    ghost_arr_yhi(i,j,k) = face_rho * ( oma   * bdyval_yhi_n  (ii,jj,k,0)
                                                  + alpha * bdyval_yhi_np1(ii,jj,k,0) );
                }
            });
        }
    }


    auto dx = geom.CellSizeArray();
    auto ProbLo = geom.ProbLoArray();
    auto ProbHi = geom.ProbHiArray();

    for (int ivar(bdy_xvel_idx); ivar < bdy_var_limit; ivar++) {
        int mapped_var_slot = intvar_index_of_var[ivar];
        int icomp    = comp_index_of_var[ivar];

        Box domain = geom.Domain();
        domain.convert(Current_data_vec[mapped_var_slot].boxArray().ixType());
        IntVect ng_vect(0);

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(Current_data_vec[mapped_var_slot],TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            Box tbx = mfi.tilebox();
            Box xmom_slab_xlo, xmom_slab_xhi, xmom_slab_ylo, xmom_slab_yhi;
            bdy_interior_boxes_xy(tbx, domain, width,
                                    xmom_slab_xlo, xmom_slab_xhi,
                                    xmom_slab_ylo, xmom_slab_yhi,
                                    ng_vect);

            Array4<Real> rhs_arr;  Array4<Real> data_arr;
            Array4<Real> ghost_arr_xlo;  Array4<Real> ghost_arr_xhi;
            Array4<Real> ghost_arr_ylo;  Array4<Real> ghost_arr_yhi;
            if (ivar  == bdy_xvel_idx) {
                ghost_arr_xlo  = Xvel_bdy_xlo.array(); ghost_arr_xhi = Xvel_bdy_xhi.array();
                ghost_arr_ylo  = Xvel_bdy_ylo.array(); ghost_arr_yhi = Xvel_bdy_yhi.array();
                rhs_arr  = S_rhs[InteriorVarIds::xmom].array(mfi);
                data_arr = Current_data_vec[InteriorVarIds::xmom].array(mfi);
            } else if (ivar  == bdy_yvel_idx) {
                ghost_arr_xlo  = Yvel_bdy_xlo.array(); ghost_arr_xhi = Yvel_bdy_xhi.array();
                ghost_arr_ylo  = Yvel_bdy_ylo.array(); ghost_arr_yhi = Yvel_bdy_yhi.array();
                rhs_arr  = S_rhs[InteriorVarIds::ymom].array(mfi);
                data_arr = Current_data_vec[InteriorVarIds::ymom].array(mfi);
            } else if (ivar  == bdy_theta_idx){
                ghost_arr_xlo  = Theta_bdy_xlo.array(); ghost_arr_xhi = Theta_bdy_xhi.array();
                ghost_arr_ylo  = Theta_bdy_ylo.array(); ghost_arr_yhi = Theta_bdy_yhi.array();
                rhs_arr  = S_rhs[InteriorVarIds::cons].array(mfi);
                data_arr = Current_data_vec[InteriorVarIds::cons].array(mfi);
            } else {
                continue;
            }

            lateral_bdy_relax(icomp, 1,
                                       width, dx, ProbLo, ProbHi, F1,
                                       xmom_slab_xlo , xmom_slab_xhi , xmom_slab_ylo , xmom_slab_yhi ,
                                       ghost_arr_xlo , ghost_arr_xhi , ghost_arr_ylo , ghost_arr_yhi ,
                                       data_arr, rhs_arr , c_p, rdOverCp);
        }
    }

    if (use_meso_bdy_density) {
        for (MFIter mfi(Current_data_vec[InteriorVarIds::cons], TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            Box domain = geom.Domain();
            Box xmom_slab_xlo, xmom_slab_xhi, xmom_slab_ylo, xmom_slab_yhi;
            bdy_interior_boxes_xy(mfi.tilebox(), domain, width,
                                    xmom_slab_xlo, xmom_slab_xhi, xmom_slab_ylo, xmom_slab_yhi);
            lateral_bdy_relax(ConsDensity_comp, 1, width, dx, ProbLo, ProbHi, rho_coupling_weight,
                                       xmom_slab_xlo, xmom_slab_xhi, xmom_slab_ylo, xmom_slab_yhi,
                                       rho_bdy_xlo_arr, rho_bdy_xhi_arr, rho_bdy_ylo_arr, rho_bdy_yhi_arr,
                                       Current_data_vec[InteriorVarIds::cons].const_array(mfi),
                                       S_rhs[InteriorVarIds::cons].array(mfi), c_p, rdOverCp);
        }
    }

    Box domain  = geom.Domain();
    Box domain_x_face_box = convert(domain, IntVect(1,0,0));
    Box domain_y_face_box = convert(domain, IntVect(0,1,0));

    int ilo = domain_x_face_box.smallEnd(0);
    int ihi = domain_x_face_box.bigEnd(0);
    int jlo = domain_y_face_box.smallEnd(1);
    int jhi = domain_y_face_box.bigEnd(1);

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(Current_data_vec[InteriorVarIds::cons],TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        Box tbx = mfi.nodaltilebox(0);
        Box lo_slab_bx, hi_slab_bx;
        if (tbx.smallEnd(0) == ilo) {
            lo_slab_bx = makeSlab(tbx,0,ilo);
        }
        if (tbx.bigEnd(0) == ihi) {
            hi_slab_bx = makeSlab(tbx,0,ihi);
        }

        Box tby = mfi.nodaltilebox(1);
        Box slab_y_lo, slab_y_hi;
        if (tby.smallEnd(1) == jlo) {
            slab_y_lo = makeSlab(tby,1,jlo);
        }
        if (tby.bigEnd(1) == jhi) {
            slab_y_hi = makeSlab(tby,1,jhi);
        }

        Array4<Real> xmom_tend_arr  = S_rhs[InteriorVarIds::xmom].array(mfi);
        Array4<Real> ymom_tend_arr  = S_rhs[InteriorVarIds::ymom].array(mfi);

        Array4<const Real> cons_tend_arr = S_rhs[InteriorVarIds::cons].const_array(mfi);
        Array4<const Real> cell_state_arr = Current_data_vec[InteriorVarIds::cons].const_array(mfi);

        const auto& bdyval_xlo_n   = face_data_xlo[bdy_idx_lo   ][bdy_xvel_idx].const_array();
        const auto& bdyval_xlo_np1 = face_data_xlo[bdy_idx_hi][bdy_xvel_idx].const_array();
        const auto& bdyval_xhi_n   = face_data_xhi[bdy_idx_lo   ][bdy_xvel_idx].const_array();
        const auto& bdyval_xhi_np1 = face_data_xhi[bdy_idx_hi][bdy_xvel_idx].const_array();

        const auto& bdyval_ylo_n   = face_data_ylo[bdy_idx_lo   ][bdy_yvel_idx].const_array();
        const auto& bdyval_ylo_np1 = face_data_ylo[bdy_idx_hi][bdy_yvel_idx].const_array();
        const auto& bdyval_yhi_n   = face_data_yhi[bdy_idx_lo   ][bdy_yvel_idx].const_array();
        const auto& bdyval_yhi_np1 = face_data_yhi[bdy_idx_hi][bdy_yvel_idx].const_array();

        Real dT = static_cast<Real>(lateral_time_interval);

        ParallelFor(lo_slab_bx, hi_slab_bx,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            Real rho_source = cons_tend_arr(i,j,k);
            Real density_bc_val  = Real(0.5) * (cell_state_arr(i,j,k) + cell_state_arr(i-1,j,k));
            Real wind_u_tend, x_vel_val;
            if (bdy_tend_xlo) {
                wind_u_tend   = bdy_tend_xlo(i,j,k,BoundaryFieldIds::x_vel_bc);
                x_vel_val    = edge_data_xlo(i,j,k,BoundaryFieldIds::x_vel_bc);
            } else {
                wind_u_tend   = (bdyval_xlo_np1(i,j,k) - bdyval_xlo_n(i,j,k)) / dT;
                x_vel_val    = oma * bdyval_xlo_n(i,j,k) + alpha * bdyval_xlo_np1(i,j,k);
            }
                xmom_tend_arr(i,j,k) = density_bc_val * wind_u_tend + x_vel_val * rho_source;
            },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            Real rho_source = cons_tend_arr(i-1,j,k);
            Real density_bc_val  = Real(0.5) * (cell_state_arr(i,j,k) + cell_state_arr(i-1,j,k));
            Real wind_u_tend, x_vel_val;
            if (bdy_tend_xhi) {
                wind_u_tend   = bdy_tend_xhi(i,j,k,BoundaryFieldIds::x_vel_bc);
                x_vel_val    = edge_data_xhi(i,j,k,BoundaryFieldIds::x_vel_bc);
            } else {
                wind_u_tend   = (bdyval_xhi_np1(i,j,k) - bdyval_xhi_n(i,j,k)) / dT;
                x_vel_val    = oma * bdyval_xhi_n(i,j,k) + alpha * bdyval_xhi_np1(i,j,k);
            }
            xmom_tend_arr(i,j,k) = density_bc_val * wind_u_tend + x_vel_val * rho_source;
        });

        ParallelFor(slab_y_lo, slab_y_hi,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            Real rho_source = cons_tend_arr(i,j,k);
            Real density_bc_val  = Real(0.5) * (cell_state_arr(i,j,k) + cell_state_arr(i,j-1,k));
            Real wind_v_tend, y_vel_val;
            if (bdy_tend_ylo) {
                wind_v_tend   = bdy_tend_ylo(i,j,k,BoundaryFieldIds::y_vel_bc);
                y_vel_val    = edge_data_ylo(i,j,k,BoundaryFieldIds::y_vel_bc);
            } else {
                wind_v_tend   = (bdyval_ylo_np1(i,j,k) - bdyval_ylo_n(i,j,k)) / dT;
                y_vel_val    = oma * bdyval_ylo_n(i,j,k) + alpha * bdyval_ylo_np1(i,j,k);
            }
            ymom_tend_arr(i,j,k) = density_bc_val * wind_v_tend + y_vel_val * rho_source;
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            Real rho_source = cons_tend_arr(i,j-1,k);
            Real density_bc_val  = Real(0.5) * (cell_state_arr(i,j,k) + cell_state_arr(i,j-1,k));
            Real wind_v_tend, y_vel_val;
            if (bdy_tend_yhi) {
                wind_v_tend   = bdy_tend_yhi(i,j,k,BoundaryFieldIds::y_vel_bc);
                y_vel_val    = edge_data_yhi(i,j,k,BoundaryFieldIds::y_vel_bc);
            } else {
                wind_v_tend   = (bdyval_yhi_np1(i,j,k) - bdyval_yhi_n(i,j,k)) / dT;
                y_vel_val    = oma * bdyval_yhi_n(i,j,k) + alpha * bdyval_yhi_np1(i,j,k);
            }
            ymom_tend_arr(i,j,k) = density_bc_val * wind_v_tend + y_vel_val * rho_source;
        });
    }
}

void
fine_ghost_rhs_fill (const double& time,
                                 const double& nudge_timestep_d,
                                 const int& width,
                                 const int& fixed_width,
                                 const Geometry& geom,
                                 AtmSimGhostFiller* CellPatchers,
                                 AtmSimGhostFiller* XFacePatchers,
                                 AtmSimGhostFiller* YFacePatchers,
                                 AtmSimGhostFiller* ZFacePatchers,
                                 Vector<BCRec>& domain_bc_records,
                                 Vector<MultiFab>& Fine_rhs_vec,
                                 Vector<MultiFab>& Fine_data_vec)
{
    BL_PROFILE_REGION("fine_compute_interior_ghost_RHS()");

    Real nudge_timestep = static_cast<Real>(nudge_timestep_d);

    Real F1 = one/(Real(10.)*nudge_timestep);
    Real F2 = one/(Real(50.)*nudge_timestep);

    Vector<MultiFab> fine_work_vec;

    for (int mapped_var_slot = 0; mapped_var_slot < InteriorVarIds::NumTypes; ++mapped_var_slot)
    {
        MultiFab& fmf = Fine_data_vec[mapped_var_slot];
        MultiFab& rhs = Fine_rhs_vec [mapped_var_slot];


        int var_comp_total = fmf.nComp();
        fine_work_vec.emplace_back(fmf.boxArray(), fmf.DistributionMap(), var_comp_total, fmf.nGrowVect());
        MultiFab& fine_work_mf = fine_work_vec[mapped_var_slot];
        MultiFab::Copy(fine_work_mf,fmf, 0, 0, var_comp_total, fmf.nGrowVect());

        int fixed_mask_code;
        int ramp_mask_code;
        iMultiFab* mask;

        if (mapped_var_slot == InteriorVarIds::cons)
        {
            CellPatchers->RelaxGhostCells(fine_work_mf, time, null_phys_bc, domain_bc_records);
            mask           = CellPatchers->CfMaskPtr();
            fixed_mask_code   = CellPatchers->SetRegionValue();
            ramp_mask_code = CellPatchers->RelaxRegionValue();
        }
        else if (mapped_var_slot == InteriorVarIds::xmom)
        {
            XFacePatchers->RelaxGhostCells(fine_work_mf, time, null_phys_bc, domain_bc_records);
            mask           = XFacePatchers->CfMaskPtr();
            fixed_mask_code   = XFacePatchers->SetRegionValue();
            ramp_mask_code = XFacePatchers->RelaxRegionValue();

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
            for ( MFIter mfi(fine_work_mf,TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                Box tbx = mfi.tilebox();

                const Array4<Real>& work_arr = fine_work_mf.array(mfi);
                const Array4<const Real>& rho_fab_view  = fine_work_vec[0].const_array(mfi);
                const Array4<const int>&  mask_arr = mask->const_array(mfi);

                ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    if (mask_arr(i,j,k) == ramp_mask_code) {
                        Real face_rho = half_value * ( rho_fab_view(i-1,j,k) + rho_fab_view(i,j,k) );
                        work_arr(i,j,k) *= face_rho;
                    }
                });
            }
        }
        else if (mapped_var_slot == InteriorVarIds::ymom)
        {
            YFacePatchers->RelaxGhostCells(fine_work_mf, time, null_phys_bc, domain_bc_records);
            mask           = YFacePatchers->CfMaskPtr();
            fixed_mask_code   = YFacePatchers->SetRegionValue();
            ramp_mask_code = YFacePatchers->RelaxRegionValue();

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
            for ( MFIter mfi(fine_work_mf,TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                Box tbx = mfi.tilebox();

                const Array4<Real>& work_arr = fine_work_mf.array(mfi);
                const Array4<const Real>& rho_fab_view  = fine_work_vec[0].const_array(mfi);
                const Array4<const int>&  mask_arr = mask->const_array(mfi);

                ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    if (mask_arr(i,j,k) == ramp_mask_code) {
                        Real face_rho = half_value * ( rho_fab_view(i,j-1,k) + rho_fab_view(i,j,k) );
                        work_arr(i,j,k) *= face_rho;
                    }
                });
            }
        }
        else if (mapped_var_slot == InteriorVarIds::zmom)
        {
            ZFacePatchers->RelaxGhostCells(fine_work_mf, time, null_phys_bc, domain_bc_records);
            mask           = ZFacePatchers->CfMaskPtr();
            fixed_mask_code   = ZFacePatchers->SetRegionValue();
            ramp_mask_code = ZFacePatchers->RelaxRegionValue();

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
            for ( MFIter mfi(fine_work_mf,TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                Box tbx = mfi.tilebox();

                const Array4<Real>& work_arr = fine_work_mf.array(mfi);
                const Array4<const Real>& rho_fab_view  = fine_work_vec[0].const_array(mfi);
                const Array4<const int>&  mask_arr = mask->const_array(mfi);

                ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    if (mask_arr(i,j,k) == ramp_mask_code) {
                        Real face_rho = half_value * ( rho_fab_view(i,j,k-1) + rho_fab_view(i,j,k) );
                        work_arr(i,j,k) *= face_rho;
                    }
                });
            }
        } else {
            Abort("Dont recognize this variable type in fine_compute_interior_ghost_RHS");
        }


#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for ( MFIter mfi(rhs,TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            Box tbx = mfi.tilebox();
            const Array4<Real>& rhs_arr  = rhs.array(mfi);
            const Array4<const int>& mask_arr = mask->const_array(mfi);

            ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                if (mask_arr(i,j,k) == fixed_mask_code) {
                    rhs_arr(i,j,k) = zero;
                }
            });
        }

        rhs.FillBoundary(geom.periodicity());


#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for ( MFIter mfi(fine_work_mf,TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            Box tbx = mfi.tilebox();
            const Array4<Real>&        rhs_arr = rhs.array(mfi);
            const Array4<const Real>& fine_arr = fine_work_mf.const_array(mfi);
            const Array4<const Real>& data_arr = fmf.const_array(mfi);
            const Array4<const int>&  mask_arr = mask->const_array(mfi);

            Box vbx = mfi.validbox();
            const auto& valid_lo = lbound(vbx);
            const auto& vbx_upper_idx = ubound(vbx);

            int icomp = 0;

            int fixed_width_z  = fixed_width;
            int ramp_width_z = width - fixed_width_z;
            Real num    = Real(fixed_width_z + ramp_width_z);
            Real denom  = Real(ramp_width_z - 1);
            ParallelFor(tbx, var_comp_total, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
            {
               if (mask_arr(i,j,k) == ramp_mask_code) {

                   Real blend_dist(-1);
                   int ii(width-1); int jj(width-1);
                   bool x_lo_edge(false); bool x_hi_edge(false);
                   bool y_lo_edge(false); bool y_hi_edge(false);
                   bool found_x_mask(false);   bool found_y_mask(false);

                   if ((i-valid_lo.x) < width) {
                       x_lo_edge = true;
                       ii = i-valid_lo.x;
                       if (mask_arr(valid_lo.x,j,k) == 2) found_x_mask = true;
                   } else if ((vbx_upper_idx.x-i) < width) {
                       x_hi_edge = true;
                       ii = vbx_upper_idx.x-i;
                       if (mask_arr(vbx_upper_idx.x,j,k) == 2) found_x_mask = true;
                   }

                   if ((j-valid_lo.y) < width) {
                       y_lo_edge = true;
                       jj = j-valid_lo.y;
                       if (mask_arr(i,valid_lo.y,k) == 2) found_y_mask = true;
                   } else if ((vbx_upper_idx.y-j) < width) {
                       y_hi_edge = true;
                       jj = vbx_upper_idx.y-j;
                       if (mask_arr(i,vbx_upper_idx.y,k) == 2) found_y_mask = true;
                   }

                   if (found_x_mask && found_y_mask) {
                       blend_dist = std::min(ii,jj) + one;
                   } else if (found_x_mask) {
                       blend_dist = ii + one;
                   } else if (found_y_mask) {
                       blend_dist = jj + one;
                   } else {
                       if (x_lo_edge || x_hi_edge) {
                           Real min_y_dist{width-one};
                           int search_j_lo = std::max(valid_lo.y,j-width);
                           int search_j_hi = std::min(vbx_upper_idx.y,j+width);
                           int li   = (x_lo_edge) ? valid_lo.x : vbx_upper_idx.x;
                           for (int lj(search_j_lo); lj<=search_j_hi; ++lj) {
                               if (mask_arr(li,lj,k) == 2) {
                                   found_y_mask = true;
                                   min_y_dist = std::min(min_y_dist,(Real) std::abs(lj-j));
                               }
                           }
                           if (found_y_mask) {
                               Real mag = std::sqrt( Real(min_y_dist*min_y_dist + ii*ii) );
                               blend_dist = std::min(mag,width-one) + one;
                           } else {
                               Abort("Mask not found near x wall!");
                           }
                       } else if (y_lo_edge || y_hi_edge) {
                           Real min_x_dist{width-one};
                           int search_i_lo = std::max(valid_lo.x,i-width);
                           int search_i_hi = std::min(vbx_upper_idx.x,i+width);
                           int lj   = (y_lo_edge) ? valid_lo.y : vbx_upper_idx.y;
                           for (int li(search_i_lo); li<=search_i_hi; ++li) {
                               if (mask_arr(li,lj,k) == 2) {
                                   found_x_mask = true;
                                   min_x_dist = std::min(min_x_dist,(Real) std::abs(li-i));
                               }
                           }
                           if (found_x_mask) {
                               Real mag = std::sqrt( Real(min_x_dist*min_x_dist + jj*jj) );
                               blend_dist = std::min(mag,width-one) + one;
                           } else {
                               Abort("Mask not found near y wall!");
                           }
                       } else {
                           Abort("Relaxation cell must be near a wall!");
                       }
                   }

                   Real Factor   = (num - blend_dist)/denom;
                   Real d        = data_arr(i  ,j  ,k  ,n+icomp) + nudge_timestep*rhs_arr(i  , j  , k  ,n+icomp);
                   Real pred_ip1    = data_arr(i+1,j  ,k  ,n+icomp) + nudge_timestep*rhs_arr(i+1, j  , k  ,n+icomp);
                   Real pred_im1    = data_arr(i-1,j  ,k  ,n+icomp) + nudge_timestep*rhs_arr(i-1, j  , k  ,n+icomp);
                   Real pred_jp1    = data_arr(i  ,j+1,k  ,n+icomp) + nudge_timestep*rhs_arr(i  , j+1, k  ,n+icomp);
                   Real pred_jm1    = data_arr(i  ,j-1,k  ,n+icomp) + nudge_timestep*rhs_arr(i  , j-1, k  ,n+icomp);
                   Real delta    = fine_arr(i  ,j  ,k,n) - d;
                   Real diff_xp = fine_arr(i+1,j  ,k,n) - pred_ip1;
                   Real diff_xm = fine_arr(i-1,j  ,k,n) - pred_im1;
                   Real diff_yp = fine_arr(i  ,j+1,k,n) - pred_jp1;
                   Real diff_ym = fine_arr(i  ,j-1,k,n) - pred_jm1;
                   Real Laplacian = diff_xp + diff_xm + diff_yp + diff_ym - Real(4.0)*delta;
                   rhs_arr(i,j,k,n) += (F1*delta - F2*Laplacian) * Factor;
               }
            });
        }
    }
}
