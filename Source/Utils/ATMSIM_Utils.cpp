#include "ATMSIM_Utils.H"

#include <AMReX_iMultiFab.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_Reduce.H>

using namespace amrex;

void
conserved_to_primitive (const MultiFab& q_cell_state, MultiFab& primitive_state, int ng)
{
    BL_PROFILE("conserved_to_primitive()");

    int prim_comp_count = primitive_state.nComp();

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(q_cell_state,TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& gbx = mfi.growntilebox(ng);
        const Array4<const Real>& cell_state_arr     = q_cell_state.array(mfi);
        const Array4<      Real>& work_arr     = primitive_state.array(mfi);

       amrex::ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
       {
           Real rho       = cell_state_arr(i,j,k,ConsDensity_comp);
           Real dens_potential = cell_state_arr(i,j,k,RhoPotTemp_comp);
           work_arr(i,j,k,PrimPotTemp_comp) = dens_potential / rho;
           for (int n = 1; n < prim_comp_count; ++n) {
               work_arr(i,j,k,PrimPotTemp_comp + n) = cell_state_arr(i,j,k,RhoPotTemp_comp + n) / rho;
           }
       });
    }
}

void
fill_wall_dist_border (MultiFab& wall_dist, const Geometry& geom)
{
    BL_PROFILE("fill_wall_dist_border()");

    wall_dist.FillBoundary(geom.periodicity());

    const Box& domain = geom.Domain();
    const auto dom_lo = amrex::lbound(domain);
    const auto dom_hi = amrex::ubound(domain);

    const GpuArray<int,AMREX_SPACEDIM> is_per = {AMREX_D_DECL(geom.isPeriodic(0),
                                                              geom.isPeriodic(1),
                                                              geom.isPeriodic(2))};

    for (MFIter mfi(wall_dist); mfi.isValid(); ++mfi)
    {
        const Box& gbx = mfi.fabbox();
        const Array4<Real>& field_arr = wall_dist.array(mfi);

        ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const int ii = (is_per[0]) ? i : amrex::min(amrex::max(i,dom_lo.x),dom_hi.x);
            const int jj = (is_per[1]) ? j : amrex::min(amrex::max(j,dom_lo.y),dom_hi.y);
            const int kk = (is_per[2]) ? k : amrex::min(amrex::max(k,dom_lo.z),dom_hi.z);
            if (ii != i || jj != j || kk != k) {
                field_arr(i,j,k) = field_arr(ii,jj,kk);
            }
        });
    }
}

void
make_total_water (const MultiFab& q_cell_state, MultiFab& qt, int n_moist_total_comps)
{
    BL_PROFILE("make_total_water()");

    MultiFab::Copy(qt, q_cell_state, RhoMoist1_comp, 0, 1, qt.nGrowVect());

    for (int n = 1; n < n_moist_total_comps; ++n) {
        MultiFab::Add(qt, q_cell_state, RhoMoist1_comp+n, 0, 1, qt.nGrowVect());
    }

    MultiFab::Divide(qt, q_cell_state, ConsDensity_comp, 0, 1, qt.nGrowVect());
}

void
immersed_average_down (const MultiFab& S_fine, MultiFab& S_crse,
                 const MultiFab& fine_weight_mf, const MultiFab& coarse_weight_mf,
                 const MultiFab& vol_fine,
                 int scomp, int ncomp, const IntVect& ratio)
{
    BL_PROFILE("immersed_average_down()");
    AMREX_ALWAYS_ASSERT(S_fine.is_cell_centered() && S_crse.is_cell_centered());
    AMREX_ALWAYS_ASSERT(scomp >= 0 && ncomp > 0 && scomp + ncomp <= S_crse.nComp());
    AMREX_ALWAYS_ASSERT(S_fine.boxArray().coarsenable(ratio));
    AMREX_ALWAYS_ASSERT(fine_weight_mf.boxArray() == S_fine.boxArray() && vol_fine.boxArray() == S_fine.boxArray());
    AMREX_ALWAYS_ASSERT(fine_weight_mf.DistributionMap() == S_fine.DistributionMap() &&
                        vol_fine.DistributionMap() == S_fine.DistributionMap());
    AMREX_ALWAYS_ASSERT(coarse_weight_mf.boxArray() == S_crse.boxArray() &&
                        coarse_weight_mf.DistributionMap() == S_crse.DistributionMap());

    BoxArray cba = S_fine.boxArray(); cba.coarsen(ratio);
    const int accum_field_count = ncomp + 2;
    MultiFab coarsened_fine_sums(cba, S_fine.DistributionMap(), accum_field_count, 0);
    const int rx = ratio[0], ry = ratio[1], rz = ratio[2];

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(coarsened_fine_sums, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const c = coarsened_fine_sums.array(mfi);
        auto const f = S_fine.const_array(mfi);
        auto const b = fine_weight_mf.const_array(mfi);
        auto const v = vol_fine.const_array(mfi);
        ParallelFor(mfi.tilebox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            Real w = zero, wr = zero;
            for (int n = 0; n < ncomp; ++n) { c(i,j,k,n) = zero; }
            for (int kk = k*rz; kk < (k+1)*rz; ++kk) {
            for (int jj = j*ry; jj < (j+1)*ry; ++jj) {
            for (int ii = i*rx; ii < (i+1)*rx; ++ii) {
                const Real wf = (one - amrex::min(amrex::max(b(ii,jj,kk), Real(zero)), Real(one)))
                              * v(ii,jj,kk);
                w  += wf;
                wr += wf * f(ii,jj,kk,ConsDensity_comp);
                for (int n = 0; n < ncomp; ++n) { c(i,j,k,n) += wf * f(ii,jj,kk,scomp+n); }
            }}}
            c(i,j,k,ncomp)   = w;
            c(i,j,k,ncomp+1) = wr;
        });
    }

    MultiFab coarse_layout_sums(S_crse.boxArray(), S_crse.DistributionMap(), accum_field_count, 0);
    coarse_layout_sums.setVal(zero);
    coarse_layout_sums.ParallelCopy(coarsened_fine_sums, 0, 0, accum_field_count);

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(S_crse, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const s  = S_crse.array(mfi);
        auto const c  = coarse_layout_sums.const_array(mfi);
        auto const bc = coarse_weight_mf.const_array(mfi);
        ParallelFor(mfi.tilebox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (c(i,j,k,ncomp) > zero && c(i,j,k,ncomp+1) > zero && bc(i,j,k) < one) {
                const Real coarse_density = (scomp == ConsDensity_comp) ? c(i,j,k,ncomp+1) / c(i,j,k,ncomp)
                                                       : s(i,j,k,ConsDensity_comp);
                const Real fac = coarse_density / c(i,j,k,ncomp+1);
                for (int n = 0; n < ncomp; ++n) {
                    s(i,j,k,scomp+n) = (scomp+n == ConsDensity_comp) ? coarse_density : fac * c(i,j,k,n);
                }
            }
        });
    }
}

std::pair<int, Real>
scan_cf_surface_offsets (const MultiFab& fine_blank_mf,
                        const BoxArray& fine_grids,
                        const BoxArray& coarse_grids,
                        const DistributionMapping& coarse_dist_map,
                        const Geometry& crse_geom,
                        const IntVect& ratio,
                        Real warn)
{
    const IntVect rr = ratio;
    const iMultiFab covered = makeFineMask(coarse_grids, coarse_dist_map, IntVect(1,1,0), fine_grids, rr,
                                           crse_geom.periodicity(), 0, 1);

    MultiFab ftmp(amrex::coarsen(fine_grids, rr), fine_blank_mf.DistributionMap(), 1, 0);
    const int rx = rr[0], ry = rr[1], rz = rr[2];
    for (MFIter mfi(ftmp, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const s = ftmp.array(mfi);
        auto const f = fine_blank_mf.const_array(mfi);
        ParallelFor(mfi.tilebox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            Real bmin = Real(one), bmax = Real(zero);
            for (int kk = k*rz; kk < (k+1)*rz; ++kk) {
            for (int jj = j*ry; jj < (j+1)*ry; ++jj) {
            for (int ii = i*rx; ii < (i+1)*rx; ++ii) {
                const Real b = amrex::min(amrex::max(f(ii,jj,kk), Real(zero)), Real(one));
                bmin = amrex::min(bmin, b);
                bmax = amrex::max(bmax, b);
            }}}
            s(i,j,k) = bmax - bmin;
        });
    }
    MultiFab spread(coarse_grids, coarse_dist_map, 1, 0);
    spread.setVal(zero);
    spread.ParallelCopy(ftmp, 0, 0, 1);

    const Box& dom = crse_geom.Domain();
    const int wrap_along_x = crse_geom.isPeriodic(0), wrap_along_y = crse_geom.isPeriodic(1);
    const int domain_lo_x = dom.smallEnd(0), domain_hi_face_x = dom.bigEnd(0), domain_lo_y = dom.smallEnd(1), domain_hi_face_y = dom.bigEnd(1);
    ReduceOps<ReduceOpSum, ReduceOpMax> reduce_op;
    ReduceData<int, Real> reduce_data(reduce_op);
    using ReduceTuple = typename decltype(reduce_data)::Type;
    for (MFIter mfi(spread, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        auto const m  = covered.const_array(mfi);
        auto const sp = spread.const_array(mfi);
        reduce_op.eval(mfi.tilebox(), reduce_data, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept -> ReduceTuple
        {
            if (m(i,j,k) != 1) { return {0, Real(zero)}; }
            const bool edge = ((wrap_along_x || i > domain_lo_x) && m(i-1,j,k) == 0) || ((wrap_along_x || i < domain_hi_face_x) && m(i+1,j,k) == 0)
                           || ((wrap_along_y || j > domain_lo_y) && m(i,j-1,k) == 0) || ((wrap_along_y || j < domain_hi_face_y) && m(i,j+1,k) == 0);
            if (!edge) { return {0, Real(zero)}; }
            return {(sp(i,j,k) >= warn) ? 1 : 0, sp(i,j,k)};
        });
    }
    ReduceTuple hv = reduce_data.value(reduce_op);
    int  flagged_count = amrex::get<0>(hv);
    Real worst    = amrex::get<1>(hv);
    ParallelDescriptor::ReduceIntSum(flagged_count);
    ParallelDescriptor::ReduceRealMax(worst);
    return {flagged_count, worst};
}

void
ib_wall_dist (MultiFab& wall_dist,
                    const MultiFab& terrain_mask_mf,
                    const MultiFab& z_phys_nd,
                    const MultiFab& z_phys_center,
                    const Box& domain,
                    Real small_volfrac,
                    MultiFab* fine_wall_height,
                    const MultiFab* coarse_wall_height)
{
    BL_PROFILE("ib_wall_dist()");

    const int  klo     = domain.smallEnd(2);
    const int  khi     = domain.bigEnd(2);
    const Real small   = small_volfrac;
    const Real distance_floor = std::numeric_limits<Real>::epsilon();
    const bool has_coarse_wall_height = (coarse_wall_height != nullptr);

    for (MFIter mfi(wall_dist); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.validbox();
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(has_coarse_wall_height || (bx.smallEnd(2) == klo && bx.bigEnd(2) == khi),
            "ib_wall_dist: the wall distance over immersed_somewhere terrain needs whole columns in each box");

        const int col_lo_k = bx.smallEnd(2);
        const int col_hi_k = bx.bigEnd(2);
        Box bx2d = bx; bx2d.setRange(2, klo);
        auto const term_blank_view   = terrain_mask_mf.const_array(mfi);
        auto const znd_view  = z_phys_nd.const_array(mfi);
        auto const z_center_arr  = z_phys_center.const_array(mfi);
        auto       wall_dist_arr = wall_dist.array(mfi);
        auto const wall_height_arr   = (fine_wall_height)  ? fine_wall_height->array(mfi) : Array4<Real>{};
        auto const coarse_wall_arr   = (has_coarse_wall_height) ? coarse_wall_height->const_array(mfi) : Array4<const Real>{};

        ParallelFor(bx2d, [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept
        {
            auto z_face = [=] (int kk) -> Real {
                return fourth * ( znd_view(i,j,kk) + znd_view(i+1,j,kk)
                                + znd_view(i,j+1,kk) + znd_view(i+1,j+1,kk) );
            };
            int kt = col_lo_k - 1;
            for (int kk = col_hi_k; kk >= col_lo_k; --kk) {
                if (!immersed_wall::is_open_cell(small, term_blank_view(i,j,kk))) { kt = kk; break; }
            }
            const bool whole  = (col_lo_k == klo) && (col_hi_k == khi);
            const bool sees   = whole || (kt >= col_lo_k && kt < col_hi_k) || (kt < col_lo_k && col_lo_k == klo);
            const bool local  = sees || !has_coarse_wall_height;

            Real h;
            int  kw = col_lo_k - 1;
            if (!local) {
                h = coarse_wall_arr(i,j,klo);
            } else {
                kw = col_lo_k;
                h  = z_face(col_lo_k);
                if (kt >= col_lo_k) {
                    const Real b = amrex::min(term_blank_view(i,j,kt), Real(one));
                    h  = z_face(kt) + b * (z_face(kt+1) - z_face(kt));
                    kw = immersed_wall::is_blocked_cell(small, term_blank_view(i,j,kt)) ? kt + 1 : kt;
                }
            }
            if (wall_height_arr) { wall_height_arr(i,j,klo) = h; }
            for (int kk = col_lo_k; kk <= col_hi_k; ++kk) {
                const Real d = (kk == kw) ? half_value * (z_face(kk+1) - h)
                                          : std::abs(z_center_arr(i,j,kk) - h);
                wall_dist_arr(i,j,kk) = amrex::max(d, distance_floor);
            }
        });
    }
}

namespace {

template <typename BetaFunctor>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real immersed_wall_face_mask_value (int k, int klo, int khi, Real small, Real dz, Real z0, int spacing, BetaFunctor const& b) noexcept
{
    const bool wall_below_flag = (k >= klo) && (k <= khi) && immersed_wall::is_transition_cell(small, b(k-1), b(k), b(k+1));
    const bool wall_above_flag = (k-1 >= klo) && (k-1 <= khi) && immersed_wall::is_transition_cell(small, b(k-2), b(k-1), b(k));
    const Real g = immersed_wall::above_face_weight(immersed_wall::solid_fraction(small, b(k-1)), dz, z0, spacing);
    return wall_below_flag ? zero : (wall_above_flag ? g : one);
}

}

void
mark_ib_wall_faces (const MultiFab& terrain_mask_mf,
                         MultiFab& ib_face_mask_x,
                         MultiFab& ib_face_mask_y,
                         MultiFab& ib_face_mask_z,
                         const Box& domain,
                         Real small_volfrac,
                         int spacing,
                         Real dz,
                         Real z0)
{
    BL_PROFILE("mark_ib_wall_faces()");
    AMREX_ALWAYS_ASSERT(terrain_mask_mf.nGrowVect().allGE(ib_face_mask_x.nGrowVect() + IntVect(1,1,2)) &&
                        terrain_mask_mf.nGrowVect().allGE(ib_face_mask_y.nGrowVect() + IntVect(1,1,2)) &&
                        terrain_mask_mf.nGrowVect().allGE(ib_face_mask_z.nGrowVect() + IntVect(0,0,2)));

    const int  klo   = domain.smallEnd(2);
    const int  khi   = domain.bigEnd(2);
    const Real small = small_volfrac;

    for (MFIter mfi(ib_face_mask_x); mfi.isValid(); ++mfi) {
        auto const tb = terrain_mask_mf.const_array(mfi);
        auto const m  = ib_face_mask_x.array(mfi);
        ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            auto b = [=] (int kk) -> Real {
                const int kc = amrex::min(amrex::max(kk, klo), khi);
                const Real v = half_value * (tb(i-1,j,kc) + tb(i,j,kc));
                return (v < small) ? zero : v;
            };
            m(i,j,k) = immersed_wall_face_mask_value(k, klo, khi, small, dz, z0, spacing, b);
        });
    }
    for (MFIter mfi(ib_face_mask_y); mfi.isValid(); ++mfi) {
        auto const tb = terrain_mask_mf.const_array(mfi);
        auto const m  = ib_face_mask_y.array(mfi);
        ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            auto b = [=] (int kk) -> Real {
                const int kc = amrex::min(amrex::max(kk, klo), khi);
                const Real v = half_value * (tb(i,j-1,kc) + tb(i,j,kc));
                return (v < small) ? zero : v;
            };
            m(i,j,k) = immersed_wall_face_mask_value(k, klo, khi, small, dz, z0, spacing, b);
        });
    }
    for (MFIter mfi(ib_face_mask_z); mfi.isValid(); ++mfi) {
        auto const tb = terrain_mask_mf.const_array(mfi);
        auto const m  = ib_face_mask_z.array(mfi);
        ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            auto b = [=] (int kk) -> Real {
                const Real v = tb(i,j,amrex::min(amrex::max(kk, klo), khi));
                return (v < small) ? zero : v;
            };
            m(i,j,k) = immersed_wall_face_mask_value(k, klo, khi, small, dz, z0, spacing, b);
        });
    }
}
