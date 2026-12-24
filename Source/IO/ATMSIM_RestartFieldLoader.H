#ifndef ATMSIM_READ_CHECKPOINT_MF_H_
#define ATMSIM_READ_CHECKPOINT_MF_H_

#include <string>

#include <AMReX_Algorithm.H>
#include <AMReX_Geometry.H>
#include <AMReX_IntVect.H>
#include <AMReX_MultiFab.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Periodicity.H>
#include <AMReX_Utility.H>
#include <AMReX_VisMF.H>

namespace atmsim_checkpoint {

inline bool
path_present_on_io (const std::string& path)
{
    int exists = 0;
    if (amrex::ParallelDescriptor::IOProcessor()) { exists = amrex::FileExists(path) ? 1 : 0; }
    amrex::ParallelDescriptor::Bcast(&exists, 1, amrex::ParallelDescriptor::IOProcessorNumber());
    return exists != 0;
}

inline amrex::Periodicity
geom_periodicity (const amrex::Geometry& geom)
{
    const amrex::Box& dom = geom.Domain();
    return amrex::Periodicity(amrex::IntVect(AMREX_D_DECL(geom.isPeriodic(0) ? dom.length(0) : 0,
                                                          geom.isPeriodic(1) ? dom.length(1) : 0,
                                                          0)));
}

inline void
complete_ghost_layers (amrex::MultiFab& dst, int dcomp, int ncomp,
                    const amrex::IntVect& filled_ghost_width, const amrex::IntVect& ng_dst,
                    const amrex::Periodicity& period)
{
    if (filled_ghost_width.allGE(ng_dst)) { return; }

    for (amrex::MFIter mfi(dst); mfi.isValid(); ++mfi) {
        const amrex::Box& vbx = mfi.validbox();
        const amrex::Box  gbx = amrex::grow(vbx, ng_dst);
        const amrex::Box  fbx = amrex::grow(vbx, filled_ghost_width);
        const amrex::Dim3 flo = amrex::lbound(fbx);
        const amrex::Dim3 fhi = amrex::ubound(fbx);
        const amrex::Array4<amrex::Real>& a = dst.array(mfi);
        amrex::ParallelFor(gbx, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            const int ii = amrex::Clamp(i, flo.x, fhi.x);
            const int jj = amrex::Clamp(j, flo.y, fhi.y);
            const int kk = amrex::Clamp(k, flo.z, fhi.z);
            if (ii != i || jj != j || kk != k) {
                a(i,j,k,dcomp+n) = a(ii,jj,kk,dcomp+n);
            }
        });
    }

    dst.FillBoundary(dcomp, ncomp, ng_dst, period);
}

inline void
load_field_multifab (amrex::MultiFab& dst,
                          const std::string& mf_name,
                          int scomp, int dcomp, int ncomp,
                          const amrex::IntVect& target_ghosts,
                          bool src_ghost_flag,
                          const amrex::Periodicity& period)
{
    amrex::MultiFab src;
    amrex::VisMF::Read(src, mf_name);

    const amrex::IntVect ng_dst = amrex::min(target_ghosts, dst.nGrowVect());

    if (src.boxArray() == dst.boxArray())
    {
        const amrex::IntVect copy_ghost_width = src_ghost_flag ? amrex::min(ng_dst, src.nGrowVect())
                                                  : amrex::IntVect(0);

        if (src.DistributionMap() == dst.DistributionMap()) {
            amrex::MultiFab::Copy(dst, src, scomp, dcomp, ncomp, copy_ghost_width);
        } else {
            amrex::MultiFab aligned(src.boxArray(), dst.DistributionMap(), src.nComp(), src.nGrowVect());
            aligned.Redistribute(src, 0, 0, src.nComp(), src.nGrowVect());
            amrex::MultiFab::Copy(dst, aligned, scomp, dcomp, ncomp, copy_ghost_width);
        }
        if (src_ghost_flag) { complete_ghost_layers(dst, dcomp, ncomp, copy_ghost_width, ng_dst, period); }
        return;
    }

    if (src_ghost_flag) {
        const amrex::IntVect ng_src = amrex::min(ng_dst, src.nGrowVect());
        dst.ParallelCopy(src, scomp, dcomp, ncomp, ng_src,            ng_dst, period);
        dst.ParallelCopy(src, scomp, dcomp, ncomp, amrex::IntVect(0), ng_dst, period);
        complete_ghost_layers(dst, dcomp, ncomp, ng_src, ng_dst, period);
    } else {
        dst.ParallelCopy(src, scomp, dcomp, ncomp, amrex::IntVect(0), ng_dst, period);
    }
}

inline void
load_checkpoint_imultifab (amrex::iMultiFab& dst,
                           const amrex::BoxArray& ba,
                           const amrex::DistributionMapping& dm,
                           const std::string& mf_name,
                           const amrex::Periodicity& period)
{
    amrex::MultiFab tmp(ba, dm, 1, 0);
    load_field_multifab(tmp, mf_name, 0, 0, 1, amrex::IntVect(0), false, period);
    dst = amrex::cast<amrex::iMultiFab>(tmp);
}

}

#endif
