#ifndef ATMSIM_HOST_FAB_ACCESSOR_H
#define ATMSIM_HOST_FAB_ACCESSOR_H

#include <AMReX_MultiFab.H>
#include <AMReX_FArrayBox.H>
#include <AMReX_Gpu.H>

struct AtmSimHostFabAccessor
{
#ifdef AMREX_USE_GPU
    amrex::FArrayBox fab;

    explicit AtmSimHostFabAccessor (const amrex::FArrayBox& origin_fab)
        : fab(origin_fab.box(), origin_fab.nComp(), amrex::The_Pinned_Arena())
    {
        amrex::Gpu::dtoh_memcpy_async(fab.dataPtr(), origin_fab.dataPtr(),
                                      origin_fab.size() * sizeof(amrex::Real));
        amrex::Gpu::streamSynchronize();
    }

    [[nodiscard]] amrex::Array4<const amrex::Real> array () const
    {
        return fab.const_array();
    }
#else
    const amrex::FArrayBox* origin_fab;

    explicit AtmSimHostFabAccessor (const amrex::FArrayBox& d) : origin_fab(&d) {}

    [[nodiscard]] amrex::Array4<const amrex::Real> array () const
    {
        return origin_fab->const_array();
    }
#endif
};

#endif
