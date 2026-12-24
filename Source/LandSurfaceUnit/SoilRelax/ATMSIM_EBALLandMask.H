#ifndef ATMSIM_EBAL_LAND_MASK_H_
#define ATMSIM_EBAL_LAND_MASK_H_

#include <string>

#include <AMReX.H>
#include <AMReX_Array4.H>
#include <AMReX_FabArrayBase.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_MFIter.H>
#include <AMReX_iMultiFab.H>


struct EBALLandMaskView
{
    bool on = false;
    amrex::Array4<const int> arr;

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    bool water (int i, int j) const noexcept { return on && arr(i, j, 0) == 0; }
};

inline void
ebal_assert_surface_mask_layout (const amrex::iMultiFab* mask, const amrex::FabArrayBase& field,
                             const char* who)
{
    if (mask == nullptr) { return; }
    if (mask->boxArray() != field.boxArray() || mask->DistributionMap() != field.DistributionMap()) {
        amrex::Abort(std::string(who) + ": the land mask is not on the level's 2D grids");
    }
}

[[nodiscard]] inline EBALLandMaskView
ebal_surface_mask_view (const amrex::iMultiFab* mask, const amrex::MFIter& mfi)
{
    EBALLandMaskView v;
    v.on = (mask != nullptr);
    if (v.on) { v.arr = mask->const_array(mfi); }
    return v;
}

[[nodiscard]] inline bool
ebal_surface_mask_has_water (const amrex::iMultiFab* mask)
{
    return mask != nullptr && mask->min(0) == 0;
}

#endif
