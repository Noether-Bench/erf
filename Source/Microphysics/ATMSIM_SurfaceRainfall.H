#ifndef ATMSIM_SFC_PRECIP_H_
#define ATMSIM_SFC_PRECIP_H_

#include <AMReX_GpuQualifiers.H>
#include <AMReX_MultiFab.H>
#include <AMReX_MFIter.H>
#include <AMReX_REAL.H>


struct SfcPrecipAccumField
{
    const amrex::MultiFab* accum = nullptr;
    amrex::Real scale_to_kg_m2 = amrex::Real(1.0);
};

struct SfcPrecipAccumFields
{
    SfcPrecipAccumField total{};
    SfcPrecipAccumField rainfall_src{};
    SfcPrecipAccumField snowfall_src{};
    SfcPrecipAccumField soft_ice{};
    SfcPrecipAccumField hard_ice{};
    bool rest_ice_flag = false;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool sfc_precip_has_source (const SfcPrecipAccumField& src) noexcept
{
    return src.accum != nullptr;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool sfc_precip_has_total_source (const SfcPrecipAccumFields& src) noexcept
{
    return sfc_precip_has_source(src.total);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool sfc_precip_has_explicit_rain_source (const SfcPrecipAccumFields& src) noexcept
{
    return sfc_precip_has_source(src.rainfall_src);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool sfc_precip_has_any_source (const SfcPrecipAccumFields& src) noexcept
{
    return sfc_precip_has_source(src.total)
        || sfc_precip_has_source(src.rainfall_src)
        || sfc_precip_has_source(src.snowfall_src)
        || sfc_precip_has_source(src.soft_ice)
        || sfc_precip_has_source(src.hard_ice);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool sfc_precip_has_any_frozen_source (const SfcPrecipAccumFields& src) noexcept
{
    return sfc_precip_has_any_source(src);
}

enum class SfcPrecipPhase { Total, Aqueous, IcePrecip };

inline void sfc_precip_fill_k0 (amrex::MultiFab& surf_precip_accum,
                                    const SfcPrecipAccumFields& sources,
                                    int klo, SfcPrecipPhase phase, bool frozen_to_slot1)
{
    using namespace amrex;
    AMREX_ALWAYS_ASSERT(surf_precip_accum.nComp() >= (frozen_to_slot1 ? 2 : 1));
    surf_precip_accum.setVal(Real(0.0));
    if (!sfc_precip_has_any_source(sources)) { return; }

    const bool has_total_precip   = sfc_precip_has_source(sources.total);
    const bool has_liquid    = sfc_precip_has_source(sources.rainfall_src);
    const bool has_crystal    = sfc_precip_has_source(sources.snowfall_src);
    const bool has_soft_ice = sfc_precip_has_source(sources.soft_ice);
    const bool has_hard_ice    = sfc_precip_has_source(sources.hard_ice);
    const Real scale_total   = sources.total.scale_to_kg_m2;
    const Real scale_liquid    = sources.rainfall_src.scale_to_kg_m2;
    const Real scale_crystal    = sources.snowfall_src.scale_to_kg_m2;
    const Real scale_soft_ice = sources.soft_ice.scale_to_kg_m2;
    const Real scale_hard_ice    = sources.hard_ice.scale_to_kg_m2;
    const bool rest_all_ice = sources.rest_ice_flag && has_total_precip;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!rest_all_ice || has_liquid,
        "sfc_precip_fill_k0: rest_ice_flag needs a rainfall_src accumulator");

    auto covers_klo = [klo] (const SfcPrecipAccumField& src, int n) {
        if (!sfc_precip_has_source(src)) { return true; }
        const Box& b = src.accum->boxArray()[n];
        return b.smallEnd(2) <= klo && klo <= b.bigEnd(2);
    };

    for (MFIter mfi(surf_precip_accum, false); mfi.isValid(); ++mfi) {
        const int n = mfi.index();
        if (!(covers_klo(sources.total, n) && covers_klo(sources.rainfall_src, n) &&
              covers_klo(sources.snowfall_src, n) && covers_klo(sources.soft_ice, n) &&
              covers_klo(sources.hard_ice, n))) { continue; }
        Array4<Real> a = surf_precip_accum.array(mfi);
        Array4<const Real> total   = has_total_precip   ? sources.total.accum->const_array(mfi)   : Array4<const Real>{};
        Array4<const Real> rainfall_src    = has_liquid    ? sources.rainfall_src.accum->const_array(mfi)    : Array4<const Real>{};
        Array4<const Real> snowfall_src    = has_crystal    ? sources.snowfall_src.accum->const_array(mfi)    : Array4<const Real>{};
        Array4<const Real> soft_ice = has_soft_ice ? sources.soft_ice.accum->const_array(mfi) : Array4<const Real>{};
        Array4<const Real> hard_ice    = has_hard_ice    ? sources.hard_ice.accum->const_array(mfi)    : Array4<const Real>{};
        ParallelFor(mfi.tilebox(), [=] AMREX_GPU_DEVICE (const IntVect& iv) noexcept
        {
            const int i = iv[0], j = iv[1];
            Real solid_precip = Real(0.0);
            if (phase != SfcPrecipPhase::Total || frozen_to_slot1) {
                if (rest_all_ice) {
                    solid_precip = total(i, j, klo) * scale_total - rainfall_src(i, j, klo) * scale_liquid;
                } else {
                    if (has_crystal)    { solid_precip += snowfall_src(i, j, klo)    * scale_crystal; }
                    if (has_soft_ice) { solid_precip += soft_ice(i, j, klo) * scale_soft_ice; }
                    if (has_hard_ice)    { solid_precip += hard_ice(i, j, klo)    * scale_hard_ice; }
                }
            }
            Real v;
            if (phase == SfcPrecipPhase::IcePrecip) {
                v = solid_precip;
            } else if (phase == SfcPrecipPhase::Aqueous) {
                if (rest_all_ice) {
                    v = rainfall_src(i, j, klo) * scale_liquid;
                } else if (has_total_precip) {
                    v = total(i, j, klo) * scale_total - solid_precip;
                } else {
                    v = has_liquid ? rainfall_src(i, j, klo) * scale_liquid : Real(0.0);
                }
            } else if (has_total_precip) {
                v = total(i, j, klo) * scale_total;
            } else {
                v = Real(0.0);
                if (has_liquid)    { v += rainfall_src(i, j, klo)    * scale_liquid; }
                if (has_crystal)    { v += snowfall_src(i, j, klo)    * scale_crystal; }
                if (has_soft_ice) { v += soft_ice(i, j, klo) * scale_soft_ice; }
                if (has_hard_ice)    { v += hard_ice(i, j, klo)    * scale_hard_ice; }
            }
            a(i, j, 0, 0) = v;
            if (frozen_to_slot1) { a(i, j, 0, 1) = solid_precip; }
        });
    }
}

inline void sfc_precip_accum_k0 (amrex::MultiFab& surf_precip_accum,
                                     const SfcPrecipAccumFields& sources,
                                     int klo,
                                     SfcPrecipPhase phase = SfcPrecipPhase::Total)
{
    sfc_precip_fill_k0(surf_precip_accum, sources, klo, phase, false);
}

inline void sfc_precip_liquid_frozen_accum_k0 (amrex::MultiFab& surf_precip_accum,
                                                   const SfcPrecipAccumFields& sources,
                                                   int klo)
{
    sfc_precip_fill_k0(surf_precip_accum, sources, klo, SfcPrecipPhase::Aqueous, true);
}

#endif
