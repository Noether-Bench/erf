#ifndef ATMSIM_SURFACE_ORIGIN_H_
#define ATMSIM_SURFACE_ORIGIN_H_

#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

namespace surface_origin
{

enum class SurfaceOrigin : int
{
    Missing              = 0,
    LandNoFlux     = 1,
    LandModelFlux              = 2,
    LandFluxFallback = 3,
    SeaPoint      = 4,
    User_spec               = 5,
    SEA_FLUX                 = 6
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int
to_int (SurfaceOrigin source) noexcept
{
    return static_cast<int>(source);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
origin_to_real (SurfaceOrigin source) noexcept
{
    return static_cast<amrex::Real>(to_int(source));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SurfaceOrigin
tag_scalar_origin (bool uses_custom_flux,
                        bool uses_rico_flux,
                        bool on_land,
                        bool has_land_model_flux,
                        bool land_flux_usable) noexcept
{
    if (on_land && has_land_model_flux && land_flux_usable) {
        return SurfaceOrigin::LandModelFlux;
    }
    if (uses_custom_flux) {
        return SurfaceOrigin::User_spec;
    }
    if (uses_rico_flux) {
        return SurfaceOrigin::SEA_FLUX;
    }
    if (on_land && has_land_model_flux && !land_flux_usable) {
        return SurfaceOrigin::LandFluxFallback;
    }
    if (on_land) {
        return SurfaceOrigin::LandNoFlux;
    }
    return SurfaceOrigin::SeaPoint;
}

inline const char*
origin_label (SurfaceOrigin source) noexcept
{
    switch (source) {
    case SurfaceOrigin::Missing:              return "missing";
    case SurfaceOrigin::LandNoFlux:     return "surface_layer_land";
    case SurfaceOrigin::LandModelFlux:              return "lsm_land";
    case SurfaceOrigin::LandFluxFallback: return "surface_layer_fallback";
    case SurfaceOrigin::SeaPoint:      return "surface_layer_sea";
    case SurfaceOrigin::User_spec:               return "user_spec";
    case SurfaceOrigin::SEA_FLUX:                 return "sea_flux";
    }
    return "unknown";
}

}

#endif
