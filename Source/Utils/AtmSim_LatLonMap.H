#ifndef ATMSIM_GEOGRIDMAP_H_
#define ATMSIM_GEOGRIDMAP_H_

#include <AMReX_Array.H>
#include <AMReX_Array4.H>
#include <AMReX_Box.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>


inline bool
invert_geo_offset (amrex::Real lat_offset, amrex::Real lon_span,
                      amrex::Real lat_slope_i, amrex::Real lon_slope_i,
                      amrex::Real lat_slope_j, amrex::Real lon_slope_j,
                      amrex::Real& di, amrex::Real& dj)
{
    const amrex::Real scale = std::max(std::max(std::abs(lat_slope_i), std::abs(lon_slope_i)),
                                       std::max(std::abs(lat_slope_j), std::abs(lon_slope_j)));
    const amrex::Real det = lat_slope_i*lon_slope_j - lat_slope_j*lon_slope_i;
    const amrex::Real rel = std::max(amrex::Real(1.0e-12),
                                     amrex::Real(64) * std::numeric_limits<amrex::Real>::epsilon());
    if (scale <= amrex::Real(0.0) || std::abs(det) <= rel*scale*scale) {
        return false;
    }
    di = ( lat_offset*lon_slope_j - lon_span*lat_slope_j) / det;
    dj = (-lat_offset*lon_slope_i + lon_span*lat_slope_i) / det;
    return true;
}

template <typename T>
inline T
wrap_degree_diff (T lon_span)
{
    if (lon_span >  T(180.0)) { return lon_span - T(360.0); }
    if (lon_span < -T(180.0)) { return lon_span + T(360.0); }
    return lon_span;
}

struct GeoLocation
{
    amrex::Real x = amrex::Real(0.0);
    amrex::Real y = amrex::Real(0.0);

    amrex::Real lat = amrex::Real(0.0);
    amrex::Real lon = amrex::Real(0.0);

    amrex::Real grid_lat = amrex::Real(0.0);
    amrex::Real grid_lon = amrex::Real(0.0);

    amrex::Real grid_angle_cos = amrex::Real(1.0);
    amrex::Real rot_sin_mf = amrex::Real(0.0);
};

enum class GeoLookupStatus {
    Ok,
    Degenerate,
    FarFromGrid
};

void grid_angle_from_geo (const amrex::Array4<const amrex::Real>& ll,
                                const amrex::Box& dom, int i, int j,
                                amrex::Real& grid_angle_cos, amrex::Real& rot_sin_mf);

GeoLookupStatus locate_geo_on_grid (const amrex::Array4<const amrex::Real>& ll,
                                    const amrex::Box& dom,
                                    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& problo,
                                    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& dx,
                                    amrex::Real target_lat, amrex::Real target_lon,
                                    GeoLocation& loc);

void fill_grid_angles (amrex::MultiFab& grid_angle_cos, amrex::MultiFab& rot_sin_mf,
                         const amrex::MultiFab& lat, const amrex::MultiFab& lon,
                         const amrex::Geometry& geom);

void pack_geo (amrex::MultiFab& geo_position, const amrex::MultiFab& lat, const amrex::MultiFab& lon);

class GeoGridMap
{
public:
    GeoGridMap (const amrex::MultiFab& lat, const amrex::MultiFab& lon,
               const amrex::BoxArray& ba2d, const amrex::DistributionMapping& dm,
               const amrex::Geometry& geom0);

    GeoLookupStatus locate (amrex::Real target_lat, amrex::Real target_lon, GeoLocation& loc) const;

    GeoLocation locate_or_fail (amrex::Real target_lat, amrex::Real target_lon,
                                    const std::string& what) const;

    void angle_at (amrex::Real x, amrex::Real y,
                      amrex::Real& grid_angle_cos, amrex::Real& rot_sin_mf) const;

private:
    amrex::MultiFab m_geo;
    amrex::Box m_domain_box;
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> m_lower_corner;
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> m_grid_spacing;
};

#endif
