#ifndef ATMSIM_EARTH_RELATIVE_WIND_H_
#define ATMSIM_EARTH_RELATIVE_WIND_H_

#include <AMReX_Array.H>
#include <AMReX_Array4.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include "AtmSim_NumConst.H"

#include <cmath>

namespace atmsim_earth_wind {

struct GridRotation {
    amrex::Real cos_angle;
    amrex::Real sin_angle;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void rotate_to_earth (amrex::Real u, amrex::Real v,
                    amrex::Real grid_angle_cos, amrex::Real rot_sin_mf,
                    amrex::Real& east_wind, amrex::Real& north_wind) noexcept
{
    east_wind  = u * grid_angle_cos - v * rot_sin_mf;
    north_wind = u * rot_sin_mf + v * grid_angle_cos;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::GpuArray<amrex::Real,2> rotate_to_grid (amrex::Real east_wind, amrex::Real north_wind,
                                               amrex::Real grid_angle_cos, amrex::Real rot_sin_mf) noexcept
{
    return { east_wind * grid_angle_cos + north_wind * rot_sin_mf,
            -east_wind * rot_sin_mf + north_wind * grid_angle_cos};
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real planar_wind_speed (amrex::Real east_wind, amrex::Real north_wind) noexcept
{
    return std::sqrt(east_wind * east_wind + north_wind * north_wind);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real wind_from_direction (amrex::Real east_wind, amrex::Real north_wind,
                                      amrex::Real no_data_value) noexcept
{
    if (planar_wind_speed(east_wind, north_wind) <= amrex::Real(1.0e-12)) {
        return no_data_value;
    }
    amrex::Real direction = amrex::Real(270.0)
        - std::atan2(north_wind, east_wind) * amrex::Real(180.0) / PI;
    while (direction < amrex::Real(0.0)) {
        direction += amrex::Real(360.0);
    }
    while (direction >= amrex::Real(360.0)) {
        direction -= amrex::Real(360.0);
    }
    return direction;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
GridRotation rotation_angles_at (const amrex::Array4<const amrex::Real>& ll, int ilo, int ihi,
                                 int i, int j) noexcept
{
    const int im = (i - 1 > ilo) ? i - 1 : ilo;
    const int ip = (i + 1 < ihi) ? i + 1 : ihi;
    const amrex::Real inv_stencil_len = (ip > im) ? amrex::Real(1.0) / amrex::Real(ip - im)
                                         : amrex::Real(0.0);

    amrex::Real lon_span = ll(ip,j,0,1) - ll(im,j,0,1);
    if (lon_span >  amrex::Real(180.0)) { lon_span -= amrex::Real(360.0); }
    if (lon_span < -amrex::Real(180.0)) { lon_span += amrex::Real(360.0); }
    const amrex::Real lat   = ll(i,j,0,0);
    const amrex::Real v_drift = (ll(ip,j,0,0) - ll(im,j,0,0)) * inv_stencil_len;
    const amrex::Real u_drift  = lon_span * inv_stencil_len * std::cos(lat * PI / amrex::Real(180.0));
    const amrex::Real norm  = std::sqrt(u_drift*u_drift + v_drift*v_drift);

    GridRotation rot;
    if (norm > amrex::Real(0.0)) {
        rot.cos_angle = u_drift / norm;
        rot.sin_angle = v_drift / norm;
    } else {
        rot.cos_angle = amrex::Real(1.0);
        rot.sin_angle = amrex::Real(0.0);
    }
    return rot;
}

}

#endif
