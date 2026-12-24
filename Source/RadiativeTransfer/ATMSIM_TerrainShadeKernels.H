#ifndef ATMSIM_TOPOGRAPHIC_SHADING_KERNELS_H_
#define ATMSIM_TOPOGRAPHIC_SHADING_KERNELS_H_

#include <AMReX_Array4.H>
#include <AMReX_GpuQualifiers.H>
#include <AtmSim_Constants.H>
#include <cmath>
#include <limits>

namespace atmsim_topography {
using amrex::Real;

struct Sun { Real x, y, z; };

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Sun solar_direction_vector (double frac_day, double solar_declination_angle, Real north_deg, Real site_longitude_deg)
{
    const double lat = double(north_deg) * double(PI) / 180.0;
    const double h = 2.0 * double(PI) * (frac_day - std::floor(frac_day))
                   + double(site_longitude_deg) * double(PI) / 180.0 - double(PI);
    return {Real(-std::cos(solar_declination_angle) * std::sin(h)),
            Real(std::cos(lat)*std::sin(solar_declination_angle) - std::sin(lat)*std::cos(solar_declination_angle)*std::cos(h)),
            Real(std::sin(lat)*std::sin(solar_declination_angle) + std::cos(lat)*std::cos(solar_declination_angle)*std::cos(h))};
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real tilted_solar_cosine (Real hx, Real hy, Sun s)
{
    return amrex::max(Real(0), (s.z - hx*s.x - hy*s.y) / std::sqrt(Real(1) + hx*hx + hy*hy));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int wrap (int i, int lo, int n) { return lo + ((i-lo) % n + n) % n; }

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool occluded_by_terrain (int i, int j, const amrex::Array4<const Real>& terrain,
               int ilo, int ihi, int jlo, int jhi, bool periodic_x, bool cyclic_y,
               Real dx, Real dy, Sun s, Real march_distance)
{
    const Real horizontal = std::sqrt(s.x*s.x + s.y*s.y);
    constexpr Real machine_epsilon = std::numeric_limits<Real>::epsilon();
    if (s.z <= Real(1.e-4) || horizontal <= std::sqrt(machine_epsilon)) { return false; }
    constexpr Real solar_dir_tol = Real(8)*machine_epsilon;
    const Real di = std::abs(s.x) < solar_dir_tol*horizontal ? Real(0) : s.x / (horizontal * dx);
    const Real dj = std::abs(s.y) < solar_dir_tol*horizontal ? Real(0) : s.y / (horizontal * dy);
    const Real ds = Real(1) / amrex::max(std::abs(di), std::abs(dj));
    const Real z = terrain(i,j,0,0);
    for (Real r = ds; r <= march_distance; r += ds) {
        const Real x = Real(i) + r*di, y = Real(j) + r*dj;
        if ((!periodic_x && (x < ilo || x > ihi)) ||
            (!cyclic_y && (y < jlo || y > jhi))) { break; }
        int ix = int(std::floor(x)), jy = int(std::floor(y));
        const Real wx = x-Real(ix), wy = y-Real(jy);
        int ip = ix+1, jp = jy+1;
        if (periodic_x) { ix = wrap(ix,ilo,ihi-ilo+1); ip = wrap(ip,ilo,ihi-ilo+1); }
        else { ip = amrex::min(ip,ihi); }
        if (cyclic_y) { jy = wrap(jy,jlo,jhi-jlo+1); jp = wrap(jp,jlo,jhi-jlo+1); }
        else { jp = amrex::min(jp,jhi); }
        AMREX_ASSERT(terrain.contains(ix,jy,0) && terrain.contains(ip,jp,0));
        const Real h = (Real(1)-wy)*((Real(1)-wx)*terrain(ix,jy,0,0) + wx*terrain(ip,jy,0,0))
                     + wy*((Real(1)-wx)*terrain(ix,jp,0,0) + wx*terrain(ip,jp,0,0));
        const Real beam_altitude = z + r*s.z/horizontal;
        const Real abs_height_bound = amrex::max(Real(1),
            amrex::max(std::abs(z), amrex::max(std::abs(h), std::abs(beam_altitude))));
        const Real height_slack = Real(8)*machine_epsilon*abs_height_bound;
        if (h > beam_altitude + height_slack) { return true; }
    }
    return false;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool occluded_by_buildings (int i, int j, const amrex::Array4<const Real>& terrain,
                             const amrex::Array4<const Real>& bldg_height, int building_height_comp,
                             int ilo, int ihi, int jlo, int jhi, bool periodic_x, bool cyclic_y,
                             Real dx, Real dy, Sun s, Real march_distance)
{
    const Real horizontal = std::sqrt(s.x*s.x + s.y*s.y);
    constexpr Real machine_epsilon = std::numeric_limits<Real>::epsilon();
    if (s.z <= Real(1.e-4) || horizontal <= std::sqrt(machine_epsilon)) { return false; }
    constexpr Real solar_dir_tol = Real(8)*machine_epsilon;
    const Real di = std::abs(s.x) < solar_dir_tol*horizontal ? Real(0) : s.x / (horizontal * dx);
    const Real dj = std::abs(s.y) < solar_dir_tol*horizontal ? Real(0) : s.y / (horizontal * dy);
    const Real ds = Real(1) / amrex::max(std::abs(di), std::abs(dj));
    const Real z = terrain(i,j,0,0);
    for (Real r = ds; r <= march_distance; r += ds) {
        const Real x = Real(i) + r*di, y = Real(j) + r*dj;
        if ((!periodic_x && (x < ilo || x > ihi)) ||
            (!cyclic_y && (y < jlo || y > jhi))) { break; }
        int ix = int(std::floor(x)), jy = int(std::floor(y));
        const Real wx = x-Real(ix), wy = y-Real(jy);
        int ip = ix+1, jp = jy+1;
        if (periodic_x) { ix = wrap(ix,ilo,ihi-ilo+1); ip = wrap(ip,ilo,ihi-ilo+1); }
        else { ip = amrex::min(ip,ihi); }
        if (cyclic_y) { jy = wrap(jy,jlo,jhi-jlo+1); jp = wrap(jp,jlo,jhi-jlo+1); }
        else { jp = amrex::min(jp,jhi); }
        AMREX_ASSERT(terrain.contains(ix,jy,0) && terrain.contains(ip,jp,0));
        const Real bh = (Real(1)-wy)*((Real(1)-wx)*bldg_height(ix,jy,0,building_height_comp) +
                                       wx*bldg_height(ip,jy,0,building_height_comp)) +
                        wy *((Real(1)-wx)*bldg_height(ix,jp,0,building_height_comp) +
                              wx*bldg_height(ip,jp,0,building_height_comp));
        if (bh <= Real(0)) { continue; }
        const Real h = (Real(1)-wy)*((Real(1)-wx)*terrain(ix,jy,0,0) + wx*terrain(ip,jy,0,0)) +
                       wy *((Real(1)-wx)*terrain(ix,jp,0,0) + wx*terrain(ip,jp,0,0)) + bh;
        const Real beam_altitude = z + r*s.z/horizontal;
        const Real abs_height_bound = amrex::max(Real(1),
            amrex::max(std::abs(z), amrex::max(std::abs(h), std::abs(beam_altitude))));
        if (h > beam_altitude + Real(8)*machine_epsilon*abs_height_bound) { return true; }
    }
    return false;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real scaled_shortwave_flux (Real direct, Real face_diffuse_flux, Real factor)
{
    return face_diffuse_flux + direct*factor;
}
}
#endif
