#ifndef ATMSIM_IBEBAL_SOLAR_H
#define ATMSIM_IBEBAL_SOLAR_H

#include <AMReX_REAL.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Algorithm.H>
#include <AMReX_Array4.H>
#include <limits>
#include <AtmSim_NumConst.H>
#include <cmath>

namespace ibebal {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real orbit_day_angle (amrex::Real start_year_day)
{
    return 2.0 * PI * (start_year_day - 1.0) / 365.0;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real calendar_day_at (amrex::Real start_day_of_year, amrex::Real t_utc_secs)
{
    return start_day_of_year + std::floor(t_utc_secs / 86400.0);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real calc_solar_decl (amrex::Real start_year_day)
{
    const amrex::Real gamma = orbit_day_angle(start_year_day);
    return 0.006918
        - 0.399912 * std::cos(gamma) + 0.070257 * std::sin(gamma)
        - 0.006758 * std::cos(2.0 * gamma) + 0.000907 * std::sin(2.0 * gamma)
        - 0.002697 * std::cos(3.0 * gamma) + 0.00148 * std::sin(3.0 * gamma);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real solar_time_offset (amrex::Real start_year_day)
{
    const amrex::Real gamma = orbit_day_angle(start_year_day);
    return 229.18 * (0.000075 + 0.001868 * std::cos(gamma) - 0.032077 * std::sin(gamma)
                     - 0.014615 * std::cos(2.0 * gamma) - 0.040849 * std::sin(2.0 * gamma));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real calc_hour_angle (amrex::Real utc_time_seconds, amrex::Real site_east_deg, amrex::Real start_year_day)
{
    amrex::Real utc_hours = std::fmod(utc_time_seconds / 3600.0, 24.0);
    if (utc_hours < 0.0) { utc_hours += 24.0; }
    const amrex::Real solar_hours = utc_hours + site_east_deg / 15.0 + solar_time_offset(start_year_day) / 60.0;
    return 15.0 * (solar_hours - 12.0) * PI / 180.0;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real day_fraction_hour_angle (double frac_day, amrex::Real site_longitude_angle)
{
    const double two_pi = 2.0 * double(PI);
    double h = two_pi * (frac_day - std::floor(frac_day)) + double(site_longitude_angle) - double(PI);
    h = std::fmod(h + double(PI), two_pi);
    if (h < 0.0) { h += two_pi; }
    return static_cast<amrex::Real>(h - double(PI));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void site_sun_vector (amrex::Real site_latitude_deg, amrex::Real site_east_deg,
                         amrex::Real decl, amrex::Real base_hour_angle,
                         amrex::Real& sx, amrex::Real& sy, amrex::Real& sz)
{
    const amrex::Real lat = site_latitude_deg * PI / amrex::Real(180.0);
    const amrex::Real ha  = base_hour_angle + site_east_deg * PI / amrex::Real(180.0);
    const amrex::Real sun_sin_lat = std::sin(lat), latitude_cosine = std::cos(lat);
    const amrex::Real sin_declination = std::sin(decl), cos_declination = std::cos(decl);
    sx = -cos_declination * std::sin(ha);
    sy = latitude_cosine * sin_declination - sun_sin_lat * cos_declination * std::cos(ha);
    sz = sun_sin_lat * sin_declination + latitude_cosine * cos_declination * std::cos(ha);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real sun_angle_from_vertical (amrex::Real site_latitude_deg, amrex::Real decl, amrex::Real sun_hour_angle)
{
    const amrex::Real lat = site_latitude_deg * PI / 180.0;
    amrex::Real cz = std::sin(lat) * std::sin(decl) + std::cos(lat) * std::cos(decl) * std::cos(sun_hour_angle);
    if (cz < -1.0) { cz = -1.0; }
    if (cz >  1.0) { cz =  1.0; }
    return std::acos(cz);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real sun_bearing_angle (amrex::Real site_latitude_deg, amrex::Real decl,
                           amrex::Real sun_hour_angle, amrex::Real zenith_angle)
{
    const amrex::Real lat = site_latitude_deg * PI / 180.0;
    const amrex::Real sz = std::sin(zenith_angle);
    const amrex::Real cz = std::cos(zenith_angle);
    if (sz < 1.0e-6) { return 0.0; }
    const amrex::Real latitude_cosine = std::cos(lat);
    if (std::abs(latitude_cosine) < 1.0e-6) { return 0.0; }
    const amrex::Real sin_bearing = -std::sin(sun_hour_angle) * std::cos(decl) / sz;
    const amrex::Real cos_bearing = (std::sin(decl) - cz * std::sin(lat)) / (sz * latitude_cosine);
    amrex::Real az = std::atan2(sin_bearing, cos_bearing);
    if (az < 0.0) { az += 2.0 * PI; }
    return az;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real earth_sun_irradiance_scale (amrex::Real start_year_day)
{
    const amrex::Real G = orbit_day_angle(start_year_day);
    return 1.000110 + 0.034221 * std::cos(G) + 0.001280 * std::sin(G)
         + 0.000719 * std::cos(2.0 * G) + 0.000077 * std::sin(2.0 * G);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void sun_unit_vector (amrex::Real zenith_angle, amrex::Real sun_bearing,
                 amrex::Real& sx, amrex::Real& sy, amrex::Real& sz)
{
    const amrex::Real s = std::sin(zenith_angle);
    sx = s * std::sin(sun_bearing);
    sy = s * std::cos(sun_bearing);
    sz = std::cos(zenith_angle);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real clear_sky_direct_normal (amrex::Real sun_incidence_cos, amrex::Real S0, amrex::Real tau,
                           amrex::Real irradiance_scale)
{
    if (sun_incidence_cos <= 1.0e-3) return 0.0;
    return S0 * irradiance_scale * std::pow(tau, 1.0 / sun_incidence_cos);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real clear_sky_horizontal_diffuse (amrex::Real sun_incidence_cos, amrex::Real S0, amrex::Real tau,
                                 amrex::Real irradiance_scale, amrex::Real k_d)
{
    if (sun_incidence_cos <= 1.0e-3) return 0.0;
    const amrex::Real tr = std::pow(tau, 1.0 / sun_incidence_cos);
    return k_d * S0 * irradiance_scale * sun_incidence_cos * (1.0 - tr);
}

struct ShadowColumnMap
{
    amrex::Array4<const int> top;
    amrex::Array4<const amrex::Real> heights;
    int  ilo = 0, jlo = 0;
    int  nx = 0, ny = 0;
    bool wrap_x_on = false, wrap_y_on = false;
    amrex::Real x_lo = 0.0, origin_y = 0.0;
    amrex::Real dx = 0.0, dy = 0.0, dz = 0.0;
    amrex::Real z_ground_mf = 0.0;
    amrex::Real z_max = 0.0;
    int  max_steps = 0;
    int  half_window_x = 0, search_span_y = 0;

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    bool locate (int& ci, int& cj) const noexcept
    {
        if (ci < top.begin[0] || ci >= top.end[0]) {
            if (!wrap_x_on) { return false; }
            ci = top.begin[0] + ((ci - top.begin[0]) % nx + nx) % nx;
        }
        if (cj < top.begin[1] || cj >= top.end[1]) {
            if (!wrap_y_on) { return false; }
            cj = top.begin[1] + ((cj - top.begin[1]) % ny + ny) % ny;
        }
        return true;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real column_top_height (int ci, int cj) const noexcept
    {
        if (heights) { return heights(ci, cj, top.begin[2], 1); }
        const int kt = top(ci, cj, top.begin[2]);
        return (kt < 0) ? z_ground_mf : z_ground_mf + (kt + 1) * dz;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real column_mid_x (int ci) const noexcept { return x_lo + (static_cast<amrex::Real>(ci - ilo) + amrex::Real(0.5)) * dx; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real column_mid_y (int cj) const noexcept { return origin_y + (static_cast<amrex::Real>(cj - jlo) + amrex::Real(0.5)) * dy; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real ground (int ci, int cj) const noexcept
    {
        return heights ? heights(ci, cj, top.begin[2], 0) : z_ground_mf;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    bool solid (int ci, int cj) const noexcept
    {
        return top(ci, cj, top.begin[2]) >= 0;
    }
};

inline int trace_halo_cells (amrex::Real height, amrex::Real dx, amrex::Real min_sin_floor)
{
    if (height <= 0.0) { return 1; }
    const amrex::Real cz = std::sqrt(amrex::max(amrex::Real(0.0), amrex::Real(1.0) - min_sin_floor * min_sin_floor));
    if (min_sin_floor <= 0.0 || cz <= 0.0) { return std::numeric_limits<int>::max() / 4; }
    const amrex::Real reach = height * cz / min_sin_floor / dx;
    if (reach >= amrex::Real(std::numeric_limits<int>::max() / 8)) { return std::numeric_limits<int>::max() / 4; }
    return amrex::max(1, static_cast<int>(std::ceil(reach)) + 1);
}

inline amrex::Real hemisphere_min_vertical_cos (int az_count, int el_count)
{
    const amrex::Real elev_frac_lower = 0.5 / el_count, elev_frac_upper = (el_count - 0.5) / el_count;
    const amrex::Real roof  = std::sqrt(1.0 - elev_frac_upper);
    const amrex::Real wall  = std::sqrt(elev_frac_lower) * std::sin(PI / az_count);
    return amrex::min(roof, wall);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real hemisphere_sample_weight (int az_count, int el_count) noexcept
{
    const amrex::Real w = 1.0 / static_cast<amrex::Real>(az_count * el_count);
    return w;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool trace_walk_blocked (amrex::Real x0, amrex::Real y0, amrex::Real z0,
                       amrex::Real sx, amrex::Real sy, amrex::Real sz, const ShadowColumnMap& m,
                       bool limit_to_window, int oi, int oj)
{
    if (sz <= 0.0) return true;
    if (z0 >= m.z_max) return false;
    const amrex::Real dx = m.dx, dy = m.dy;
    const amrex::Real eps = 1.0e-6 * amrex::min(dx, dy);
    const amrex::Real t0  = 1.0e-3 * amrex::min(dx, dy);
    amrex::Real x = x0 + t0 * sx, y = y0 + t0 * sy, z = z0 + t0 * sz;
    int ci = m.ilo + static_cast<int>(std::floor((x - m.x_lo) / dx));
    int cj = m.jlo + static_cast<int>(std::floor((y - m.origin_y) / dy));
    const int cell_step_x = (sx > 0.0) ? 1 : ((sx < 0.0) ? -1 : 0);
    const int cell_step_y = (sy > 0.0) ? 1 : ((sy < 0.0) ? -1 : 0);
    const amrex::Real big = 1.0e30;
    const amrex::Real tdx = (cell_step_x != 0) ? dx / std::abs(sx) : big;
    const amrex::Real tdy = (cell_step_y != 0) ? dy / std::abs(sy) : big;
    amrex::Real tmx = big, tmy = big;
    if (cell_step_x > 0)      tmx = ((m.x_lo + (ci - m.ilo + 1) * dx) - x) / sx;
    else if (cell_step_x < 0) tmx = ((m.x_lo + (ci - m.ilo) * dx) - x) / sx;
    if (cell_step_y > 0)      tmy = ((m.origin_y + (cj - m.jlo + 1) * dy) - y) / sy;
    else if (cell_step_y < 0) tmy = ((m.origin_y + (cj - m.jlo) * dy) - y) / sy;
    const amrex::Real t_exit_top = (m.z_max - z) / sz;
    const amrex::Real steps = amrex::min(t_exit_top * (std::abs(sx) / dx + std::abs(sy) / dy), amrex::Real(m.max_steps));
    const int max_iter = static_cast<int>(amrex::min(amrex::Real(1.0e9), steps)) + 8;
    for (int it = 0; it < max_iter; ++it) {
        if (limit_to_window && (std::abs(oi) > m.half_window_x || std::abs(oj) > m.search_span_y)) return false;
        if (!m.locate(ci, cj)) return false;
        if (z + eps < m.column_top_height(ci, cj)) return true;
        amrex::Real t;
        if (tmx < tmy) { t = tmx; tmx += tdx; ci += cell_step_x; oi += cell_step_x; }
        else           { t = tmy; tmy += tdy; cj += cell_step_y; oj += cell_step_y; }
        z = z0 + t0 * sz + t * sz;
        if (z >= m.z_max) return false;
    }
    return false;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool trace_shadowed (amrex::Real x0, amrex::Real y0, amrex::Real z0,
                  amrex::Real sx, amrex::Real sy, amrex::Real sz, const ShadowColumnMap& m)
{
    return trace_walk_blocked(x0, y0, z0, sx, sy, sz, m, false, 0, 0);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool trace_shadowed_near (int ci0, int cj0,
                       amrex::Real sx, amrex::Real sy, amrex::Real sz, const ShadowColumnMap& m,
                       int ref_cell_i, int ref_cell_j)
{
    int ci = ci0, cj = cj0;
    if (!m.locate(ci, cj)) { return false; }
    return trace_walk_blocked(m.column_mid_x(ci0), m.column_mid_y(cj0), m.ground(ci, cj), sx, sy, sz, m,
                            true, ci0 - ref_cell_i, cj0 - ref_cell_j);
}

enum HitTarget : int { HIT_SKY = 0, HIT_GROUND = 1, HIT_SOLID = 2 };

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int trace_landing (amrex::Real x0, amrex::Real y0, amrex::Real z0,
                     amrex::Real sx, amrex::Real sy, amrex::Real sz, const ShadowColumnMap& m,
                     bool& landed, int& li, int& lj)
{
    landed = false; li = 0; lj = 0;
    const amrex::Real dx = m.dx, dy = m.dy;
    const amrex::Real eps = 1.0e-6 * amrex::min(dx, dy);
    if (sz > 0.0 && z0 >= m.z_max) return HIT_SKY;
    const amrex::Real t0 = 1.0e-3 * amrex::min(dx, dy);
    amrex::Real x = x0 + t0 * sx, y = y0 + t0 * sy, z = z0 + t0 * sz;
    int ui = m.ilo + static_cast<int>(std::floor((x - m.x_lo) / dx));
    int uj = m.jlo + static_cast<int>(std::floor((y - m.origin_y) / dy));
    const int cell_step_x = (sx > 0.0) ? 1 : ((sx < 0.0) ? -1 : 0);
    const int cell_step_y = (sy > 0.0) ? 1 : ((sy < 0.0) ? -1 : 0);
    const amrex::Real big = 1.0e30;
    const amrex::Real tdx = (cell_step_x != 0) ? dx / std::abs(sx) : big;
    const amrex::Real tdy = (cell_step_y != 0) ? dy / std::abs(sy) : big;
    amrex::Real tmx = big, tmy = big;
    if (cell_step_x > 0)      tmx = ((m.x_lo + (ui - m.ilo + 1) * dx) - x) / sx;
    else if (cell_step_x < 0) tmx = ((m.x_lo + (ui - m.ilo) * dx) - x) / sx;
    if (cell_step_y > 0)      tmy = ((m.origin_y + (uj - m.jlo + 1) * dy) - y) / sy;
    else if (cell_step_y < 0) tmy = ((m.origin_y + (uj - m.jlo) * dy) - y) / sy;
    if (cell_step_x == 0 && cell_step_y == 0) {
        if (sz > 0.0) return HIT_SKY;
        return HIT_GROUND;
    }
    const bool level = (std::abs(sz) < 1.0e-9);
    const amrex::Real t_exit_top = (sz > 0.0) ? (m.z_max - z) / sz : ((sz < 0.0) ? (z - m.z_ground_mf) / (-sz) : big);
    const amrex::Real rounds = amrex::Real(2 * ((m.top.end[0] - m.top.begin[0]) + (m.top.end[1] - m.top.begin[1])));
    const amrex::Real steps = level ? rounds
                            : amrex::min(t_exit_top * (std::abs(sx) / dx + std::abs(sy) / dy), amrex::Real(m.max_steps));
    const int max_iter = static_cast<int>(amrex::min(amrex::Real(1.0e9), steps)) + 8;
    for (int it = 0; it < max_iter; ++it) {
        int ci = ui, cj = uj;
        if (!m.locate(ci, cj)) return (sz >= 0.0) ? HIT_SKY : HIT_GROUND;
        const amrex::Real top = m.column_top_height(ci, cj);
        const bool solid = m.solid(ci, cj);
        const amrex::Real t_next_crossing = amrex::min(tmx, tmy);
        const amrex::Real z_crossing  = z0 + t0 * sz + t_next_crossing * sz;
        if (sz >= 0.0) {
            if (z + eps < top) return solid ? HIT_SOLID : HIT_GROUND;
        } else {
            if (solid && z + eps < top) return HIT_SOLID;
            if (solid && z_crossing < top - eps) return HIT_SOLID;
            if (z_crossing <= m.ground(ci, cj) + eps) { landed = true; li = ui; lj = uj; return HIT_GROUND; }
        }
        if (tmx < tmy) { tmx += tdx; ui += cell_step_x; }
        else           { tmy += tdy; uj += cell_step_y; }
        z = z_crossing;
        if (sz > 0.0 && z >= m.z_max) return HIT_SKY;
    }
    return (sz >= 0.0) ? HIT_SKY : HIT_GROUND;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int trace_hit (amrex::Real x0, amrex::Real y0, amrex::Real z0,
             amrex::Real sx, amrex::Real sy, amrex::Real sz, const ShadowColumnMap& m)
{
    bool landed = false;
    int li = 0, lj = 0;
    return trace_landing(x0, y0, z0, sx, sy, sz, m, landed, li, lj);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void hemisphere_sample_direction (int dir, int normal_dir_sign, int ia, int ie, int az_count, int el_count,
                           amrex::Real& sx, amrex::Real& sy, amrex::Real& sz)
{
    const amrex::Real u     = (ie + 0.5) / el_count;
    const amrex::Real pottemp = std::asin(std::sqrt(u));
    const amrex::Real phi   = 2.0 * PI * (ia + 0.5) / az_count;
    const amrex::Real cn = std::cos(pottemp), ct = std::sin(pottemp) * std::cos(phi), st = std::sin(pottemp) * std::sin(phi);
    amrex::Real n[3] = {0.0, 0.0, 0.0}, t1[3] = {0.0, 0.0, 0.0}, t2[3] = {0.0, 0.0, 0.0};
    n[dir] = normal_dir_sign;
    if (dir == 0)      { t1[1] = 1.0; t2[2] = 1.0; }
    else if (dir == 1) { t1[0] = 1.0; t2[2] = 1.0; }
    else               { t1[0] = 1.0; t2[1] = 1.0; }
    sx = cn * n[0] + ct * t1[0] + st * t2[0];
    sy = cn * n[1] + ct * t1[1] + st * t2[1];
    sz = cn * n[2] + ct * t1[2] + st * t2[2];
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void hemisphere_sample_direction (amrex::Real nx, amrex::Real ny, amrex::Real nz,
                           int ia, int ie, int az_count, int el_count,
                           amrex::Real& sx, amrex::Real& sy, amrex::Real& sz)
{
    const amrex::Real u = (ie + amrex::Real(0.5)) / el_count;
    const amrex::Real pottemp = std::asin(std::sqrt(u));
    const amrex::Real phi = amrex::Real(2.0) * PI * (ia + amrex::Real(0.5)) / az_count;
    const amrex::Real cn = std::cos(pottemp), ct = std::sin(pottemp) * std::cos(phi);
    const amrex::Real st = std::sin(pottemp) * std::sin(phi);
    amrex::Real t1x, t1y, t1z;
    if (std::abs(nx) < amrex::Real(0.9)) {
        const amrex::Real inv = amrex::Real(1.0) / std::sqrt(amrex::Real(1.0) - nx*nx);
        t1x = (amrex::Real(1.0) - nx*nx) * inv; t1y = -nx*ny*inv; t1z = -nx*nz*inv;
    } else {
        const amrex::Real inv = amrex::Real(1.0) / std::sqrt(amrex::Real(1.0) - ny*ny);
        t1x = -ny*nx*inv; t1y = (amrex::Real(1.0) - ny*ny)*inv; t1z = -ny*nz*inv;
    }
    const amrex::Real t2x = ny*t1z - nz*t1y;
    const amrex::Real t2y = nz*t1x - nx*t1z;
    const amrex::Real t2z = nx*t1y - ny*t1x;
    sx = cn*nx + ct*t1x + st*t2x;
    sy = cn*ny + ct*t1y + st*t2y;
    sz = cn*nz + ct*t1z + st*t2z;
}

constexpr int landing_offset_limit = 32767;
constexpr unsigned int landing_miss = 0U;
constexpr unsigned int landing_outside_window  = 1U;

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool landing_in_window (int di, int dj, const ShadowColumnMap& m) noexcept
{
    const int rx = (m.half_window_x < landing_offset_limit) ? m.half_window_x : landing_offset_limit;
    const int ry = (m.search_span_y < landing_offset_limit) ? m.search_span_y : landing_offset_limit;
    return std::abs(di) <= rx && std::abs(dj) <= ry;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
unsigned int encode_landing_offset (int di, int dj) noexcept
{
    return (static_cast<unsigned int>(di + 32768) << 16) | static_cast<unsigned int>(dj + 32768);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void decode_landing_offset (unsigned int w, int& di, int& dj) noexcept
{
    di = static_cast<int>(w >> 16) - 32768;
    dj = static_cast<int>(w & 0xFFFFu) - 32768;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
unsigned int trace_landing_word (amrex::Real x0, amrex::Real y0, amrex::Real z0,
                               amrex::Real sx, amrex::Real sy, amrex::Real sz, const ShadowColumnMap& m,
                               int face_cell_i, int face_cell_j)
{
    bool landed = false;
    int li = 0, lj = 0;
    if (trace_landing(x0, y0, z0, sx, sy, sz, m, landed, li, lj) != HIT_GROUND) { return landing_miss; }
    if (landed && landing_in_window(li - face_cell_i, lj - face_cell_j, m)) { return encode_landing_offset(li - face_cell_i, lj - face_cell_j); }
    return landing_outside_window;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool has_ground_direct_upwelling (amrex::Real sz, amrex::Real ground_direct_flux) noexcept
{
    return sz > 0.0 && ground_direct_flux > 0.0;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real sun_visible_fraction (int face_cell_i, int face_cell_j, int outside_window_count, const unsigned int* land, const int* rays, int landing_count,
                             amrex::Real inv, amrex::Real sx, amrex::Real sy, amrex::Real sz, const ShadowColumnMap& m)
{
    if (sz <= 0.0) { return 0.0; }
    int sunlit_count = outside_window_count;
    for (int n = 0; n < landing_count; ++n) {
        int di = 0, dj = 0;
        decode_landing_offset(land[n], di, dj);
        if (!trace_shadowed_near(face_cell_i + di, face_cell_j + dj, sx, sy, sz, m, face_cell_i, face_cell_j)) { sunlit_count += rays[n]; }
    }
    return sunlit_count * inv;
}

}

#endif
