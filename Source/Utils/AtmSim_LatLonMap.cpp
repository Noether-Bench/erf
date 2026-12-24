#include "AtmSim_LatLonMap.H"
#include "AtmSim_EarthRelativeWind.H"
#include "AtmSim_NumConst.H"

#include <algorithm>

#include <AMReX_Arena.H>
#include <AMReX_GpuDevice.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>

using namespace amrex;

namespace {

struct DiffStencil
{
    int im, ip, jm, jp;
    Real inv_stencil_len, inv_step_j;
};

DiffStencil
diff_stencil (const Box& dom, int i, int j)
{
    DiffStencil s{};
    s.im = std::max(i-1, dom.smallEnd(0));
    s.ip = std::min(i+1, dom.bigEnd(0));
    s.jm = std::max(j-1, dom.smallEnd(1));
    s.jp = std::min(j+1, dom.bigEnd(1));
    s.inv_stencil_len = (s.ip > s.im) ? Real(1.0)/Real(s.ip - s.im) : Real(0.0);
    s.inv_step_j = (s.jp > s.jm) ? Real(1.0)/Real(s.jp - s.jm) : Real(0.0);
    return s;
}

}

void
pack_geo (MultiFab& geo_position, const MultiFab& lat, const MultiFab& lon)
{
    for (MFIter mfi(geo_position, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        const Array4<Real>&       ll  = geo_position.array(mfi);
        const Array4<const Real>& latitude_arr = lat.const_array(mfi);
        const Array4<const Real>& longitude_arr = lon.const_array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            ll(i,j,k,0) = latitude_arr(i,j,0);
            ll(i,j,k,1) = longitude_arr(i,j,0);
        });
    }
}

void
grid_angle_from_geo (const Array4<const Real>& ll, const Box& dom, int i, int j,
                           Real& grid_angle_cos, Real& rot_sin_mf)
{
    const atmsim_earth_wind::GridRotation rot =
        atmsim_earth_wind::rotation_angles_at(ll, dom.smallEnd(0), dom.bigEnd(0), i, j);
    grid_angle_cos = rot.cos_angle;
    rot_sin_mf = rot.sin_angle;
}

void
fill_grid_angles (MultiFab& grid_angle_cos, MultiFab& rot_sin_mf,
                    const MultiFab& lat, const MultiFab& lon, const Geometry& geom)
{
    const Box& dom = geom.Domain();
    const int ilo = dom.smallEnd(0);
    const int ihi = dom.bigEnd(0);

    const IntVect ng(1,1,0);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(lat.nGrowVect().allGE(ng) && lon.nGrowVect().allGE(ng),
        "fill_grid_angles: lat/lon need one ghost cell in x and y");
    MultiFab ll(grid_angle_cos.boxArray(), grid_angle_cos.DistributionMap(), 2, ng);
    ll.setVal(Real(0.0));
    const Periodicity period(IntVect(geom.isPeriodic(0) ? dom.length(0) : 0,
                                     geom.isPeriodic(1) ? dom.length(1) : 0, 0));
    ll.ParallelCopy(lat, 0, 0, 1, ng, ng, period);
    ll.ParallelCopy(lon, 0, 1, 1, ng, ng, period);

    for (MFIter mfi(grid_angle_cos, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        const Array4<const Real>& lat_lon_arr = ll.const_array(mfi);
        const Array4<Real>& surf_heat_arr = grid_angle_cos.array(mfi);
        const Array4<Real>& s_arr = rot_sin_mf.array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const auto rot = atmsim_earth_wind::rotation_angles_at(lat_lon_arr, ilo, ihi, i, j);
            surf_heat_arr(i,j,k) = rot.cos_angle;
            s_arr(i,j,k) = rot.sin_angle;
        });
    }
}

GeoLookupStatus
locate_geo_on_grid (const Array4<const Real>& ll, const Box& dom,
                       const GpuArray<Real, AMREX_SPACEDIM>& problo,
                       const GpuArray<Real, AMREX_SPACEDIM>& dx,
                       Real target_lat, Real target_lon, GeoLocation& loc)
{
    const int ilo = dom.smallEnd(0), ihi = dom.bigEnd(0);
    const int jlo = dom.smallEnd(1), jhi = dom.bigEnd(1);

    const Real lon_scale = std::cos(target_lat * PI / Real(180.0));
    auto dist2 = [&](int i, int j) {
        const Real lat_offset = ll(i,j,0,0) - target_lat;
        const Real lon_span = wrap_degree_diff(ll(i,j,0,1) - target_lon) * lon_scale;
        return lat_offset*lat_offset + lon_span*lon_span;
    };

    int  bi = ilo, bj = jlo;
    Real best = dist2(ilo,jlo);
    for (int j = jlo; j <= jhi; ++j) {
        for (int i = ilo; i <= ihi; ++i) {
            const Real d = dist2(i,j);
            if (d < best) { best = d; bi = i; bj = j; }
        }
    }

    loc.grid_lat = ll(bi,bj,0,0);
    loc.grid_lon = ll(bi,bj,0,1);

    const DiffStencil s = diff_stencil(dom, bi, bj);

    const Real lat_slope_i = (ll(s.ip,bj,0,0) - ll(s.im,bj,0,0)) * s.inv_stencil_len;
    const Real lon_slope_i = wrap_degree_diff(ll(s.ip,bj,0,1) - ll(s.im,bj,0,1)) * s.inv_stencil_len;
    const Real lat_slope_j = (ll(bi,s.jp,0,0) - ll(bi,s.jm,0,0)) * s.inv_step_j;
    const Real lon_slope_j = wrap_degree_diff(ll(bi,s.jp,0,1) - ll(bi,s.jm,0,1)) * s.inv_step_j;

    const Real lat_off = target_lat - ll(bi,bj,0,0);
    const Real lon_off = wrap_degree_diff(target_lon - ll(bi,bj,0,1));
    Real di = Real(0.0), dj = Real(0.0);
    if (!invert_geo_offset(lat_off, lon_off, lat_slope_i, lon_slope_i, lat_slope_j, lon_slope_j, di, dj)) {
        return GeoLookupStatus::Degenerate;
    }

    if (std::abs(di) > Real(1.0) || std::abs(dj) > Real(1.0)) {
        return GeoLookupStatus::FarFromGrid;
    }

    loc.x   = problo[0] + (Real(bi) + Real(0.5) + di) * dx[0];
    loc.y   = problo[1] + (Real(bj) + Real(0.5) + dj) * dx[1];
    loc.lat = ll(bi,bj,0,0) + lat_slope_i*di + lat_slope_j*dj;
    loc.lon = wrap_degree_diff(ll(bi,bj,0,1) + lon_slope_i*di + lon_slope_j*dj);

    grid_angle_from_geo(ll, dom, bi, bj, loc.grid_angle_cos, loc.rot_sin_mf);

    return GeoLookupStatus::Ok;
}

GeoGridMap::GeoGridMap (const MultiFab& lat, const MultiFab& lon,
                      const BoxArray& ba2d, const DistributionMapping& dm,
                      const Geometry& geom0)
    : m_lower_corner(geom0.ProbLoArray()),
      m_grid_spacing(geom0.CellSizeArray())
{
    m_domain_box = geom0.Domain();
    m_domain_box.setRange(2,0);

    MultiFab geo_position(ba2d, dm, 2, 0);
    pack_geo(geo_position, lat, lon);

    BoxArray domain_boxes(m_domain_box);
    Vector<int> pmap(1, ParallelDescriptor::IOProcessorNumber());
    DistributionMapping domain_map(pmap);
    m_geo.define(domain_boxes, domain_map, 2, 0, MFInfo().SetArena(The_Pinned_Arena()));
    m_geo.ParallelCopy(geo_position, 0, 0, 2);

    Gpu::streamSynchronize();
}

GeoLookupStatus
GeoGridMap::locate (Real target_lat, Real target_lon, GeoLocation& loc) const
{
    Real out[9] = {Real(0.0), Real(0.0), Real(0.0), Real(0.0), Real(0.0),
                   Real(0.0), Real(0.0), Real(0.0), Real(0.0)};

    if (ParallelDescriptor::IOProcessor()) {
        GeoLocation l;
        const GeoLookupStatus status = locate_geo_on_grid(m_geo.const_array(0), m_domain_box, m_lower_corner, m_grid_spacing,
                                                          target_lat, target_lon, l);
        out[0] = l.x;        out[1] = l.y;
        out[2] = l.lat;      out[3] = l.lon;
        out[4] = l.grid_lat; out[5] = l.grid_lon;
        out[6] = l.grid_angle_cos; out[7] = l.rot_sin_mf;
        out[8] = static_cast<Real>(static_cast<int>(status));
    }

    ParallelDescriptor::Bcast(out, 9, ParallelDescriptor::IOProcessorNumber());

    loc.x = out[0];        loc.y = out[1];
    loc.lat = out[2];      loc.lon = out[3];
    loc.grid_lat = out[4]; loc.grid_lon = out[5];
    loc.grid_angle_cos = out[6]; loc.rot_sin_mf = out[7];
    return static_cast<GeoLookupStatus>(static_cast<int>(std::lround(out[8])));
}

GeoLocation
GeoGridMap::locate_or_fail (Real target_lat, Real target_lon, const std::string& what) const
{
    GeoLocation loc;
    const GeoLookupStatus status = locate(target_lat, target_lon, loc);
    const std::string at = what + " at lat=" + std::to_string(target_lat) +
                           " long=" + std::to_string(target_lon);
    if (status == GeoLookupStatus::Degenerate) {
        Abort(at + ": the geo_latitude/geo_longitude arrays are degenerate near it, so it cannot be inverted");
    }
    const Real xhi = m_lower_corner[0] + m_domain_box.length(0) * m_grid_spacing[0];
    const Real yhi = m_lower_corner[1] + m_domain_box.length(1) * m_grid_spacing[1];
    if (status == GeoLookupStatus::FarFromGrid ||
        loc.x < m_lower_corner[0] || loc.x > xhi || loc.y < m_lower_corner[1] || loc.y > yhi) {
        Abort(at + " is outside the domain (the nearest grid point is at lat=" +
              std::to_string(loc.grid_lat) + " long=" + std::to_string(loc.grid_lon) + ")");
    }
    return loc;
}

void
GeoGridMap::angle_at (Real x, Real y, Real& grid_angle_cos, Real& rot_sin_mf) const
{
    Real out[2] = {Real(1.0), Real(0.0)};

    if (ParallelDescriptor::IOProcessor()) {
        const int i = std::clamp(static_cast<int>(std::floor((x - m_lower_corner[0]) / m_grid_spacing[0])),
                                 m_domain_box.smallEnd(0), m_domain_box.bigEnd(0));
        const int j = std::clamp(static_cast<int>(std::floor((y - m_lower_corner[1]) / m_grid_spacing[1])),
                                 m_domain_box.smallEnd(1), m_domain_box.bigEnd(1));
        grid_angle_from_geo(m_geo.const_array(0), m_domain_box, i, j, out[0], out[1]);
    }

    ParallelDescriptor::Bcast(out, 2, ParallelDescriptor::IOProcessorNumber());
    grid_angle_cos = out[0];
    rot_sin_mf = out[1];
}
