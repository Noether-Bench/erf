#include <AtmSim_TerrainShading.H>
#include <ATMSIM_TerrainShadeKernels.H>
#include <AtmSim_LatLonMap.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParallelDescriptor.H>

using namespace amrex;

namespace atmsim_detail_TerrainShading {
constexpr Real missing = Real(-1.e30);

void prolong (MultiFab& dst, const MultiFab& src, const IntVect& ratio, int nc)
{
    MultiFab coarse(amrex::coarsen(dst.boxArray(), ratio), dst.DistributionMap(), nc, 0);
    coarse.setVal(missing);
    coarse.ParallelCopy(src, 0, 0, nc);
    for (MFIter mfi(dst); mfi.isValid(); ++mfi) {
        auto d = dst.array(mfi);
        auto c = coarse.const_array(mfi);
        ParallelFor(mfi.validbox(), nc, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) {
            const int ic = amrex::coarsen(i, ratio[0]);
            const int jc = amrex::coarsen(j, ratio[1]);
            if (c(ic,jc,0,n) != missing) { d(i,j,k,n) = c(ic,jc,0,n); }
        });
    }
}

IntVect horiz_refine_ratio (const Geometry& coarse, const Geometry& fine)
{
    return IntVect(fine.Domain().length(0)/coarse.Domain().length(0),
                   fine.Domain().length(1)/coarse.Domain().length(1), 1);
}
}
using namespace atmsim_detail_TerrainShading;

void TerrainShadingChoice::read (const std::string& prefix, Real solar_fixed_cos_zenith,
                                     Real solar_geo_latitude, Real solar_geo_longitude,
                                     int solar_radiation_period)
{
    ParmParse pp(prefix);
    pp.queryAdd("slope_correction", slope_correction);
    pp.queryAdd("terrain_shading_enabled", terrain_shading_enabled);
    pp.queryAdd("building_shading_enabled", building_shading_enabled);
    if (!active()) { return; }
    pp.queryAdd("shadow_length", shadow_length);
    pp.queryAdd("shading_update_period", shading_update_period);
    const bool azimuth_given = pp.query("fixed_solar_azimuth_angle", fixed_sun_azimuth);
    pinned_mu = solar_fixed_cos_zenith;
    geo_latitude = solar_geo_latitude;
    geo_longitude = solar_geo_longitude;
    radiation_period = solar_radiation_period;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::isfinite(shadow_length) && shadow_length > 0,
        "sim.shadow_length must be a positive finite horizontal distance in meters");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::isfinite(shading_update_period) &&
        shading_update_period >= 0,
        "sim.shading_update_period must be finite and nonnegative seconds");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::isfinite(pinned_mu) && pinned_mu <= 1,
        "sim.fixed_zenith_cosine is a cosine and must not exceed 1");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!azimuth_given || pinned_mu > 0,
        "sim.fixed_solar_azimuth_angle requires a positive fixed_zenith_cosine");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(pinned_mu <= 0 ||
        (azimuth_given && std::isfinite(fixed_sun_azimuth) && fixed_sun_azimuth >= 0 && fixed_sun_azimuth < 360),
        "Topographic radiativetransfer with fixed_zenith_cosine requires "
        "fixed_solar_azimuth_angle in [0,360), clockwise from geographic v_drift");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(radiation_period > 0,
        "Topographic radiativetransfer requires sim.rad_freq_in_steps > 0");
}

void OrographicShade::allocate_level_flags (int lev, const BoxArray& ba,
                                       const DistributionMapping& dm, const Geometry& geom)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ba.isDisjoint(),
        "Topographic radiativetransfer requires horizontally disjoint column boxes; "
        "set amr.no_box_split_dir = 2");
    if (lev >= int(m_levels.size())) { m_levels.resize(lev+1); }
    m_levels[lev] = std::make_unique<Level>();
    auto& l = *m_levels[lev];
    l.geom = geom;
    l.ground.define(ba, dm, NGeomKinds, 0);
    l.raw.define(ba, dm, NRadKinds, 0);
    l.shadow.define(ba, dm, 2, 0);
    l.diagnostic.define(ba, dm, NDiagKinds, 0);
    l.raw.setVal(missing);
    l.shadow.setVal(0);
    l.diagnostic.setVal(-999);
    for (int n = 0; n < NRadKinds; ++n) {
        l.aliases.push_back(std::make_unique<MultiFab>(l.raw, make_alias, n, 1));
    }
    for (int f = lev+1; f < int(m_levels.size()); ++f) {
        if (m_levels[f]) {
            m_levels[f]->geometry_valid = false;
            m_levels[f]->shadow_valid = false;
        }
    }
}

bool OrographicShade::geometry_valid (int lev) const
{
    return lev < int(m_levels.size()) && m_levels[lev] && m_levels[lev]->geometry_valid;
}

bool OrographicShade::forcing_valid (int lev) const
{
    return lev < int(m_levels.size()) && m_levels[lev] && m_levels[lev]->forcing_valid;
}

void OrographicShade::setup_geometry (int lev, const TerrainShadingChoice& choice,
    const MultiFab& z_node_heights, const MultiFab& metric_x, const MultiFab& metric_y,
    const MultiFab* lat, const MultiFab* lon, const MultiFab* bldg_height)
{
    auto& l = *m_levels.at(lev);
    l.shadow_valid = false;
    const Box dom = makeSlab(l.geom.Domain(), 2, 0);
    const auto dx = l.geom.CellSizeArray();
    l.ground.setVal(missing);
    l.ground.setVal(0, BldgHeight, 1);
    if (lev > 0) {
        AMREX_ALWAYS_ASSERT(geometry_valid(lev-1));
        prolong(l.ground, m_levels[lev-1]->ground,
                horiz_refine_ratio(m_levels[lev-1]->geom, l.geom), NGeomKinds);
    }
    l.ground.ParallelCopy(metric_x, 0, MapFactorX, 1);
    l.ground.ParallelCopy(metric_y, 0, MapFactorY, 1);
    l.ground.setVal(choice.geo_latitude, LatCoord, 1);
    l.ground.setVal(choice.geo_longitude, LonCoord, 1);
    l.ground.setVal(1, GridRotCos, 1);
    l.ground.setVal(0, GridRotSin, 1);
    if (lat && lon) {
        l.ground.ParallelCopy(*lat, 0, LatCoord, 1);
        l.ground.ParallelCopy(*lon, 0, LonCoord, 1);
        MultiFab c(l.ground, make_alias, GridRotCos, 1);
        MultiFab s(l.ground, make_alias, GridRotSin, 1);
        fill_grid_angles(c, s, *lat, *lon, l.geom);
    }
    if (bldg_height) {
        l.ground.ParallelCopy(*bldg_height, 0, BldgHeight, 1);
    }
    const int bottom_k = l.geom.Domain().smallEnd(2);
    for (MFIter mfi(l.ground); mfi.isValid(); ++mfi) {
        if (z_node_heights.boxArray()[mfi.index()].smallEnd(2) != bottom_k) { continue; }
        const auto z = z_node_heights.const_array(mfi);
        const auto g = l.ground.array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            g(i,j,k,Height) = Real(0.25)*(z(i,j,bottom_k) + z(i+1,j,bottom_k)
                                        + z(i,j+1,bottom_k) + z(i+1,j+1,bottom_k));
        });
    }
    AMREX_ALWAYS_ASSERT(l.ground.min(Height) > missing);
    AMREX_ALWAYS_ASSERT(l.ground.min(MapFactorX) > 0 && l.ground.min(MapFactorY) > 0);

    const auto& ba = l.ground.boxArray();
    const auto& dm = l.ground.DistributionMap();
    BoxList boxes;
    Vector<int> owners;
    const Real map_factor_max[] = {l.ground.max(MapFactorX), l.ground.max(MapFactorY)};
    for (int rank = 0; rank < ParallelDescriptor::NProcs(); ++rank) {
        Box patch;
        for (int b = 0; b < int(ba.size()); ++b) {
            if (dm[b] == rank) { patch.minBox(ba[b]); }
        }
        if (!patch.ok()) { continue; }
        for (int d = 0; d < 2; ++d) {
            const Real cells = (choice.terrain_shading_enabled || choice.building_shading_enabled)
                ? choice.shadow_length*map_factor_max[d]/dx[d] : 0;
            const int ng = int(std::min(Real(dom.length(d)), std::ceil(cells))) + 2;
            patch.grow(d, ng);
            if (l.geom.isPeriodic(d) &&
                (patch.smallEnd(d) < dom.smallEnd(d) || patch.bigEnd(d) > dom.bigEnd(d))) {
                patch.setSmall(d, dom.smallEnd(d));
                patch.setBig(d, dom.bigEnd(d));
            }
        }
        boxes.push_back(patch & dom);
        owners.push_back(rank);
    }
    l.patch.define(BoxArray(std::move(boxes)), DistributionMapping(std::move(owners)), 2, 0);
    l.patch.setVal(missing);
    for (int c = 0; c < lev; ++c) {
        AMREX_ALWAYS_ASSERT(geometry_valid(c));
        prolong(l.patch, m_levels[c]->ground, horiz_refine_ratio(m_levels[c]->geom, l.geom), 2);
    }
    l.patch.ParallelCopy(l.ground, Height, Height, 2);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(l.patch.min(Height) > missing,
        "Topographic search patch contains terrain not supplied by any AMR level");
    l.geometry_valid = true;
}

Vector<MultiFab*> OrographicShade::raw_field_ptrs (int lev)
{
    Vector<MultiFab*> fields;
    for (auto& f : m_levels.at(lev)->aliases) { fields.push_back(f.get()); }
    return fields;
}

MultiFab* OrographicShade::raw (int lev) { return &m_levels.at(lev)->raw; }

void OrographicShade::set_raw_from_radiation (int lev, const MultiFab& sw_flux,
                                                   const MultiFab& direct_sw,
                                                   const MultiFab& thermal_ir_flux,
                                                   const MultiFab& sun_incidence_cos,
                                                   Real vis_band_fraction)
{
    auto& l = *m_levels.at(lev);
    AMREX_ALWAYS_ASSERT(l.raw.boxArray() == sw_flux.boxArray() &&
                        l.raw.DistributionMap() == sw_flux.DistributionMap());
    AMREX_ALWAYS_ASSERT(l.raw.boxArray() == direct_sw.boxArray() &&
                        l.raw.DistributionMap() == direct_sw.DistributionMap());
    AMREX_ALWAYS_ASSERT(l.raw.boxArray() == thermal_ir_flux.boxArray() &&
                        l.raw.DistributionMap() == thermal_ir_flux.DistributionMap());
    AMREX_ALWAYS_ASSERT(l.raw.boxArray() == sun_incidence_cos.boxArray() &&
                        l.raw.DistributionMap() == sun_incidence_cos.DistributionMap());
    AMREX_ALWAYS_ASSERT(vis_band_fraction >= Real(0) && vis_band_fraction <= Real(1));
    for (MFIter mfi(l.raw, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        const auto dst = l.raw.array(mfi);
        const auto sw = sw_flux.const_array(mfi);
        const auto direct = direct_sw.const_array(mfi);
        const auto lw = thermal_ir_flux.const_array(mfi);
        const auto mu = sun_incidence_cos.const_array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const Real total = sw(i,j,k);
            const Real beam = amrex::min(amrex::max(direct(i,j,k), Real(0)),
                                         amrex::max(total, Real(0)));
            const Real face_diffuse_flux = amrex::max(total - beam, Real(0));
            dst(i,j,k,CosSolarZenith) = mu(i,j,k);
            dst(i,j,k,SwFlux) = total;
            dst(i,j,k,BeamVis) = vis_band_fraction*beam;
            dst(i,j,k,BeamNir) = (Real(1)-vis_band_fraction)*beam;
            dst(i,j,k,SkyDiffVis) = vis_band_fraction*face_diffuse_flux;
            dst(i,j,k,SkyDiffNir) = (Real(1)-vis_band_fraction)*face_diffuse_flux;
            dst(i,j,k,LwFlux) = lw(i,j,k);
        });
    }
    l.forcing_valid = true;
}

const MultiFab* OrographicShade::diagnostics (int lev) const
{
    return lev < int(m_levels.size()) && m_levels[lev] ? &m_levels[lev]->diagnostic : nullptr;
}

void OrographicShade::set_sun_state (int lev, double frac_day, double solar_declination_angle)
{
    auto& l = *m_levels.at(lev);
    l.frac_day = frac_day;
    l.solar_declination_angle = solar_declination_angle;
    l.forcing_valid = true;
}

void OrographicShade::fill_from_coarse (int lev)
{
    AMREX_ALWAYS_ASSERT(lev > 0 && forcing_valid(lev-1));
    auto& l = *m_levels.at(lev);
    const auto& c = *m_levels[lev-1];
    prolong(l.raw, c.raw, horiz_refine_ratio(c.geom, l.geom), NRadKinds);
    set_sun_state(lev, c.frac_day, c.solar_declination_angle);
}

bool OrographicShade::shadow_refresh_due (int lev, double time, Real interval,
                                              bool lev_sunlit_flag) const
{
    AMREX_ALWAYS_ASSERT(std::isfinite(time) && std::isfinite(interval) && interval >= 0);
    const auto& l = *m_levels.at(lev);
    return !l.shadow_valid || lev_sunlit_flag != l.shadow_sun_at_update ||
           interval == Real(0) || time < l.shadow_last_time ||
           time - l.shadow_last_time >= interval;
}

void OrographicShade::shadow_mark_refreshed (int lev, double time, bool lev_sunlit_flag)
{
    AMREX_ALWAYS_ASSERT(std::isfinite(time));
    auto& l = *m_levels.at(lev);
    l.shadow_valid = true;
    l.shadow_sun_at_update = lev_sunlit_flag;
    l.shadow_last_time = time;
}

bool OrographicShade::level_sunlit (int lev) const
{
    return m_levels.at(lev)->raw.max(CosSolarZenith) > Real(1.e-4);
}

void OrographicShade::apply (int lev, const TerrainShadingChoice& choice,
                               const Vector<MultiFab*>& destinations, bool recalc_shadows)
{
    AMREX_ALWAYS_ASSERT(geometry_valid(lev) && forcing_valid(lev));
    auto& l = *m_levels.at(lev);
    const Box dom = l.geom.Domain();
    const int ilo = dom.smallEnd(0), ihi = dom.bigEnd(0);
    const int jlo = dom.smallEnd(1), jhi = dom.bigEnd(1);
    const bool px = l.geom.isPeriodic(0), py = l.geom.isPeriodic(1);
    const auto dx = l.geom.CellSizeArray();
    const double frac_day = l.frac_day, solar_declination_angle = l.solar_declination_angle;
    Array4<const Real> terrain;
    Array4<const Real> building_mask;
    for (MFIter mfi(l.patch); mfi.isValid(); ++mfi) {
        terrain = l.patch.const_array(mfi);
        building_mask = l.patch.const_array(mfi);
    }
    for (MFIter mfi(l.raw); mfi.isValid(); ++mfi) {
        auto g = l.ground.const_array(mfi);
        auto r = l.raw.const_array(mfi);
        auto shadow = l.shadow.array(mfi);
        auto diag = l.diagnostic.array(mfi);
        GpuArray<Array4<Real>, NRadKinds> out;
        for (int n = 0; n < NRadKinds; ++n) {
            out[n] = n < int(destinations.size()) && destinations[n]
                       ? destinations[n]->array(mfi) : Array4<Real>{};
        }
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            auto s = atmsim_topography::solar_direction_vector(frac_day, solar_declination_angle, g(i,j,k,LatCoord), g(i,j,k,LonCoord));
            if (choice.pinned_mu > 0) {
                const Real az = choice.fixed_sun_azimuth*PI/Real(180);
                const Real h = std::sqrt(Real(1)-choice.pinned_mu*choice.pinned_mu);
                s = {h*std::sin(az), h*std::cos(az), choice.pinned_mu};
            }
            const Real u_drift = s.x, v_drift = s.y;
            s.x = g(i,j,k,GridRotCos)*u_drift + g(i,j,k,GridRotSin)*v_drift;
            s.y = -g(i,j,k,GridRotSin)*u_drift + g(i,j,k,GridRotCos)*v_drift;
            const Real dxp = dx[0]/g(i,j,k,MapFactorX), dyp = dx[1]/g(i,j,k,MapFactorY);
            const int im = px ? atmsim_topography::wrap(i-1,ilo,ihi-ilo+1) : amrex::max(i-1,ilo);
            const int ip = px ? atmsim_topography::wrap(i+1,ilo,ihi-ilo+1) : amrex::min(i+1,ihi);
            const int jm = py ? atmsim_topography::wrap(j-1,jlo,jhi-jlo+1) : amrex::max(j-1,jlo);
            const int jp = py ? atmsim_topography::wrap(j+1,jlo,jhi-jlo+1) : amrex::min(j+1,jhi);
            const Real hx = (terrain(ip,j,0)-terrain(im,j,0))/(dxp*(px ? 2 : amrex::max(1,ip-im)));
            const Real hy = (terrain(i,jp,0)-terrain(i,jm,0))/(dyp*(py ? 2 : amrex::max(1,jp-jm)));
            const Real mu0 = r(i,j,k,CosSolarZenith);
            const bool level_sunlit = mu0 > Real(1.e-4);
            const bool mid_above_horizon = s.z > Real(1.e-4);
            const Real inc = mid_above_horizon ? atmsim_topography::tilted_solar_cosine(hx,hy,s) : Real(0);
            const bool traced_hill_shadow = recalc_shadows && level_sunlit && choice.terrain_shading_enabled &&
                (!mid_above_horizon || atmsim_topography::occluded_by_terrain(
                    i,j,terrain,ilo,ihi,jlo,jhi,px,py,dxp,dyp,s,choice.shadow_length));
            const bool traced_bldg_shadow = recalc_shadows && level_sunlit && choice.building_shading_enabled &&
                (!mid_above_horizon || atmsim_topography::occluded_by_buildings(
                    i,j,terrain,building_mask,BldgHeight,ilo,ihi,jlo,jhi,px,py,dxp,dyp,s,choice.shadow_length));
            if (recalc_shadows) {
                shadow(i,j,k,0) = traced_hill_shadow ? Real(1) : Real(0);
                shadow(i,j,k,1) = traced_bldg_shadow ? Real(1) : Real(0);
            }
            const bool hill_shadow = level_sunlit && choice.terrain_shading_enabled &&
                (recalc_shadows ? traced_hill_shadow : shadow(i,j,k,0) != Real(0));
            const bool bldg_shadow = level_sunlit && choice.building_shading_enabled &&
                (recalc_shadows ? traced_bldg_shadow : shadow(i,j,k,1) != Real(0));
            const Real slope_beam_factor = hill_shadow ? Real(0) :
                ((level_sunlit && choice.slope_correction) ? inc/mu0 : Real(1));
            const Real bldg_factor = bldg_shadow ? Real(0) : Real(1);
            const Real sfc_factor = slope_beam_factor*bldg_factor;
            const Real direct = r(i,j,k,BeamVis) + r(i,j,k,BeamNir);
            const Real face_diffuse_flux = r(i,j,k,SkyDiffVis) + r(i,j,k,SkyDiffNir);
            const Real slope_sw = slope_beam_factor == Real(1) ? r(i,j,k,SwFlux) :
                atmsim_topography::scaled_shortwave_flux(direct,face_diffuse_flux,slope_beam_factor);
            const Real bldg_sw = bldg_factor == Real(1) ? r(i,j,k,SwFlux) :
                atmsim_topography::scaled_shortwave_flux(direct,face_diffuse_flux,bldg_factor);
            const Real sfc_sw = sfc_factor == Real(1) ? r(i,j,k,SwFlux) :
                atmsim_topography::scaled_shortwave_flux(direct,face_diffuse_flux,sfc_factor);
            diag(i,j,k,ReliefBlocked) = hill_shadow ? Real(1) : Real(0);
            diag(i,j,k,ReliefDirectFactor) = slope_beam_factor;
            diag(i,j,k,ImmersedDirectFactor) = bldg_factor;
            diag(i,j,k,GroundDirectFactor) = sfc_factor;
            diag(i,j,k,SunCosine) = inc;
            diag(i,j,k,OpenSkySW) = r(i,j,k,SwFlux);
            diag(i,j,k,ReliefSW) = slope_sw;
            diag(i,j,k,ImmersedSW) = bldg_sw;
            diag(i,j,k,GroundSW) = sfc_sw;
            diag(i,j,k,ImmersedBlocked) = bldg_shadow ? Real(1) : Real(0);
            for (int n = 0; n < NRadKinds; ++n) {
                if (out[n]) {
                    out[n](i,j,0) = n == SwFlux ? sfc_sw :
                        ((n == BeamVis || n == BeamNir) ? sfc_factor*r(i,j,k,n) : r(i,j,k,n));
                }
            }
        });
    }
}
