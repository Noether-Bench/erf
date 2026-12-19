#ifndef ATMSIM_TERRAIN_SHADING_H_
#define ATMSIM_TERRAIN_SHADING_H_

#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AtmSim_RadStruct.H>
#include <memory>

class OrographicShade
{
public:
    enum RadiationChannel { CosSolarZenith, SwFlux, BeamVis, BeamNir, SkyDiffVis, SkyDiffNir, LwFlux, NRadKinds };
    enum Diagnostic {
        ReliefBlocked,
        ReliefDirectFactor,
        ImmersedDirectFactor,
        GroundDirectFactor,
        SunCosine,
        OpenSkySW,
        ReliefSW,
        ImmersedSW,
        GroundSW,
        ImmersedBlocked,
        NDiagKinds
    };
    enum GroundField { Height, BldgHeight, MapFactorX, MapFactorY, LatCoord, LonCoord, GridRotCos, GridRotSin, NGeomKinds };

    void allocate_level_flags (int lev, const amrex::BoxArray& ba2d,
                       const amrex::DistributionMapping& dm, const amrex::Geometry& geom);
    bool geometry_valid (int lev) const;
    bool forcing_valid (int lev) const;
    void setup_geometry (int lev, const TerrainShadingChoice& choice,
                              const amrex::MultiFab& z_node_heights,
                              const amrex::MultiFab& metric_x, const amrex::MultiFab& metric_y,
                              const amrex::MultiFab* lat, const amrex::MultiFab* lon,
                              const amrex::MultiFab* bldg_height = nullptr);
    amrex::Vector<amrex::MultiFab*> raw_field_ptrs (int lev);
    amrex::MultiFab* raw (int lev);
    void set_raw_from_radiation (int lev, const amrex::MultiFab& sw_flux,
                                  const amrex::MultiFab& direct_sw,
                                  const amrex::MultiFab& thermal_ir_flux,
                                  const amrex::MultiFab& sun_incidence_cos,
                                  amrex::Real vis_band_fraction);
    const amrex::MultiFab* diagnostics (int lev) const;
    void set_sun_state (int lev, double frac_day, double solar_declination_angle);
    void fill_from_coarse (int lev);
    bool level_sunlit (int lev) const;
    bool shadow_refresh_due (int lev, double time, amrex::Real interval,
                              bool lev_sunlit_flag) const;
    void shadow_mark_refreshed (int lev, double time, bool lev_sunlit_flag);
    void apply (int lev, const TerrainShadingChoice& choice,
                const amrex::Vector<amrex::MultiFab*>& destinations,
                bool recalc_shadows = true);

private:
    struct Level {
        amrex::Geometry geom;
        amrex::MultiFab ground, patch, raw, shadow, diagnostic;
        amrex::Vector<std::unique_ptr<amrex::MultiFab>> aliases;
        bool geometry_valid = false;
        bool forcing_valid = false;
        bool shadow_valid = false;
        bool shadow_sun_at_update = false;
        double frac_day = 0, solar_declination_angle = 0;
        double shadow_last_time = 0;
    };
    amrex::Vector<std::unique_ptr<Level>> m_levels;
};
#endif
