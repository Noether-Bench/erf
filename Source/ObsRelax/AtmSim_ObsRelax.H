#ifndef ATMSIM_OBSRELAX_H_
#define ATMSIM_OBSRELAX_H_

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>
#include <AMReX_Vector.H>

#include <memory>
#include <string>

#include "AtmSim_StateData.H"
#include "AtmSim_LatLonMap.H"
#include "ATMSIM_ObsRelaxKernel.H"
#include "ATMSIM_ObsRelaxSeries.H"

class ProblemSetup;

struct ObsRelaxStation
{
    std::string name;
    std::string file;

    bool given_by_latlon = false;
    amrex::Real target_lat = amrex::Real(0.0);
    amrex::Real target_lon = amrex::Real(0.0);

    amrex::Real x = amrex::Real(0.0);
    amrex::Real y = amrex::Real(0.0);

    amrex::Real snapped_lat = amrex::Real(0.0);
    amrex::Real snapped_lon = amrex::Real(0.0);

    bool wind_earth_frame = true;
    bool agl = true;

    amrex::Real grid_angle_cos = amrex::Real(1.0);
    amrex::Real rot_sin_mf = amrex::Real(0.0);

    obs_relax::SiteSeries series;
};

class ObsRelax
{
public:
    ObsRelax (TerrainKind terrain_mode, ProblemSetup* prob,
                bool datetime_on, double start_time);

    [[nodiscard]] bool requests_latlon () const;

    void bind_positions (const amrex::Geometry& geom0, const GeoGridMap* geo_position);

    void report_summary () const;

    void stage_level_inputs (int lev, const amrex::Geometry& geom, const amrex::MultiFab& cons,
                        const amrex::MultiFab* z_phys_nd, double time);

    void accum_theta_source (int lev, double time, amrex::Real dt, const amrex::Geometry& geom,
                           const amrex::MultiFab& cons, amrex::MultiFab& center_source,
                           const amrex::MultiFab* z_phys_nd, const amrex::MultiFab* blank);

    void accum_momentum_sources (int lev, double time, amrex::Real dt, const amrex::Geometry& geom,
                               const amrex::MultiFab& cons,
                               const amrex::MultiFab& xvel, const amrex::MultiFab& yvel,
                               const amrex::MultiFab& zvel,
                               amrex::MultiFab& xmom_forcing, amrex::MultiFab& ymom_forcing,
                               amrex::MultiFab& zmom_forcing,
                               const amrex::MultiFab* z_phys_nd,
                               const amrex::MultiFab* xface_blank, const amrex::MultiFab* yface_blank,
                               const amrex::MultiFab* mask_z);

private:
    void refresh_targets (double time);

    const amrex::MultiFab& surface (int lev, const amrex::Geometry& geom,
                                    const amrex::MultiFab& cons,
                                    const amrex::MultiFab* z_phys_nd, double time);

    [[nodiscard]] obs_relax::ObsRelaxView view (amrex::Real dt, const amrex::Geometry& geom) const;

    amrex::Vector<ObsRelaxStation> m_probes;

    TerrainKind  m_terrain_kind = TerrainKind::None;
    ProblemSetup* m_problem = nullptr;

    amrex::Real m_relax_time = amrex::Real(-1.0);
    amrex::Real m_horiz_influence = amrex::Real(500.0);
    amrex::Real m_vert_influence = amrex::Real(25.0);
    amrex::Real m_max_scaled_dist = amrex::Real(6.0);
    amrex::Real m_band_scale = amrex::Real(1.0);
    amrex::Real m_nodata_value = amrex::Real(-9999.0);
    bool m_relax_wind = true;
    bool m_relax_w = true;
    bool m_relax_theta = true;
    double m_time_zero = 0.0;

    bool   m_targets_ready = false;
    double m_target_time = 0.0;
    amrex::Gpu::DeviceVector<amrex::Real> m_d_xpos, m_d_ypos, m_d_zlev, m_d_target_mean, m_d_target_sigma;
    amrex::Gpu::DeviceVector<int> m_d_is_agl, m_d_profile_start, m_d_profile_len;

    amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_surface_height;
    amrex::Vector<amrex::BoxArray> m_height_grids;
    amrex::Vector<amrex::DistributionMapping> m_height_dm;
    amrex::Vector<double> m_surface_time;
};

#endif
