#ifndef ATMSIM_IMMERSED_FACE_SET_H
#define ATMSIM_IMMERSED_FACE_SET_H

#include <AMReX_MultiFab.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_iMultiFab.H>
#include <cmath>
#include <string>
#include <vector>
#include "ATMSIM_IBEBALParams.H"
#include "ATMSIM_IBEBALMaterials.H"
#include "AtmSim_IBEBALSolar.H"
#include <ATMSIM_CanopyRadForcing.H>

class ImmersedFaceSet
{
public:
    ImmersedFaceSet (const IbEbalParams& params, int lev, int vap_comp_index = -1)
        : m_ibebal_config(params), m_lev(lev), m_vapor_comp(vap_comp_index) {}

    void build (const amrex::MultiFab& solid_mask, const amrex::Geometry& geom,
                const amrex::MultiFab* z_phys_nd = nullptr);

    void append_lower_level_occluders (const std::vector<const ImmersedFaceSet*>& below);

    void set_two_stream_forcing (amrex::Real sun_declination, amrex::Real sun_hour_angle,
                             amrex::Real site_latitude_deg, amrex::Real toa_flux, double frac_day)
    {
        m_two_stream_sun = {true, sun_declination, sun_hour_angle, site_latitude_deg, toa_flux, frac_day};
    }

    void map_buildings_to_root (const ImmersedFaceSet& coarser, const amrex::IntVect& ratio);

    int root_building_index (int b) const { return m_to_root_building.at(b); }

    void release_building_labels () { m_building_labels.clear(); }

    ibebal::ShadowColumnMap ray_lookup () const;

    amrex::IntVect ray_margin () const { return m_ray_margin; }

    bool ray_lookup_spans_domain () const { return m_lookup_spans_domain; }

    int n_sfc_faces () const { return m_num_faces; }
    int num_buildings () const { return m_num_buildings; }
    int num_slab_layers () const { return m_ibebal_config.slab_layer_count; }

    void estimate_sky_visibility ();

    void build_ground_hit_lists ();

    void fill_rooftops (amrex::MultiFab& out, const amrex::iMultiFab& rooftop_id_map, bool include_fixed_terms, amrex::Real time);

    enum WallComponent : int { WALL_VIEW = 0, WALL_SOLAR = 1, WALL_THERMAL = 2, WALL_NCOMP = 3 };

    void compute_wall_components (amrex::MultiFab& out, bool include_view);

    void compute_thermal_exchange (const amrex::MultiFab& cons, const DualStreamCanopyView& canopy_params = DualStreamCanopyView{});

    void assign_surface_types ();

    void step_ground_conduction (amrex::Real dt);

    void resolve_energy_budget (amrex::Real dt);

    void compute_turbulent_heat_flux (const amrex::MultiFab& cons, const amrex::MultiFab& xvel,
                           const amrex::MultiFab& yvel, const amrex::MultiFab& zvel, amrex::Real c_p,
                           const amrex::MultiFab* mo_len_ground = nullptr,
                           const amrex::MultiFab* mixing_depth_ground = nullptr,
                           amrex::Real bulk_mixing_depth = 0.0);

    void add_surface_heat_source (amrex::MultiFab& source, const amrex::MultiFab& cons,
                                  const amrex::Geometry& geom, amrex::Real c_p, amrex::Real rdOverCp,
                                  const amrex::MultiFab* detJ = nullptr) const;

    void compute_solar_radiation (amrex::Real time, const DualStreamCanopyView& canopy_params = DualStreamCanopyView{},
                            const amrex::MultiFab* geo_latitude = nullptr, const amrex::MultiFab* geo_longitude = nullptr);

    void evaluate_ground_shade (amrex::MultiFab& shadow,
                                const amrex::MultiFab* geo_latitude = nullptr,
                                const amrex::MultiFab* geo_longitude = nullptr) const;

    int top_iface_index () const { return m_top_iface_index; }

    bool is_populated () const { return m_top_iface_index >= 0; }

    void verify_canopy_grid (const amrex::MultiFab& cons, const DualStreamCanopyView& canopy_params) const;

    void compute_solar_two_stream (const DualStreamCanopyView& canopy_params,
                                       const amrex::MultiFab* geo_latitude, const amrex::MultiFab* geo_longitude);
    void compute_thermal_two_stream (const amrex::MultiFab& cons, const DualStreamCanopyView& canopy_params);

    void spread_field (const amrex::Gpu::DeviceVector<amrex::Real>& v, amrex::MultiFab& out) const;

    void write_face_table (const std::string& prefix) const;

    void spread_diagnostics (amrex::MultiFab& nfaces, amrex::MultiFab& skin_tmp_fab) const;

    void save_face_state (const std::string& file) const;

    void load_face_state (const std::string& file);

    struct RegridSnapshot {
        std::vector<amrex::Long> keys;
        std::vector<double> values;
        amrex::Long face_total = 0;
        int num_slab_layers = 0;
        int nx = 0, ny = 0, nz = 0;
    };

    RegridSnapshot capture_regrid_snapshot () const;

    void restore_regrid_snapshot (const RegridSnapshot& state);

    void report (amrex::Real time, int step, bool emit_csv) const;

    amrex::Gpu::DeviceVector<int>         d_i, d_j, d_k;
    amrex::Gpu::DeviceVector<int>         d_face_dir;
    amrex::Gpu::DeviceVector<int>         d_face_side;
    amrex::Gpu::DeviceVector<int>         d_building_id;
    amrex::Gpu::DeviceVector<int>         d_material;
    amrex::Gpu::DeviceVector<amrex::Real> d_reflectance, d_emittance;
    amrex::Gpu::DeviceVector<amrex::Real> d_conductivity, d_heat_capacity, d_layer_depth;
    amrex::Gpu::DeviceVector<amrex::Real> d_face_area;
    amrex::Gpu::DeviceVector<amrex::Real> d_face_x, d_face_y, d_face_z;
    amrex::Gpu::DeviceVector<amrex::Real> d_wall_distance;
    amrex::Gpu::DeviceVector<amrex::Real> d_surface_z;
    amrex::Gpu::DeviceVector<amrex::Real> d_normal_x, d_normal_y, d_nz;
    amrex::Gpu::DeviceVector<amrex::Real> d_skin_temp;
    amrex::Gpu::DeviceVector<amrex::Real> d_slab_temp;
    amrex::Gpu::DeviceVector<amrex::Real> d_sky_view, d_ground_view, d_building_view;
    amrex::Gpu::DeviceVector<amrex::Real> d_ground_lit;
    amrex::Gpu::DeviceVector<int>          d_ground_ray_start, d_ground_far_count, d_ground_ray_list;
    amrex::Gpu::DeviceVector<unsigned int> d_ground_hit_list;
    amrex::Gpu::DeviceVector<int> d_rooftop_index;
    std::vector<int> m_rooftop_offsets;
    bool m_rooftop_lists_built = false;
    amrex::MultiFab m_ground_patch;
    bool m_ground_patch_built = false;
    bool m_hit_lists_built = false;
    amrex::Gpu::DeviceVector<amrex::Real> d_solar_absorbed, d_longwave_net, d_H, d_latent_flux, d_G;
    amrex::Gpu::DeviceVector<amrex::Real> d_external_heat;
    amrex::Gpu::DeviceVector<amrex::Real> d_shade_fraction;
    amrex::Gpu::DeviceVector<amrex::Real> d_solar_direct_in;
    amrex::Gpu::DeviceVector<amrex::Real> d_solar_diffuse_in;
    amrex::Gpu::DeviceVector<amrex::Real> d_thermal_down_in;
    amrex::Gpu::DeviceVector<amrex::Real> d_air_temp;
    amrex::Gpu::DeviceVector<amrex::Real> d_air_potential_temp;
    amrex::Gpu::DeviceVector<amrex::Real> d_air_density;
    amrex::Gpu::DeviceVector<amrex::Real> d_tangent_wind;
    amrex::Gpu::DeviceVector<amrex::Real> d_friction_speed;
    amrex::Gpu::DeviceVector<amrex::Real> d_sensible_coeff;
    amrex::Gpu::DeviceVector<amrex::Real> d_mixing_depth;
    amrex::Gpu::DeviceVector<amrex::Real> d_conv_velocity;
    amrex::Gpu::DeviceVector<amrex::Real> d_mo_len;
    amrex::Gpu::DeviceVector<amrex::Real> d_inversion_z;
    amrex::Gpu::DeviceVector<amrex::Real> d_thermal_ext;
    amrex::Gpu::DeviceVector<amrex::Real> d_balance_error;
    amrex::Gpu::DeviceVector<int>         d_iter_count;
    amrex::iMultiFab m_column_top_index;
    amrex::MultiFab  m_column_heights;
    amrex::iMultiFab m_ray_index_patch;
    amrex::MultiFab  m_ray_elevation_patch;
    amrex::Box       m_ray_region;
    amrex::IntVect   m_ray_margin{AMREX_D_DECL(0, 0, 0)};
    amrex::Real      m_min_view_extent = 0.0;
    bool m_is_wrapped_x = false, m_is_wrapped_y = false;
    bool m_lookup_spans_domain = false;
    int  m_ray_step_limit = 0;
    int  m_ray_reach[2] = {0, 0};

    struct SunSample {
        amrex::Real zenith_angle = 0.0, sun_bearing = 0.0;
        amrex::Real sx = 0.0, sy = 0.0, sz = 1.0;
        amrex::Real dni = 0.0;
        amrex::Real diffuse_horizontal = 0.0;
    };
    const SunSample& sun () const { return m_current_sun; }
    SunSample sun_sample_at (amrex::Real time) const;

    void emit_debug_summary () const;

    void tally_wall_time (double seconds) { m_cost_seconds += seconds; ++m_cost_samples; }
    void set_init_wall_time (double seconds) { m_init_cost_seconds = seconds; }

    const std::vector<int>& fab_face_offsets () const { return m_fab_face_offsets; }

    void build_ray_lookup (const std::vector<const ImmersedFaceSet*>& below);

private:
    IbEbalParams m_ibebal_config;
    int m_lev   = 0;
    int m_vapor_comp = -1;
    int m_num_faces = 0;
    int m_top_iface_index = -1;
    int m_num_buildings  = 0;
    std::vector<int> m_fab_face_offsets;

    std::vector<amrex::Long> m_building_face_count;
    std::vector<amrex::Real> m_building_area;
    amrex::Long m_num_faces_dir[3] = {0, 0, 0};
    amrex::Real m_total_area = 0.0;
    std::vector<amrex::Long> m_building_col_count;
    std::vector<int>  m_building_ilo, m_building_ihi, m_building_jlo, m_building_jhi;
    std::vector<int>  m_to_root_building;
    amrex::iMultiFab  m_building_labels;

    amrex::Geometry m_geom;
    int  m_cells_x = 0, m_cells_y = 0, m_cells_z = 0;
    amrex::IntVect m_domain_low{AMREX_D_DECL(0, 0, 0)};
    amrex::Real m_x_origin = 0.0, m_y_origin = 0.0;
    amrex::Real m_grid_spacing[3] = {0.0, 0.0, 0.0};
    bool m_periodic_x = false, m_periodic_y = false;
    amrex::Real m_column_ceiling = 0.0;
    amrex::Real m_surface_z = 0.0;
    SunSample m_current_sun;
    struct TwoStreamSolarInput {
        bool set = false;
        amrex::Real decl = 0.0, sun_hour_angle = 0.0, north_deg = 0.0, S0 = 0.0;
        double frac_day = 0.0;
    };
    TwoStreamSolarInput m_two_stream_sun;
    double m_cost_seconds = 0.0;
    amrex::Long m_cost_samples = 0;
    double m_init_cost_seconds = 0.0;

    void warn_fixed_sun_below_ground () const;
};

#endif
