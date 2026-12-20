#ifndef ATMSIM_SurfaceRefAverager_H
#define ATMSIM_SurfaceRefAverager_H

#include "AMReX_Gpu.H"
#include "AMReX_FArrayBox.H"
#include "AMReX_MultiFab.H"
#include "AMReX_iMultiFab.H"
#include "AMReX_ParmParse.H"

#include <limits>

#include "AtmSim_IndexMap.H"
#include "ATMSIM_TerrainGeometry.H"
#include "AtmSim_StateData.H"
#include "ATMSIM_EMBBOUND.H"
#include "AtmSim_PlanarBoundary.H"

class SurfaceRefAverager {
public:
    explicit SurfaceRefAverager (amrex::Orientation face,
                          amrex::Vector<amrex::Geometry>  geom,
                          const bool& has_physical_z,
                          std::string a_input_scope,
                          const MeshType& m_grid_kind,
                          const TerrainKind& m_terrain_kind,
                          const amrex::Vector<amrex::Vector<amrex::Real>>& level_heights_stag,
                          const amrex::Vector<const eb_*>& eb_objects = {});


    ~SurfaceRefAverager ()
    {}

    SurfaceRefAverager (SurfaceRefAverager&&)  noexcept = default;

    SurfaceRefAverager& operator= (SurfaceRefAverager&& other)  noexcept = delete;

    SurfaceRefAverager (const SurfaceRefAverager& other) = delete;

    SurfaceRefAverager& operator= (const SurfaceRefAverager& other) = delete;

    void build_means_at_level (const int& lev,
                                    const amrex::Vector<amrex::MultiFab*>& vars_prev,
                                    std::unique_ptr<amrex::MultiFab>& pot_temp_prim,
                                    std::unique_ptr<amrex::MultiFab>& vapor_mix_prim,
                                    std::unique_ptr<amrex::MultiFab>& rain_mix_prim,
                                    std::unique_ptr<amrex::MultiFab>& z_phys_nd,
                                    const amrex::Vector<std::unique_ptr<amrex::MultiFab>>* mapfac = nullptr);

    void refresh_field_ptrs (const int& lev,
                            amrex::Vector<amrex::Vector<amrex::MultiFab>>& vars_prev,
                            amrex::Vector<std::unique_ptr<amrex::MultiFab>>& pot_temp_prim,
                            amrex::Vector<std::unique_ptr<amrex::MultiFab>>& vapor_mix_prim,
                            amrex::Vector<std::unique_ptr<amrex::MultiFab>>& rain_mix_prim);

    void set_wind_field_ptrs (const int& lev, amrex::MultiFab* xvel, amrex::MultiFab* yvel)
    {
        m_input_fields[lev][0] = xvel;
        m_input_fields[lev][1] = yvel;
    }

    void set_frame_fields (const int& lev);

    void set_plane_scaling (const int& lev);

    void set_eb_scaling (const int& lev);

    void set_region_scaling (const int&  )
    {m_region_cell_count = (2 * m_radius + 1) * (2 * m_radius + 1) * (2 * m_radius + 1);}

    void set_k_index_map_N (const int& lev);

    void check_lateral_footprint (const int& lev);

    void set_k_index_map_T (const int& lev);

    void set_normal_map_T (const int& lev);

    void set_z_coords_T (const int& lev);

    void set_z_coords_EB (const int& lev);

    void set_normal_coords_T (const int& lev);

    void do_plane_averages (const int& lev);

    void compute_plane_means (const int& lev);

    void compute_region_means (const int& lev);

    void compute_eb_means (const int& lev);

    void write_k_index_map (const int& lev);

    void write_normal_map (const int& lev);

    void write_xz_coords (const int& lev,
                             const int& j);

    void write_means (const int& lev);

    [[nodiscard]] const amrex::MultiFab* get_layer_mean (const int& lev, const int& comp) const { return m_mean_fields[lev][comp].get(); }

    [[nodiscard]] amrex::MultiFab* get_layer_mean (const int& lev, const int& comp) { return m_mean_fields[lev][comp].get(); }

    [[nodiscard]] bool time_mean_enabled () const { return m_time_mean_on; }

    [[nodiscard]] int get_num_means () const { return m_num_means; }

    [[nodiscard]] bool time_mean_is_init (const int& lev) const
    {
        return ( m_time_mean_on && (lev < static_cast<int>(m_time_mean_init.size())) && (m_time_mean_init[lev] == 1) );
    }

    void set_time_mean_init (const int& lev)
    {
        if (m_time_mean_on) { m_time_mean_init[lev] = 1; }
    }

    [[nodiscard]] amrex::Vector<amrex::Real> get_plane_mean (const int& lev) const
    {
        if (lev < static_cast<int>(m_plane_mean.size())) { return m_plane_mean[lev]; }
        return amrex::Vector<amrex::Real>{};
    }

    bool set_plane_mean (const int& lev, const amrex::Vector<amrex::Real>& plane_mean_vals)
    {
        const int n_stored = (lev < static_cast<int>(m_plane_mean.size())) ?
                            static_cast<int>(m_plane_mean[lev].size()) : 0;
        if (n_stored != static_cast<int>(plane_mean_vals.size())) { return false; }
        if (n_stored > 0) { m_plane_mean[lev] = plane_mean_vals; }
        return true;
    }

    [[nodiscard]] amrex::MultiFab* get_ref_height (const int& lev) const { return m_ref_height[lev].get(); }

    [[nodiscard]] const amrex::MultiFab* get_input_ptr (const int& lev, const int& comp) const
    {
        return m_input_fields[lev][comp];
    }

    [[nodiscard]] const amrex::iMultiFab* get_k_index_map (const int& lev) const { return m_k_index_map[lev].get(); }

    AMREX_GPU_HOST_DEVICE AMREX_INLINE
    static bool z_within_cell (const amrex::Real& z,
                           const amrex::Real& lower_height,
                           const amrex::Real& upper_height)
    {
        return ( (z >= lower_height) && (z < upper_height) );
    }

    static int k_floor_index (const amrex::Vector<amrex::Real>& zlev_vec,
                              const amrex::Real& ref_height)
    {
        const int nz = static_cast<int>(zlev_vec.size()) - 1;
        int lk = -1;
        for (int k(0); k < nz; ++k) {
            if (cell_mid_altitude(zlev_vec, k) <= ref_height) { lk = k; } else { break; }
        }
        return lk;
    }

    static amrex::Real cell_mid_altitude (const amrex::Vector<amrex::Real>& zlev_vec,
                                           const int& k)
    {
        return half_value * (zlev_vec[k] + zlev_vec[k+1]) - zlev_vec[0];
    }

    static amrex::Real column_extent (const amrex::Vector<amrex::Real>& zlev_vec)
    {
        return zlev_vec.back() - zlev_vec[0];
    }

    AMREX_GPU_HOST_DEVICE AMREX_INLINE
    static bool locate_point_index_T (const amrex::Real& xp,
                                      const amrex::Real& yp,
                                      const amrex::Real& zp,
                                      amrex::Array4<amrex::Real const> const& z_field_view,
                                      const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& plo,
                                      const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& dxi,
                                      amrex::Real& i_frac,
                                      amrex::Real& j_frac,
                                      amrex::Real& k_frac)
    {
        bool found = false;
        int kmax   = ubound(z_field_view).z;
        k_frac       = zero;
        amrex::Real z_query = zp;

        i_frac = (xp - plo[0]) * dxi[0];
        j_frac = (yp - plo[1]) * dxi[1];
        int i_base = (int) (i_frac - half_value);
        int j_base = (int) (j_frac - half_value);

        for (int lk(0); lk<kmax; ++lk) {
            amrex::Real lower_height = fourth * ( z_field_view(i_base,j_base  ,lk  ) + z_field_view(i_base+1,j_base  ,lk  )
                                        + z_field_view(i_base,j_base+1,lk  ) + z_field_view(i_base+1,j_base+1,lk  ) );
            amrex::Real upper_height = fourth * ( z_field_view(i_base,j_base  ,lk+1) + z_field_view(i_base+1,j_base  ,lk+1)
                                        + z_field_view(i_base,j_base+1,lk+1) + z_field_view(i_base+1,j_base+1,lk+1) );
            if (z_within_cell(z_query, lower_height, upper_height)) {
                found = true;
                amrex::Real zc = half_value * (lower_height + upper_height);
                if (z_query >= zc) {
                    amrex::Real zc_above = two * upper_height - zc;
                    if (lk + 2 <= kmax) {
                        amrex::Real z_up_val = fourth * ( z_field_view(i_base,j_base  ,lk+2) + z_field_view(i_base+1,j_base  ,lk+2)
                                                    + z_field_view(i_base,j_base+1,lk+2) + z_field_view(i_base+1,j_base+1,lk+2) );
                        zc_above = half_value * (upper_height + z_up_val);
                    }
                    k_frac = (amrex::Real) (lk + 1) + (z_query - zc) / (zc_above - zc);
                } else {
                    amrex::Real zc_below = two * lower_height - zc;
                    if (lk >= 1) {
                        amrex::Real z_down_val = fourth * ( z_field_view(i_base,j_base  ,lk-1) + z_field_view(i_base+1,j_base  ,lk-1)
                                                    + z_field_view(i_base,j_base+1,lk-1) + z_field_view(i_base+1,j_base+1,lk-1) );
                        zc_below = half_value * (z_down_val + lower_height);
                    }
                    k_frac = (amrex::Real) lk + (z_query - zc_below) / (zc - zc_below);
                }
                break;
            }
        }

        return found;
    }

    AMREX_GPU_HOST_DEVICE AMREX_INLINE
    static void trilinear_sample_T (const amrex::Real& xp,
                                    const amrex::Real& yp,
                                    const amrex::Real& zp,
                                    amrex::Real* out_vals,
                                    amrex::Array4<amrex::Real const> const& source_array,
                                    amrex::Array4<amrex::Real const> const& z_field_view,
                                    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& plo,
                                    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& dxi,
                                    const int sample_field_count)
    {
        amrex::Real i_frac, j_frac, k_frac;
        const bool found = locate_point_index_T(xp, yp, zp, z_field_view, plo, dxi, i_frac, j_frac, k_frac);

        amrex::ignore_unused(found);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(found, "SurfaceRefAverager: Height above terrain not found, try increasing wall_ref_height!");

        const amrex::RealVect lx(i_frac + half_value, j_frac + half_value, k_frac);

        const amrex::IntVect ijk = lx.floor();

        int i = ijk[0]; int j = ijk[1]; int k = ijk[2];

        amrex::RealVect ijk_point(static_cast<amrex::Real>(ijk[0]),
                              static_cast<amrex::Real>(ijk[1]),
                              static_cast<amrex::Real>(ijk[2]));

        const amrex::RealVect wgt_hi = lx  - ijk_point;
        const amrex::RealVect wgt_lo = one - wgt_hi;

        for (int n = 0; n < sample_field_count; n++) {
            out_vals[n] = wgt_lo[0]*wgt_lo[1]*wgt_lo[2]*source_array(i-1, j-1, k-1,n) +
                             wgt_lo[0]*wgt_lo[1]*wgt_hi[2]*source_array(i-1, j-1, k  ,n) +
                             wgt_lo[0]*wgt_hi[1]*wgt_lo[2]*source_array(i-1, j  , k-1,n) +
                             wgt_lo[0]*wgt_hi[1]*wgt_hi[2]*source_array(i-1, j  , k  ,n) +
                             wgt_hi[0]*wgt_lo[1]*wgt_lo[2]*source_array(i  , j-1, k-1,n) +
                             wgt_hi[0]*wgt_lo[1]*wgt_hi[2]*source_array(i  , j-1, k  ,n) +
                             wgt_hi[0]*wgt_hi[1]*wgt_lo[2]*source_array(i  , j  , k-1,n) +
                             wgt_hi[0]*wgt_hi[1]*wgt_hi[2]*source_array(i  , j  , k  ,n);
        }
    }

    [[nodiscard]] amrex::IntVect get_fill_ghosts (const int& lev) const;

    struct InterpFootprint
    {
        amrex::GpuArray<amrex::Box,5> reach;
        amrex::GpuArray<amrex::Box,5> held;
        int active_field_count = 0;

        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void clamp_point_inside (const int i, const int j,
                            amrex::Real& xp, amrex::Real& yp,
                            const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& plo,
                            const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& dxi) const
        {
            int ilo = std::numeric_limits<int>::lowest(), ihi = std::numeric_limits<int>::max();
            int jlo = std::numeric_limits<int>::lowest(), jhi = std::numeric_limits<int>::max();
            for (int n = 0; n < active_field_count; ++n) {
                const amrex::Box& r = reach[n];
                if (i < r.smallEnd(0) || i > r.bigEnd(0) ||
                    j < r.smallEnd(1) || j > r.bigEnd(1)) { continue; }
                const amrex::Box& h = held[n];
                ilo = amrex::max(ilo, h.smallEnd(0)); ihi = amrex::min(ihi, h.bigEnd(0) - 1);
                jlo = amrex::max(jlo, h.smallEnd(1)); jhi = amrex::min(jhi, h.bigEnd(1) - 1);
            }

            const amrex::Real xi = (xp - plo[0]) * dxi[0] - half_value;
            const amrex::Real yj = (yp - plo[1]) * dxi[1] - half_value;
            if (xi < amrex::Real(ilo)) { xp = plo[0] + (amrex::Real(ilo) + half_value) / dxi[0]; }
            if (xi > amrex::Real(ihi)) { xp = plo[0] + (amrex::Real(ihi) + half_value) / dxi[0]; }
            if (yj < amrex::Real(jlo)) { yp = plo[1] + (amrex::Real(jlo) + half_value) / dxi[1]; }
            if (yj > amrex::Real(jhi)) { yp = plo[1] + (amrex::Real(jhi) + half_value) / dxi[1]; }
        }
    };

    [[nodiscard]] InterpFootprint compute_footprint (const int& lev,
                                                             const amrex::MFIter& mfi) const;

    [[nodiscard]] int max_k_needed (const int& lev) const;

    [[nodiscard]] bool max_k_needed_varies () const
    {
        return m_interp && (m_terrain_kind == TerrainKind::DeformingMesh);
    }

    void fill_plane_edges (const int& lev, amrex::MultiFab& mf);

    void fill_zref_plane (const int& lev);

    void extrapolate_ghost_zone (const int& lev,
                             const int& mean_idx,
                             const amrex::IntVect& ghost_fill);

protected:

    amrex::Orientation m_face;
    const amrex::Vector<amrex::Geometry> m_geom;
    amrex::Vector<amrex::Vector<amrex::MultiFab*>> m_input_fields;
    amrex::Vector<amrex::MultiFab*> m_height_nodes;
    amrex::Vector<amrex::Vector<amrex::MultiFab*>> m_mapfac;
    std::string m_param_prefix;
    MeshType m_grid_kind;
    TerrainKind m_terrain_kind;
    amrex::Vector<amrex::Vector<amrex::Real>> physical_z_levels;

    int  m_num_fields{6};
    int  m_num_means{9};
    int  m_hierarchy_depth{0};
    int  m_mean_policy{0};
    bool m_use_frame{false};
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_ref_height;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_x_coords;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_y_coords;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_z_coords;
    amrex::Vector<std::unique_ptr<amrex::iMultiFab>> m_i_index_map;
    amrex::Vector<std::unique_ptr<amrex::iMultiFab>> m_j_index_map;
    amrex::Vector<std::unique_ptr<amrex::iMultiFab>> m_k_index_map;
    amrex::Vector<amrex::Vector<std::unique_ptr<amrex::MultiFab>>> m_mean_fields;
    amrex::Vector<SurfaceProjector> m_plane_edges;
    amrex::Vector<amrex::Vector<std::unique_ptr<amrex::MultiFab>>> m_frame_fields;

    amrex::Vector<amrex::Vector<int>> m_plane_cell_count;
    amrex::Vector<amrex::Vector<amrex::Real>> m_plane_mean;

    int m_radius{0};
    int m_region_cell_count{1};
    amrex::Vector<int> m_user_k_list;

    bool m_interp{false};
    bool m_use_normal_vec{false};

    amrex::Vector<const eb_*> m_eb_objects;
    amrex::Vector<amrex::Vector<amrex::Real>> m_total_edge_area;

    bool m_time_mean_on{false};
    amrex::Vector<int> m_time_mean_init;
    double m_time_scale{1.0e-16};
    amrex::Real m_blend_new, m_blend_old;

    bool use_subgrid_vel = false;
    amrex::Vector<amrex::Real> m_subgrid_vel;


    const amrex::Real ref_height_unset = amrex::Real(-1.0);
};
#endif
