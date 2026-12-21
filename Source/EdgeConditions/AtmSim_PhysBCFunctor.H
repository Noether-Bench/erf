#ifndef ATMSIM_BoundaryFiller_H_
#define ATMSIM_BoundaryFiller_H_

#include <AMReX_Config.H>

#include <AMReX_BCRec.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ArrayLim.H>
#include <AMReX_FilCC_C.H>
#include <AMReX_FilND_C.H>
#include <AMReX_FilFC_C.H>
#include "AMReX_TypeTraits.H"
#include "AMReX_Orientation.H"

#include <AtmSim_BoundaryPlaneReader.H>
#include <ATMSIM_TimeInterpolatedData.H>
#include <AtmSim_IndexMap.H>
#include <AtmSim_StateData.H>
#include <AtmSim_EddyViscosity.H>
#include <ATMSIM_TerrainGeometry.H>
#include <AtmSim_InflowProfile.H>

using BoundaryValueTable =
    amrex::Array<amrex::Array<amrex::Real, AMREX_SPACEDIM*2>, AMREX_SPACEDIM+NBOUNDARY_max>;

struct BelowGroundGhostFill
{
    void operator() (amrex::MultiFab& mf, int icomp, int ncomp,
                     const amrex::IntVect& nghost, const amrex::Geometry& geom);

private:
    amrex::BoxArray            m_src_boxes;
    amrex::DistributionMapping m_src_distribution;
    amrex::IntVect             m_nghost;
    amrex::BoxArray            m_bc_region_grids;
    amrex::DistributionMapping m_slab_distribution;
    amrex::Vector<int>         m_src_box_ids;
};

class AtmSimBoundaryFiller_cons
{
public:
    AtmSimBoundaryFiller_cons (const int lev,
                         const amrex::Geometry& geom, const amrex::Vector<amrex::BCRec>& domain_bc_records,
                         const amrex::Gpu::DeviceVector<amrex::BCRec>& domain_bc_records_d,
                         BoundaryValueTable bc_fixed_vals,
                         BoundaryValueTable bc_gradient_vals,
                         const TerrainKind& terrain_mode,
                         amrex::Vector<std::unique_ptr<amrex::MultiFab>>& map_scale_lev,
                         std::unique_ptr<amrex::MultiFab>& z_phys_nd,
                         const bool use_file_driven_bcs,
                         amrex::Real* th_bc_list,
                         const amrex::Array<int,AMREX_SPACEDIM*2>& theta_file_face)
        : m_lev(lev), m_geom(geom),
          m_domain_bc_records(domain_bc_records),
          m_domain_bc_records_dev(domain_bc_records_d),
          m_bc_fixed_vals(bc_fixed_vals),
          m_bc_gradient_vals(bc_gradient_vals),
          m_terrain_kind(terrain_mode),
          m_height_nodes(z_phys_nd.get()),
          m_use_file_driven_bcs(use_file_driven_bcs),
          m_theta_bc_data(th_bc_list)
    {
        m_map_scale_x = map_scale_lev[MapFactorField::m_x].get();
        m_map_scale_y = map_scale_lev[MapFactorField::m_y].get();
        for (int ori = 0; ori < 2*AMREX_SPACEDIM; ++ori) { m_theta_from_file[ori] = theta_file_face[ori]; }
    }

    ~AtmSimBoundaryFiller_cons () {}

    void set_inlet_table (const amrex::Array<InflowTable,2*AMREX_SPACEDIM>* profiles) { m_inlet_profiles = profiles; }

    void set_pressure_inflow_faces (const amrex::GpuArray<int,AMREX_SPACEDIM*2>& face,
                              const amrex::GpuArray<amrex::Real,AMREX_SPACEDIM*2>& pottemp)
    {
        m_inflow_face_flags  = face;
        m_inflow_theta_vals = pottemp;
    }

    void set_ref_state (const amrex::MultiFab* background_state) { m_reference_state = background_state; }

    struct PerturbExtrapFaces {
        enum { none = 0, zeroth_order, linear, upwind };
        amrex::GpuArray<int,AMREX_SPACEDIM*2> density_bc_kind{};
        amrex::GpuArray<int,AMREX_SPACEDIM*2> mode{};
        amrex::GpuArray<int,NCOMP_max> comp{};
    };

    PerturbExtrapFaces classify_extrap_faces (int icomp, int ncomp) const;

    void fill_lateral_cons_perturb_extrap (const amrex::Array4<amrex::Real>& dest_arr,
                                          const amrex::Array4<amrex::Real const>& reference_state_arr,
                                          const amrex::Array4<amrex::Real const>& wind_u_arr,
                                          const amrex::Array4<amrex::Real const>& wind_v_arr,
                                          const amrex::Box& bx, const amrex::Box& domain,
                                          int icomp, int ncomp, amrex::IntVect ng,
                                          const PerturbExtrapFaces& faces);

    void apply_inflow_profile_cons (const amrex::Array4<amrex::Real>& dest_arr,
                                     const amrex::Array4<amrex::Real const>& wind_u_arr,
                                     const amrex::Array4<amrex::Real const>& wind_v_arr,
                                     const amrex::Array4<amrex::Real const>& z_node_heights,
                                     const amrex::Box& bx, const amrex::Box& domain,
                                     int icomp, int ncomp);

    void operator() (amrex::MultiFab& mf, amrex::MultiFab& xvel, amrex::MultiFab& yvel,
                     int icomp, int ncomp, amrex::IntVect const& nghost,
                     const double time, int cons_bc_index, bool do_fill_bnd = true, bool apply_terrain_correction = true);

    void fill_lateral_cons_bcs (const amrex::Array4<amrex::Real>& dest_arr,
                                  const amrex::Array4<amrex::Real const>& wind_u_arr,
                                  const amrex::Array4<amrex::Real const>& wind_v_arr,
                                  const amrex::Box& bx, const amrex::Box& domain,
                                  int icomp, int ncomp, amrex::IntVect ng,
                                  const double time);

    void fill_vertical_cons_bcs (const amrex::Array4<amrex::Real>& dest_arr,
                                   const amrex::Box& bx, const amrex::Box& work,
                                   const amrex::Box& domain,
                                   const amrex::Array4<amrex::Real const>& z_node_heights,
                                   const amrex::Array4<amrex::Real const>& mf_x,
                                   const amrex::Array4<amrex::Real const>& mf_y,
                                   const amrex::GpuArray<amrex::Real,AMREX_SPACEDIM> dxInv,
                                   int icomp, int ncomp, const double time,
                                   bool apply_terrain_correction = true);

    bool face_rho_is_fixed_value (const amrex::Orientation& ori) const {
        const int dir = ori.coordDir();
        const int t   = (!(ori.isLow()) ? (m_domain_bc_records[BoundaryFieldIds::ConsDensity_bc_comp].hi(dir)) : (m_domain_bc_records[BoundaryFieldIds::ConsDensity_bc_comp].lo(dir)));
        return (t == AtmSimBCType::ext_dir || t == AtmSimBCType::ext_dir_flow_aware)
               && m_bc_fixed_vals[BoundaryFieldIds::ConsDensity_bc_comp][ori] > amrex::Real(0.0);
    }

private:
    int                  m_lev;
    amrex::Geometry      m_geom;
    amrex::Vector<amrex::BCRec>            m_domain_bc_records;
    amrex::Gpu::DeviceVector<amrex::BCRec> m_domain_bc_records_dev;
    BoundaryValueTable m_bc_fixed_vals;
    BoundaryValueTable m_bc_gradient_vals;
    TerrainKind      m_terrain_kind;
    amrex::MultiFab* m_map_scale_x;
    amrex::MultiFab* m_map_scale_y;
    amrex::MultiFab* m_height_nodes;
    bool             m_use_file_driven_bcs;
    amrex::Real*     m_theta_bc_data;
    const amrex::Array<InflowTable,2*AMREX_SPACEDIM>* m_inlet_profiles = nullptr;
    const amrex::MultiFab* m_reference_state = nullptr;
    amrex::GpuArray<int,AMREX_SPACEDIM*2> m_theta_from_file;
    amrex::GpuArray<int,AMREX_SPACEDIM*2> m_inflow_face_flags{};
    amrex::GpuArray<amrex::Real,AMREX_SPACEDIM*2> m_inflow_theta_vals{};
    BelowGroundGhostFill m_below_ground_fill;
};

class AtmSimBoundaryFiller_u
{
public:
    AtmSimBoundaryFiller_u (const int lev, const amrex::Geometry& geom,
                      const amrex::Vector<amrex::BCRec>& domain_bc_records,
                      const amrex::Gpu::DeviceVector<amrex::BCRec>& domain_bc_records_d,
                      BoundaryValueTable bc_fixed_vals,
                      BoundaryValueTable bc_gradient_vals,
                      const TerrainKind& terrain_mode,
                      amrex::Vector<std::unique_ptr<amrex::MultiFab>>& map_scale_lev,
                      std::unique_ptr<amrex::MultiFab>& z_phys_nd,
                      const bool use_file_driven_bcs,
                      amrex::Real* u_bc_buf)
        : m_lev(lev), m_geom(geom),
          m_domain_bc_records(domain_bc_records),
          m_domain_bc_records_dev(domain_bc_records_d),
          m_bc_fixed_vals(bc_fixed_vals),
          m_bc_gradient_vals(bc_gradient_vals),
          m_terrain_kind(terrain_mode),
          m_height_nodes(z_phys_nd.get()),
          m_use_file_driven_bcs(use_file_driven_bcs),
          m_xvel_bc_data(u_bc_buf)
    {
        m_map_scale_x = map_scale_lev[MapFactorField::u_x].get();
        m_map_scale_y = map_scale_lev[MapFactorField::u_y].get();
    }

    ~AtmSimBoundaryFiller_u () {}

    void set_inlet_table (const amrex::Array<InflowTable,2*AMREX_SPACEDIM>* profiles) { m_inlet_profiles = profiles; }

    void apply_inflow_profile_xvel (const amrex::Array4<amrex::Real>& dest_arr,
                                     const amrex::Array4<amrex::Real const>& wind_u_arr,
                                     const amrex::Array4<amrex::Real const>& wind_v_arr,
                                     const amrex::Array4<amrex::Real const>& z_node_heights,
                                     const amrex::Box& bx, const amrex::Box& domain,
                                     int bccomp);

    void operator() (amrex::MultiFab& mf, amrex::MultiFab& xvel, amrex::MultiFab& yvel,
                     amrex::IntVect const& nghost, const double time, int bccomp, bool do_fill_bnd);

    void fill_lateral_wind_u (const amrex::Array4<amrex::Real>& dest_arr,
                                  const amrex::Array4<amrex::Real const>& wind_u_arr,
                                  const amrex::Array4<amrex::Real const>& wind_v_arr,
                                  const amrex::Box& bx, const amrex::Box& domain,
                                  int bccomp,
                                  const double time);

    void fill_vertical_wind_u (const amrex::Array4<amrex::Real>& dest_arr,
                                   const amrex::Box& bx, const amrex::Box& domain,
                                   const amrex::Array4<amrex::Real const>& z_node_heights,
                                   const amrex::Array4<amrex::Real const>& mf_x,
                                   const amrex::Array4<amrex::Real const>& mf_y,
                                   const amrex::GpuArray<amrex::Real,AMREX_SPACEDIM> dxInv,
                                   int bccomp,
                                   const double time);

private:
    int                  m_lev;
    amrex::Geometry      m_geom;
    amrex::Vector<amrex::BCRec>            m_domain_bc_records;
    amrex::Gpu::DeviceVector<amrex::BCRec> m_domain_bc_records_dev;
    BoundaryValueTable m_bc_fixed_vals;
    BoundaryValueTable m_bc_gradient_vals;
    TerrainKind      m_terrain_kind;
    amrex::MultiFab* m_map_scale_x;
    amrex::MultiFab* m_map_scale_y;
    amrex::MultiFab* m_height_nodes;
    bool             m_use_file_driven_bcs;
    amrex::Real*     m_xvel_bc_data;
    const amrex::Array<InflowTable,2*AMREX_SPACEDIM>* m_inlet_profiles = nullptr;
    BelowGroundGhostFill m_below_ground_fill;
};

class AtmSimBoundaryFiller_v
{
public:
    AtmSimBoundaryFiller_v (const int lev, const amrex::Geometry& geom,
                      const amrex::Vector<amrex::BCRec>& domain_bc_records,
                      const amrex::Gpu::DeviceVector<amrex::BCRec>& domain_bc_records_d,
                      BoundaryValueTable bc_fixed_vals,
                      BoundaryValueTable bc_gradient_vals,
                      const TerrainKind& terrain_mode,
                      amrex::Vector<std::unique_ptr<amrex::MultiFab>>& map_scale_lev,
                      std::unique_ptr<amrex::MultiFab>& z_phys_nd,
                      const bool use_file_driven_bcs,
                      amrex::Real* v_bc_buf)
        : m_lev(lev),
          m_geom(geom), m_domain_bc_records(domain_bc_records),
          m_domain_bc_records_dev(domain_bc_records_d),
          m_bc_fixed_vals(bc_fixed_vals),
          m_bc_gradient_vals(bc_gradient_vals),
          m_terrain_kind(terrain_mode),
          m_height_nodes(z_phys_nd.get()),
          m_use_file_driven_bcs(use_file_driven_bcs),
          m_yvel_bc_data(v_bc_buf)
    {
        m_map_scale_x = map_scale_lev[MapFactorField::v_x].get();
        m_map_scale_y = map_scale_lev[MapFactorField::v_y].get();
    }

    ~AtmSimBoundaryFiller_v () {}

    void set_inlet_table (const amrex::Array<InflowTable,2*AMREX_SPACEDIM>* profiles) { m_inlet_profiles = profiles; }

    void apply_inflow_profile_yvel (const amrex::Array4<amrex::Real>& dest_arr,
                                     const amrex::Array4<amrex::Real const>& wind_u_arr,
                                     const amrex::Array4<amrex::Real const>& wind_v_arr,
                                     const amrex::Array4<amrex::Real const>& z_node_heights,
                                     const amrex::Box& bx, const amrex::Box& domain,
                                     int bccomp);

    void operator() (amrex::MultiFab& mf, amrex::MultiFab& xvel, amrex::MultiFab& yvel,
                     amrex::IntVect const& nghost, const double time, int bccomp, bool do_fill_bnd);

    void fill_lateral_wind_v (const amrex::Array4<amrex::Real>& dest_arr,
                                  const amrex::Array4<amrex::Real const>& wind_u_arr,
                                  const amrex::Array4<amrex::Real const>& wind_v_arr,
                                  const amrex::Box& bx, const amrex::Box& domain,
                                  int bccomp,
                                  const double time);

    void fill_vertical_wind_v (const amrex::Array4<amrex::Real>& dest_arr,
                                   const amrex::Box& bx, const amrex::Box& domain,
                                   const amrex::Array4<amrex::Real const>& z_node_heights,
                                   const amrex::Array4<amrex::Real const>& mf_x,
                                   const amrex::Array4<amrex::Real const>& mf_y,
                                   const amrex::GpuArray<amrex::Real,AMREX_SPACEDIM> dxInv,
                                   int bccomp,
                                   const double time);

private:
    int                  m_lev;
    amrex::Geometry      m_geom;
    amrex::Vector<amrex::BCRec>            m_domain_bc_records;
    amrex::Gpu::DeviceVector<amrex::BCRec> m_domain_bc_records_dev;
    BoundaryValueTable m_bc_fixed_vals;
    BoundaryValueTable m_bc_gradient_vals;
    TerrainKind      m_terrain_kind;
    amrex::MultiFab* m_map_scale_x;
    amrex::MultiFab* m_map_scale_y;
    amrex::MultiFab* m_height_nodes;
    bool             m_use_file_driven_bcs;
    amrex::Real*     m_yvel_bc_data;
    const amrex::Array<InflowTable,2*AMREX_SPACEDIM>* m_inlet_profiles = nullptr;
    BelowGroundGhostFill m_below_ground_fill;
};

class AtmSimBoundaryFiller_w
{
public:
    AtmSimBoundaryFiller_w (const int lev, const amrex::Geometry& geom,
                      const amrex::Vector<amrex::BCRec>& domain_bc_records,
                      const amrex::Gpu::DeviceVector<amrex::BCRec>& domain_bc_records_d,
                      BoundaryValueTable bc_fixed_vals,
                      BoundaryValueTable bc_gradient_vals,
                      const TerrainKind& terrain_mode,
                      amrex::Vector<std::unique_ptr<amrex::MultiFab>>& map_scale_lev,
                      std::unique_ptr<amrex::MultiFab>& z_phys_nd,
                      const bool use_file_driven_bcs,
                      amrex::Real* w_bc_buf)
        : m_lev(lev),
          m_geom(geom), m_domain_bc_records(domain_bc_records),
          m_domain_bc_records_dev(domain_bc_records_d),
          m_bc_fixed_vals(bc_fixed_vals),
          m_bc_gradient_vals(bc_gradient_vals),
          m_terrain_kind(terrain_mode),
          m_height_nodes(z_phys_nd.get()),
          m_use_file_driven_bcs(use_file_driven_bcs),
          m_zvel_bc_data(w_bc_buf)
    {
          m_map_scale_u = map_scale_lev[MapFactorField::u_x].get();
          m_map_scale_v = map_scale_lev[MapFactorField::v_y].get();
    }

    ~AtmSimBoundaryFiller_w () {}

    void operator() (amrex::MultiFab& mf, amrex::MultiFab& xvel, amrex::MultiFab& yvel,
                     amrex::IntVect const& nghost, const double time, int bccomp,
                     bool do_fill_bnd);

    void fill_lateral_wind_w (const amrex::Array4<amrex::Real>& dest_arr,
                                  const amrex::Array4<amrex::Real const>& wind_u_arr,
                                  const amrex::Array4<amrex::Real const>& wind_v_arr,
                                  const amrex::Box& bx, const amrex::Box& domain,
                                  const amrex::Array4<amrex::Real const>& map_factor_u,
                                  const amrex::Array4<amrex::Real const>& mf_v,
                                  const amrex::Array4<amrex::Real const>& z_node_heights,
                                  const amrex::GpuArray<amrex::Real,AMREX_SPACEDIM> dxInv,
                                  TerrainKind terrain_mode, int bccomp,
                                  const double time);

    void fill_vertical_wind_w (const amrex::Array4<amrex::Real>& dest_arr,
                                   const amrex::Array4<amrex::Real const>& wind_u_arr,
                                   const amrex::Array4<amrex::Real const>& wind_v_arr,
                                   const amrex::Box& bx, const amrex::Box& domain,
                                   const amrex::Array4<amrex::Real const>& map_factor_u,
                                   const amrex::Array4<amrex::Real const>& mf_v,
                                   const amrex::Array4<amrex::Real const>& z_node_heights,
                                   const amrex::GpuArray<amrex::Real,AMREX_SPACEDIM> dxInv,
                                   int bc_index_u, int bc_index_v, int bc_index_w,
                                   TerrainKind terrain_mode,
                                   const double time);

private:
    int                  m_lev;
    amrex::Geometry      m_geom;
    amrex::Vector<amrex::BCRec>            m_domain_bc_records;
    amrex::Gpu::DeviceVector<amrex::BCRec> m_domain_bc_records_dev;
    BoundaryValueTable m_bc_fixed_vals;
    BoundaryValueTable m_bc_gradient_vals;
    TerrainKind      m_terrain_kind;
    amrex::MultiFab* m_map_scale_u;
    amrex::MultiFab* m_map_scale_v;
    amrex::MultiFab* m_height_nodes;
    bool             m_use_file_driven_bcs;
    amrex::Real*     m_zvel_bc_data;
};

class AtmSimBoundaryFiller_base
{
public:
    AtmSimBoundaryFiller_base (const int lev,
                         const amrex::Geometry& geom, const amrex::Vector<amrex::BCRec>& domain_bc_records,
                         const amrex::Gpu::DeviceVector<amrex::BCRec>& domain_bc_records_d,
                         std::unique_ptr<amrex::MultiFab>& z_phys_nd,
                         bool terrain_in_motion,
                         bool terrain_enabled,
                         amrex::Real rdOverCp,
                         amrex::Real gravity)
        : m_lev(lev), m_geom(geom),
          m_terrain_is_moving(terrain_in_motion),
          m_terrain_enabled(terrain_enabled),
          m_rdOverCp(rdOverCp),
          m_gravity_accel(gravity),
          m_domain_bc_records(domain_bc_records),
          m_domain_bc_records_dev(domain_bc_records_d),
          m_height_nodes(z_phys_nd.get())
    {}

    ~AtmSimBoundaryFiller_base () {}

    void operator() (amrex::MultiFab& mf, int icomp, int ncomp, amrex::IntVect const& nghost);

    void fill_lateral_base_edges (const amrex::Array4<amrex::Real>& dest_arr,
                                       const amrex::Array4<amrex::Real const>& z_node_heights,
                                       const amrex::Box& bx, const amrex::Box& domain,
                                       int ncomp, const amrex::IntVect& nghost);

    void fill_vertical_base_edges (const amrex::Array4<amrex::Real>& dest_arr,
                                        const amrex::Array4<amrex::Real const>& z_node_heights,
                                        const amrex::Box& bx, const amrex::Box& domain,
                                        int ncomp, const amrex::IntVect& nghost);

private:
    int                  m_lev;
    amrex::Geometry      m_geom;
    bool                 m_terrain_is_moving;
    bool                 m_terrain_enabled;
    amrex::Real          m_rdOverCp;
    amrex::Real          m_gravity_accel;
    amrex::Vector<amrex::BCRec>            m_domain_bc_records;
    amrex::Gpu::DeviceVector<amrex::BCRec> m_domain_bc_records_dev;
    amrex::MultiFab*     m_height_nodes;
};

#endif
