#ifndef ATMSIM_BOUNDARY_H_
#define ATMSIM_BOUNDARY_H_

#include <AMReX_Geometry.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_BoxArray.H>

#include <AMReX_EB2.H>
#include <AMReX_EBFabFactory.H>
#include <AMReX_Dim3.H>
#include <AMReX_GpuContainers.H>

#include <AtmSim_EmbBoundAux.H>

class eb_ {

  public:

    using CutSiteCoords = amrex::Gpu::DeviceVector<amrex::Dim3>;

    ~eb_ ();

    eb_ ();

    void create_all_factories ( int level,
                        amrex::Geometry   const& a_geom,
                        amrex::BoxArray            const& ba,
                        amrex::DistributionMapping const& dm,
                        amrex::EB2::Level const& a_boundary_level,
                        bool cover_empty_faces = false);

    void create_cell_factory ( int level,
                        amrex::Geometry   const& a_geom,
                        amrex::BoxArray            const& ba,
                        amrex::DistributionMapping const& dm,
                        amrex::EB2::Level const& a_boundary_level);

    void reset_factories ();

    int ghost_width_basic () const  { return 5; }
    int ghost_width_volume () const { return 5; }
    int ghost_width_full () const   { return 4; }

    #ifndef USE_FACE_CENTERED_FACTORY
    #define USE_FACE_CENTERED_FACTORY 1
    #endif

    [[nodiscard]] CutSiteCoords const& get_u_cut_cell_list (int grid_index) const noexcept
    {
        return m_u_cut_sites[grid_index];
    }

    [[nodiscard]] CutSiteCoords const& get_v_cut_cell_list (int grid_index) const noexcept
    {
        return m_v_cut_sites[grid_index];
    }

    [[nodiscard]] CutSiteCoords const& get_w_cut_cell_list (int grid_index) const noexcept
    {
        return m_w_cut_sites[grid_index];
    }

    const std::unique_ptr<amrex::EBFArrayBoxFactory>& get_readonly_eb_factory () const noexcept { return m_factory; }

    void set_connection_flags (amrex::EBFArrayBoxFactory* factory);

    void mask_face_from_cell (amrex::EBFArrayBoxFactory* fc_factory,
                          const amrex::EBFArrayBoxFactory* cc_factory,
                          int idim,
                          bool cover_empty_faces);

    #if USE_FACE_CENTERED_FACTORY
    amrex::EBFArrayBoxFactory const* get_xface_factory () const noexcept { return m_u_face_factory.get(); }
    amrex::EBFArrayBoxFactory const* get_yface_factory () const noexcept { return m_v_face_factory.get(); }
    amrex::EBFArrayBoxFactory const* fetch_w_face_factory () const noexcept { return m_w_face_factory.get(); }
    #else
    cutcell_data_ const* get_xface_factory () const noexcept { return &m_u_stag_factory; }
    cutcell_data_ const* get_yface_factory () const noexcept { return &m_v_stag_factory; }
    cutcell_data_ const* fetch_w_face_factory () const noexcept { return &m_w_stag_factory; }
    #endif

    class EBToPVD;

  private:

    int m_has_eb;
    std::string m_type;

    amrex::EBSupport m_support_mode;

    int m_write_boundary_surface;

    amrex::FabArray<amrex::EBCellFlagFab>* m_cellflags = nullptr;

    amrex::EB2::Level const* m_boundary_level;

    std::unique_ptr<amrex::EBFArrayBoxFactory> m_factory = nullptr;

    cutcell_data_ m_u_stag_factory;
    cutcell_data_ m_v_stag_factory;
    cutcell_data_ m_w_stag_factory;

    std::unique_ptr<amrex::EBFArrayBoxFactory> m_u_face_factory = nullptr;
    std::unique_ptr<amrex::EBFArrayBoxFactory> m_v_face_factory = nullptr;
    std::unique_ptr<amrex::EBFArrayBoxFactory> m_w_face_factory = nullptr;

    amrex::Vector<CutSiteCoords> m_u_cut_sites;
    amrex::Vector<CutSiteCoords> m_v_cut_sites;
    amrex::Vector<CutSiteCoords> m_w_cut_sites;

    void gather_cut_sites (
        amrex::FabArray<amrex::EBCellFlagFab> const& flags,
        amrex::Vector<CutSiteCoords>& cut_cell_list);

    void create_terrain_boundary (amrex::Geometry const& a_geom);

    template<class F>
    void assemble_level (amrex::Geometry const& a_geom,
                      amrex::EB2::GeometryShop<F> a_geometry_shop)
    {
      int const eb_req_lev(0);
      int const max_lev(2);

      amrex::EB2::Build(a_geometry_shop, a_geom, eb_req_lev, max_lev);
      const amrex::EB2::IndexSpace& ebis = amrex::EB2::IndexSpace::top();
      m_boundary_level = &(ebis.getLevel(a_geom));
    }

    inline amrex::FabArray<amrex::EBCellFlagFab>&
    getMutableCellFlags (const amrex::EBFArrayBoxFactory& ebfact)
    {
      const amrex::FabArray<amrex::EBCellFlagFab>& cell_flags_view = ebfact.getMultiEBCellFlagFab();
      return const_cast<amrex::FabArray<amrex::EBCellFlagFab>&>(cell_flags_view);
    }

    inline amrex::MultiFab&
    getMutableVolumeFrac (const amrex::EBFArrayBoxFactory& ebfact)
    {
      const amrex::MultiFab& vol_frac_view = ebfact.getVolFrac();
      return const_cast<amrex::MultiFab&>(vol_frac_view);
    }

    inline amrex::MultiCutFab&
    getMutableCentroid (const amrex::EBFArrayBoxFactory& ebfact)
    {
      const amrex::MultiCutFab& centroid_view = ebfact.getCentroid();
      return const_cast<amrex::MultiCutFab&>(centroid_view);
    }

    inline amrex::Array<amrex::MultiCutFab*, AMREX_SPACEDIM>
    getMutableAreaFrac (const amrex::EBFArrayBoxFactory& ebfact)
    {
      auto area_frac_view = ebfact.getAreaFrac();
      amrex::Array<amrex::MultiCutFab*, AMREX_SPACEDIM> afrac;
      for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
          afrac[dir] = const_cast<amrex::MultiCutFab*>(area_frac_view[dir]);
      }
      return afrac;
    }

    inline amrex::Array<amrex::MultiCutFab*, AMREX_SPACEDIM>
    getMutableFaceCentroid (const amrex::EBFArrayBoxFactory& ebfact)
    {
      auto face_centroid_view = ebfact.getFaceCent();
      amrex::Array<amrex::MultiCutFab*, AMREX_SPACEDIM> fcent;
      for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
          fcent[dir] = const_cast<amrex::MultiCutFab*>(face_centroid_view[dir]);
      }
      return fcent;
    }

};
#endif
