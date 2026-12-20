#ifndef ATMSIM_CUTCELL_DATA_H_
#define ATMSIM_CUTCELL_DATA_H_

#include <memory>

#include <AMReX_Geometry.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_BoxArray.H>

#include <AMReX_EB2.H>
#include <AMReX_EBFabFactory.H>

class cutcell_data_
{
  public:

    cutcell_data_ ();
    ~cutcell_data_ () = default;

    void clear ();

    void define ( int const& a_level,
                  int const& a_axis_index,
                  amrex::Geometry            const& a_geom,
                  amrex::BoxArray            const& a_grids,
                  amrex::DistributionMapping const& a_dmap,
                  amrex::Vector<int>         const& a_ngrow,
                  amrex::EBFArrayBoxFactory  const* a_factory);

    void set_verbose ( ) { m_verbose = 1; }

    [[nodiscard]] const amrex::FabArray<amrex::EBCellFlagFab>& getMultiEBCellFlagFab () const;
    [[nodiscard]] const amrex::MultiFab& getVolFrac () const;
    [[nodiscard]] const amrex::MultiFab& getCentroid () const;
    [[nodiscard]] const amrex::MultiFab& getBndryArea () const;
    [[nodiscard]] const amrex::MultiFab& getBndryCent () const;
    [[nodiscard]] const amrex::MultiFab& getBndryNormal () const;

    [[nodiscard]] amrex::Array<const amrex::MultiFab*, AMREX_SPACEDIM> getAreaFrac () const;
    [[nodiscard]] amrex::Array<const amrex::MultiFab*, AMREX_SPACEDIM> getFaceCent () const;

  private:

    int m_verbose;


    std::unique_ptr<amrex::FabArray<amrex::EBCellFlagFab>> m_cellflags;
    std::unique_ptr<amrex::MultiFab> m_volfrac;
    std::unique_ptr<amrex::MultiFab> m_vol_centroid;
    std::unique_ptr<amrex::MultiFab> m_bndryarea;
    std::unique_ptr<amrex::MultiFab> m_bndrycent;
    std::unique_ptr<amrex::MultiFab> m_bndrynorm;

    amrex::Array<std::unique_ptr<amrex::MultiFab>,AMREX_SPACEDIM> m_areafrac;
    amrex::Array<std::unique_ptr<amrex::MultiFab>,AMREX_SPACEDIM> m_facecent;

};

#endif
