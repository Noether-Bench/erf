#include <AMReX_BoxList.H>
#include <AMReX_ParmParse.H>
#include <AtmSim_EmbBoundAux.H>
#include <AtmSim_EmbBoundCutCell.H>
#include <AMReX_MultiFabUtil.H>

using namespace amrex;

cutcell_data_::
cutcell_data_ ()
  : m_verbose(0)
{}

void
cutcell_data_::
define ( [[maybe_unused]] int const& a_level,
        int const& a_axis_index,
        Geometry            const& a_geom,
        BoxArray            const& a_grids,
        DistributionMapping const& a_dmap,
        Vector<int>         const& a_ngrow,
        EBFArrayBoxFactory  const* a_factory)
{

  Real small_volfrac = Real(1.e-14);
  ParmParse pp("eb2");
  pp.queryAdd("small_volfrac", small_volfrac);
  const Real near_zero_tol = Real(10)*machine_epsilon;

  const IntVect unit_dir(IntVect::TheDimensionVector(a_axis_index));

  const BoxArray& staggered_grids = amrex::convert(a_grids, unit_dir);

  m_cellflags = std::make_unique<FabArray<EBCellFlagFab>>(staggered_grids, a_dmap, 1, a_ngrow[0], MFInfo(),
                                                          DefaultFabFactory<EBCellFlagFab>());

  m_cellflags->setVal(EBCellFlag::TheDefaultCell());
  for (MFIter mfi(*m_cellflags, false); mfi.isValid(); ++mfi) {
    auto& fab = (*m_cellflags)[mfi];
    fab.setType(FabType::singlevalued);
  }

  m_volfrac = std::make_unique<MultiFab>(staggered_grids, a_dmap, 1, a_ngrow[1], MFInfo(), FArrayBoxFactory());
  m_vol_centroid = std::make_unique<MultiFab>(staggered_grids, a_dmap, AMREX_SPACEDIM, a_ngrow[2], MFInfo(), FArrayBoxFactory());

  for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
    m_areafrac[idim] = std::make_unique<MultiFab>(a_grids, a_dmap,                1, a_ngrow[1]+1, MFInfo(), FArrayBoxFactory());
    m_facecent[idim] = std::make_unique<MultiFab>(a_grids, a_dmap, AMREX_SPACEDIM-1, a_ngrow[2], MFInfo(), FArrayBoxFactory());
  }

  m_bndryarea = std::make_unique<MultiFab>(staggered_grids, a_dmap, 1, a_ngrow[2], MFInfo(), FArrayBoxFactory());
  m_bndrycent = std::make_unique<MultiFab>(staggered_grids, a_dmap, AMREX_SPACEDIM, a_ngrow[2], MFInfo(), FArrayBoxFactory());
  m_bndrynorm = std::make_unique<MultiFab>(staggered_grids, a_dmap, AMREX_SPACEDIM, a_ngrow[2], MFInfo(), FArrayBoxFactory());

  m_volfrac->setVal(0.0);
  m_vol_centroid->setVal(0.0);

  for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
    m_areafrac[idim]->setVal(0.0);
    m_facecent[idim]->setVal(0.0);
  }

  m_bndryarea->setVal(0.0);
  m_bndrycent->setVal(0.0);
  m_bndrynorm->setVal(0.0);

  const auto& cell_type_map = a_factory->getMultiEBCellFlagFab();

  for (MFIter mfi(*m_cellflags, false); mfi.isValid(); ++mfi) {

    const Box& bx = mfi.validbox();
    const Box& grown_tile = mfi.growntilebox();
    const Box tbx = mfi.nodaltilebox(a_axis_index);
    const Box domain = surroundingNodes(a_geom.Domain(), a_axis_index);

    GpuArray<Real, AMREX_SPACEDIM> dx = a_geom.CellSizeArray();
    bool periodic_dir   = a_geom.isPeriodic(a_axis_index);

    Array4<EBCellFlag> const& aux_cell_type  = m_cellflags->array(mfi);
    Array4<Real>       const& aux_vol_fraction = m_volfrac->array(mfi);
    Array4<Real>       const& aux_face_aperture_x = m_areafrac[0]->array(mfi);
    Array4<Real>       const& aux_face_aperture_y = m_areafrac[1]->array(mfi);
    Array4<Real>       const& aux_face_aperture_z = m_areafrac[2]->array(mfi);

    if (cell_type_map[mfi].getType(bx) == FabType::covered ) {

      ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
      {
        aux_cell_type(i,j,k).setCovered();
        aux_cell_type(i,j,k).setDisconnected();
        if (i==bx.bigEnd(0)) {
          aux_cell_type(i+1,j,k).setCovered();
        }
        if (j==bx.bigEnd(1)) {
          aux_cell_type(i,j+1,k).setCovered();
        }
        if (k==bx.bigEnd(2)) {
          aux_cell_type(i,j,k+1).setCovered();
        }
      });

    } else if (cell_type_map[mfi].getType(bx) == FabType::regular ) {

      ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
      {
        aux_cell_type(i,j,k).setRegular();
        aux_cell_type(i,j,k).setDisconnected();
        aux_vol_fraction(i,j,k) = one;
        aux_face_aperture_x(i,j,k) = one;
        aux_face_aperture_y(i,j,k) = one;
        aux_face_aperture_z(i,j,k) = one;
        if (i==bx.bigEnd(0)) {
          aux_cell_type(i+1,j,k).setRegular();
          aux_vol_fraction(i+1,j,k) = one;
          aux_face_aperture_x(i+1,j,k) = one;
        }
        if (j==bx.bigEnd(1)) {
          aux_cell_type(i,j+1,k).setRegular();
          aux_vol_fraction(i,j+1,k) = one;
          aux_face_aperture_y(i,j+1,k) = one;
        }
        if (k==bx.bigEnd(2)) {
          aux_cell_type(i,j,k+1).setRegular();
          aux_vol_fraction(i,j,k+1) = one;
          aux_face_aperture_z(i,j,k+1) = one;
        }
      });

    } else if (cell_type_map[mfi].getType(bx) == FabType::singlevalued ) {


      Array4<EBCellFlag const> const& flag = cell_type_map.const_array(mfi);
      Array4<Real const> const& afrac = (a_factory->getAreaFrac()[a_axis_index])->const_array(mfi);
      Array4<Real const> const& bnorm = a_factory->getBndryNormal()[mfi].const_array();
      Array4<Real const> const& bcent = a_factory->getBndryCent()[mfi].const_array();

      Array4<Real>       const& aux_vol_centroid = m_vol_centroid->array(mfi);
      Array4<Real>       const& aux_face_centroid_x = m_facecent[0]->array(mfi);
      Array4<Real>       const& aux_face_centroid_y = m_facecent[1]->array(mfi);
      Array4<Real>       const& aux_face_centroid_z = m_facecent[2]->array(mfi);
      Array4<Real>       const& aux_bndry_area = m_bndryarea->array(mfi);
      Array4<Real>       const& aux_bndry_centroid = m_bndrycent->array(mfi);
      Array4<Real>       const& aux_bndry_normal = m_bndrynorm->array(mfi);

      Box ghosted_domain = domain;
      for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        if (a_geom.isPeriodic(idim)) {
          ghosted_domain.grow(idim, a_ngrow[0]);
        }
      }

      const IntVect ghosted_lo_corner = ghosted_domain.smallEnd();
      const IntVect ghosted_hi_corner = ghosted_domain.bigEnd();

      BoxList remainder_boxes = boxDiff(grown_tile, bx);
      for (const Box& b : remainder_boxes) {
        ParallelFor(b, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
          if ( i < ghosted_lo_corner[0] || i > ghosted_hi_corner[0] ||
               j < ghosted_lo_corner[1] || j > ghosted_hi_corner[1] ||
               k < ghosted_lo_corner[2] || k > ghosted_hi_corner[2] ) {
            aux_cell_type(i,j,k).setCovered();
            aux_cell_type(i,j,k).setDisconnected();
          }
        });
      }

#ifndef AMREX_USE_GPU
      int const verbose=m_verbose;
#endif

      ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
      {
        aux_cell_type(i,j,k).setCovered();
        aux_cell_type(i,j,k).setDisconnected();

        if (i==bx.bigEnd(0)) {
          aux_cell_type(i+1,j,k).setCovered();
        }
        if (j==bx.bigEnd(1)) {
          aux_cell_type(i,j+1,k).setCovered();
        }
        if (k==bx.bigEnd(2)) {
          aux_cell_type(i,j,k+1).setCovered();
        }

        IntVect hi_cell_index(i,j,k);
        IntVect lo_corners(hi_cell_index - unit_dir);

        bool lower_cell_covered = flag(lo_corners).isCovered();
        bool hi_side_covered = flag(hi_cell_index).isCovered();
        bool lo_regular = flag(lo_corners).isRegular();
        bool hi_regular = flag(hi_cell_index).isRegular();
        bool lo_graph_cut = flag(lo_corners).isSingleValued();
        bool hi_graph_cut = flag(hi_cell_index).isSingleValued();

        const bool on_lo_domain_edge = (!periodic_dir && hi_cell_index[a_axis_index]==domain.smallEnd(a_axis_index));
        const bool on_hi_domain_edge = (!periodic_dir && hi_cell_index[a_axis_index]==domain.bigEnd(a_axis_index));


        if (on_lo_domain_edge) {
          if (hi_side_covered) {
            lower_cell_covered = true;
            lo_regular = false;
            lo_graph_cut = false;
          } else if (hi_regular) {
            lower_cell_covered = false;
            lo_regular = true;
            lo_graph_cut = false;
          } else if (hi_graph_cut) {
            if (almostEqual(afrac(i,j,k),zero)) {
              lower_cell_covered = true;
              lo_regular = false;
              lo_graph_cut = false;
            } else if (almostEqual(afrac(i,j,k),one)) {
              lower_cell_covered = false;
              lo_regular = true;
              lo_graph_cut = false;
            } else {
              lower_cell_covered = false;
              lo_regular = false;
              lo_graph_cut = true;
              lo_corners = hi_cell_index;
            }
          }
        }


        if (on_hi_domain_edge) {
          if (lower_cell_covered) {
            hi_side_covered = true;
            hi_regular = false;
            hi_graph_cut = false;
          } else if (lo_regular) {
            hi_side_covered = false;
            hi_regular = true;
            hi_graph_cut = false;
          } else if (lo_graph_cut) {
            if (almostEqual(afrac(i,j,k),zero)) {
              hi_side_covered = true;
              hi_regular = false;
              hi_graph_cut = false;
            } else if (almostEqual(afrac(i,j,k),one)) {
              hi_side_covered = false;
              hi_regular = true;
              hi_graph_cut = false;
            } else {
              hi_side_covered = false;
              hi_regular = false;
              hi_graph_cut = true;
              hi_cell_index = lo_corners;
            }
          }
        }

        if ( lower_cell_covered && hi_side_covered) {


        } else if ( lo_regular && hi_regular) {

          aux_cell_type(i,j,k).setRegular();
          aux_cell_type(i,j,k).setConnected();

          aux_vol_fraction(i,j,k) = one;

          aux_face_aperture_x(i,j,k) = one;
          aux_face_aperture_y(i,j,k) = one;
          aux_face_aperture_z(i,j,k) = one;

          if (i==bx.bigEnd(0)) {
            aux_face_aperture_x(i+1,j,k) = one;
          }
          if (j==bx.bigEnd(1)) {
            aux_face_aperture_y(i,j+1,k) = one;
          }
          if (k==bx.bigEnd(2)) {
            aux_face_aperture_z(i,j,k+1) = one;
          }

        } else {

#ifndef AMREX_USE_GPU
          if (verbose) { Print() << "\ncell: " << amrex::IntVect(i,j,k) << "\n"; }
#endif
          Array<Real,AMREX_SPACEDIM> lo_arr = {-half_value,-half_value,-half_value};
          Array<Real,AMREX_SPACEDIM> hi_arr = { half_value, half_value, half_value};



          RealVect lo_bndry_point (bcent(lo_corners,0), bcent(lo_corners,1), bcent(lo_corners,2));
          RealVect lo_bndry_normal(bnorm(lo_corners,0), bnorm(lo_corners,1), bnorm(lo_corners,2));

          if (on_lo_domain_edge) {
            lo_bndry_point[a_axis_index] += one;
          }

          if (lo_graph_cut ) {
            Real scaled_norm_x = bnorm(lo_corners,0) * dx[0];
            Real scaled_norm_y = bnorm(lo_corners,1) * dx[1];
            Real scaled_norm_z = bnorm(lo_corners,2) * dx[2];

            Real norm = std::sqrt( scaled_norm_x*scaled_norm_x + scaled_norm_y*scaled_norm_y + scaled_norm_z*scaled_norm_z);

            RealVect unit_bndry_normal ( scaled_norm_x / norm, scaled_norm_y / norm, scaled_norm_z / norm);

            lo_bndry_normal = unit_bndry_normal;
          }

          lo_arr[a_axis_index] = zero;
          hi_arr[a_axis_index] = half_value;
          RealBox lo_region(lo_arr.data(), hi_arr.data());

          cut_cell_geometry_ lo_cut_cell(flag(lo_corners), lo_region, lo_bndry_point, lo_bndry_normal);

          AMREX_ASSERT( !lower_cell_covered || lo_cut_cell.isCovered() );
          AMREX_ASSERT( !lo_regular || lo_cut_cell.isRegular() );


          RealVect hi_bndry_point (bcent(hi_cell_index,0), bcent(hi_cell_index,1), bcent(hi_cell_index,2));
          RealVect hi_bndry_normal(bnorm(hi_cell_index,0), bnorm(hi_cell_index,1), bnorm(hi_cell_index,2));

          if (on_hi_domain_edge) {
            hi_bndry_point[a_axis_index] += -one;
          }

          if (hi_graph_cut ) {
            Real scaled_norm_x = bnorm(hi_cell_index,0) * dx[0];
            Real scaled_norm_y = bnorm(hi_cell_index,1) * dx[1];
            Real scaled_norm_z = bnorm(hi_cell_index,2) * dx[2];

            Real norm = std::sqrt( scaled_norm_x*scaled_norm_x + scaled_norm_y*scaled_norm_y + scaled_norm_z*scaled_norm_z);

            RealVect unit_bndry_normal ( scaled_norm_x / norm, scaled_norm_y / norm, scaled_norm_z / norm);

            hi_bndry_normal = unit_bndry_normal;
          }

          lo_arr[a_axis_index] = -half_value;
          hi_arr[a_axis_index] =  zero;
          RealBox hi_region(lo_arr.data(), hi_arr.data());

          cut_cell_geometry_ hi_cut_cell(flag(hi_cell_index), hi_region, hi_bndry_point, hi_bndry_normal);

          AMREX_ASSERT( !hi_side_covered || hi_cut_cell.isCovered() );
          AMREX_ASSERT( !hi_regular || hi_cut_cell.isRegular() );



          if (lo_cut_cell.isCovered() && hi_cut_cell.isCovered()) {


          } else if (lo_cut_cell.isRegular() && hi_cut_cell.isRegular()) {

            aux_cell_type(i,j,k).setRegular();
            aux_cell_type(i,j,k).setConnected();

            aux_vol_fraction(i,j,k) = one;

            aux_face_aperture_x(i,j,k) = one;
            aux_face_aperture_y(i,j,k) = one;
            aux_face_aperture_z(i,j,k) = one;

            aux_face_centroid_x(i,j,k,0) = zero; aux_face_centroid_x(i,j,k,1) = zero;
            aux_face_centroid_y(i,j,k,0) = zero; aux_face_centroid_y(i,j,k,1) = zero;
            aux_face_centroid_z(i,j,k,0) = zero; aux_face_centroid_z(i,j,k,1) = zero;

            if (i==bx.bigEnd(0)) {
              aux_face_aperture_x(i+1,j,k) = one;
              aux_face_centroid_x(i+1,j,k,0) = zero; aux_face_centroid_x(i+1,j,k,1) = zero;
            }
            if (j==bx.bigEnd(1)) {
              aux_face_aperture_y(i,j+1,k) = one;
              aux_face_centroid_y(i,j+1,k,0) = zero; aux_face_centroid_y(i,j+1,k,1) = zero;
            }
            if (k==bx.bigEnd(2)) {
              aux_face_aperture_z(i,j,k+1) = one;
              aux_face_centroid_z(i,j,k+1,0) = zero; aux_face_centroid_z(i,j,k+1,1) = zero;
            }

          } else if ( (lo_cut_cell.isRegular() && hi_cut_cell.isCovered())
                   || (lo_cut_cell.isCovered() && hi_cut_cell.isRegular()) ) {

#ifndef AMREX_USE_GPU
            Print()<< "cutcell_data_ / Check: Regular and Covered cut cells are facing each other." << std::endl;
#endif

          } else {


            aux_cell_type(i,j,k).setSingleValued();


            Real lo_cut_volume {lo_cut_cell.volume()}; AMREX_ASSERT(lo_cut_volume >= zero && lo_cut_volume <= half_value);
            Real hi_cut_volume {hi_cut_cell.volume()}; AMREX_ASSERT(hi_cut_volume >= zero && hi_cut_volume <= half_value);

            aux_vol_fraction(i,j,k) = lo_cut_volume + hi_cut_volume;



            RealVect lo_vol_centroid {lo_cut_cell.cellCentroid()};
            RealVect hi_vol_centroid {hi_cut_cell.cellCentroid()};

            lo_vol_centroid[a_axis_index] = lo_vol_centroid[a_axis_index] - half_value;
            hi_vol_centroid[a_axis_index] = hi_vol_centroid[a_axis_index] + half_value;

            aux_vol_centroid(i,j,k,0) = ( lo_cut_volume * lo_vol_centroid[0] + hi_cut_volume * hi_vol_centroid[0] ) / aux_vol_fraction(i,j,k);
            aux_vol_centroid(i,j,k,1) = ( lo_cut_volume * lo_vol_centroid[1] + hi_cut_volume * hi_vol_centroid[1] ) / aux_vol_fraction(i,j,k);
            aux_vol_centroid(i,j,k,2) = ( lo_cut_volume * lo_vol_centroid[2] + hi_cut_volume * hi_vol_centroid[2] ) / aux_vol_fraction(i,j,k);


            Real lo_low_area_x {lo_cut_cell.lowFaceArea(0)};
            Real lo_low_area_y {lo_cut_cell.lowFaceArea(1)};
            Real lo_low_area_z {lo_cut_cell.lowFaceArea(2)};

            Real hi_low_area_x {hi_cut_cell.lowFaceArea(0)};
            Real hi_low_area_y {hi_cut_cell.lowFaceArea(1)};
            Real hi_low_area_z {hi_cut_cell.lowFaceArea(2)};

            aux_face_aperture_x(i,j,k) = (a_axis_index == 0) ? lo_low_area_x : lo_low_area_x + hi_low_area_x;
            aux_face_aperture_y(i,j,k) = (a_axis_index == 1) ? lo_low_area_y : lo_low_area_y + hi_low_area_y;
            aux_face_aperture_z(i,j,k) = (a_axis_index == 2) ? lo_low_area_z : lo_low_area_z + hi_low_area_z;

            if (i==bx.bigEnd(0)) {
              Real lo_high_area_x {lo_cut_cell.highFaceArea(0)};
              Real hi_high_area_x {hi_cut_cell.highFaceArea(0)};
              aux_face_aperture_x(i+1,j,k) = (a_axis_index == 0) ? hi_high_area_x : lo_high_area_x + hi_high_area_x;
            }
            if (j==bx.bigEnd(1)) {
              Real lo_high_area_y {lo_cut_cell.highFaceArea(1)};
              Real hi_high_area_y {hi_cut_cell.highFaceArea(1)};
              aux_face_aperture_y(i,j+1,k) = (a_axis_index == 1) ? hi_high_area_y : lo_high_area_y + hi_high_area_y;
            }
            if (k==bx.bigEnd(2)) {
              Real lo_high_area_z {lo_cut_cell.highFaceArea(2)};
              Real hi_high_area_z {hi_cut_cell.highFaceArea(2)};
              aux_face_aperture_z(i,j,k+1) = (a_axis_index == 2) ? hi_high_area_z : lo_high_area_z + hi_high_area_z;
            }



            RealVect lo_low_centroid_x {lo_cut_cell.lowFaceCentroid(0)};
            RealVect lo_low_centroid_y {lo_cut_cell.lowFaceCentroid(1)};
            RealVect lo_low_centroid_z {lo_cut_cell.lowFaceCentroid(2)};

            RealVect hi_low_centroid_x {hi_cut_cell.lowFaceCentroid(0)};
            RealVect hi_low_centroid_y {hi_cut_cell.lowFaceCentroid(1)};
            RealVect hi_low_centroid_z {hi_cut_cell.lowFaceCentroid(2)};

            if (a_axis_index == 0) {
              aux_face_centroid_x(i,j,k,0) = lo_low_centroid_x[1];
              aux_face_centroid_x(i,j,k,1) = lo_low_centroid_x[2];
              aux_face_centroid_y(i,j,k,0) = (aux_face_aperture_y(i,j,k) > zero)
                                    ? ( lo_low_area_y * (lo_low_centroid_y[0] - half_value)
                                      + hi_low_area_y * (hi_low_centroid_y[0] + half_value) ) / aux_face_aperture_y(i,j,k)
                                    : zero;
              aux_face_centroid_y(i,j,k,1) = (aux_face_aperture_y(i,j,k) > zero)
                                    ? ( lo_low_area_y * lo_low_centroid_y[2]
                                      + hi_low_area_y * hi_low_centroid_y[2] ) / aux_face_aperture_y(i,j,k)
                                    : zero;
              aux_face_centroid_z(i,j,k,0) = (aux_face_aperture_z(i,j,k) > zero)
                                    ? ( lo_low_area_z * (lo_low_centroid_z[0] - half_value)
                                      + hi_low_area_z * (hi_low_centroid_z[0] + half_value) ) / aux_face_aperture_z(i,j,k)
                                    : zero;
              aux_face_centroid_z(i,j,k,1) = (aux_face_aperture_z(i,j,k) > zero)
                                    ? ( lo_low_area_z * lo_low_centroid_z[1]
                                      + hi_low_area_z * hi_low_centroid_z[1] ) / aux_face_aperture_z(i,j,k)
                                    : zero;
            } else if (a_axis_index == 1) {
              aux_face_centroid_x(i,j,k,0) = (aux_face_aperture_x(i,j,k) > zero)
                                    ? ( lo_low_area_x * (lo_low_centroid_x[1] - half_value)
                                      + hi_low_area_x * (hi_low_centroid_x[1] + half_value) ) / aux_face_aperture_x(i,j,k)
                                    : zero;
              aux_face_centroid_x(i,j,k,1) = (aux_face_aperture_x(i,j,k) > zero)
                                    ? ( lo_low_area_x * lo_low_centroid_x[2]
                                      + hi_low_area_x * hi_low_centroid_x[2] ) / aux_face_aperture_x(i,j,k)
                                    : zero;
              aux_face_centroid_y(i,j,k,0) = lo_low_centroid_y[0];
              aux_face_centroid_y(i,j,k,1) = lo_low_centroid_y[2];
              aux_face_centroid_z(i,j,k,0) = (aux_face_aperture_z(i,j,k) > zero)
                                    ? ( lo_low_area_z * lo_low_centroid_z[0]
                                      + hi_low_area_z * hi_low_centroid_z[0] ) / aux_face_aperture_z(i,j,k)
                                    : zero;
              aux_face_centroid_z(i,j,k,1) = (aux_face_aperture_z(i,j,k) > zero)
                                    ? ( lo_low_area_z * (lo_low_centroid_z[1] - half_value)
                                      + hi_low_area_z * (hi_low_centroid_z[1] + half_value) ) / aux_face_aperture_z(i,j,k)
                                    : zero;
            } else if (a_axis_index == 2) {
              aux_face_centroid_x(i,j,k,0) = (aux_face_aperture_x(i,j,k) > zero)
                                    ? ( lo_low_area_x * lo_low_centroid_x[1]
                                      + hi_low_area_x * hi_low_centroid_x[1] ) / aux_face_aperture_x(i,j,k)
                                    : zero;
              aux_face_centroid_x(i,j,k,1) = (aux_face_aperture_x(i,j,k) > zero)
                                    ? ( lo_low_area_x * (lo_low_centroid_x[2] - half_value)
                                      + hi_low_area_x * (hi_low_centroid_x[2] + half_value) ) / aux_face_aperture_x(i,j,k)
                                    : zero;
              aux_face_centroid_y(i,j,k,0) = (aux_face_aperture_y(i,j,k) > zero)
                                    ? ( lo_low_area_y * lo_low_centroid_y[0]
                                      + hi_low_area_y * hi_low_centroid_y[0] ) / aux_face_aperture_y(i,j,k)
                                    : zero;
              aux_face_centroid_y(i,j,k,1) = (aux_face_aperture_y(i,j,k) > zero)
                                    ? ( lo_low_area_y * (lo_low_centroid_y[2] - half_value)
                                      + hi_low_area_y * (hi_low_centroid_y[2] + half_value) ) / aux_face_aperture_y(i,j,k)
                                    : zero;
              aux_face_centroid_z(i,j,k,0) = lo_low_centroid_z[0];
              aux_face_centroid_z(i,j,k,1) = lo_low_centroid_z[1];
            }

            if (i==bx.bigEnd(0)) {
              Real lo_high_area_x {lo_cut_cell.highFaceArea(0)};
              Real hi_high_area_x {hi_cut_cell.highFaceArea(0)};
              RealVect lo_high_centroid_x {lo_cut_cell.highFaceCentroid(0)};
              RealVect hi_high_centroid_x {hi_cut_cell.highFaceCentroid(0)};
              if (a_axis_index == 0) {
                aux_face_centroid_x(i+1,j,k,0) = hi_high_centroid_x[1];
                aux_face_centroid_x(i+1,j,k,1) = hi_high_centroid_x[2];
              } else if (a_axis_index == 1) {
                aux_face_centroid_x(i+1,j,k,0) = (aux_face_aperture_x(i+1,j,k) > zero)
                                      ? ( lo_high_area_x * (lo_high_centroid_x[1] - half_value)
                                        + hi_high_area_x * (hi_high_centroid_x[1] + half_value) ) / aux_face_aperture_x(i+1,j,k)
                                      : zero;
                aux_face_centroid_x(i+1,j,k,1) = (aux_face_aperture_x(i+1,j,k) > zero)
                                      ? ( lo_high_area_x * lo_high_centroid_x[2]
                                        + hi_high_area_x * hi_high_centroid_x[2] ) / aux_face_aperture_x(i+1,j,k)
                                      : zero;
              } else if (a_axis_index == 2) {
                aux_face_centroid_x(i+1,j,k,0) = (aux_face_aperture_x(i+1,j,k) > zero)
                                      ? ( lo_high_area_x * lo_high_centroid_x[1]
                                        + hi_high_area_x * hi_high_centroid_x[1] ) / aux_face_aperture_x(i+1,j,k)
                                      : zero;
                aux_face_centroid_x(i+1,j,k,1) = (aux_face_aperture_x(i+1,j,k) > zero)
                                      ? ( lo_high_area_x * (lo_high_centroid_x[2] - half_value)
                                        + hi_high_area_x * (hi_high_centroid_x[2] + half_value) ) / aux_face_aperture_x(i+1,j,k)
                                      : zero;
              }
            }
            if (j==bx.bigEnd(1)) {
              Real lo_high_area_y {lo_cut_cell.highFaceArea(1)};
              Real hi_high_area_y {hi_cut_cell.highFaceArea(1)};
              RealVect lo_high_centroid_y {lo_cut_cell.highFaceCentroid(1)};
              RealVect hi_high_centroid_y {hi_cut_cell.highFaceCentroid(1)};
              if (a_axis_index == 0) {
                aux_face_centroid_y(i,j+1,k,0) = (aux_face_aperture_y(i,j+1,k) > zero)
                                      ? ( lo_high_area_y * (lo_high_centroid_y[0] - half_value)
                                        + hi_high_area_y * (hi_high_centroid_y[0] + half_value) ) / aux_face_aperture_y(i,j+1,k)
                                      : zero;
                aux_face_centroid_y(i,j+1,k,1) = (aux_face_aperture_y(i,j+1,k) > zero)
                                      ? ( lo_high_area_y * lo_high_centroid_y[2]
                                        + hi_high_area_y * hi_high_centroid_y[2] ) / aux_face_aperture_y(i,j+1,k)
                                      : zero;
              } else if (a_axis_index == 1) {
                aux_face_centroid_y(i,j+1,k,0) = hi_high_centroid_y[0];
                aux_face_centroid_y(i,j+1,k,1) = hi_high_centroid_y[2];
              } else if (a_axis_index == 2) {
                aux_face_centroid_y(i,j+1,k,0) = (aux_face_aperture_y(i,j+1,k) > zero)
                                      ? ( lo_high_area_y * lo_high_centroid_y[0]
                                        + hi_high_area_y * hi_high_centroid_y[0] ) / aux_face_aperture_y(i,j+1,k)
                                      : zero;
                aux_face_centroid_y(i,j+1,k,1) = (aux_face_aperture_y(i,j+1,k) > zero)
                                      ? ( lo_high_area_y * (lo_high_centroid_y[2] - half_value)
                                        + hi_high_area_y * (hi_high_centroid_y[2] + half_value) ) / aux_face_aperture_y(i,j+1,k)
                                      : zero;
              }
            }
            if (k==bx.bigEnd(2)) {
              Real lo_high_area_z {lo_cut_cell.highFaceArea(2)};
              Real hi_high_area_z {hi_cut_cell.highFaceArea(2)};
              RealVect lo_high_centroid_z {lo_cut_cell.highFaceCentroid(2)};
              RealVect hi_high_centroid_z {hi_cut_cell.highFaceCentroid(2)};
              if (a_axis_index == 0) {
                aux_face_centroid_z(i,j,k+1,0) = (aux_face_aperture_z(i,j,k+1) > zero)
                                      ? ( lo_high_area_z * (lo_high_centroid_z[0] - half_value)
                                        + hi_high_area_z * (hi_high_centroid_z[0] + half_value) ) / aux_face_aperture_z(i,j,k+1)
                                      : zero;
                aux_face_centroid_z(i,j,k+1,1) = (aux_face_aperture_z(i,j,k+1) > zero)
                                      ? ( lo_high_area_z * lo_high_centroid_z[1]
                                        + hi_high_area_z * hi_high_centroid_z[1] ) / aux_face_aperture_z(i,j,k+1)
                                      : zero;
              } else if (a_axis_index == 1) {
                aux_face_centroid_z(i,j,k+1,0) = (aux_face_aperture_z(i,j,k+1) > zero)
                                      ? ( lo_high_area_z * lo_high_centroid_z[0]
                                        + hi_high_area_z * hi_high_centroid_z[0] ) / aux_face_aperture_z(i,j,k+1)
                                      : zero;
                aux_face_centroid_z(i,j,k+1,1) = (aux_face_aperture_z(i,j,k+1) > zero)
                                      ? ( lo_high_area_z * (lo_high_centroid_z[1] - half_value)
                                        + hi_high_area_z * (hi_high_centroid_z[1] + half_value) ) / aux_face_aperture_z(i,j,k+1)
                                      : zero;
              } else if (a_axis_index == 2) {
                aux_face_centroid_z(i,j,k+1,0) = hi_high_centroid_z[0];
                aux_face_centroid_z(i,j,k+1,1) = hi_high_centroid_z[1];
              }
            }


            Real lo_bndry_area {lo_cut_cell.cutFaceArea()};
            Real hi_bndry_area {hi_cut_cell.cutFaceArea()};

            aux_bndry_area(i,j,k) = lo_bndry_area + hi_bndry_area;


            RealVect lo_bndry_centroid {lo_cut_cell.cutFaceCentroid()};
            RealVect hi_bndry_centroid {hi_cut_cell.cutFaceCentroid()};

            if (a_axis_index == 0) {
              aux_bndry_centroid(i,j,k,0) = ( lo_bndry_area * (lo_bndry_centroid[0]-half_value) + hi_bndry_area * (hi_bndry_centroid[0]+half_value) ) / aux_bndry_area(i,j,k);
              aux_bndry_centroid(i,j,k,1) = ( lo_bndry_area * lo_bndry_centroid[1] + hi_bndry_area * hi_bndry_centroid[1] ) / aux_bndry_area(i,j,k);
              aux_bndry_centroid(i,j,k,2) = ( lo_bndry_area * lo_bndry_centroid[2] + hi_bndry_area * hi_bndry_centroid[2] ) / aux_bndry_area(i,j,k);
            } else if (a_axis_index == 1) {
              aux_bndry_centroid(i,j,k,0) = ( lo_bndry_area * lo_bndry_centroid[0] + hi_bndry_area * hi_bndry_centroid[0] ) / aux_bndry_area(i,j,k);
              aux_bndry_centroid(i,j,k,1) = ( lo_bndry_area * (lo_bndry_centroid[1]-half_value) + hi_bndry_area * (hi_bndry_centroid[1]+half_value) ) / aux_bndry_area(i,j,k);
              aux_bndry_centroid(i,j,k,2) = ( lo_bndry_area * lo_bndry_centroid[2] + hi_bndry_area * hi_bndry_centroid[2] ) / aux_bndry_area(i,j,k);
            } else if (a_axis_index == 2) {
              aux_bndry_centroid(i,j,k,0) = ( lo_bndry_area * lo_bndry_centroid[0] + hi_bndry_area * hi_bndry_centroid[0] ) / aux_bndry_area(i,j,k);
              aux_bndry_centroid(i,j,k,1) = ( lo_bndry_area * lo_bndry_centroid[1] + hi_bndry_area * hi_bndry_centroid[1] ) / aux_bndry_area(i,j,k);
              aux_bndry_centroid(i,j,k,2) = ( lo_bndry_area * (lo_bndry_centroid[2]-half_value) + hi_bndry_area * (hi_bndry_centroid[2]+half_value) ) / aux_bndry_area(i,j,k);
            }


            RealVect eb_normal = ( lo_bndry_area * lo_bndry_normal + hi_bndry_area * hi_bndry_normal )/ aux_bndry_area(i,j,k);

            aux_bndry_normal(i,j,k,0) = eb_normal[0];
            aux_bndry_normal(i,j,k,1) = eb_normal[1];
            aux_bndry_normal(i,j,k,2) = eb_normal[2];

          }

        }

      });

      ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
      {
        if (aux_vol_fraction(i,j,k) < small_volfrac)
        {
          aux_vol_fraction(i,j,k)   = zero;
        }
      });

    }

  }

  m_volfrac->FillBoundary(a_geom.periodicity());

  for (MFIter mfi(*m_cellflags, false); mfi.isValid(); ++mfi) {

    const Box& bx = mfi.validbox();
    const Box& grown_tile = mfi.growntilebox();

    Array4<EBCellFlag> const& aux_cell_type  = m_cellflags->array(mfi);
    Array4<Real>       const& aux_vol_fraction = m_volfrac->array(mfi);
    Array4<Real>       const& aux_face_aperture_x = m_areafrac[0]->array(mfi);
    Array4<Real>       const& aux_face_aperture_y = m_areafrac[1]->array(mfi);
    Array4<Real>       const& aux_face_aperture_z = m_areafrac[2]->array(mfi);
    Array4<Real>       const& aux_face_aperture_idim = m_areafrac[a_axis_index]->array(mfi);

    Array4<Real>       const& aux_vol_centroid = m_vol_centroid->array(mfi);
    Array4<Real>       const& aux_face_centroid_x = m_facecent[0]->array(mfi);
    Array4<Real>       const& aux_face_centroid_y = m_facecent[1]->array(mfi);
    Array4<Real>       const& aux_face_centroid_z = m_facecent[2]->array(mfi);
    Array4<Real>       const& aux_bndry_area = m_bndryarea->array(mfi);
    Array4<Real>       const& aux_bndry_centroid = m_bndrycent->array(mfi);
    Array4<Real>       const& aux_bndry_normal = m_bndrynorm->array(mfi);

    if (cell_type_map[mfi].getType(bx) == FabType::singlevalued ) {

      Box x_face_box(bx); x_face_box.growHi(0,1);
      int x_face_lo = x_face_box.smallEnd(0);
      int x_face_hi = x_face_box.bigEnd(0);
      ParallelFor(x_face_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
      {
        if ((i == x_face_lo && aux_vol_fraction(i,j,k) < small_volfrac) ||
            (i == x_face_hi && aux_vol_fraction(i-1,j,k) < small_volfrac) ||
            (i > x_face_lo && i < x_face_hi &&
            (aux_vol_fraction(i,j,k) < small_volfrac || aux_vol_fraction(i-1,j,k) < small_volfrac))) {
            aux_face_aperture_x(i,j,k) = zero;
        }
      });

      Box y_face_box(bx); y_face_box.growHi(1,1);
      int y_face_lo = y_face_box.smallEnd(1);
      int y_face_hi = y_face_box.bigEnd(1);
      ParallelFor(y_face_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
      {
        if ((j == y_face_lo && aux_vol_fraction(i,j,k) < small_volfrac) ||
            (j == y_face_hi && aux_vol_fraction(i,j-1,k) < small_volfrac) ||
            (j > y_face_lo && j < y_face_hi &&
            (aux_vol_fraction(i,j,k) < small_volfrac || aux_vol_fraction(i,j-1,k) < small_volfrac))) {
            aux_face_aperture_y(i,j,k) = zero;
        }
      });

      Box z_face_box(bx); z_face_box.growHi(2,1);
      int zbx_lo_idx = z_face_box.smallEnd(2);
      int zbx_hi_idx = z_face_box.bigEnd(2);
      ParallelFor(z_face_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
      {
        if ((k == zbx_lo_idx && aux_vol_fraction(i,j,k) < small_volfrac) ||
            (k == zbx_hi_idx && aux_vol_fraction(i,j,k-1) < small_volfrac) ||
            (k > zbx_lo_idx && k < zbx_hi_idx &&
            (aux_vol_fraction(i,j,k) < small_volfrac || aux_vol_fraction(i,j,k-1) < small_volfrac))) {
            aux_face_aperture_z(i,j,k) = zero;
        }
      });

      ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
      {
        if (aux_vol_fraction(i,j,k) < small_volfrac)
        {
          aux_vol_centroid(i,j,k,0) = zero;
          aux_vol_centroid(i,j,k,1) = zero;
          aux_vol_centroid(i,j,k,2) = zero;

          aux_face_centroid_x(i  ,j  ,k  ,0) = zero;
          aux_face_centroid_x(i  ,j  ,k  ,1) = zero;
          aux_face_centroid_x(i+1,j  ,k  ,0) = zero;
          aux_face_centroid_x(i+1,j  ,k  ,1) = zero;

          aux_face_centroid_y(i  ,j  ,k  ,0) = zero;
          aux_face_centroid_y(i  ,j  ,k  ,1) = zero;
          aux_face_centroid_y(i  ,j+1,k  ,0) = zero;
          aux_face_centroid_y(i  ,j+1,k  ,1) = zero;

          aux_face_centroid_z(i  ,j  ,k  ,0) = zero;
          aux_face_centroid_z(i  ,j  ,k  ,1) = zero;
          aux_face_centroid_z(i  ,j  ,k+1,0) = zero;
          aux_face_centroid_z(i  ,j  ,k+1,1) = zero;

          aux_bndry_area(i,j,k) = zero;

          aux_bndry_centroid(i,j,k,0) = zero;
          aux_bndry_centroid(i,j,k,1) = zero;
          aux_bndry_centroid(i,j,k,2) = zero;

          aux_bndry_normal(i,j,k,0) = zero;
          aux_bndry_normal(i,j,k,1) = zero;
          aux_bndry_normal(i,j,k,2) = zero;

          aux_cell_type(i,j,k).setCovered();
        }

        if (std::abs(aux_vol_centroid(i,j,k,0)) < near_zero_tol) aux_vol_centroid(i,j,k,0) = zero;
        if (std::abs(aux_vol_centroid(i,j,k,1)) < near_zero_tol) aux_vol_centroid(i,j,k,1) = zero;
        if (std::abs(aux_vol_centroid(i,j,k,2)) < near_zero_tol) aux_vol_centroid(i,j,k,2) = zero;
        if (std::abs(aux_bndry_centroid(i,j,k,0)) < near_zero_tol) aux_bndry_centroid(i,j,k,0) = zero;
        if (std::abs(aux_bndry_centroid(i,j,k,1)) < near_zero_tol) aux_bndry_centroid(i,j,k,1) = zero;
        if (std::abs(aux_bndry_centroid(i,j,k,2)) < near_zero_tol) aux_bndry_centroid(i,j,k,2) = zero;
      });


      Box hi_side_slab = makeSlab(grown_tile, a_axis_index, bx.bigEnd(a_axis_index)+1);
      Box dir_grown_box = bx; dir_grown_box.grow(a_axis_index,1);
      BoxList slab_remainder_boxes = boxDiff(hi_side_slab, dir_grown_box);

      for (const Box& b : slab_remainder_boxes) {
        ParallelFor(b, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
          IntVect iv(AMREX_D_DECL(i,j,k));
          IntVect clamped_index = iv;
          for (int d=0; d<AMREX_SPACEDIM; ++d) {
              clamped_index[d] = Clamp(iv[d], dir_grown_box.smallEnd(d), dir_grown_box.bigEnd(d));
          }
          aux_face_aperture_idim(iv) = aux_face_aperture_idim(clamped_index);
        });
      }

    }

  }



  m_vol_centroid->FillBoundary(a_geom.periodicity());
  for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
    m_areafrac[idim]->FillBoundary(a_geom.periodicity());
    m_facecent[idim]->FillBoundary(a_geom.periodicity());
  }
  m_bndryarea->FillBoundary(a_geom.periodicity());
  m_bndrycent->FillBoundary(a_geom.periodicity());
  m_bndrynorm->FillBoundary(a_geom.periodicity());

  for (MFIter mfi(*m_cellflags, false); mfi.isValid(); ++mfi) {

    const Box& bx = mfi.validbox();
    const Box domain = surroundingNodes(a_geom.Domain(), a_axis_index);

    if (cell_type_map[mfi].getType(bx) == FabType::singlevalued ) {

      Array4<EBCellFlag> const& aux_cell_type  = m_cellflags->array(mfi);
      Array4<Real>       const& aux_face_aperture_x = m_areafrac[0]->array(mfi);
      Array4<Real>       const& aux_face_aperture_y = m_areafrac[1]->array(mfi);
      Array4<Real>       const& aux_face_aperture_z = m_areafrac[2]->array(mfi);

      ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
      {
        EB2::build_cellflag_from_ap (i, j, k, aux_cell_type, aux_face_aperture_x, aux_face_aperture_y, aux_face_aperture_z);
      });

      if (!a_geom.isPeriodic(0)) {
        const Box ghosted_domain = grow(grow(domain,1,1),2,1);
        const Box grown_tile  = grow(grow(    bx,1,1),2,1);
        const Box x_lo_edge_slab = grown_tile & makeSlab(ghosted_domain,0,domain.smallEnd(0));
        const Box x_hi_edge_slab = grown_tile & makeSlab(ghosted_domain,0,domain.bigEnd(0));

        ParallelFor(x_lo_edge_slab, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
          for(int kk(-1); kk<=1; kk++) {
          for(int jj(-1); jj<=1; jj++) {
            aux_cell_type(i,j,k).setDisconnected(-1,jj,kk);
          }}
        });
        ParallelFor(x_hi_edge_slab, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
          for(int kk(-1); kk<=1; kk++) {
          for(int jj(-1); jj<=1; jj++) {
            aux_cell_type(i,j,k).setDisconnected( 1,jj,kk);
          }}
        });
      }

      if (!a_geom.isPeriodic(1)) {
        const Box ghosted_domain = grow(grow(domain,0,1),2,1);
        const Box grown_tile  = grow(grow(    bx,0,1),2,1);
        const Box y_lo_edge_slab = grown_tile & makeSlab(ghosted_domain,1,domain.smallEnd(1));
        const Box y_hi_edge_slab = grown_tile & makeSlab(ghosted_domain,1,domain.bigEnd(1));

        ParallelFor(y_lo_edge_slab, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
          for(int kk(-1); kk<=1; kk++) {
          for(int ii(-1); ii<=1; ii++) {
            aux_cell_type(i,j,k).setDisconnected(ii,-1,kk);
          }}
        });
        ParallelFor(y_hi_edge_slab, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
          for(int kk(-1); kk<=1; kk++) {
          for(int ii(-1); ii<=1; ii++) {
            aux_cell_type(i,j,k).setDisconnected(ii, 1,kk);
          }}
        });
      }

      if (!a_geom.isPeriodic(2)) {
        const Box ghosted_domain = grow(grow(domain,0,1),1,1);
        const Box grown_tile  = grow(grow(    bx,0,1),1,1);
        const Box z_lo_edge_slab = grown_tile & makeSlab(ghosted_domain,2,domain.smallEnd(2));
        const Box z_hi_edge_slab = grown_tile & makeSlab(ghosted_domain,2,domain.bigEnd(2));

        ParallelFor(z_lo_edge_slab, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
          for(int jj(-1); jj<=1; jj++) {
          for(int ii(-1); ii<=1; ii++) {
            aux_cell_type(i,j,k).setDisconnected(ii,jj,-1);
          }}
        });
        ParallelFor(z_hi_edge_slab, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
          for(int jj(-1); jj<=1; jj++) {
          for(int ii(-1); ii<=1; ii++) {
            aux_cell_type(i,j,k).setDisconnected(ii,jj, 1);
          }}
        });
      }

    }

  }


  for (MFIter mfi(*m_cellflags, false); mfi.isValid(); ++mfi) {

    const Box& bx = mfi.validbox();
    const Box gbx = amrex::grow(bx, m_cellflags->nGrow()-1);

    Array4<EBCellFlag> const& aux_cell_type  = m_cellflags->array(mfi);
    Array4<Real>       const& aux_vol_fraction = m_volfrac->array(mfi);

    ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
      for(int kk(-1); kk<=1; kk++) {
      for(int jj(-1); jj<=1; jj++) {
      for(int ii(-1); ii<=1; ii++)
      {
        if (aux_vol_fraction(i+ii,j+jj,k+kk) == zero) {
            aux_cell_type(i,j,k).setDisconnected(ii,jj,kk);
        }
      }}}
    });

    ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        if (aux_vol_fraction(i,j,k)==zero) {
            aux_cell_type(i,j,k).setCovered();
        }
    });

  }


  m_cellflags->FillBoundary(a_geom.periodicity());

}

void
cutcell_data_::clear ()
{
    m_cellflags.reset();
    m_volfrac.reset();
    m_vol_centroid.reset();
    m_bndryarea.reset();
    m_bndrycent.reset();
    m_bndrynorm.reset();
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        m_areafrac[idim].reset();
        m_facecent[idim].reset();
    }
}

const FabArray<EBCellFlagFab>&
cutcell_data_::getMultiEBCellFlagFab () const
{
    AMREX_ASSERT(m_cellflags != nullptr);
    return *m_cellflags;
}

const MultiFab&
cutcell_data_::getVolFrac () const
{
    AMREX_ASSERT(m_volfrac != nullptr);
    return *m_volfrac;
}

const MultiFab&
cutcell_data_::getCentroid () const
{
    AMREX_ASSERT(m_vol_centroid != nullptr);
    return *m_vol_centroid;
}

const MultiFab&
cutcell_data_::getBndryArea () const
{
    AMREX_ASSERT(m_bndryarea != nullptr);
    return *m_bndryarea;
}

const MultiFab&
cutcell_data_::getBndryCent () const
{
    AMREX_ASSERT(m_bndrycent != nullptr);
    return *m_bndrycent;
}

const MultiFab&
cutcell_data_::getBndryNormal () const
{
    AMREX_ASSERT(m_bndrynorm != nullptr);
    return *m_bndrynorm;
}

Array<const MultiFab*, AMREX_SPACEDIM>
cutcell_data_::getAreaFrac () const
{
    AMREX_ASSERT(m_areafrac[0] != nullptr);
    return {AMREX_D_DECL(m_areafrac[0].get(), m_areafrac[1].get(), m_areafrac[2].get())};
}

Array<const MultiFab*, AMREX_SPACEDIM>
cutcell_data_::getFaceCent () const
{
    AMREX_ASSERT(m_facecent[0] != nullptr);
    return {AMREX_D_DECL(m_facecent[0].get(), m_facecent[1].get(), m_facecent[2].get())};
}
