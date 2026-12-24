#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <AMReX_WriteEBSurface.H>

#include <AtmSim_EmbBoundIFTerrain.H>
#include <AtmSim_ProbCommon.H>

#include <ATMSIM.H>
#include <ATMSIM_EMBBOUND.H>

#include <AMReX.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_MultiCutFab.H>
#include <AMReX_EBFArrayBox.H>
#include <AMReX_EB2.H>
#include <AMReX_EBToPVD.H>
#include <AMReX_Scan.H>

#include <string>

using namespace amrex;

namespace atmsim_detail_boundary {

#ifdef AMREX_USE_GPU
int
compact_cut_sites (Box const& bx, Array4<EBCellFlag const> const& flag,
                    Dim3* tile_cut_sites)
{
    return Scan::PrefixSum<int>(
        bx.numPts(),
        [=] AMREX_GPU_DEVICE (Long offset) noexcept -> int
        {
            Dim3 const cell = bx.atOffset(offset).dim3();
            return flag(cell.x,cell.y,cell.z).isSingleValued();
        },
        [=] AMREX_GPU_DEVICE (Long offset, int cut_cell_ordinal) noexcept
        {
            Dim3 const cell = bx.atOffset(offset).dim3();
            if (flag(cell.x,cell.y,cell.z).isSingleValued()) {
                tile_cut_sites[cut_cell_ordinal] = cell;
            }
        },
        Scan::Type::exclusive, Scan::retSum);
}
#endif

}
using namespace atmsim_detail_boundary;

eb_::eb_ ( )
    : m_has_eb(0),
      m_support_mode(EBSupport::full),
      m_write_boundary_surface(0)
{ }

eb_::~eb_ ()
{
}

void
eb_::create_all_factories ([[maybe_unused]] int level,
                         Geometry            const& a_geom,
                         BoxArray            const& ba,
                         DistributionMapping const& dm,
                         EB2::Level const& a_boundary_level,
                         [[maybe_unused]] bool cover_empty_faces)
{
#if USE_FACE_CENTERED_FACTORY
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        if (!a_boundary_level.hasFCData(idim)) {
            Abort("ATMSIM: native face-centered EB data are unavailable at level " +
                  std::to_string(level) + ", direction " + std::to_string(idim) +
                  ". EB2::BuildFC() must successfully build data before factory construction.");
        }
    }
#endif

    Print() << "making EB factory\n";
    m_factory = std::make_unique<EBFArrayBoxFactory>(a_boundary_level, a_geom, ba, dm,
        Vector<int>{ghost_width_basic(), ghost_width_volume(), ghost_width_full()}, m_support_mode);

    eb_::set_connection_flags(m_factory.get());

#if USE_FACE_CENTERED_FACTORY
    if (cover_empty_faces) {
        Print() << "covering staggered EB cells at faces with zero area fraction\n";
    }
    { int const idim(0);
        Print() << "making EB staggered u-factory\n";
        m_u_face_factory = std::make_unique<EBFArrayBoxFactory>(
            a_boundary_level, a_geom, ba, dm,
            Vector<int>{ghost_width_basic(), ghost_width_volume(), ghost_width_full()},
            m_support_mode, idim);
        eb_::mask_face_from_cell(m_u_face_factory.get(), m_factory.get(), idim, cover_empty_faces);
        eb_::set_connection_flags(m_u_face_factory.get());
    }

    { int const idim(1);
        Print() << "making EB staggered v-factory\n";
        m_v_face_factory = std::make_unique<EBFArrayBoxFactory>(
            a_boundary_level, a_geom, ba, dm,
            Vector<int>{ghost_width_basic(), ghost_width_volume(), ghost_width_full()},
            m_support_mode, idim);
        eb_::mask_face_from_cell(m_v_face_factory.get(), m_factory.get(), idim, cover_empty_faces);
        eb_::set_connection_flags(m_v_face_factory.get());
    }

    { int const idim(2);
        Print() << "making EB staggered w-factory\n";
        m_w_face_factory = std::make_unique<EBFArrayBoxFactory>(
            a_boundary_level, a_geom, ba, dm,
            Vector<int>{ghost_width_basic(), ghost_width_volume(), ghost_width_full()},
            m_support_mode, idim);
        eb_::mask_face_from_cell(m_w_face_factory.get(), m_factory.get(), idim, cover_empty_faces);
        eb_::set_connection_flags(m_w_face_factory.get());
    }
#else
    { int const idim(0);
        Print() << "making EB staggered u-factory\n";
        m_u_stag_factory.define(level, idim, a_geom, ba, dm,
            Vector<int>{ghost_width_basic(), ghost_width_volume(), ghost_width_full()},
            m_factory.get());
    }

    { int const idim(1);
        Print() << "making EB staggered v-factory\n";
        m_v_stag_factory.define(level, idim, a_geom, ba, dm,
            Vector<int>{ghost_width_basic(), ghost_width_volume(), ghost_width_full()},
            m_factory.get());
    }

    { int const idim(2);
        Print() << "making EB staggered w-factory\n";
        m_w_stag_factory.define(level, idim, a_geom, ba, dm,
            Vector<int>{ghost_width_basic(), ghost_width_volume(), ghost_width_full()},
            m_factory.get());
    }
#endif

#if USE_FACE_CENTERED_FACTORY
    gather_cut_sites(m_u_face_factory->getMultiEBCellFlagFab(), m_u_cut_sites);
    gather_cut_sites(m_v_face_factory->getMultiEBCellFlagFab(), m_v_cut_sites);
    gather_cut_sites(m_w_face_factory->getMultiEBCellFlagFab(), m_w_cut_sites);
#else
    gather_cut_sites(m_u_stag_factory.getMultiEBCellFlagFab(), m_u_cut_sites);
    gather_cut_sites(m_v_stag_factory.getMultiEBCellFlagFab(), m_v_cut_sites);
    gather_cut_sites(m_w_stag_factory.getMultiEBCellFlagFab(), m_w_cut_sites);
#endif
    Print() << "\nDone making EB factory at level = " << level << ".\n\n";
}

void
eb_::reset_factories ()
{
    m_factory.reset();
#if USE_FACE_CENTERED_FACTORY
    m_u_face_factory.reset();
    m_v_face_factory.reset();
    m_w_face_factory.reset();
#else
    m_u_stag_factory.clear();
    m_v_stag_factory.clear();
    m_w_stag_factory.clear();
#endif
    m_u_cut_sites.clear();
    m_v_cut_sites.clear();
    m_w_cut_sites.clear();
}

void
eb_::create_cell_factory ([[maybe_unused]] int level,
                        Geometry            const& a_geom,
                        BoxArray            const& ba,
                        DistributionMapping const& dm,
                        EB2::Level const& a_boundary_level)
{
    Print() << "making EB factory\n";
    m_factory = std::make_unique<EBFArrayBoxFactory>(a_boundary_level, a_geom, ba, dm,
        Vector<int>{ghost_width_basic(), ghost_width_volume(), ghost_width_full()}, m_support_mode);

    eb_::set_connection_flags(m_factory.get());

    m_u_cut_sites.clear();
    m_v_cut_sites.clear();
    m_w_cut_sites.clear();

    Print() << "\nDone making EB factory at level " << level << ".\n\n";
}

void
eb_::gather_cut_sites (FabArray<EBCellFlagFab> const& flags,
                           Vector<CutSiteCoords>& cut_cell_list)
{
    BL_PROFILE("eb_::gather_cut_sites()");

    cut_cell_list.clear();
    cut_cell_list.resize(flags.boxArray().size());

#ifdef AMREX_USE_GPU
    for (MFIter mfi(flags, false); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        if (flags[mfi].getType(bx) != FabType::singlevalued) {
            continue;
        }

        Array4<EBCellFlag const> const& flag = flags.const_array(mfi);
        Long const scan_cell_count = bx.numPts();
        CutSiteCoords tile_cut_sites(scan_cell_count);
        Dim3* const tile_cut_sites_ptr = tile_cut_sites.data();

        int const cut_cell_count = compact_cut_sites(bx, flag, tile_cut_sites_ptr);

        tile_cut_sites.resize(cut_cell_count);
        tile_cut_sites.shrink_to_fit();
        cut_cell_list[mfi.index()] = std::move(tile_cut_sites);
    }
#else
    amrex::ignore_unused(flags);
#endif
}

void
eb_::set_connection_flags (EBFArrayBoxFactory* factory)
{
    FabArray<EBCellFlagFab>& cellflag = getMutableCellFlags(*factory);

    const MultiFab& volfrac = factory->getVolFrac();

    for (MFIter mfi(cellflag, false); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        const Box gbx = amrex::grow(bx, cellflag.nGrow()-1);

        Array4<EBCellFlag> const& flag = cellflag.array(mfi);
        Array4<Real const> const& vfrac = volfrac.const_array(mfi);

        ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            for(int kk(-1); kk<=1; kk++) {
            for(int jj(-1); jj<=1; jj++) {
            for(int ii(-1); ii<=1; ii++)
            {
                if (vfrac(i+ii,j+jj,k+kk) == zero) {
                    flag(i,j,k).setDisconnected(ii,jj,kk);
                }
            }}}
        });

        ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (vfrac(i,j,k)==zero) {
                flag(i,j,k).setCovered();
            }
        });

    }
}

void
eb_::mask_face_from_cell (EBFArrayBoxFactory* fc_factory,
                      const EBFArrayBoxFactory* cc_factory,
                      int idim,
                      bool cover_empty_faces)
{

    FabArray<EBCellFlagFab>& fc_cellflag = getMutableCellFlags(*fc_factory);
    MultiFab& fc_volfrac = getMutableVolumeFrac(*fc_factory);
    const FabArray<EBCellFlagFab>& cc_cellflag = cc_factory->getMultiEBCellFlagFab();
    const auto cc_open_area = cc_factory->getAreaFrac();

    for (MFIter mfi(fc_cellflag, false); mfi.isValid(); ++mfi) {
        const Box face_box = mfi.nodaltilebox(idim);
        const Box gbx = amrex::grow(face_box, fc_cellflag.nGrow()-1);

        Array4<EBCellFlag> const& face_flag_arr = fc_cellflag.array(mfi);
        Array4<Real> const& face_vfrac_arr = fc_volfrac.array(mfi);
        Array4<EBCellFlag const> const& cell_center_flags = cc_cellflag.const_array(mfi);

        if (cover_empty_faces && cc_cellflag[mfi].getType() == FabType::singlevalued) {
            Array4<Real const> const& ap = cc_open_area[idim]->const_array(mfi);
            const Box abx = gbx & (*cc_open_area[idim])[mfi].box();
            ParallelFor(abx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                if (ap(i,j,k) == Real(0.0)) {
                    face_vfrac_arr(i,j,k) = Real(0.0);
                    face_flag_arr(i,j,k).setCovered();
                }
            });
        }

        if (idim == 0) {
            ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                if (cell_center_flags(i-1,j,k).isCovered() && cell_center_flags(i,j,k).isCovered()) {
                    face_vfrac_arr(i,j,k) = Real(0.0);
                    face_flag_arr(i,j,k).setCovered();
                }
            });
        } else if (idim == 1) {
            ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                if (cell_center_flags(i,j-1,k).isCovered() && cell_center_flags(i,j,k).isCovered()) {
                    face_vfrac_arr(i,j,k) = Real(0.0);
                    face_flag_arr(i,j,k).setCovered();
                }
            });
        } else if (idim == 2) {
            ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                if (cell_center_flags(i,j,k-1).isCovered() && cell_center_flags(i,j,k).isCovered()) {
                    face_vfrac_arr(i,j,k) = Real(0.0);
                    face_flag_arr(i,j,k).setCovered();
                }
            });
        }
    }
}
