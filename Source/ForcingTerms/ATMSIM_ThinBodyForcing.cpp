#include <AMReX_MultiFab.H>
#include <AMReX_ArrayLim.H>
#include <AMReX_BCRec.H>
#include <AMReX_TableData.H>
#include <AMReX_GpuContainers.H>

#include "ATMSIM_Integrator_slow_headers.H"
#include "ATMSIM_SourceTermHeaders.H"
#include "ATMSIM_Utils.H"

using namespace amrex;


void apply_thin_body_forcing ( MultiFab & xmom_forcing,
                             MultiFab & ymom_forcing,
                             MultiFab & zmom_forcing,
                             std::unique_ptr<iMultiFab>& xface_mask_lev,
                             std::unique_ptr<iMultiFab>& yface_mask_lev,
                             std::unique_ptr<iMultiFab>& zface_mask_lev,
                             std::unique_ptr<MultiFab>& xmom_correction_lev,
                             std::unique_ptr<MultiFab>& ymom_correction_lev,
                             std::unique_ptr<MultiFab>& zmom_correction_lev)
{
    BL_PROFILE_REGION("atmsim_add_thin_body_sources()");

    const bool l_xmom_correction_present = (xmom_correction_lev != nullptr);
    const bool l_ymom_correction_present = (ymom_correction_lev != nullptr);
    const bool l_zmom_correction_present = (zmom_correction_lev != nullptr);

    if (l_xmom_correction_present) {
        MultiFab::Copy(*xmom_correction_lev, xmom_forcing, 0, 0, 1, 0);
        xmom_correction_lev->mult(-one, 0, 1, 0);
        ApplyComplementMask(*xmom_correction_lev, *xface_mask_lev, 0);
        MultiFab::Add(xmom_forcing, *xmom_correction_lev, 0, 0, 1, 0);
    }

    if (l_ymom_correction_present) {
        MultiFab::Copy(*ymom_correction_lev, ymom_forcing, 0, 0, 1, 0);
        ymom_correction_lev->mult(-one, 0, 1, 0);
        ApplyComplementMask(*ymom_correction_lev, *yface_mask_lev, 0);
        MultiFab::Add(ymom_forcing, *ymom_correction_lev, 0, 0, 1, 0);
    }

    if (l_zmom_correction_present) {
        MultiFab::Copy(*zmom_correction_lev, zmom_forcing, 0, 0, 1, 0);
        zmom_correction_lev->mult(-one, 0, 1, 0);
        ApplyComplementMask(*zmom_correction_lev, *zface_mask_lev, 0);
        MultiFab::Add(zmom_forcing, *zmom_correction_lev, 0, 0, 1, 0);
    }



}
