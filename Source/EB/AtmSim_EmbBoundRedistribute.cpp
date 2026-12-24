
#include <AMReX_Config.H>
#include <AMReX_Geometry.H>

#include <ATMSIM.H>
#include <ATMSIM_EMBBOUND.H>
#include <AtmSim_EmbBoundRedistribute.H>
#include "AMReX_EB_Redistribution.H"

using namespace amrex;

template <typename CutFactoryType>
void
spread_excess_term ( int ncomp,
                    const Geometry& geom,
                    MultiFab& result,
                    MultiFab& result_scratch,
                    MultiFab const& state,
                    CutFactoryType const& ebfact,
                    BCRec const* bc,
                    double redist_dt_in,
                    int const igrid)
{
    BL_PROFILE_VAR("spread_excess_term", spread_excess_term);
    AMREX_ASSERT(result.nComp() == state.nComp());

    Real redist_dt = static_cast<Real>(redist_dt_in);

    result_scratch.FillBoundary(geom.periodicity());

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(state,TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        Box const& bx = mfi.tilebox();

        EBCellFlagFab const& flagfab = ebfact.getMultiEBCellFlagFab()[mfi];
        Array4<EBCellFlag const> const& flag = flagfab.const_array();

        bool simple_cut_flag = (flagfab.getType() == FabType::singlevalued);
        bool box_all_regular = (flagfab.getType(amrex::grow(bx,4)) == FabType::regular);
        bool mask_covered = (flagfab.getType(bx) == FabType::covered);

        Array4<Real> out = result.array(mfi);
        Array4<Real> in  = result_scratch.array(mfi);

        if (simple_cut_flag && !box_all_regular && !mask_covered)
        {
            auto const& vfrac = ebfact.getVolFrac().const_array(mfi);
            auto const& ccc = ebfact.getCentroid().const_array(mfi);
            auto const& apx = ebfact.getAreaFrac()[0]->const_array(mfi);
            auto const& apy = ebfact.getAreaFrac()[1]->const_array(mfi);
            auto const& apz = ebfact.getAreaFrac()[2]->const_array(mfi);
            auto const& fcx = ebfact.getFaceCent()[0]->const_array(mfi);
            auto const& fcy = ebfact.getFaceCent()[1]->const_array(mfi);
            auto const& fcz = ebfact.getFaceCent()[2]->const_array(mfi);

            Box bx_padded = bx;
            Geometry effective_geom = geom;

            if (igrid >= 0) {
                bx_padded = bx_padded.convert(IntVect::TheZeroVector());

                if (igrid == InteriorVarIds::xmom) bx_padded = bx_padded.setBig(0, bx_padded.bigEnd(0) + 1);
                if (igrid == InteriorVarIds::ymom) bx_padded = bx_padded.setBig(1, bx_padded.bigEnd(1) + 1);
                if (igrid == InteriorVarIds::zmom) bx_padded = bx_padded.setBig(2, bx_padded.bigEnd(2) + 1);

                Box domain_grown = geom.Domain();
                domain_grown.growHi(igrid-1, 1);
                effective_geom = Geometry(domain_grown, geom.ProbDomain(), geom.Coord(), geom.isPeriodic());
            }

            Box gbx = bx_padded; gbx.grow(3);

            FArrayBox scratch_fab(gbx,ncomp);
            Array4<Real> scratch = scratch_fab.array();
            Elixir scratch_keepalive = scratch_fab.elixir();

            std::string redistribution_type = "StateRedist";

            Array4<Real const> state_cell_view = state.const_array(mfi);
            ApplyRedistribution( bx_padded, ncomp, out, in, state_cell_view,
                                 scratch, flag,
                                 apx, apy, apz, vfrac,
                                 fcx, fcy, fcz, ccc,
                                 bc, effective_geom, redist_dt, redistribution_type,
                                 false, 2, 0.5_rt, {});
        }
        else
        {
            ParallelFor(bx, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
            {
                out(i,j,k,n) = in(i,j,k,n);
            });
        }
    }
}

template void spread_excess_term (int, const Geometry&, MultiFab&, MultiFab&,
                                MultiFab const&, EBFArrayBoxFactory const&,
                                BCRec const*, double, int const);
template void spread_excess_term (int, const Geometry&, MultiFab&, MultiFab&,
                                MultiFab const&, cutcell_data_ const&,
                                BCRec const*, double, int const);
