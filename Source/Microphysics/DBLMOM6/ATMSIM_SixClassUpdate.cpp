#include "ATMSIM_SixClassScheme.H"
#include <AMReX_MultiFab.H>
#include <AMReX_ArrayLim.H>
#include <iomanip>

using namespace amrex;

void
DBLMOM6::Transfer_Micro_to_State (MultiFab& cons)
{
    for (MFIter mfi(cons, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const auto& bx_tile = mfi.tilebox();
        auto states = cons.array(mfi);

        const auto& rho   = mic_field_ptrs[MicVar_TWOMOMENT::rho]->array(mfi);
        const auto& pottemp = mic_field_ptrs[MicVar_TWOMOMENT::pottemp]->array(mfi);
        const auto& qv    = mic_field_ptrs[MicVar_TWOMOMENT::qv]->array(mfi);
        const auto& qc    = mic_field_ptrs[MicVar_TWOMOMENT::qc]->array(mfi);
        const auto& qi    = mic_field_ptrs[MicVar_TWOMOMENT::qi]->array(mfi);
        const auto& qr    = mic_field_ptrs[MicVar_TWOMOMENT::qr]->array(mfi);
        const auto& qs    = mic_field_ptrs[MicVar_TWOMOMENT::qs]->array(mfi);
        const auto& qg    = mic_field_ptrs[MicVar_TWOMOMENT::qg]->array(mfi);
        const auto& nn    = mic_field_ptrs[MicVar_TWOMOMENT::nn]->array(mfi);
        const auto& nc    = mic_field_ptrs[MicVar_TWOMOMENT::nc]->array(mfi);
        const auto& nr    = mic_field_ptrs[MicVar_TWOMOMENT::nr]->array(mfi);

        ParallelFor(bx_tile, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            states(i,j,k,RhoPotTemp_comp) = rho(i,j,k) * pottemp(i,j,k);

            states(i,j,k,RhoMoist1_comp) = rho(i,j,k) * amrex::max(Real(0), qv(i,j,k));
            states(i,j,k,RhoMoist2_comp) = rho(i,j,k) * amrex::max(Real(0), qc(i,j,k));
            states(i,j,k,RhoMoist3_comp) = rho(i,j,k) * amrex::max(Real(0), qi(i,j,k));
            states(i,j,k,RhoMoist4_comp) = rho(i,j,k) * amrex::max(Real(0), qr(i,j,k));
            states(i,j,k,RhoMoist5_comp) = rho(i,j,k) * amrex::max(Real(0), qs(i,j,k));
            states(i,j,k,RhoMoist6_comp) = rho(i,j,k) * amrex::max(Real(0), qg(i,j,k));

            states(i,j,k,RhoMoist7_comp) = amrex::max(Real(0), nc(i,j,k));
            states(i,j,k,RhoMoist8_comp) = amrex::max(Real(0), nn(i,j,k));
            states(i,j,k,RhoMoist9_comp) = amrex::max(Real(0), nr(i,j,k));
        });
    }


    cons.FillBoundary(m_geom.periodicity());
}
