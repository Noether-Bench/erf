#include "ATMSIM_SingleMoment6.H"
#include "ATMSIM_STATE_LAW.H"

using namespace amrex;

void
SNGLMOM6::Transfer_Micro_to_State (MultiFab& cons)
{
    for (MFIter mfi(cons, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const auto& bx_tile = mfi.tilebox();
        auto states = cons.array(mfi);

        auto rho = mic_field_ptrs[MicIndex_SingleMoment6::rho]->array(mfi);
        auto pottemp = mic_field_ptrs[MicIndex_SingleMoment6::pottemp]->array(mfi);
        auto tabs = mic_field_ptrs[MicIndex_SingleMoment6::tabs]->array(mfi);
        auto pres = mic_field_ptrs[MicIndex_SingleMoment6::pres]->const_array(mfi);

        auto qv = mic_field_ptrs[MicIndex_SingleMoment6::qv]->array(mfi);
        auto qc = mic_field_ptrs[MicIndex_SingleMoment6::qc]->array(mfi);
        auto qi = mic_field_ptrs[MicIndex_SingleMoment6::qi]->array(mfi);
        auto qr = mic_field_ptrs[MicIndex_SingleMoment6::qr]->array(mfi);
        auto qs = mic_field_ptrs[MicIndex_SingleMoment6::qs]->array(mfi);
        auto qg = mic_field_ptrs[MicIndex_SingleMoment6::qg]->array(mfi);
        const Real rdOverCp = m_rdOverCp;
        const bool anelastic_p0_flag =
            m_anelastic_pressure_mode;

        ParallelFor(bx_tile, [=]
                    AMREX_GPU_DEVICE(int i, int j, int k) {
            single_moment6_copy_micro_to_state_cell(
                states, pottemp, rho, tabs, pres, qv, qc, qi, qr, qs, qg,
                anelastic_p0_flag, rdOverCp, i, j, k);
        });
    }

    cons.FillBoundary(m_geom.periodicity());
}
