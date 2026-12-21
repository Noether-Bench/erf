#include "ATMSIM_SaturationAdjust.H"

using namespace amrex;

void SaturationAdjust::AdvanceSaturationAdjust (const SolverSettings& solveConfig)
{
    if (!m_allow_cond) { return; }

    auto tabs  = mic_field_ptrs[MicVar_SaturationAdjust::tabs];

    Real device_cond_factor = m_cond_factor;
    Real rdOverCp      = m_rdOverCp;
    const SaturationFormula saturation_formula = solveConfig.saturation_scheme;

    for ( MFIter mfi(*tabs,TilingIfNotGPU()); mfi.isValid(); ++mfi) {

        auto tbx = mfi.tilebox();

        auto vapor_array    = mic_field_ptrs[MicVar_SaturationAdjust::qv]->array(mfi);
        auto cloud_liq_array    = mic_field_ptrs[MicVar_SaturationAdjust::qc]->array(mfi);
        auto abs_temp_array  = mic_field_ptrs[MicVar_SaturationAdjust::tabs]->array(mfi);
        auto pot_temp_array = mic_field_ptrs[MicVar_SaturationAdjust::pottemp]->array(mfi);
        auto ref_pressure_view  = mic_field_ptrs[MicVar_SaturationAdjust::pres]->array(mfi);

        ParallelFor(tbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            Real T  = abs_temp_array(i,j,k);
            Real p  = ref_pressure_view(i,j,k);
            Real th = pot_temp_array(i,j,k);
            Real qv = vapor_array(i,j,k);
            Real qc = cloud_liq_array(i,j,k);

            AdjustSaturationCell(device_cond_factor, rdOverCp, T, p, th, qv, qc, saturation_formula);

            abs_temp_array(i,j,k)  = T;
            pot_temp_array(i,j,k) = th;
            vapor_array(i,j,k)    = qv;
            cloud_liq_array(i,j,k)    = qc;
        });
    }
}
