#include <AtmSim_ForceRestorePrecipRate.H>

#include <AMReX_MFIter.H>
#include <AMReX_Print.H>

#include <AtmSim_ForceRestoreHydrology.H>
#include <AtmSim_RadStruct.H>

using namespace amrex;

void
SurfaceRelaxPrecipRate::resize (int nlevs_max)
{
    m_accum_begin.resize(nlevs_max);
    m_accum_latest.resize(nlevs_max);
    m_precip_rate.resize(nlevs_max);
    m_step_open.resize(nlevs_max, 0);
    m_used_flag.resize(nlevs_max, 0);
    m_time_accrued.resize(nlevs_max, 0.0);
}

void
SurfaceRelaxPrecipRate::allocate_level_flags (int lev, const RadiationChoice& rc, const BoxArray& ba2d,
                                      const DistributionMapping& dm)
{
    if (rc.ebal_precipitation_source == EbalPrecipitationSource::None) { return; }
    m_split = rc.ebal_snow_enable;
    const int ncomp = (!(m_split) ? (1) : (2));
    m_accum_begin[lev] = std::make_unique<MultiFab>(ba2d, dm, ncomp, 0);
    m_accum_latest[lev]   = std::make_unique<MultiFab>(ba2d, dm, ncomp, 0);
    m_precip_rate[lev]        = std::make_unique<MultiFab>(ba2d, dm, ncomp, 0);
    m_accum_begin[lev]->setVal(0.0);
    m_accum_latest[lev]->setVal(0.0);
    m_precip_rate[lev]->setVal(0.0);
    m_step_open[lev] = 0;
    m_used_flag[lev] = 0;
    m_time_accrued[lev] = 0.0;
}

void
SurfaceRelaxPrecipRate::build_accumulation (MultiFab& accum,
                                           const SfcPrecipAccumFields& sources,
                                           int klo) const
{
    if (m_split) {
        sfc_precip_liquid_frozen_accum_k0(accum, sources, klo);
    } else {
        sfc_precip_accum_k0(accum, sources, klo, SfcPrecipPhase::Total);
    }
}

void
SurfaceRelaxPrecipRate::open_step (int lev, const SfcPrecipAccumFields& sources,
                                    int klo)
{
    if (!defined(lev)) { return; }
    if (m_split && !m_logged_no_ice &&
        !(sfc_precip_has_source(sources.snowfall_src) || sfc_precip_has_source(sources.soft_ice) ||
          sfc_precip_has_source(sources.hard_ice))) {
        m_logged_no_ice = true;
        amrex::Print() << "NOTE: sim.radiativetransfer.ebal_snow_enable is on, but the microphysics scheme "
                          "has no snowfall_src, soft_ice or hard_ice accumulation at the surface: no snowfall_src will "
                          "fall, and the snowfall_src is that of sim.radiativetransfer.ebal_snow_initial_swe_kg_m2\n";
    }
    if (m_used_flag[lev] == 0) { build_accumulation(*m_accum_begin[lev], sources, klo); }
    m_step_open[lev] = 1;
}

void
SurfaceRelaxPrecipRate::finish_step (int lev, const SfcPrecipAccumFields& sources,
                                  int klo, Real dt)
{
    if (!defined(lev)) { return; }
    if (m_step_open[lev] == 0) { m_precip_rate[lev]->setVal(0.0); return; }
    build_accumulation(*m_accum_latest[lev], sources, klo);
    m_time_accrued[lev] += dt;
    const Real elapsed = m_time_accrued[lev];
    const int ncomp = m_precip_rate[lev]->nComp();
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(*m_precip_rate[lev], TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        Array4<Real> r = m_precip_rate[lev]->array(mfi);
        Array4<const Real> a0 = m_accum_begin[lev]->const_array(mfi);
        Array4<const Real> a1 = m_accum_latest[lev]->const_array(mfi);
        ParallelFor(bx, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            r(i, j, k, n) = soil_relax_rain_rate(a1(i, j, k, n), a0(i, j, k, n), elapsed);
        });
    }
    m_step_open[lev] = 0;
    m_used_flag[lev] = 1;
}

SurfaceRelaxPrecipInput
SurfaceRelaxPrecipRate::input (int lev, int comp, Real dt) const noexcept
{
    SurfaceRelaxPrecipInput in;
    if (!defined(lev)) { return in; }
    in.rate = m_precip_rate[lev].get();
    in.comp = comp;
    in.scale = (m_used_flag[lev] != 0 && dt > Real(0.0)) ? m_time_accrued[lev] / dt : Real(0.0);
    return in;
}

void
SurfaceRelaxPrecipRate::note_level_used (int lev) noexcept
{
    if (!defined(lev)) { return; }
    m_used_flag[lev] = 0;
    m_time_accrued[lev] = 0.0;
}
