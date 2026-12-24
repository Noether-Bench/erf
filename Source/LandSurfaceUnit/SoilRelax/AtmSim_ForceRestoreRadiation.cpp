#include <AtmSim_ForceRestoreRadiation.H>
#include <ATMSIM_RestartFieldLoader.H>
#include <ATMSIM_EBALNestForcing.H>
#include <ATMSIM_LongwaveSolver.H>

#include <AMReX_Gpu.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_PlotFileUtil.H>
#include <AMReX_Print.H>
#include <AMReX_Utility.H>
#include <AMReX_VisMF.H>

#include <cmath>
#include <limits>
#include <string>

using namespace amrex;

void
RelaxRadForcing::resize (int nlevs_max, LandEbalModel& land, const RadiationChoice& radiation_options)
{
    m_restore_ground = &land;
    m_radiation_options = &radiation_options;
    m_incoming.resize(nlevs_max);
    m_incoming_set.resize(nlevs_max, 0);
    m_rrtmgp_ready.resize(nlevs_max, 0);
}

void
RelaxRadForcing::allocate_level_flags (int lev, const BoxArray& ba2d, const DistributionMapping& dm)
{
    if (lev < 0 || lev >= static_cast<int>(m_incoming.size())) { return; }
    m_incoming_set[lev] = 0;
    m_rrtmgp_ready[lev] = 0;
    if (!uses_radiation_input()) {
        m_incoming[lev].reset();
        return;
    }
    m_incoming[lev] = std::make_unique<MultiFab>(ba2d, dm, COMPONENT_COUNT, 0);
    m_incoming[lev]->setVal(0.0);
}

bool
RelaxRadForcing::requires_radiation (int lev) const
{
    return uses_radiation_input() && held(lev) && !m_incoming_set[lev];
}

Vector<const MultiFab*>
RelaxRadForcing::radiation_input_fields (int lev)
{
    Vector<const MultiFab*> inputs(6, nullptr);
    if (!active() || !m_restore_ground->defined(lev)) { return inputs; }
    const MultiFab* alb = m_restore_ground->shortwave_albedo_data(lev);
    inputs[0] = m_restore_ground->ebal_t_sfc(lev);
    inputs[1] = m_restore_ground->longwave_emissivity_data(lev);
    for (int n = 2; n < 6; ++n) { inputs[n] = alb; }
    return inputs;
}

void
RelaxRadForcing::capture (int lev, const MultiFab& rad_flux_mf, int k_surface)
{
    if (!held(lev)) { return; }
    MultiFab& dst = *m_incoming[lev];
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(rad_flux_mf.nComp() >= 4 &&
                                     rad_flux_mf.boxArray().size() == dst.boxArray().size() &&
                                     rad_flux_mf.DistributionMap() == dst.DistributionMap(),
        "RelaxRadForcing::capture: rad_flux_mf and the ground's fields of level " +
        std::to_string(lev) + " are laid out differently");
    for (int b = 0; b < rad_flux_mf.boxArray().size(); ++b) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(rad_flux_mf.boxArray()[b].smallEnd(2) == k_surface,
            "RelaxRadForcing::capture: a box of rad_flux_mf on level " + std::to_string(lev) +
            " does not start at the ground; the ground needs every box to span the column "
            "(amr.no_box_split_dir = 2, the default)");
    }
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(dst, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        const auto d = dst.array(mfi);
        const auto f = rad_flux_mf.const_array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            d(i, j, k, SHORTWAVE_IN) = f(i, j, k_surface, 1);
            d(i, j, k, LONGWAVE_IN) = f(i, j, k_surface, 3);
        });
    }
    m_incoming_set[lev] = 1;
}

void
RelaxRadForcing::populate_surface_forcing (int lev, LandModelHost& lsm,
                                  const MultiFab* surface_sensible_flux,
                                  const MultiFab* surface_latent_flux,
                                  int surface_level_index,
                                  const EBALSurfaceMaps& surface_map_set,
                                  const iMultiFab* land_flag_map)
{
    if (!active()) { return; }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_restore_ground->defined(lev),
        "RelaxRadForcing: the force-restore ground of level " + std::to_string(lev) +
        " was not defined");
    m_restore_ground->release_shortwave_restart(lev);

    const Vector<const MultiFab*> null_inputs(6, nullptr);
    const bool fed_by_radiation = uses_radiation_input();
    m_restore_ground->populate_surface_forcing(lev, lsm, null_inputs, false, fed_by_radiation, fed_by_radiation,
                         surface_sensible_flux, surface_latent_flux, surface_level_index, surface_map_set,
                         nullptr, land_flag_map);
    m_rrtmgp_ready[lev] = 1;
}

void
RelaxRadForcing::compute_net_radiation (int lev)
{
    if (!uses_radiation_input() || !held(lev) || !m_incoming_set[lev]) { return; }

    const MultiFab& dn = *m_incoming[lev];
    MultiFab& solar_net = *m_restore_ground->shortwave_net_data(lev);
    MultiFab& thermal_net = *m_restore_ground->longwave_net_data(lev);
    const MultiFab& alb = *m_restore_ground->shortwave_albedo_data(lev);
    const MultiFab& emit_coef = *m_restore_ground->longwave_emissivity_data(lev);
    const MultiFab& t_s = *m_restore_ground->ebal_t_sfc(lev);
    const Real sigma = blackbody_sigma;
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(dn, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        const auto d = dn.const_array(mfi);
        const auto sw = solar_net.array(mfi);
        const auto lw = thermal_net.array(mfi);
        const auto a = alb.const_array(mfi);
        const auto e = emit_coef.const_array(mfi);
        const auto t = t_s.const_array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            Real shortwave_net = 0.0;
            Real longwave_net = 0.0;
            ebal_nest_net_radiation(d(i, j, k, SHORTWAVE_IN), Real(0.0), d(i, j, k, LONGWAVE_IN),
                                   a(i, j, k), a(i, j, k), e(i, j, k), t(i, j, k), sigma,
                                   shortwave_net, longwave_net);
            sw(i, j, k) = shortwave_net;
            lw(i, j, k) = longwave_net;
        });
    }
}

void
RelaxRadForcing::post_dycore (int lev, int nstep, Real step_duration, LandModelHost& lsm,
                                 const MultiFab* surface_sensible_flux,
                                 const MultiFab* surface_latent_flux,
                                 int surface_level_index,
                                 const EBALSurfaceMaps& surface_map_set,
                                 const iMultiFab* land_flag_map)
{
    if (!active() || lev < 0 || lev >= static_cast<int>(m_rrtmgp_ready.size())) { return; }
    if (!m_rrtmgp_ready[lev]) { return; }
    m_rrtmgp_ready[lev] = 0;
    if (uses_radiation_input() && !m_incoming_set[lev]) { return; }

    const Vector<const MultiFab*> null_inputs(6, nullptr);
    const bool fed_by_radiation = uses_radiation_input();
    m_restore_ground->populate_surface_forcing(lev, lsm, null_inputs, false, fed_by_radiation, fed_by_radiation,
                         surface_sensible_flux, surface_latent_flux, surface_level_index, surface_map_set,
                         nullptr, land_flag_map);

    m_restore_ground->flag_ebal_updated(lev);
    const RadiationChoice& rc = *m_radiation_options;
    LandEbalModel::Residual r;
    if (rc.ebal_diagnostic_enable) {
        r = m_restore_ground->residual(lev, nullptr, land_flag_map);
    }
    LandEbalModel::StepDiagnostics st;
    if (rc.ebal_prognostic_enable) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(step_duration > 0.0 && std::isfinite(step_duration),
            "RelaxRadForcing: the force-restore update needs a positive, finite step_duration");
        st = m_restore_ground->step(lev, nstep, step_duration, false, nullptr, land_flag_map);
    }
    if (rc.ebal_diagnostic_enable && rc.diagnostic_stdout_enable && ParallelDescriptor::IOProcessor()) {
        const Real mean = (r.columns > 0) ? r.sum / static_cast<Real>(r.columns)
                                          : std::numeric_limits<Real>::quiet_NaN();
        Print() << "CORRELATED_K ground balance: level " << lev << " step " << nstep
                << " residual mean " << mean << " max " << r.max << " W/m^2 over "
                << r.columns << " columns; T_s mean " << st.surface_temp_mean << " max "
                << st.surface_temp_max << " K\n";
    }
}

const MultiFab*
RelaxRadForcing::down (int lev) const
{
    return (held(lev) && m_incoming_set[lev]) ? m_incoming[lev].get() : nullptr;
}

void
RelaxRadForcing::dump_checkpoint (int lev, const std::string& checkpointname) const
{
    if (!held(lev) || !m_incoming_set[lev]) { return; }
    VisMF::Write(*m_incoming[lev], MultiFabFileFullPrefix(lev, checkpointname, "Level_", "RRTMGP_Land_Down"));
}

void
RelaxRadForcing::restore_surface_fields (int lev, const std::string& restart_chkfile,
                                     const Periodicity& period)
{
    if (!held(lev)) { return; }
    const std::string name = MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "RRTMGP_Land_Down");
    if (!atmsim_checkpoint::path_present_on_io(name + "_H")) {
        Print() << "NOTE: the checkpoint has no RRTMGP_Land_Down for level " << lev
                << ": CORRELATED_K runs at the first step to give the ground its radiativetransfer.\n";
        return;
    }
    atmsim_checkpoint::load_field_multifab(*m_incoming[lev], name, 0, 0, COMPONENT_COUNT,
                                             m_incoming[lev]->nGrowVect(), true, period);
    m_incoming_set[lev] = 1;
}
