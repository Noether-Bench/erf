#include <AtmSim_ForceRestoreSnowState.H>

#include <limits>

#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_PlotFileUtil.H>
#include <AMReX_Reduce.H>
#include <AMReX_Utility.H>
#include <AMReX_VisMF.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_iMultiFab.H>

#include <AtmSim_Constants.H>
#include <AtmSim_RadStruct.H>
#include <ATMSIM_EBALLandMask.H>
#include <ATMSIM_RestartFieldLoader.H>

using namespace amrex;

RelaxSnowParams
RelaxSnow::params (const RadiationChoice& rc)
{
    RelaxSnowParams p;
    p.swe_critical  = rc.ebal_snow_critical_swe_kg_m2;
    p.shortwave_refl = rc.ebal_snow_albedo;
    p.c_s    = rc.ebal_surface_heat_capacity;
    p.t_exit_top  = rc.ebal_prognostic_t_max_k;
    p.temp_min  = rc.ebal_prognostic_t_min_k;
    p.z0n    = rc.ebal_snow_roughness_length_m;
    p.aging_on    = rc.ebal_snow_ageing_enable;
    p.density_min   = rc.ebal_snow_density_min_kg_m3;
    p.density_max   = rc.ebal_snow_density_max_kg_m3;
    p.albedo_min   = rc.ebal_snow_albedo_min;
    p.albedo_max   = rc.ebal_snow_albedo_max;
    p.swe_refresh = rc.ebal_snow_refresh_swe_kg_m2;
    p.w_1       = rc.ebal_snow_thermal_swe_kg_m2;
    p.tau       = rc.ebal_restore_timescale_s;
    p.mask_by_canopy = rc.ebal_snow_canopy_masking;
    return p;
}

void
RelaxSnow::resize (int nlevs_max)
{
    m_snow_water.resize(nlevs_max);
    m_budget_totals.resize(nlevs_max);
    m_soil_moisture.resize(nlevs_max);
    m_aging_state.resize(nlevs_max);
}

void
RelaxSnow::allocate_level_flags (int lev, const RadiationChoice& rc, const BoxArray& ba2d,
                                const DistributionMapping& dm, const IntVect& ng)
{
    if (!rc.ebal_snow_enable) { return; }
    m_snow_water[lev]         = std::make_unique<MultiFab>(ba2d, dm, 1, ng);
    m_budget_totals[lev]      = std::make_unique<MultiFab>(ba2d, dm, NumBudgetTerms, ng);
    m_soil_moisture[lev]  = std::make_unique<MultiFab>(ba2d, dm, 1, 0);
    m_snow_water[lev]->setVal(rc.ebal_snow_initial_swe_kg_m2);
    m_budget_totals[lev]->setVal(0.0);
    m_soil_moisture[lev]->setVal(0.0);
    if (rc.ebal_snow_ageing_enable) {
        const bool starts_with_snow = rc.ebal_snow_initial_swe_kg_m2 > 0.0;
        m_default_density = rc.ebal_snow_initial_density_kg_m3;
        m_default_albedo = rc.ebal_snow_albedo;
        m_aging_state[lev] = std::make_unique<MultiFab>(ba2d, dm, AgeCount, ng);
        m_aging_state[lev]->setVal(starts_with_snow ? rc.ebal_snow_initial_density_kg_m3
                                         : rc.ebal_snow_density_min_kg_m3, Density, 1, ng);
        m_aging_state[lev]->setVal(starts_with_snow ? rc.ebal_snow_albedo : rc.ebal_snow_albedo_max,
                           Shortwave_refl, 1, ng);
        m_aging_state[lev]->setVal(0.0, FreshSwe, 1, ng);
    } else {
        m_aging_state[lev].reset();
    }
}

RelaxSnow::StepBudget
RelaxSnow::step (int lev, MultiFab& t_s, const MultiFab& lh, const MultiFab* footprint,
                        Real dt, const RelaxSnowParams& prm,
                        const SurfaceRelaxPrecipInput& snow_input,
                        Real& t_s_total_local, Real& t_s_peak_local,
                        const iMultiFab* land_flag_map, const MultiFab* veg, int veg_index,
                        int z0_index, const MultiFab* t_subsoil)
{
    StepBudget sums;
    t_s_total_local = Real(0.0);
    t_s_peak_local = std::numeric_limits<Real>::lowest();
    if (!defined(lev)) { return sums; }
    ebal_assert_surface_mask_layout(land_flag_map, t_s, "RelaxSnow::step");
    const bool aging_on = prm.aging_on && m_aging_state[lev] != nullptr;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(prm.aging_on == (m_aging_state[lev] != nullptr),
        "RelaxSnow::step: sim.radiativetransfer.ebal_snow_ageing_enable does not match the level's fields");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(veg == nullptr ||
        (veg->boxArray() == t_s.boxArray() && veg->DistributionMap() == t_s.DistributionMap() &&
         veg_index >= 0 && veg_index < veg->nComp()),
        "RelaxSnow::step: the veg_type_map fraction is not on the layout of T_s");
    const bool masking = aging_on && prm.mask_by_canopy;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!masking ||
        (veg != nullptr && z0_index >= 0 && z0_index < veg->nComp() && t_subsoil != nullptr &&
         t_subsoil->boxArray() == t_s.boxArray() && t_subsoil->DistributionMap() == t_s.DistributionMap()),
        "RelaxSnow::step: sim.radiativetransfer.ebal_snow_canopy_masking needs the veg_type_map "
        "fraction, its rough_len length and the deep temperature on the layout of T_s");

    const bool has_snow_input = snow_input.rate != nullptr;
    const Real snow_input_scale = snow_input.scale;
    const int snow_input_index = snow_input.comp;

    ReduceOps<ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpMax, ReduceOpSum,
              ReduceOpSum, ReduceOpMax, ReduceOpSum> reduce_op;
    ReduceData<Real, Real, Real, Real, Real, Long, Real, Real, Long> reduce_data(reduce_op);
    using ReduceTuple = typename decltype(reduce_data)::Type;

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(*m_snow_water[lev], TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        Array4<Real>       ts  = t_s.array(mfi);
        Array4<Real>       wn  = m_snow_water[lev]->array(mfi);
        Array4<Real>       tot = m_budget_totals[lev]->array(mfi);
        Array4<Real>       out = m_soil_moisture[lev]->array(mfi);
        Array4<const Real> le  = lh.const_array(mfi);
        Array4<const Real> pn  = has_snow_input ? snow_input.rate->const_array(mfi)
                                              : Array4<const Real>{};
        const bool has_footprint = footprint != nullptr;
        Array4<const Real> cover_map_arr = has_footprint ? footprint->const_array(mfi) : Array4<const Real>{};
        const EBALLandMaskView mask = ebal_surface_mask_view(land_flag_map, mfi);
        Array4<Real> ag = aging_on ? m_aging_state[lev]->array(mfi) : Array4<Real>{};
        const bool has_veg_input = aging_on && veg != nullptr;
        Array4<const Real> vg = has_veg_input ? veg->const_array(mfi) : Array4<const Real>{};
        Array4<const Real> td = masking ? t_subsoil->const_array(mfi) : Array4<const Real>{};

        reduce_op.eval(bx, reduce_data,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept -> ReduceTuple
        {
            if ((has_footprint && cover_map_arr(i, j, k) > Real(0.5)) || mask.water(i, j)) {
                wn(i, j, k) = Real(0.0);
                out(i, j, k) = Real(0.0);
                if (aging_on) {
                    ag(i, j, k, Density) = prm.density_min;
                    ag(i, j, k, Shortwave_refl) = prm.albedo_max;
                    ag(i, j, k, FreshSwe) = Real(0.0);
                }
                return {Real(0.), Real(0.), Real(0.), Real(0.), Real(0.), Long(0), Real(0.),
                        std::numeric_limits<Real>::lowest(), Long(0)};
            }
            const Real p = has_snow_input ? pn(i, j, k, snow_input_index) * snow_input_scale : Real(0.0);
            const Real e = le(i, j, k) / L_v;

            const Real swe_prev = wn(i, j, k);
            const Real t_old = ts(i, j, k);
            Real w_c = swe_prev, t_c = t_old;
            RelaxSnowFluxes f;
            bool aging_invalid = false;
            if (aging_on) {
                RelaxSnowAge a;
                a.rho = ag(i, j, k, Density);
                a.alb = ag(i, j, k, Shortwave_refl);
                a.fresh = ag(i, j, k, FreshSwe);
                const Real tol = Real(100.0) * std::numeric_limits<Real>::epsilon();
                aging_invalid = swe_prev > Real(0.0) &&
                          (!(a.rho >= prm.density_min * (Real(1.0) - tol) &&
                             a.rho <= prm.density_max * (Real(1.0) + tol)) ||
                           !(a.alb >= prm.albedo_min - tol && a.alb <= prm.albedo_max + tol) ||
                           !(a.fresh >= Real(0.0) && amrex::Math::isfinite(a.fresh)));
                const Real v = has_veg_input ? vg(i, j, k, veg_index) : Real(0.0);
                const Real z0 = masking ? vg(i, j, k, z0_index) : Real(0.0);
                const Real t_p = masking ? td(i, j, k) : Real(0.0);
                f = relax_snow_advance_aged(w_c, t_c, a, p, e, v, dt, prm, z0, t_p);
                ag(i, j, k, Density) = a.rho;
                ag(i, j, k, Shortwave_refl) = a.alb;
                ag(i, j, k, FreshSwe) = a.fresh;
            } else {
                f = relax_snow_advance(w_c, t_c, p, e, dt, prm);
            }
            wn(i, j, k) = w_c;
            ts(i, j, k) = t_c;
            out(i, j, k) = f.thaw_mass + f.vapor_loss;

            tot(i, j, k, SnowInput)    += f.snow_input;
            tot(i, j, k, SnowToVapor) += f.vapor_loss;
            tot(i, j, k, MeltWater)        += f.thaw_mass;

            const Real residual = amrex::Math::abs((w_c - swe_prev)
                                                   - (f.snow_input - f.vapor_loss - f.thaw_mass));
            const bool bad = !amrex::Math::isfinite(t_old) || !amrex::Math::isfinite(swe_prev) ||
                             swe_prev < Real(0.0) ||
                             !amrex::Math::isfinite(t_c) || !amrex::Math::isfinite(w_c) ||
                             w_c < Real(0.0) || aging_invalid;
            return {f.snow_input, f.vapor_loss, f.thaw_mass, w_c, residual, Long(1), t_c,
                    amrex::Math::abs(t_c), bad ? Long(1) : Long(0)};
        });
    }

    ReduceTuple h = reduce_data.value(reduce_op);
    Real s[4] = {amrex::get<0>(h), amrex::get<1>(h), amrex::get<2>(h), amrex::get<3>(h)};
    Real rmax = amrex::get<4>(h);
    Long counts[2] = {amrex::get<5>(h), amrex::get<8>(h)};
    t_s_total_local = amrex::get<6>(h);
    t_s_peak_local = amrex::get<7>(h);
    ParallelDescriptor::ReduceRealSum(s, 4);
    ParallelDescriptor::ReduceRealMax(rmax);
    ParallelDescriptor::ReduceLongSum(counts, 2);
    sums.snow_input = s[0]; sums.vapor_loss = s[1]; sums.thaw_mass = s[2]; sums.swe = s[3];
    sums.budget_residual_max = rmax; sums.columns = counts[0]; sums.invalid_columns = counts[1];
    return sums;
}

void
RelaxSnow::fill_albedo (int lev, MultiFab& shortwave_albedo, const RelaxSnowParams& prm,
                                const MultiFab* footprint, const iMultiFab* land_flag_map,
                                const MultiFab* veg, int veg_index, int z0_index) const
{
    if (!defined(lev)) { return; }
    ebal_assert_surface_mask_layout(land_flag_map, shortwave_albedo, "RelaxSnow::fill_albedo");
    const bool masking = prm.aging_on && prm.mask_by_canopy && m_aging_state[lev] != nullptr;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!masking ||
        (veg != nullptr && veg->boxArray() == shortwave_albedo.boxArray() &&
         veg->DistributionMap() == shortwave_albedo.DistributionMap() &&
         veg_index >= 0 && veg_index < veg->nComp() && z0_index >= 0 && z0_index < veg->nComp()),
        "RelaxSnow::fill_albedo: sim.radiativetransfer.ebal_snow_canopy_masking needs the "
        "veg_type_map fraction and its rough_len length on the layout of the shortwave_refl");
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(shortwave_albedo, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        Array4<Real> a = shortwave_albedo.array(mfi);
        Array4<const Real> wn = m_snow_water[lev]->const_array(mfi);
        const bool has_footprint = footprint != nullptr;
        Array4<const Real> cover_map_arr = has_footprint ? footprint->const_array(mfi) : Array4<const Real>{};
        const EBALLandMaskView mask = ebal_surface_mask_view(land_flag_map, mfi);
        const bool aging_on = prm.aging_on && m_aging_state[lev] != nullptr;
        Array4<const Real> ag = aging_on ? m_aging_state[lev]->const_array(mfi) : Array4<const Real>{};
        Array4<const Real> vg = masking ? veg->const_array(mfi) : Array4<const Real>{};
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (has_footprint && cover_map_arr(i, j, k) > Real(0.5)) { return; }
            if (mask.water(i, j)) { return; }
            if (masking) {
                const Real v = relax_snow_exposed_veg(vg(i, j, k, veg_index), wn(i, j, k),
                                                             ag(i, j, k, Density), vg(i, j, k, z0_index), prm);
                a(i, j, k) = relax_snow_canopy_albedo(a(i, j, k), wn(i, j, k),
                                                              ag(i, j, k, Shortwave_refl), v, prm);
                return;
            }
            a(i, j, k) = aging_on
                ? relax_snow_mixed_albedo(a(i, j, k), wn(i, j, k), ag(i, j, k, Shortwave_refl), prm)
                : relax_snow_mixed_albedo(a(i, j, k), wn(i, j, k), prm);
        });
    }
}

void
RelaxSnow::adjust_z0_for_snow (int lev, MultiFab& z0, const RelaxSnowParams& prm) const
{
    if (!defined(lev)) { return; }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(z0.boxArray() == m_snow_water[lev]->boxArray() &&
                                     z0.DistributionMap() == m_snow_water[lev]->DistributionMap(),
        "RelaxSnow::adjust_z0_for_snow: the rough_len is not on the layout of the snowfall_src");
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(z0, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        Array4<Real> z = z0.array(mfi);
        Array4<const Real> wn = m_snow_water[lev]->const_array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (z(i, j, k) > Real(0.0)) {
                z(i, j, k) = relax_snow_blend_z0(z(i, j, k), wn(i, j, k), prm);
            }
        });
    }
}

void
RelaxSnow::dump_checkpoint (int lev, const std::string& checkpointname) const
{
    if (!defined(lev)) { return; }
    VisMF::Write(*m_snow_water[lev],
                 MultiFabFileFullPrefix(lev, checkpointname, "Level_", "TwoStream_SnowSWE"));
    VisMF::Write(*m_budget_totals[lev],
                 MultiFabFileFullPrefix(lev, checkpointname, "Level_", "TwoStream_SnowTotals"));
    if (m_aging_state[lev]) {
        VisMF::Write(*m_aging_state[lev],
                     MultiFabFileFullPrefix(lev, checkpointname, "Level_", "TwoStream_SnowAge"));
    }
}

void
RelaxSnow::restore_surface_fields (int lev, const std::string& restart_chkfile,
                                   const Periodicity& period)
{
    if (!defined(lev)) { return; }
    const std::string snow_water_path =
        MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "TwoStream_SnowSWE");
    const std::string totals_path =
        MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "TwoStream_SnowTotals");
    const bool has_snow_water = atmsim_checkpoint::path_present_on_io(snow_water_path + "_H");
    const bool has_totals_file = atmsim_checkpoint::path_present_on_io(totals_path + "_H");
    const std::string aging_path =
        MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "TwoStream_SnowAge");
    const bool has_aging_file = atmsim_checkpoint::path_present_on_io(aging_path + "_H");
    if (has_aging_file && !(has_snow_water && has_totals_file)) {
        amrex::Abort("The checkpoint " + restart_chkfile + " holds the force-restore snowfall_src file " +
                     aging_path + " but not " + (has_snow_water ? totals_path : snow_water_path) +
                     ": the checkpoint is incomplete");
    }
    if (!has_snow_water && !has_totals_file) {
        if (lev == 0) {
            amrex::Print() << "NOTE: the checkpoint has no force-restore snowfall_src; seb_snow_swe "
                           << "starts from sim.radiativetransfer.ebal_snow_initial_swe_kg_m2 and the "
                           << "snowfall_src totals restart from zero.\n";
        }
        return;
    }
    if (has_snow_water != has_totals_file) {
        amrex::Abort("The checkpoint " + restart_chkfile + " holds the force-restore snowfall_src file " +
                     (has_snow_water ? snow_water_path : totals_path) + " but not " +
                     (has_snow_water ? totals_path : snow_water_path) + ": the checkpoint is incomplete");
    }
    atmsim_checkpoint::load_field_multifab(*m_snow_water[lev], snow_water_path, 0, 0, 1,
                                             m_snow_water[lev]->nGrowVect(), true, period);
    atmsim_checkpoint::load_field_multifab(*m_budget_totals[lev], totals_path, 0, 0, NumBudgetTerms,
                                             m_budget_totals[lev]->nGrowVect(), true, period);
    if (!m_aging_state[lev]) { return; }
    if (!has_aging_file) {
        m_aging_state[lev]->setVal(m_default_density, Density, 1, m_aging_state[lev]->nGrowVect());
        m_aging_state[lev]->setVal(m_default_albedo, Shortwave_refl, 1, m_aging_state[lev]->nGrowVect());
        m_aging_state[lev]->setVal(0.0, FreshSwe, 1, m_aging_state[lev]->nGrowVect());
        if (lev == 0) {
            amrex::Print() << "NOTE: the checkpoint has no force-restore snowfall_src density and shortwave_refl; "
                           << "its snowfall_src starts from sim.radiativetransfer.ebal_snow_initial_density_kg_m3 = "
                           << m_default_density << " kg/m^3 and sim.radiativetransfer.ebal_snow_albedo = "
                           << m_default_albedo << ".\n";
        }
        return;
    }
    atmsim_checkpoint::load_field_multifab(*m_aging_state[lev], aging_path, 0, 0, AgeCount,
                                             m_aging_state[lev]->nGrowVect(), true, period);
}
