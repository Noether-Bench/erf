#include <AtmSim_ForceRestoreHydrologyState.H>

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

SoilRelaxHydrologyParams
SoilRelaxHydrology::params (const RadiationChoice& rc)
{
    SoilRelaxHydrologyParams p;
    p.rainfall_src  = rc.ebal_precipitation_source != EbalPrecipitationSource::None;
    p.deep  = rc.ebal_deep_prognostic_enable;
    p.drain = rc.ebal_drainage_enable;
    p.d_s   = rc.ebal_moisture_layer_depth_m;
    p.d_2   = rc.ebal_deep_layer_depth_m;
    p.tau   = rc.ebal_restore_timescale_s;
    p.wfield_cap  = rc.ebal_soil_moisture_field_capacity;
    p.sat_content = rc.ebal_soil_porosity;
    p.c3    = p.drain ? rc.ebal_drainage_coef_m / rc.ebal_deep_layer_depth_m : Real(0.0);
    p.q_min = rc.ebal_prognostic_q_min;
    p.q_max = rc.ebal_prognostic_q_max;
    return p;
}

void
SoilRelaxHydrology::resize (int nlevs_max)
{
    m_budget_totals.resize(nlevs_max);
}

void
SoilRelaxHydrology::allocate_level_flags (int lev, const RadiationChoice& rc, const BoxArray& ba2d,
                                     const DistributionMapping& dm, const IntVect& ng)
{
    if (!rc.ebal_hydrology_enabled()) { return; }
    m_budget_totals[lev] = std::make_unique<MultiFab>(ba2d, dm, NumBudgetTerms, ng);
    m_budget_totals[lev]->setVal(0.0);
}

SoilRelaxHydrology::StepBudget
SoilRelaxHydrology::step (int lev, const MultiFab& t_s, MultiFab& q_s,
                             MultiFab& q_subsoil, MultiFab& t_subsoil,
                             const MultiFab& lh, const MultiFab* footprint,
                             Real dt, const SoilRelaxHydrologyParams& prm,
                             const SurfaceRelaxPrecipInput& rainfall_src,
                             const MultiFab* snow_water_col,
                             const iMultiFab* land_flag_map,
                             const MultiFab* soil_frozen_field,
                             const MultiFab* c1)
{
    StepBudget sums;
    if (!defined(lev)) { return sums; }
    ebal_assert_surface_mask_layout(land_flag_map, q_s, "SoilRelaxHydrology::step");

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(snow_water_col == nullptr || prm.rainfall_src,
        "SoilRelaxHydrology::step: the snowfall_src layer's water (snow_water_col) needs "
        "sim.radiativetransfer.ebal_precipitation_source, which lets the soil take water");

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        soil_frozen_field == nullptr || (soil_frozen_field->nComp() >= 2 &&
                                soil_frozen_field->boxArray() == q_s.boxArray() &&
                                soil_frozen_field->DistributionMap() == q_s.DistributionMap()),
        "SoilRelaxHydrology::step: the soil ice is not two components on the layout of q_s");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        c1 == nullptr || (c1->nComp() == EbalMoistureCurve::MoistFieldCount &&
                          c1->boxArray() == q_s.boxArray() &&
                          c1->DistributionMap() == q_s.DistributionMap()),
        "SoilRelaxHydrology::step: the C1 terms are not on the layout of q_s");

    const bool has_liquid = prm.rainfall_src && rainfall_src.rate != nullptr;
    const Real rain_scale_fac = rainfall_src.scale;
    const int rain_slot = rainfall_src.comp;

    ReduceOps<ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpMax,
              ReduceOpSum> reduce_op;
    ReduceData<Real, Real, Real, Real, Real, Real, Long> reduce_data(reduce_op);
    using ReduceTuple = typename decltype(reduce_data)::Type;

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(q_s, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        Array4<const Real> ts  = t_s.const_array(mfi);
        Array4<Real>       qs  = q_s.array(mfi);
        Array4<Real>       qd  = q_subsoil.array(mfi);
        Array4<Real>       td  = t_subsoil.array(mfi);
        Array4<const Real> le  = lh.const_array(mfi);
        Array4<const Real> pr  = has_liquid ? rainfall_src.rate->const_array(mfi) : Array4<const Real>{};
        Array4<Real>       tot = m_budget_totals[lev]->array(mfi);
        const bool has_footprint = footprint != nullptr;
        Array4<const Real> cover_map_arr = has_footprint ? footprint->const_array(mfi) : Array4<const Real>{};
        const bool has_crystal = snow_water_col != nullptr;
        Array4<const Real> sw = has_crystal ? snow_water_col->const_array(mfi) : Array4<const Real>{};
        const bool has_ice_field = soil_frozen_field != nullptr;
        Array4<const Real> ice = has_ice_field ? soil_frozen_field->const_array(mfi) : Array4<const Real>{};
        const bool has_moisture_coef = c1 != nullptr;
        Array4<const Real> moisture_coef_arr = has_moisture_coef ? c1->const_array(mfi) : Array4<const Real>{};
        const EBALLandMaskView mask = ebal_surface_mask_view(land_flag_map, mfi);

        reduce_op.eval(bx, reduce_data,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept -> ReduceTuple
        {
            if ((has_footprint && cover_map_arr(i, j, k) > Real(0.5)) || mask.water(i, j)) {
                return {Real(0.), Real(0.), Real(0.), Real(0.), Real(0.), Real(0.), Long(0)};
            }
            Real p = has_liquid ? pr(i, j, k, rain_slot) * rain_scale_fac : Real(0.0);
            if (!amrex::Math::isfinite(p)) { p = Real(0.0); }
            Real e = le(i, j, k) / L_v;
            if (!amrex::Math::isfinite(e)) { e = Real(0.0); }

            const Real q_deep_prev = qd(i, j, k);
            Real q_surf_work = qs(i, j, k), q_deep_work = q_deep_prev, t_deep_work = td(i, j, k);
            const Real rain_input = p;
            if (has_crystal) { p += sw(i, j, k) / dt; }
            const Real ice_surface = has_ice_field ? ice(i, j, k, 0) : Real(0.0);
            const Real ice_deep = has_ice_field ? ice(i, j, k, 1) : Real(0.0);
            const SoilRelaxHydrologyFluxes f =
                soil_relax_hydrology_step(q_surf_work, q_deep_work, t_deep_work, ts(i, j, k), p, e, dt, prm,
                                             ice_surface, ice_deep,
                                             has_moisture_coef ? EbalMoistureCurve::read_from_field(moisture_coef_arr, i, j, k)
                                                    : EbalMoistureCurve{});
            qs(i, j, k) = q_surf_work;
            if (prm.deep) { qd(i, j, k) = q_deep_work; td(i, j, k) = t_deep_work; }

            tot(i, j, k, Hydrometeor)     += rain_input * dt;
            tot(i, j, k, OverlandFlow)   += f.overland_flow;
            tot(i, j, k, Percolation) += f.percolation;
            tot(i, j, k, WaterShortfall)  += f.water_shortfall;

            Real residual = Real(0.0);
            if (prm.deep) {
                residual = amrex::Math::abs(bulk_dens_rain * prm.d_2 * (q_deep_work - q_deep_prev)
                                            - ((p - e) * dt - f.percolation - f.overland_flow + f.water_shortfall));
            }
            return {rain_input * dt, e * dt, f.overland_flow, f.percolation, f.water_shortfall, residual, Long(1)};
        });
    }

    ReduceTuple h = reduce_data.value(reduce_op);
    Real s[5] = {amrex::get<0>(h), amrex::get<1>(h), amrex::get<2>(h), amrex::get<3>(h),
                 amrex::get<4>(h)};
    Real rmax = amrex::get<5>(h);
    Long n = amrex::get<6>(h);
    ParallelDescriptor::ReduceRealSum(s, 5);
    ParallelDescriptor::ReduceRealMax(rmax);
    ParallelDescriptor::ReduceLongSum(n);
    sums.rainfall_src = s[0]; sums.evap_total = s[1]; sums.overland_flow = s[2];
    sums.percolation = s[3]; sums.water_shortfall = s[4]; sums.budget_residual_max = rmax; sums.columns = n;
    return sums;
}

void
SoilRelaxHydrology::dump_checkpoint (int lev, const std::string& checkpointname) const
{
    if (!defined(lev)) { return; }
    VisMF::Write(*m_budget_totals[lev],
                 MultiFabFileFullPrefix(lev, checkpointname, "Level_", "TwoStream_HydrologyTotals"));
}

void
SoilRelaxHydrology::restore_surface_fields (int lev, const std::string& restart_chkfile,
                                        const Periodicity& period)
{
    if (!defined(lev)) { return; }
    const std::string name =
        MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "TwoStream_HydrologyTotals");
    if (!atmsim_checkpoint::path_present_on_io(name + "_H")) {
        if (lev == 0) {
            amrex::Print() << "NOTE: the checkpoint has no force-restore water_budget_enabled totals; "
                           << "seb_rain_total, seb_runoff_total, seb_drainage_total and "
                           << "seb_deficit_total restart from zero.\n";
        }
        return;
    }
    atmsim_checkpoint::load_field_multifab(*m_budget_totals[lev], name, 0, 0, NumBudgetTerms,
                                             m_budget_totals[lev]->nGrowVect(), true, period);
}
