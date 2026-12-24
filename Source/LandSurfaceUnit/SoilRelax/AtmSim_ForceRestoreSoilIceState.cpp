#include <AtmSim_ForceRestoreSoilIceState.H>

#include <limits>

#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_PlotFileUtil.H>
#include <AMReX_Reduce.H>
#include <AMReX_Utility.H>
#include <AMReX_VisMF.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_iMultiFab.H>

#include <AtmSim_LsmSoilTable.H>
#include <AtmSim_RadStruct.H>
#include <ATMSIM_EBALLandMask.H>
#include <ATMSIM_RestartFieldLoader.H>

using namespace amrex;

RelaxSoilIceParams
SoilIceState::params (const RadiationChoice& rc)
{
    RelaxSoilIceParams p;
    p.d_s    = rc.ebal_moisture_layer_depth_m;
    p.d_2    = rc.ebal_deep_layer_depth_m;
    p.sat_content  = rc.ebal_soil_porosity;
    p.c_s    = rc.ebal_surface_heat_capacity;
    p.ice_inertia  = relax_soil_ice_inertia(rc.ebal_restore_timescale_s);
    p.soil_capacity = land_soil_heat_capacity;
    p.lai    = (rc.ebal_vegetation_type != 0) ? rc.ebal_leaf_area_index : Real(0.0);
    p.swe_critical  = rc.ebal_snow_critical_swe_kg_m2;
    return p;
}

void
SoilIceState::resize (int nlevs_max)
{
    m_layer_ice.resize(nlevs_max);
    m_budget_totals.resize(nlevs_max);
}

void
SoilIceState::allocate_level_flags (int lev, const RadiationChoice& rc, const BoxArray& ba2d,
                                   const DistributionMapping& dm, const IntVect& ng)
{
    if (!rc.ebal_soil_freezing_enable) { return; }
    m_layer_ice[lev]    = std::make_unique<MultiFab>(ba2d, dm, LayerCount, ng);
    m_budget_totals[lev] = std::make_unique<MultiFab>(ba2d, dm, NumBudgetTerms, ng);
    m_layer_ice[lev]->setVal(rc.ebal_soil_ice_surface_default, Surface, 1, ng);
    m_layer_ice[lev]->setVal(rc.ebal_soil_ice_deep_default, Deep, 1, ng);
    m_budget_totals[lev]->setVal(0.0);
}

SoilIceState::StepBudget
SoilIceState::step (int lev, MultiFab& t_s, MultiFab& t_subsoil, MultiFab& q_s,
                           MultiFab& q_subsoil, const MultiFab* swe, const MultiFab* veg,
                           int veg_index, const MultiFab* footprint,
                           const MultiFab* surf_heat_field, Real dt,
                           const RelaxSoilIceParams& prm,
                           Real& t_s_total_local, Real& t_s_peak_local,
                           Real& surf_moisture_sum_local, Real& surf_moisture_max_local,
                           const iMultiFab* land_flag_map)
{
    StepBudget sums;
    t_s_total_local = Real(0.0);
    t_s_peak_local = std::numeric_limits<Real>::lowest();
    surf_moisture_sum_local = Real(0.0);
    surf_moisture_max_local = std::numeric_limits<Real>::lowest();
    if (!defined(lev)) { return sums; }
    ebal_assert_surface_mask_layout(land_flag_map, t_s, "SoilIceState::step");
    for (const MultiFab* mf : {static_cast<const MultiFab*>(&t_s),
                               static_cast<const MultiFab*>(&t_subsoil),
                               static_cast<const MultiFab*>(&q_s),
                               static_cast<const MultiFab*>(&q_subsoil), swe, veg, footprint,
                               surf_heat_field}) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            mf == nullptr || (mf->boxArray() == m_layer_ice[lev]->boxArray() &&
                              mf->DistributionMap() == m_layer_ice[lev]->DistributionMap()),
            "SoilIceState::step: a field is not on the layout of the soil ice");
    }

    const Real surf_layer_mass = bulk_dens_rain * prm.d_s;
    const Real deep_layer_mass = bulk_dens_rain * (prm.d_2 - prm.d_s);
    const Real mass_2 = bulk_dens_rain * prm.d_2;

    ReduceOps<ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum,
              ReduceOpMax, ReduceOpMax, ReduceOpSum, ReduceOpSum,
              ReduceOpSum, ReduceOpMax, ReduceOpSum, ReduceOpMax> reduce_op;
    ReduceData<Real, Real, Real, Real, Real, Real, Real, Real, Long, Long,
               Real, Real, Real, Real> reduce_data(reduce_op);
    using ReduceTuple = typename decltype(reduce_data)::Type;

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(*m_layer_ice[lev], TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        Array4<Real> ts  = t_s.array(mfi);
        Array4<Real> td  = t_subsoil.array(mfi);
        Array4<Real> qs  = q_s.array(mfi);
        Array4<Real> qd  = q_subsoil.array(mfi);
        Array4<Real> wf  = m_layer_ice[lev]->array(mfi);
        Array4<Real> tot = m_budget_totals[lev]->array(mfi);
        const bool has_snow_water = swe != nullptr;
        Array4<const Real> wn = has_snow_water ? swe->const_array(mfi) : Array4<const Real>{};
        const bool has_veg_input = veg != nullptr;
        Array4<const Real> vg = has_veg_input ? veg->const_array(mfi) : Array4<const Real>{};
        const bool has_footprint = footprint != nullptr;
        Array4<const Real> cover_map_arr = has_footprint ? footprint->const_array(mfi) : Array4<const Real>{};
        const bool has_capacity_field = surf_heat_field != nullptr;
        Array4<const Real> cs = has_capacity_field ? surf_heat_field->const_array(mfi) : Array4<const Real>{};
        const EBALLandMaskView mask = ebal_surface_mask_view(land_flag_map, mfi);

        reduce_op.eval(bx, reduce_data,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept -> ReduceTuple
        {
            constexpr Real lowest = std::numeric_limits<Real>::lowest();
            const bool cell_is_water = mask.water(i, j);
            if ((has_footprint && cover_map_arr(i, j, k) > Real(0.5)) || cell_is_water) {
                if (cell_is_water) {
                    wf(i, j, k, Surface) = Real(0.0);
                    wf(i, j, k, Deep) = Real(0.0);
                }
                return {Real(0.), Real(0.), Real(0.), Real(0.), Real(0.), Real(0.),
                        Real(0.), Real(0.), Long(0), Long(0), Real(0.), lowest,
                        Real(0.), lowest};
            }
            const Real t_surf_old = ts(i, j, k), deep_temp_old = td(i, j, k);
            const Real q_surf_old = qs(i, j, k), deep_moisture_old = qd(i, j, k);
            const Real surf_water_old = wf(i, j, k, Surface), deep_water_old = wf(i, j, k, Deep);
            Real surf_temp_new = t_surf_old, deep_temp_new = deep_temp_old, surf_moisture_new = q_surf_old, deep_moisture_new = deep_moisture_old;
            Real surf_water_new = surf_water_old, deep_water_new = deep_water_old;
            const Real w_n = has_snow_water ? wn(i, j, k) : Real(0.0);
            const Real cover_value = has_veg_input ? vg(i, j, k, veg_index) : Real(0.0);
            const Real c_t = has_capacity_field ? cs(i, j, k) : prm.c_s;
            const RelaxSoilIceFluxes f = relax_soil_ice_advance(
                surf_temp_new, deep_temp_new, surf_moisture_new, deep_moisture_new, surf_water_new, deep_water_new, w_n, cover_value, c_t, dt, prm);
            ts(i, j, k) = surf_temp_new;
            td(i, j, k) = deep_temp_new;
            qs(i, j, k) = surf_moisture_new;
            qd(i, j, k) = deep_moisture_new;
            wf(i, j, k, Surface) = surf_water_new;
            wf(i, j, k, Deep) = deep_water_new;

            tot(i, j, k, GroundFreeze) += f.surface_ice_gain;
            tot(i, j, k, GroundMelt)   += f.surface_ice_loss;
            tot(i, j, k, SubsoilFreeze)    += f.deep_ice_gain;
            tot(i, j, k, SubsoilMelt)      += f.deep_ice_loss;

            const Real surf_net_freeze = f.surface_ice_gain - f.surface_ice_loss;
            const Real deep_net_freeze = f.deep_ice_gain - f.deep_ice_loss;
            const Real water_imbalance = amrex::max(
                amrex::max(amrex::Math::abs(surf_layer_mass * (surf_water_new - surf_water_old) - surf_net_freeze),
                           amrex::Math::abs(surf_layer_mass * (surf_moisture_new - q_surf_old) + surf_net_freeze)),
                amrex::max(amrex::Math::abs(deep_layer_mass * (deep_water_new - deep_water_old) - deep_net_freeze),
                           amrex::Math::abs(mass_2 * (deep_moisture_new - deep_moisture_old) + deep_net_freeze)));
            const Real heat_imbalance = amrex::max(
                amrex::Math::abs(c_t * (surf_temp_new - t_surf_old) - heat_fusion * surf_net_freeze),
                amrex::Math::abs(prm.c_s * (deep_temp_new - deep_temp_old) - heat_fusion * deep_net_freeze));
            const bool bad = !amrex::Math::isfinite(t_surf_old) || !amrex::Math::isfinite(deep_temp_old) ||
                             !amrex::Math::isfinite(q_surf_old) || !amrex::Math::isfinite(deep_moisture_old) ||
                             !amrex::Math::isfinite(surf_water_old) || !amrex::Math::isfinite(deep_water_old) ||
                             !amrex::Math::isfinite(c_t) || !(c_t > Real(0.0)) ||
                             surf_water_old < Real(0.0) || deep_water_old < Real(0.0) ||
                             !amrex::Math::isfinite(surf_temp_new) || !amrex::Math::isfinite(deep_temp_new) ||
                             !amrex::Math::isfinite(surf_moisture_new) || !amrex::Math::isfinite(deep_moisture_new) ||
                             !amrex::Math::isfinite(surf_water_new) || !amrex::Math::isfinite(deep_water_new) ||
                             surf_water_new < Real(0.0) || deep_water_new < Real(0.0);
            return {f.surface_ice_gain, f.surface_ice_loss, f.deep_ice_gain, f.deep_ice_loss,
                    surf_layer_mass * surf_water_new, deep_layer_mass * deep_water_new, water_imbalance, heat_imbalance, Long(1),
                    bad ? Long(1) : Long(0), surf_temp_new, amrex::Math::abs(surf_temp_new),
                    surf_moisture_new, amrex::Math::abs(surf_moisture_new)};
        });
    }

    ReduceTuple h = reduce_data.value(reduce_op);
    Real s[6] = {amrex::get<0>(h), amrex::get<1>(h), amrex::get<2>(h), amrex::get<3>(h),
                 amrex::get<4>(h), amrex::get<5>(h)};
    Real r[2] = {amrex::get<6>(h), amrex::get<7>(h)};
    Long counts[2] = {amrex::get<8>(h), amrex::get<9>(h)};
    t_s_total_local = amrex::get<10>(h);
    t_s_peak_local = amrex::get<11>(h);
    surf_moisture_sum_local = amrex::get<12>(h);
    surf_moisture_max_local = amrex::get<13>(h);
    ParallelDescriptor::ReduceRealSum(s, 6);
    ParallelDescriptor::ReduceRealMax(r, 2);
    ParallelDescriptor::ReduceLongSum(counts, 2);
    sums.surface_ice_gain = s[0]; sums.surface_ice_loss = s[1]; sums.deep_ice_gain = s[2]; sums.deep_ice_loss = s[3];
    sums.surf_frozen_sum = s[4]; sums.deep_frozen_sum = s[5];
    sums.peak_water_imbalance = r[0]; sums.peak_heat_imbalance = r[1];
    sums.columns = counts[0]; sums.invalid_columns = counts[1];
    return sums;
}

void
SoilIceState::dump_checkpoint (int lev, const std::string& checkpointname) const
{
    if (!defined(lev)) { return; }
    VisMF::Write(*m_layer_ice[lev],
                 MultiFabFileFullPrefix(lev, checkpointname, "Level_", "TwoStream_SoilIce"));
    VisMF::Write(*m_budget_totals[lev],
                 MultiFabFileFullPrefix(lev, checkpointname, "Level_", "TwoStream_SoilIceTotals"));
}

void
SoilIceState::restore_surface_fields (int lev, const std::string& restart_chkfile,
                                      const Periodicity& period)
{
    const std::string soil_ice_file_prefix =
        MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "TwoStream_SoilIce");
    if (!defined(lev)) {
        if (lev == 0 && atmsim_checkpoint::path_present_on_io(soil_ice_file_prefix + "_H")) {
            amrex::Print() << "NOTE: the checkpoint holds force-restore soil ice, and this run "
                           << "has sim.radiativetransfer.ebal_soil_freezing_enable = false: the ice is "
                           << "dropped, with the water it held.\n";
        }
        return;
    }
    const std::string totals_path =
        MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "TwoStream_SoilIceTotals");
    const bool has_ice_field = atmsim_checkpoint::path_present_on_io(soil_ice_file_prefix + "_H");
    const bool has_totals_file = atmsim_checkpoint::path_present_on_io(totals_path + "_H");
    if (!has_ice_field && !has_totals_file) {
        if (lev == 0) {
            amrex::Print() << "NOTE: the checkpoint has no force-restore soil ice; it starts "
                           << "from sim.radiativetransfer.ebal_soil_ice_surface_default and "
                           << "ebal_soil_ice_deep_default, and the soil ice totals restart "
                           << "from zero.\n";
        }
        return;
    }
    if (has_ice_field != has_totals_file) {
        amrex::Abort("The checkpoint " + restart_chkfile + " holds the force-restore soil ice file " +
                     (has_ice_field ? soil_ice_file_prefix : totals_path) + " but not " +
                     (has_ice_field ? totals_path : soil_ice_file_prefix) + ": the checkpoint is incomplete");
    }
    atmsim_checkpoint::load_field_multifab(*m_layer_ice[lev], soil_ice_file_prefix, 0, 0, LayerCount,
                                             m_layer_ice[lev]->nGrowVect(), true, period);
    atmsim_checkpoint::load_field_multifab(*m_budget_totals[lev], totals_path, 0, 0, NumBudgetTerms,
                                             m_budget_totals[lev]->nGrowVect(), true, period);
}
