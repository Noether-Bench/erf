#include <ATMSIM.H>
#include "ATMSIM_SBMStateManager.H"
#include "ATMSIM_GroundLayerRestrict.H"

using namespace amrex;

namespace atmsim_detail_AdvanceCloudProcesses {

bool
build_sediment_inflow (const BoxArray& ba, const DistributionMapping& dm, const Box& domain,
                 const IntVect& rr, const SettlingFlux& crse, Real dt_fine,
                 MultiFab& inflow)
{
    bool any_box_below_top = false;
    for (int ib = 0; ib < ba.size() && !any_box_below_top; ++ib) {
        any_box_below_top = (ba[ib].bigEnd(2) < domain.bigEnd(2));
    }
    if (!any_box_below_top) { return false; }

    AMREX_ALWAYS_ASSERT(crse.down && crse.dt > Real(0));
    const int ncomp = crse.down->nComp();

    BoxList bl(IndexType(IntVect(0,0,1)));
    for (int ib = 0; ib < ba.size(); ++ib) {
        const Box& b = ba[ib];
        const Box top(IntVect(b.smallEnd(0), b.smallEnd(1), b.bigEnd(2)+1),
                      IntVect(b.bigEnd(0),   b.bigEnd(1),   b.bigEnd(2)+1),
                      IndexType(IntVect(0,0,1)));
        bl.push_back(coarsen(top, rr));
    }
    MultiFab coarse_top_slab(BoxArray(std::move(bl)), dm, ncomp, 0);
    coarse_top_slab.ParallelCopy(*crse.down);

    inflow.define(convert(ba, IntVect(0,0,1)), dm, ncomp+1, 0);
    inflow.setVal(0.0);

    const Real frac = dt_fine / crse.dt;
    for (MFIter mfi(inflow); mfi.isValid(); ++mfi) {
        const Box& b = ba[mfi.index()];
        if (b.bigEnd(2) >= domain.bigEnd(2)) { continue; }

        Box above(b);
        above.setRange(2, b.bigEnd(2)+1);
        const auto ct = coarse_top_slab.const_array(mfi);
        const auto in = inflow.array(mfi);
        for (const Box& ub : ba.complementIn(above)) {
            ParallelFor(ub, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                const int ic = amrex::coarsen(i, rr[0]);
                const int jc = amrex::coarsen(j, rr[1]);
                const int kc = amrex::coarsen(k, rr[2]);
                for (int n = 0; n < ncomp; ++n) {
                    in(i,j,k,n) = ct(ic,jc,kc,n) * frac;
                }
                in(i,j,k,ncomp) = Real(1);
            });
        }
    }
    return true;
}

void
fill_sediment_flux_register (YAFluxRegister& fr, bool as_crse, const SettlingFlux& sf,
                     const MultiFab& cons, const MultiFab& mfx, const MultiFab& mfy,
                     const Geometry& geom)
{
    const int ncomp = sf.down->nComp();
    const Real inv_dt = Real(1) / sf.dt;
    for (MFIter mfi(cons); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        FArrayBox fx(surroundingNodes(bx,0), ncomp, The_Async_Arena());
        FArrayBox fy(surroundingNodes(bx,1), ncomp, The_Async_Arena());
        FArrayBox fz(surroundingNodes(bx,2), ncomp, The_Async_Arena());
        fx.setVal<RunOn::Device>(0.0);
        fy.setVal<RunOn::Device>(0.0);

        const auto down = sf.down->const_array(mfi);
        const auto mx = mfx.const_array(mfi);
        const auto my = mfy.const_array(mfi);
        const auto f = fz.array();
        ParallelFor(fz.box(), ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            f(i,j,k,n) = -down(i,j,k,n) * inv_dt / (mx(i,j,0) * my(i,j,0));
        });

        const std::array<FArrayBox const*, AMREX_SPACEDIM> flux{{&fx, &fy, &fz}};
        for (int n = 0; n < ncomp; ++n) {
            if (as_crse) {
                fr.CrseAdd(mfi, flux, geom.CellSize(), sf.dt, n, sf.conserved_comp[n], 1, RunOn::Device);
            } else {
                fr.FineAdd(mfi, flux, geom.CellSize(), sf.dt, n, sf.conserved_comp[n], 1, RunOn::Device);
            }
        }
        Gpu::streamSynchronize();
    }
}

}
using namespace atmsim_detail_AdvanceCloudProcesses;

void ATMSIM::advance_cloud_processes (int lev,
                                MultiFab& cons,
                                const double& advance_timestep,
                                const int& iteration,
                                const double& time )
{
    BL_PROFILE("ATMSIM::advance_cloud_processes()");
    if (solveConfig.moist_physics_kind != MoistureScheme::None) {
        if (lev > 0) {
            MultiFab& X_vel_new = vars_next[lev][Vars::xvel];
            MultiFab& Y_vel_new = vars_next[lev][Vars::yvel];
            MultiFab& Z_vel_new = vars_next[lev][Vars::zvel];
            PopulateFineLevelPatch(lev, time + advance_timestep,
                               {&cons, &X_vel_new, &Y_vel_new, &Z_vel_new},
                               {&cons, &mom_x_new[lev], &mom_y_new[lev], &mom_z_new[lev]});
        } else {
            cons.FillBoundary(geom[lev].periodicity());
        }
        const auto budget_state_before = chamber_budget_tracker ?
            chamber_budget_tracker->state_totals(cons, geom[lev]) :
            std::array<Real, ScalarBudgetLedger::ScalarCount>{};
        const amrex::MultiFab* base = solveConfig.compressibility_mode[lev] != CompressionMode::DensityEvolving ? &background_state[lev] : nullptr;
        micro->Sync_Micro_Fields_Lev(lev, cons, base);

        MultiFab sediment_inflow;
        const SettlingFlux* coarse_sediment_flux = (lev > 0) ? micro->Get_Settling_Flux(lev-1) : nullptr;
        const bool has_inflow = coarse_sediment_flux && coarse_sediment_flux->down &&
            build_sediment_inflow(grids[lev], dmap[lev], geom[lev].Domain(), ref_ratio[lev-1],
                            *coarse_sediment_flux, static_cast<Real>(advance_timestep), sediment_inflow);
        if (has_inflow) {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!solveConfig.moisture_strict_coupling,
                "sim.moisture_strict_coupling is not supported with refined levels that stop short of the domain top");
            micro->Set_Settling_Inflow(lev, &sediment_inflow);
        }

        {
            BL_PROFILE("ATMSIM::advance_cloud_processes()::scheme");
            micro->Advance(lev, static_cast<Real>(advance_timestep), iteration,
                           static_cast<Real>(time), solveConfig, vars_next, z_phys_nd, physical_bc_kind);
        }

        if (has_inflow) { micro->Set_Settling_Inflow(lev, nullptr); }

        const SettlingFlux* sed = micro->Get_Settling_Flux(lev);
        if (sed && sed->down && solveConfig.coupling_mode == FeedbackMode::Feedback && finest_level > 0) {
            if (lev > 0) {
                bool any_box_raised = false;
                for (int ib = 0; ib < grids[lev].size(); ++ib) {
                    any_box_raised = any_box_raised ||
                        (grids[lev][ib].smallEnd(2) > geom[lev].Domain().smallEnd(2));
                }
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!(solveConfig.moisture_strict_coupling && any_box_raised),
                    "sim.moisture_strict_coupling is not supported with refined levels that stop short of the ground");
            }
            if (lev < finest_level) {
                fill_sediment_flux_register(*getRefluxLedger(lev+1), true, *sed, cons,
                                    *mapfac[lev][MapFactorField::m_x], *mapfac[lev][MapFactorField::m_y], geom[lev]);
            }
            if (lev > 0) {
                fill_sediment_flux_register(*getRefluxLedger(lev), false, *sed, cons,
                                    *mapfac[lev][MapFactorField::m_x], *mapfac[lev][MapFactorField::m_y], geom[lev]);
            }
        }
        micro->Sync_Grid_State_Lev(lev, cons, *z_phys_nd[lev]);
        if (sbm_state_mgr) {
            sbm_state_mgr->fill_core_from_state(lev, cons,
                                               solveConfig.humid_indices.qc,
                                               solveConfig.humid_indices.qr);
        }
        if (chamber_budget_tracker) {
            chamber_budget_tracker->record_micro_increment(
                budget_state_before, chamber_budget_tracker->state_totals(cons, geom[lev]));
        }

        if (lev > 0 && solveConfig.coupling_mode == FeedbackMode::Feedback &&
            Microphysics::moistureModelClass(solveConfig.moist_physics_kind) == MicroFrameType::Lagrangian) {
            CoarsenMoistState(lev - 1);
        }
    }
}

void
ATMSIM::push_precip_totals_down (int lev)
{
    if (!micro || !micro->Get_Settling_Flux(lev+1)) { return; }

    const IntVect rr = ref_ratio[lev];
    GroundLayerRestrict ground(grids[lev+1], dmap[lev+1], rr,
                             geom[lev+1].Domain().smallEnd(2), geom[lev].Domain().smallEnd(2));

    const Real recip_area = Real(1) / static_cast<Real>(rr[0] * rr[1]);
    for (int n = 0; n < micro->Get_MoistField_Size(lev+1); ++n) {
        const MultiFab* fine = micro->Get_MoistField_Ptr(lev+1, n);
        MultiFab* crse = micro->Get_MoistField_Ptr(lev, n);
        if (!fine || !crse) { continue; }
        ground.apply(*fine, *crse, recip_area);
    }
}

void
ATMSIM::strip_lagged_mp_heat (int lev, MultiFab& cons, const double& advance_timestep,
                               MultiFab& theta_pre_mp)
{
    BL_PROFILE("ATMSIM::strip_lagged_mp_heat()");
    const Real dt_lev   = static_cast<Real>(advance_timestep);
    const int  vap_comp_index  = solveConfig.humid_indices.qv;
    const bool has_vapor_comp   = (vap_comp_index >= 0);
    const Real GasConstantRatio = R_v / R_d;

    theta_pre_mp.define(cons.boxArray(), cons.DistributionMap(), 1, 0);

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(cons, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        const auto& cell_state_arr = cons.array(mfi);
        const auto& heating_arr    = microphys_heating[lev]->const_array(mfi);
        const auto& theta_m_view  = theta_pre_mp.array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            cell_state_arr(i,j,k,RhoPotTemp_comp) -= dt_lev * heating_arr(i,j,k);
            const Real qv = (has_vapor_comp) ? cell_state_arr(i,j,k,vap_comp_index) / cell_state_arr(i,j,k,ConsDensity_comp) : zero;
            theta_m_view(i,j,k) = cell_state_arr(i,j,k,RhoPotTemp_comp) * (one + GasConstantRatio * qv);
        });
    }
}

void
ATMSIM::apply_lagged_mp_heat (int lev, const MultiFab& cons, const double& advance_timestep,
                            const MultiFab& theta_pre_mp)
{
    BL_PROFILE("ATMSIM::apply_lagged_mp_heat()");
    const Real inv_dt   = one / static_cast<Real>(advance_timestep);
    const int  vap_comp_index  = solveConfig.humid_indices.qv;
    const bool has_vapor_comp   = (vap_comp_index >= 0);
    const Real GasConstantRatio = R_v / R_d;

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(cons, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        const auto& cell_state_arr = cons.const_array(mfi);
        const auto& theta_m_view  = theta_pre_mp.const_array(mfi);
        const auto& heating_arr    = microphys_heating[lev]->array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const Real qv  = (has_vapor_comp) ? cell_state_arr(i,j,k,vap_comp_index) / cell_state_arr(i,j,k,ConsDensity_comp) : zero;
            const Real fac = one + GasConstantRatio * qv;
            heating_arr(i,j,k) = (cell_state_arr(i,j,k,RhoPotTemp_comp) * fac - theta_m_view(i,j,k)) * inv_dt / fac;
        });
    }
}

namespace atmsim_detail_AdvanceLandSurface {

void update_sland_precipitation (MultiFab& surface_precip_mf,
                               const SfcPrecipAccumFields& sources,
                               const Real dt,
                               const bool save_accumulation)
{
    const bool prefer_total_source = sfc_precip_has_total_source(sources);
    for (MFIter mfi(surface_precip_mf, TileXYOnly()); mfi.isValid(); ++mfi) {
        const Box& bx_horiz = mfi.tilebox();
        auto rainfall_arr = surface_precip_mf.array(mfi);

        Array4<const Real> total_accum_arr{};
        Array4<const Real> rain_src_view{};
        if (sources.total.accum)   { total_accum_arr = sources.total.accum->const_array(mfi); }
        if (sources.rainfall_src.accum)    { rain_src_view = sources.rainfall_src.accum->const_array(mfi); }

        const Real total_to_kgm2 = sources.total.scale_to_kg_m2;
        const Real rain_to_kgm2 = sources.rainfall_src.scale_to_kg_m2;

        ParallelFor(bx_horiz, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            Real accumulation = Real(0.0);
            if (prefer_total_source) {
                accumulation = total_accum_arr(i,j,k) * total_to_kgm2;
            } else {
                if (rain_src_view) { accumulation = rain_src_view(i,j,k) * rain_to_kgm2; }
            }
            if (save_accumulation) {
                rainfall_arr(i,j,k) = accumulation;
            } else {
                rainfall_arr(i,j,k) = amrex::max(Real(0.0),
                    (accumulation - rainfall_arr(i,j,k)) / dt);
            }
        });
    }
}

}
using namespace atmsim_detail_AdvanceLandSurface;

void ATMSIM::advance_land_surface (int lev,
                       MultiFab& state_working,
                       MultiFab& u_lsm_in,
                       MultiFab& yvel_lsm_in,
                       const double& time,
                       const double& advance_timestep)
{
    BL_PROFILE("ATMSIM::advance_land_surface()");
    if (solveConfig.land_model_type != LandModelScheme::None) {
        u_lsm_in.FillBoundary(geom[lev].periodicity());
        yvel_lsm_in.FillBoundary(geom[lev].periodicity());

        lsm.Update_Land_Vars_Lev(lev, state_working, u_lsm_in, yvel_lsm_in);
        const bool moist_precip_on = solveConfig.moist_physics_kind != MoistureScheme::None && solveConfig.moist_physics_kind != MoistureScheme::WarmCloud && solveConfig.moist_physics_kind != MoistureScheme::SaturationAdjust;
        const bool is_sland = solveConfig.land_model_type == LandModelScheme::SLM;
        SfcPrecipAccumFields sland_precip_sources{};
        if (moist_precip_on && is_sland) {
            sland_precip_sources = micro ? micro->Get_SurfPrecipTallyPtrs(lev)
                                       : SfcPrecipAccumFields{};
            update_sland_precipitation(*surface_precip_mf[lev], sland_precip_sources, advance_timestep, false);
            lsm.set_LAND_precip_input(lev, surface_precip_mf[lev].get());
        }

        lsm.set_LAND_terrain_inputs(lev, tsk_by_lev, land_flag_lev);
        if (solveConfig.land_model_type == LandModelScheme::MULTIPHYS) {
            const SfcPrecipAccumFields rainfall_sources =
                micro ? micro->Get_SurfPrecipTallyPtrs(lev)
                      : SfcPrecipAccumFields{};
            BL_PROFILE("ATMSIM::advance_land_surface()::scheme");
            lsm.Advance(lev, state_working, u_lsm_in, yvel_lsm_in,
                        subfilter_hfx3_lev[lev].get(), subfilter_q1fx3_lev[lev].get(),
                        rainfall_sources, time, advance_timestep, istep[0],
                        lsm.Get_LAND_Update_Status(0), z_phys_nd[lev].get());
        } else {
            BL_PROFILE("ATMSIM::advance_land_surface()::scheme");
            lsm.Advance(lev, advance_timestep, t_new[lev], start_time);
        }
        lsm.Sync_Grid_State_Lev(lev, state_working);

        if (moist_precip_on && is_sland) {
            update_sland_precipitation(*surface_precip_mf[lev], sland_precip_sources,
                                     advance_timestep, true);
        }
    }
}

void
ATMSIM::step_urban_model (int lev,
                    MultiFab& state_working,
                    MultiFab& u_wind_in,
                    MultiFab& v_wind_in,
                    const Real& advance_timestep,
                    const Geometry& geom_in,
                    const MultiFab* z_phys_nd_given,
                    MultiFab& turbDiffusivity_in)
{
    BL_PROFILE("ATMSIM::step_urban_model()");
    if (solveConfig.urban_model_type != BuiltUpType::None &&
        solveConfig.urban_active_levels[lev] == 1) {
        u_wind_in.FillBoundary(geom_in.periodicity());
        v_wind_in.FillBoundary(geom_in.periodicity());

        urban_module.Update_CityCanopy_Vars_Lev(lev, state_working, u_wind_in, v_wind_in);

        MultiFab* latitude_ptr = nullptr;
        MultiFab* longitude_ptr = nullptr;
        urban_module.set_city_canopy_terrain_inputs(lev, tsk_by_lev, land_flag_lev, vegetation_class_lev,
                                       urban_share_lev, latitude_ptr, longitude_ptr);

        if (solveConfig.radiation_type != RadiationKind::None) {
            urban_module.set_city_canopy_flux_inputs(lev, solar_decl_val);
        }

        urban_module.Advance(lev, advance_timestep, t_new[lev], start_time, geom_in,
                      z_phys_nd_given, turbDiffusivity_in, frac_day);
        urban_module.Sync_Grid_State_Lev(lev, state_working);
    }
}
