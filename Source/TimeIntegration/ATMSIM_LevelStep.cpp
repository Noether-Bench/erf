#include <ATMSIM.H>
#include "AtmSim_Constants.H"
#include <ATMSIM_Utils.H>
#include "ATMSIM_PBLModels.H"
#include "Microphysics/SBM/ATMSIM_SBMStateManager.H"
#include "Microphysics/SBM/ATMSIM_SBMSpectralDriver.H"

#include <ATMSIM_WindPark.H>

using namespace amrex;

namespace {

void
apply_density_theta_forcing_after_step (MultiFab& S_new, const MultiFab& rhotheta_forcing,
                                   const bool spatial, const bool primitive_forcing, const Real forcing_dt)
{
    for (MFIter mfi(S_new, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        const Array4<Real>&       cell_state_arr = S_new.array(mfi);
        const Array4<const Real>& src_cell_view  = rhotheta_forcing.const_array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            Real src = (spatial) ? src_cell_view(i,j,k) : src_cell_view(0,0,k);
            if (primitive_forcing) { src *= cell_state_arr(i,j,k,ConsDensity_comp); }
            cell_state_arr(i,j,k,RhoPotTemp_comp) += forcing_dt * src;
        });
    }
}

}


void
ATMSIM::Advance (int lev, double time, double dt_lev, int iteration, int  )
{
    BL_PROFILE("ATMSIM::Advance()");

    std::swap(vars_prev[lev], vars_next[lev]);

    if (sbm_state_mgr) {
        std::string diagnostic;
        const bool step_started = lev > 0
            ? sbm_state_mgr->open_step(lev, time, diagnostic, dt_lev)
            : sbm_state_mgr->open_step(lev, time, diagnostic);
        if (!step_started) {
            Abort("SBM state lifecycle at ATMSIM::Advance: " + diagnostic);
        }
        if (!sbm_transport_obj ||
            !sbm_transport_obj->open_physical_step(lev, time, time + dt_lev,
                                                diagnostic)) {
            Abort("SBM AMR register step lifecycle at ATMSIM::Advance: " + diagnostic);
        }
    }

    if (!ibebal_after_radiation()) {
        ibebal_advance(lev, time, dt_lev, vars_prev[lev][Vars::cons],
                      vars_prev[lev][Vars::xvel], vars_prev[lev][Vars::yvel], vars_prev[lev][Vars::zvel]);
    }

    if (land_relaxation_model.active() && ebal_runs_on(lev)) {
        land_relaxation_model.water_begin_step(lev, micro ? micro->Get_SurfPrecipTallyPtrs(lev)
                                                       : SfcPrecipAccumFields{},
                                            geom[lev].Domain().smallEnd(2));
    }

    MultiFab& S_old = vars_prev[lev][Vars::cons];
    MultiFab& S_new = vars_next[lev][Vars::cons];

    MultiFab& x_vel_old = vars_prev[lev][Vars::xvel];
    MultiFab& y_vel_old = vars_prev[lev][Vars::yvel];
    MultiFab& vert_vel_old = vars_prev[lev][Vars::zvel];

    MultiFab& X_vel_new = vars_next[lev][Vars::xvel];
    MultiFab& Y_vel_new = vars_next[lev][Vars::yvel];
    MultiFab& Z_vel_new = vars_next[lev][Vars::zvel];

    X_vel_new.setVal(sentinel_large_value,X_vel_new.nGrowVect());
    Y_vel_new.setVal(sentinel_large_value,Y_vel_new.nGrowVect());
    Z_vel_new.setVal(sentinel_large_value,Z_vel_new.nGrowVect());

    if (lev > 0) {
        vert_vel_old.setBndry(sentinel_large_value);
        PopulateFineLevelPatch(lev, time, {&S_old, &x_vel_old, &y_vel_old, &vert_vel_old},
                           {&S_old, &mom_x_old[lev], &mom_y_old[lev], &mom_z_old[lev]});
    }

    bool perturbation_active = true;
    if (solveConfig.perturb_active(lev))
    {
        turb_pert_fit_height_range(lev);
        if (solveConfig.perturb_auto) {
            turb_pert_auto_refresh(lev, time);
        }
        if (turb_pert_obj.horizontal_refresh_enabled(lev)) {
            if (!solveConfig.perturb_auto) { turb_pert_uniform_wind_refresh(lev, time); }
            perturbation_active = turb_pert_obj.calc_inflow_horizontal_update(lev, time);
        } else {
            turb_pert_obj.calc_inflow_update(lev, dt_lev, x_vel_old, y_vel_old, S_old);
        }
    }

    if (solveConfig.direct_perturb_active(lev) && perturbation_active)
    {
        if (solveConfig.wvel_perturb_active(lev)) {
            auto m_ixtype = vert_vel_old.boxArray().ixType();
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for (MFIter mfi(vert_vel_old,TileXYOnly()); mfi.isValid(); ++mfi) {
                Box bx  = mfi.tilebox();
                const Array4<Real> &cell_values  = vert_vel_old.array(mfi);
                const Array4<const Real> &fluct_cell_arr = turb_pert_obj.fluct_cells[lev].array(mfi);
                turb_pert_obj.apply_inflow(lev, bx, -1, m_ixtype, cell_values, fluct_cell_arr);
            }
            (*bcfuncs_w[lev])(vert_vel_old, x_vel_old, y_vel_old, vert_vel_old.nGrowVect(), time, BoundaryFieldIds::z_vel_bc, true);
        } else {
            auto m_ixtype = S_old.boxArray().ixType();
            const Real perturbation_scale = (solveConfig.disturb_type[lev] == InjectionMode::Direct) ? Real(dt_lev) : one;
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for (MFIter mfi(S_old,TileXYOnly()); mfi.isValid(); ++mfi) {
                Box bx  = mfi.tilebox();
                const Array4<Real> &cell_values  = S_old.array(mfi);
                const Array4<const Real> &fluct_cell_arr = turb_pert_obj.fluct_cells[lev].array(mfi);
                turb_pert_obj.apply_inflow(lev, bx, RhoPotTemp_comp, m_ixtype, cell_values, fluct_cell_arr, perturbation_scale);
            }
            (*bcfuncs_cons[lev])(S_old, x_vel_old, y_vel_old, RhoPotTemp_comp, 1, S_old.nGrowVect(),
                                 time, BoundaryFieldIds::state_bc, true);
        }
    }

    const MultiFab* cell_vol_frac = nullptr;
    if (solveConfig.terrain_mode == TerrainKind::EB) {
        cell_vol_frac = &((get_level_embedded_boundary(lev).get_readonly_eb_factory())->getVolFrac());
    }

    ComposeMomentumComps(x_vel_old, mom_x_old[lev].nGrowVect(),
                       y_vel_old, mom_y_old[lev].nGrowVect(),
                       vert_vel_old, mom_z_old[lev].nGrowVect(),
                       S_old, mom_x_old[lev], mom_y_old[lev], mom_z_old[lev],
                       Geom(lev).Domain(),
                       domain_bc_records, cell_vol_frac, iface_side_arrays(lev, S_old));

    bool prim_refreshed = false;
    for (OrientationIter oit; oit; ++oit) {
        Orientation ori = oit();
        const bool eb_sfc_layer = static_cast<int>(ori) == Orientation::zlo() && eb_sfc_layer_on();
        if ((physical_bc_kind[ori] == ATMSIM_BC::sfc_layer) || eb_sfc_layer) {
            AMREX_ALWAYS_ASSERT(m_SurfaceLayer[ori]);
            if (!prim_refreshed) {
                IntVect ng = pot_temp_prim[lev]->nGrowVect();
                MultiFab::Copy(  *pot_temp_prim[lev], S_old, RhoPotTemp_comp, 0, 1, ng);
                MultiFab::Divide(*pot_temp_prim[lev], S_old, ConsDensity_comp     , 0, 1, ng);
                if (solveConfig.moist_physics_kind != MoistureScheme::None) {
                    ng = vapor_mix_prim[lev]->nGrowVect();

                    MultiFab::Copy(  *vapor_mix_prim[lev], S_old, RhoMoist1_comp, 0, 1, ng);
                    MultiFab::Divide(*vapor_mix_prim[lev], S_old, ConsDensity_comp  , 0, 1, ng);

                    if (solveConfig.humid_indices.qr > -1) {
                        MultiFab::Copy(  *rain_mix_prim[lev], S_old, solveConfig.humid_indices.qr, 0, 1, ng);
                        MultiFab::Divide(*rain_mix_prim[lev], S_old, ConsDensity_comp  , 0, 1, ng);
                    } else {
                        rain_mix_prim[lev]->setVal(0);
                    }
                }
                prim_refreshed = true;
            }
            m_SurfaceLayer[ori]->update_mean_ptrs(lev, vars_prev, pot_temp_prim, vapor_mix_prim, rain_mix_prim);
            m_SurfaceLayer[ori]->update_bl_height(lev, vars_prev, z_phys_center[lev].get(),
                                             solveConfig.humid_indices);

            double elapsed_low_time = time;
            if (static_cast<int>(ori) == Orientation::zlo()) {
                set_sfc_layer_skin(lev);
                set_sfc_layer_snow_z0(lev);
            }
            m_SurfaceLayer[ori]->refresh_fluxes(lev, time, elapsed_low_time,
                                               S_old, z_phys_nd[lev], wall_dist_mf[lev]);
        }
    }

    if (solveConfig.turbine_array_type != WindParkKind::None) {
        step_windfarm_model(Geom(lev), dt_lev, S_old,
                         x_vel_old, y_vel_old, vert_vel_old, windfarm_vars[lev],
                         WindTurbineField[lev], CellMarkers[lev],
                         z_phys_nd[lev].get(), z_phys_center[lev].get(), time);
    }



    advance_radiative_heating(lev, S_old, dt_lev);

    if (ibebal_after_radiation()) {
        ibebal_advance(lev, time, dt_lev, vars_prev[lev][Vars::cons],
                      vars_prev[lev][Vars::xvel], vars_prev[lev][Vars::yvel], vars_prev[lev][Vars::zvel]);
    }

    if (solveConfig.turbSettings[lev].uses_tke_family()) {
        if (m_SurfaceLayer[Orientation::zlo()]) {
            Vector<const MultiFab*> mfs = {&S_old, &x_vel_old, &y_vel_old, &vert_vel_old};
            m_SurfaceLayer[Orientation::zlo()]->impose_SurfaceBoundary_bcs(lev, mfs, Tau[lev],
                                                                        subfilter_hfx1_lev[lev].get() , subfilter_hfx2_lev[lev].get() , subfilter_hfx3_lev[lev].get(),
                                                                        subfilter_q1fx1_lev[lev].get(), subfilter_q1fx2_lev[lev].get(), subfilter_q1fx3_lev[lev].get(),
                                                                        z_phys_nd[lev].get(), &mfs_surface_fluxes[lev]);
        }

        Real* subs_vel_view = (solveConfig.user_w_subsidence) ? d_subsidence_w[lev].data() : nullptr;
        if (solveConfig.turbSettings[lev].uses_native_closure()) {
            native_shoc_increments(lev, &S_old, &x_vel_old, &y_vel_old, &vert_vel_old, subs_vel_view,
                                           Tau[lev][StressIndex::stress13_mf].get(), Tau[lev][StressIndex::stress23_mf].get(),
                                           subfilter_hfx3_lev[lev].get()       , subfilter_q1fx3_lev[lev].get()      ,
                                           turbDiffusivity_lev[lev].get()      , z_phys_nd[lev].get()          ,
                                           dt_lev);

            if (shoc_level_drivers[lev]) {
                Vector<MultiFab*> mfs_velocity = {&S_old, &x_vel_old, &y_vel_old, &vert_vel_old};
                if (lev == 0) {
                    PopulateCoarseLevelPatch(lev, time, mfs_velocity, false);
                    ComposeMomentumComps(x_vel_old, mom_x_old[lev].nGrowVect(),
                                       y_vel_old, mom_y_old[lev].nGrowVect(),
                                       vert_vel_old, mom_z_old[lev].nGrowVect(),
                                       S_old, mom_x_old[lev], mom_y_old[lev], mom_z_old[lev],
                                       Geom(lev).Domain(),
                                       domain_bc_records, cell_vol_frac);
                } else {
                    Vector<MultiFab*> mfs_momentum = {&S_old, &mom_x_old[lev], &mom_y_old[lev], &mom_z_old[lev]};
                    PopulateFineLevelPatch(lev, time, mfs_velocity, mfs_momentum,
                                       true, false);
                }
            }
        }
    }

    if (solveConfig.turbSettings[lev].pbl_scheme == LayerScheme::TWOHALF_EDMF &&
        solveConfig.turbSettings[lev].mynnedmf_as_tendency)
    {
        AMREX_ALWAYS_ASSERT(m_SurfaceLayer[Orientation::zlo()] && edmf_level_states[lev]);
        ApplyMYNNEDMFSources(dt_lev, S_old, x_vel_old, y_vel_old, vert_vel_old, Geom(lev),
                                *m_SurfaceLayer[Orientation::zlo()],
                                (solveConfig.moist_physics_kind != MoistureScheme::None), lev,
                                z_phys_nd[lev].get(), solveConfig.humid_indices,
                                heat_rate_mf[lev].get(), *edmf_level_states[lev]);

        Vector<MultiFab*> mfs_velocity = {&S_old, &x_vel_old, &y_vel_old, &vert_vel_old};
        if (lev == 0) {
            PopulateCoarseLevelPatch(lev, time, mfs_velocity, false);
            ComposeMomentumComps(x_vel_old, mom_x_old[lev].nGrowVect(),
                               y_vel_old, mom_y_old[lev].nGrowVect(),
                               vert_vel_old, mom_z_old[lev].nGrowVect(),
                               S_old, mom_x_old[lev], mom_y_old[lev], mom_z_old[lev],
                               Geom(lev).Domain(),
                               domain_bc_records, cell_vol_frac);
        } else {
            Vector<MultiFab*> mfs_momentum = {&S_old, &mom_x_old[lev], &mom_y_old[lev], &mom_z_old[lev]};
            PopulateFineLevelPatch(lev, time, mfs_velocity, mfs_momentum,
                               true, false);
        }
    }

    const BoxArray&            ba = S_old.boxArray();
    const DistributionMapping& dm = S_old.DistributionMap();

    int nvars = S_old.nComp();

    MultiFab cell_center_source(ba,dm,nvars,1); cell_center_source.setVal(0);

    BoxArray ba_xface(ba); ba_xface.surroundingNodes(0);
    MultiFab x_momentum_source(ba_xface,dm,1,1); x_momentum_source.setVal(0);

    BoxArray ba_yface(ba); ba_yface.surroundingNodes(1);
    MultiFab y_momentum_source(ba_yface,dm,1,1); y_momentum_source.setVal(0);

    BoxArray z_face_boxes(ba); z_face_boxes.surroundingNodes(2);
    MultiFab z_momentum_source(z_face_boxes,dm,1,1); z_momentum_source.setVal(0);
    MultiFab    buoy_force(z_face_boxes,dm,1,1); buoy_force.setVal(0);

    amrex::Vector<MultiFab> dycore_state_old;
    amrex::Vector<MultiFab> dycore_state_new;

    dycore_state_old.push_back(MultiFab(S_old      , amrex::make_alias, 0, nvars));
    dycore_state_old.push_back(MultiFab(mom_x_old[lev], amrex::make_alias, 0,     1));
    dycore_state_old.push_back(MultiFab(mom_y_old[lev], amrex::make_alias, 0,     1));
    dycore_state_old.push_back(MultiFab(mom_z_old[lev], amrex::make_alias, 0,     1));

    dycore_state_new.push_back(MultiFab(S_new      , amrex::make_alias, 0, nvars));
    dycore_state_new.push_back(MultiFab(mom_x_new[lev], amrex::make_alias, 0,     1));
    dycore_state_new.push_back(MultiFab(mom_y_new[lev], amrex::make_alias, 0,     1));
    dycore_state_new.push_back(MultiFab(mom_z_new[lev], amrex::make_alias, 0,     1));

    if (nan_scan_enabled > 1) {
        if (verbose > 1) {
            amrex::Print() << "Testing old state and vels for NaNs before dycore" << std::endl;
        }
        find_nans_in_state(S_old);
        find_nans_in_velocities(mom_x_old[lev],mom_y_old[lev],mom_z_old[lev]);
    }

    if (solveConfig.moist_physics_kind != MoistureScheme::None) {
        if (verbose > 1) {
            amrex::Print() << "Testing on low temperature before dycore" << std::endl;
        }
        scan_low_temperature(S_old);
    } else {
        if (verbose > 1) {
            amrex::Print() << "Testing on negative temperature before dycore" << std::endl;
        }
        scan_negative_theta(S_old);
    }

    advance_dynamics(lev, dycore_state_old, dycore_state_new,
                   x_vel_old, y_vel_old, vert_vel_old,
                   X_vel_new, Y_vel_new, Z_vel_new,
                   cell_center_source, x_momentum_source, y_momentum_source, z_momentum_source, buoy_force,
                   Geom(lev), dt_lev, time);

    if (nan_scan_enabled > 0) {
        if (verbose > 1) {
            amrex::Print() << "Testing new state and vels for NaNs after dycore" << std::endl;
        }
        find_nans_in_state(S_new);
        find_nans_in_velocities(mom_x_new[lev],mom_y_new[lev],mom_z_new[lev]);
    }

    if (solveConfig.moist_physics_kind != MoistureScheme::None) {
        if (verbose > 1) {
            amrex::Print() << "Testing on low temperature after dycore" << std::endl;
        }
        scan_low_temperature(S_new);
    } else {
        if (verbose > 1) {
            amrex::Print() << "Testing on negative temperature after dycore" << std::endl;
        }
        scan_negative_theta(S_new);
    }

    MultiFab theta_pre_mp;
    if (solveConfig.lagged_microphys_heating) {
        strip_lagged_mp_heat(lev, S_new, dt_lev, theta_pre_mp);
    }

    if (solveConfig.user_rhotheta_forcing && solveConfig.user_rhotheta_forcing_post_step)
    {
        apply_density_theta_forcing_after_step(S_new, *rhotheta_forcing[lev],
                                          solveConfig.spatial_rhotheta_source,
                                          solveConfig.forcing_on_primitive_vars, dt_lev);
    }

    if (!solveConfig.moisture_strict_coupling)
    {
        if (Microphysics::moistureModelClass(solveConfig.moist_physics_kind) == MicroFrameType::Lagrangian) {
            if (lev == 0) {
                PopulateCoarseLevelPatch(lev, t_new[lev],
                                   {&S_new, &X_vel_new, &Y_vel_new, &Z_vel_new},
                                    true);
            } else {
                PopulateFineLevelPatch(lev, t_new[lev],
                                   {&S_new, &X_vel_new, &Y_vel_new, &Z_vel_new},
                                   {&S_new, &mom_x_new[lev], &mom_y_new[lev], &mom_z_new[lev]},
                                    true,  true);
            }
        }

        advance_cloud_processes(lev, S_new, dt_lev, iteration, time);

        if (nan_scan_enabled > 0) {
            amrex::Print() << "Testing new state for NaNs after advance_cloud_processes" << std::endl;
            find_nans_in_state(S_new);
        }
    }

    if (solveConfig.lagged_microphys_heating) {
        apply_lagged_mp_heat(lev, S_new, dt_lev, theta_pre_mp);
    }

    double step_end_time = time+dt_lev;
    advance_land_surface(lev, S_new, X_vel_new, Y_vel_new, step_end_time, dt_lev);

    step_urban_model(lev, S_new, X_vel_new, Y_vel_new, dt_lev, Geom(lev),
                  z_phys_nd[lev].get(), *turbDiffusivity_lev[lev]);

    if (m_SfcBoundaryModel) {
        m_SfcBoundaryModel->compute_blend_weights(lev, urban_share_lev[lev][0].get());
        m_SfcBoundaryModel->mark_fields_ready();
    }

   advanceTracers(lev, dt_lev, vars_next, z_phys_nd);

    if (lev < finest_level) {
         IntVect ghost_vels = vars_next[lev][Vars::xvel].nGrowVect();
         (*bcfuncs_cons[lev])(vars_next[lev][Vars::cons], vars_next[lev][Vars::xvel], vars_next[lev][Vars::yvel],
                              0,vars_next[lev][Vars::cons].nComp(),
                              vars_next[lev][Vars::cons].nGrowVect(),time,BoundaryFieldIds::state_bc,true);
            (*bcfuncs_u[lev])(vars_next[lev][Vars::xvel], vars_next[lev][Vars::xvel], vars_next[lev][Vars::yvel],
                              ghost_vels,time,BoundaryFieldIds::x_vel_bc,true);
            (*bcfuncs_v[lev])(vars_next[lev][Vars::yvel], vars_next[lev][Vars::xvel], vars_next[lev][Vars::yvel],
                              ghost_vels,time,BoundaryFieldIds::y_vel_bc,true);
            (*bcfuncs_w[lev])(vars_next[lev][Vars::zvel], vars_next[lev][Vars::xvel], vars_next[lev][Vars::yvel],
                              ghost_vels,time,BoundaryFieldIds::z_vel_bc,true);
    }

    if (lev < finest_level) {
        if (iface_fill_width > 0) {
            dycore_state_old[InteriorVarIds::cons].FillBoundary(geom[lev].periodicity());
            dycore_state_new[InteriorVarIds::cons].FillBoundary(geom[lev].periodicity());
            CellPatchers[lev].RecordCoarseSnapshots({&dycore_state_old[InteriorVarIds::cons], &dycore_state_new[InteriorVarIds::cons]},
                                          {time, time+dt_lev});
        }

        if (iface_fill_width >= 0) {
            dycore_state_old[InteriorVarIds::xmom].FillBoundary(geom[lev].periodicity());
            dycore_state_new[InteriorVarIds::xmom].FillBoundary(geom[lev].periodicity());
            dycore_state_old[InteriorVarIds::ymom].FillBoundary(geom[lev].periodicity());
            dycore_state_new[InteriorVarIds::ymom].FillBoundary(geom[lev].periodicity());
            RegisterCoarseMomentumSeam(lev, dycore_state_old[InteriorVarIds::xmom], dycore_state_new[InteriorVarIds::xmom],
                                     dycore_state_old[InteriorVarIds::ymom], dycore_state_new[InteriorVarIds::ymom],
                                     {time, time+dt_lev});

            dycore_state_old[InteriorVarIds::zmom].FillBoundary(geom[lev].periodicity());
            dycore_state_new[InteriorVarIds::zmom].FillBoundary(geom[lev].periodicity());
            RegisterCoarseZMomentumSeam(lev, dycore_state_old[InteriorVarIds::zmom], dycore_state_new[InteriorVarIds::zmom],
                                      {time, time+dt_lev});
        }

            Interpolater* face_interp_ptr = &face_cons_linear_interp;



            MultiFab zmom_coarse_interp(zmom_crse_mf[lev+1].boxArray(),zmom_crse_mf[lev+1].DistributionMap(),1,0);
            InterpFromCoarseLevel(zmom_coarse_interp,            IntVect{0}, IntVect{0}, dycore_state_old[InteriorVarIds::zmom], 0, 0, 1,
                                  geom[lev], geom[lev+1], refRatio(lev), face_interp_ptr, domain_bc_records, BoundaryFieldIds::z_vel_bc);
            InterpFromCoarseLevel(zmom_crse_mf[lev+1],  IntVect{0}, IntVect{0}, dycore_state_new[InteriorVarIds::zmom], 0, 0, 1,
                                  geom[lev], geom[lev+1], refRatio(lev), face_interp_ptr, domain_bc_records, BoundaryFieldIds::z_vel_bc);
            MultiFab::Subtract(zmom_crse_mf[lev+1],zmom_coarse_interp,0,0,1,IntVect{0});

            Real inv_dt = static_cast<Real>(one/dt_lev);
            zmom_crse_mf[lev+1].mult(inv_dt,0,1,0);
    }

    if (solveConfig.time_avg_velocity) {
        Mean_Vel_atCC(dt[lev], t_avg_count[lev], vel_time_mean[lev].get(), X_vel_new, Y_vel_new, Z_vel_new);
    }

    if (solveConfig.face_sync_int > 0 && (istep[lev] % solveConfig.face_sync_int == 0)
        && geom[lev].isAnyPeriodic())
    {
        X_vel_new.OverrideSync(geom[lev].periodicity());
        Y_vel_new.OverrideSync(geom[lev].periodicity());
        Z_vel_new.OverrideSync(geom[lev].periodicity());
    }



    if (land_relaxation_model.active() && ebal_runs_on(lev)) {
        land_relaxation_model.water_end_step(lev, micro ? micro->Get_SurfPrecipTallyPtrs(lev)
                                                     : SfcPrecipAccumFields{},
                                          geom[lev].Domain().smallEnd(2), dt_lev);
    }

    if (solveConfig.radiation_type == RadiationKind::BiStream) {
        const MultiFab* latitude_ptr = nullptr;
        const MultiFab* longitude_ptr = nullptr;
        const MultiFab* temp_surf = (m_SurfaceLayer[Orientation::zlo()])
                               ? m_SurfaceLayer[Orientation::zlo()]->get_surf_theta(lev)
                               : nullptr;
        const MultiFab* surface_sensible_flux = nullptr;
        const MultiFab* surface_latent_flux = nullptr;
        ebal_sfc_layer_fluxes(lev, surface_sensible_flux, surface_latent_flux);
        Vector<const MultiFab*> radiation_input_fields(6, nullptr);
        const bool multilayer_land_active = solveConfig.land_model_type == LandModelScheme::MULTIPHYS;
        if (m_SfcBoundaryModel) {
            radiation_input_fields = m_SfcBoundaryModel->fetch_radiation_channels(lev);
        }
        twostream_solver.advance(lev, iteration, time + dt_lev, dt_lev, "post_dycore",
                               vars_prev[lev][Vars::cons], z_phys_nd[lev].get(), geom[lev],
                               lsm, radiation_input_fields, multilayer_land_active,
                               heat_rate_mf[lev].get(), rad_flux_mf[lev].get(),
                               temp_surf, surface_sensible_flux, surface_latent_flux, latitude_ptr, longitude_ptr,
                               time + dt_lev + start_time, datetime_on,
                               land_flag_lev[lev].empty() ? nullptr : land_flag_lev[lev][0].get(),
                               ebal_sfc_maps(lev));
    }
    if (rrtmgp_lsm_obj.active() && ebal_runs_on(lev)) {
        const MultiFab* surface_sensible_flux = nullptr;
        const MultiFab* surface_latent_flux = nullptr;
        ebal_sfc_layer_fluxes(lev, surface_sensible_flux, surface_latent_flux);
        rrtmgp_lsm_obj.post_dycore(lev, istep[lev], dt_lev, lsm, surface_sensible_flux, surface_latent_flux,
                                geom[lev].Domain().smallEnd(2), ebal_sfc_maps(lev),
                                land_flag_lev[lev].empty() ? nullptr : land_flag_lev[lev][0].get());
    }
    if (solveConfig.accumulate_mean_vars) {
        if (solveConfig.mean_vars_restart_mode == "time" &&
            time >= static_cast<double>(solveConfig.mean_vars_restart_time)) {
            if (interval_reset_applied == 0) {
                ClearWindowAverages();
                interval_reset_applied = 1;
            }
        }

        Accumulate_Window_Means(dt_lev, t_mean_count[lev], interval_averages[lev].get(),
                                  X_vel_new, Y_vel_new, Z_vel_new, S_new);
    }

}
