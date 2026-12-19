#include <ATMSIM.H>
#include <ATMSIM_Utils.H>
#include <ATMSIM_ReadFromMesobdy.H>
#include <AtmSimBdyReader.H>
#include <AtmSim_LagrangianMicrophysics.H>
#include "Microphysics/SBM/ATMSIM_SBMAMRSeamLedger.H"
#include "Microphysics/SBM/ATMSIM_SBMSpectralDriver.H"

using namespace amrex;


void
ATMSIM::timeStep (int lev, double time, int  )
{
    MultiFab& S_new = vars_next[lev][Vars::cons];
    MultiFab& X_vel_new = vars_next[lev][Vars::xvel];
    MultiFab& Y_vel_new = vars_next[lev][Vars::yvel];
    MultiFab& Z_vel_new = vars_next[lev][Vars::zvel];


    if (lev == 0) {
        PopulateCoarseLevelPatch(lev, time, {&S_new, &X_vel_new, &Y_vel_new, &Z_vel_new});
    } else if (lev < finest_level) {
        PopulateFineLevelPatch(lev, time, {&S_new, &X_vel_new, &Y_vel_new, &Z_vel_new},
                           {&S_new, &mom_x_new[lev], &mom_y_new[lev], &mom_z_new[lev]});
    }

    const bool nest_pending = (lev == 0) && (lev < max_level) && any_nest_launch_pending(t_new[lev]);

    if (regrid_int > 0 || nest_pending)
    {
        static Vector<int> last_regrid_step(max_level+1, 0);

        if (lev < max_level)
        {
            const bool interval_regrid_due = (regrid_int > 0) && (istep[lev] % regrid_int == 0) &&
                                         (istep[lev] > last_regrid_step[lev]);
            if (interval_regrid_due || nest_pending)
            {
                int old_finest = finest_level;

                if (solveConfig.coupling_mode == FeedbackMode::Feedback &&
                    solveConfig.moist_physics_kind != MoistureScheme::None &&
                    Microphysics::moistureModelClass(solveConfig.moist_physics_kind) == MicroFrameType::Lagrangian &&
                    finest_level >= 1) {
                    micro->CoarsenMicroFields(finest_level);
                    for (int flev = finest_level-1; flev >= lev; --flev) {
                        CoarsenMoistState(flev);
                    }
                }

                Vector<BoxArray> old_particle_grids;
                if (Microphysics::moistureModelClass(solveConfig.moist_physics_kind) == MicroFrameType::Lagrangian) {
                    auto* pc = dynamic_cast<ParticleMicrophysics&>(*micro).getParticleStore();
                    AMREX_ALWAYS_ASSERT(pc != nullptr);
                    old_particle_grids.resize(old_finest + 1);
                    for (int k = 0; k <= old_finest; k++) {
                        old_particle_grids[k] = pc->ParticleBoxArray(k);
                    }
                }

                std::vector<ImmersedFaceSet::RegridSnapshot> ibebal_old_state;
                Vector<BoxArray> ibebal_old_grids;
                Vector<Vector<int>> ibebal_old_proc_map;
                if (ibebal_params.enable) {
                    ibebal_old_state.reserve(old_finest + 1);
                    ibebal_old_grids.reserve(old_finest + 1);
                    ibebal_old_proc_map.reserve(old_finest + 1);
                    for (int k = 0; k <= old_finest; ++k) {
                        AMREX_ALWAYS_ASSERT(m_ibebal[k]);
                        ibebal_old_state.push_back(m_ibebal[k]->capture_regrid_snapshot());
                        ibebal_old_grids.push_back(grids[k]);
                        ibebal_old_proc_map.push_back(dmap[k].ProcessorMap());
                    }
                }

                regrid(lev, static_cast<Real>(time));

                if (nest_pending) {
                    int finest_built = old_finest;
                    while (finest_level > finest_built && any_nest_launch_pending(t_new[lev])) {
                        finest_built = finest_level;
                        regrid(lev, static_cast<Real>(time));
                    }
                }

                if (ibebal_params.enable) {
                    bool changed = (finest_level != old_finest);
                    for (int k = 0; !changed && k <= finest_level; ++k) {
                        changed = (grids[k] != ibebal_old_grids[k] ||
                                   dmap[k].ProcessorMap() != ibebal_old_proc_map[k]);
                    }
                    if (changed) { ibebal_rebuild_after_regrid(ibebal_old_state); }
                }

                if (Microphysics::moistureModelClass(solveConfig.moist_physics_kind) == MicroFrameType::Lagrangian) {
                    auto* pc = dynamic_cast<ParticleMicrophysics&>(*micro).getParticleStore();
                    AMREX_ALWAYS_ASSERT(pc != nullptr);
                    pc->Redistribute();
                    pc->SplitParticlesAtFinerLevel(finest_level);
                }
                particleStore.Redistribute(z_phys_nd);

                if (Microphysics::moistureModelClass(solveConfig.moist_physics_kind) == MicroFrameType::Lagrangian) {
                    auto* pc = dynamic_cast<ParticleMicrophysics&>(*micro).getParticleStore();
                    AMREX_ALWAYS_ASSERT(pc != nullptr);
                    for (int k = old_finest; k >= 1; k--) {
                        pc->MergeParticlesAtCoarserLevel(k, old_particle_grids[k], refRatio(k-1));
                    }
                    if (solveConfig.diffusionSettings.nonmoist_species_count > 0) {
                        for (int k = lev; k <= finest_level; ++k) {
                            micro->Sync_Diagnostic_Field_Lev(k, vars_next[k][Vars::cons], *z_phys_nd[k]);
                        }
                    }
                }

                PropagateCurrentsToFiner(lev+1);
                PropagateSeaSurfaceTempToFiner(lev+1);

                for (int k = lev; k <= finest_level; ++k) {
                    last_regrid_step[k] = istep[k];
                }

                for (int k = old_finest+1; k <= finest_level; ++k) {
                    dt[k] = dt[k-1] / static_cast<double>(nsubsteps[k]);
                }

                VerifyFixedDtCourantLimitAfterRegrid(lev);

                for (int k = lev+1; k <= finest_level; ++k) {
                    ValidateBetaSFactor(k);
                }

                if (solveConfig.relax_from_observations && obs_relax) {
                    for (int k = lev+1; k <= finest_level; ++k) {
                        obs_relax->stage_level_inputs(k, geom[k], vars_next[k][Vars::cons],
                                                   z_phys_nd[k].get(), time);
                    }
                }
            }
        }
    }

    t_old[lev] = time;
    t_new[lev] = time + dt[lev];
    land_relaxation_model.set_model_clock(lev, start_time + t_old[lev]);

    if (Verbose()) {
        amrex::Print() << "[Level " << lev << " step " << istep[lev]+1 << "] ";
        amrex::Print() << std::setprecision(time_fmt_digits)
                       << "ADVANCE from elapsed time = " << t_old[lev] << " to " << t_new[lev]
                       << " with dt = " << dt[lev] << std::endl;
    }

    if (sbm_state_mgr && lev < finest_level &&
        lev + 1 < static_cast<int>(sbm_level_fluxregs.size()) &&
        sbm_level_fluxregs[lev + 1]) {
        std::string diagnostic;
        if (!sbm_level_fluxregs[lev + 1]->open_window(
                time, time + dt[lev], nsubsteps[lev + 1], diagnostic)) {
            Abort("SBM AMR register interval at ATMSIM::timeStep: " + diagnostic);
        }
    }

    Advance(lev, time, dt[lev], istep[lev], nsubsteps[lev]);
    land_relaxation_model.set_model_clock(lev, start_time + t_new[lev]);

    if (sbm_state_mgr) {
        std::string diagnostic;
        if (!sbm_transport_obj ||
            !sbm_transport_obj->commit_physical_step(
                lev, time, time + dt[lev], diagnostic)) {
            Abort("SBM AMR register step intake_gate at ATMSIM::timeStep: " + diagnostic);
        }
    }

    ++istep[lev];

    if (Verbose()) {
        amrex::Print() << "[Level " << lev << " step " << istep[lev] << "] ";
        amrex::Print() << "Advanced " << CountCells(lev) << " cells" << std::endl;
    }

    if (lev < finest_level)
    {
        for (int i = 1; i <= nsubsteps[lev+1]; ++i)
        {
            double fine_start_time = time + (i-1)*dt[lev+1];
            timeStep(lev+1, fine_start_time, i);
        }

        t_new[lev+1] = t_new[lev];
        for (int flev = lev + 1; flev <= finest_level; ++flev) {
            land_relaxation_model.set_model_clock(flev, start_time + t_new[lev]);
        }

        if (solveConfig.coupling_mode == FeedbackMode::Feedback && lev > 0) {
            sync_with_finer(lev);
        }
    }

    if ( verbose && lev == 0 && solveConfig.moist_physics_kind != MoistureScheme::None) {
        amrex::Print() << "CondenseVapor fraction " << time << "  " << cloud_coverage(time) << std::endl;
    }
}
