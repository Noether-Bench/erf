    auto advance_nosubstep = [&,sentinel_value_d=sentinel_large_value](Vector<MultiFab>& state_sum,
                              Vector<MultiFab>& S_old,
                              Vector<MultiFab>& slow_forcing,
                              const double fill_time, const double slow_interval_d,
                              const int nrk)
    {
        BL_PROFILE("advance_nosubstep");
        int num_state_types = InteriorVarIds::NumTypes;

        amrex::Real slow_stage_dt = static_cast<Real>(slow_interval_d);

        const auto& dxInv = fine_geom.InvCellSizeArray();

        const amrex::GpuArray<int, InteriorVarIds::NumTypes> fast_comp_start = {0,0,0,0};
        const amrex::GpuArray<int, InteriorVarIds::NumTypes> fast_comp_count = {2,1,1,1};

        if (verbose) amrex::Print() << " No-substepping time integration at level " << level
                                    << std::setprecision(time_fmt_digits)
                                    << " to " << fill_time
                                    << " with dt = " << slow_stage_dt << std::endl;

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        {
            const bool do_tiling = (solveConfig.terrain_mode == TerrainKind::DeformingMesh)
                                 ? false : TilingIfNotGPU();

            for ( MFIter mfi(state_sum[InteriorVarIds::cons],do_tiling); mfi.isValid(); ++mfi)
            {
                const Box bx = mfi.tilebox();
                Box tbx = mfi.nodaltilebox(0);
                Box tby = mfi.nodaltilebox(1);
                Box tbz = mfi.nodaltilebox(2);

                Vector<Array4<Real> >  state_sum_h(num_state_types);
                Vector<Array4<Real> >  old_state_h(num_state_types);
                Vector<Array4<Real> > slow_tendency_h(num_state_types);

                for (int i = 0; i < num_state_types; ++i) {
                     state_sum_h[i]  = state_sum[i].array(mfi);
                     old_state_h[i]  = S_old[i].array(mfi);
                    slow_tendency_h[i] = slow_forcing[i].array(mfi);
                }

                Gpu::AsyncVector<Array4<Real> >  old_state_d(num_state_types);
                Gpu::AsyncVector<Array4<Real> >  state_sum_d(num_state_types);
                Gpu::AsyncVector<Array4<Real> > slow_tendency_d(num_state_types);

                Gpu::copy(Gpu::hostToDevice,  old_state_h.begin(),  old_state_h.end(),  old_state_d.begin());
                Gpu::copy(Gpu::hostToDevice,  state_sum_h.begin(),  state_sum_h.end(),  state_sum_d.begin());
                Gpu::copy(Gpu::hostToDevice, slow_tendency_h.begin(), slow_tendency_h.end(), slow_tendency_d.begin());

                Array4<Real>*  sold =  old_state_d.dataPtr();
                Array4<Real>*  stage_acc =  state_sum_d.dataPtr();
                Array4<Real>* slow_forcing_arr = slow_tendency_d.dataPtr();

                if ( solveConfig.terrain_mode == TerrainKind::DeformingMesh )
                {
                    const Array4<const Real>& jac_old =     jacobian_cc[level]->const_array(mfi);
                    const Array4<const Real>& jac_new = jacobian_cc_new[level]->const_array(mfi);
                    const Array4<const Real>& jac_stage = jacobian_cc_src[level]->const_array(mfi);

                    const Array4<const Real>& z_node_old =     z_phys_nd[level]->const_array(mfi);
                    const Array4<const Real>& z_node_new = z_node_new_mf[level]->const_array(mfi);

                    const Array4<const Real>& map_factor_u = mapfac[level][MapFactorField::u_x]->const_array(mfi);
                    const Array4<const Real>& mf_v = mapfac[level][MapFactorField::v_y]->const_array(mfi);

                    const Array4<Real      >& z_height_arr  =  z_t_rk_mf[level]->array(mfi);

                    ParallelFor(bx, fast_comp_count[InteriorVarIds::cons],
                    [=] AMREX_GPU_DEVICE (int i, int j, int k, int nn) {
                        const int n = fast_comp_start[InteriorVarIds::cons] + nn;
                        stage_acc[InteriorVarIds::cons](i,j,k,n)  = jac_old(i,j,k) *  sold[InteriorVarIds::cons](i,j,k,n)
                                                      + slow_stage_dt * jac_stage(i,j,k) * slow_forcing_arr[InteriorVarIds::cons](i,j,k,n);
                        stage_acc[InteriorVarIds::cons](i,j,k,n) /= jac_new(i,j,k);
                    });

                    ParallelFor(tbx, tby,
                    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                        Real scale_zeta_old = Evaluate_Metric_zeta_AtIface(i, j, k, dxInv, z_node_old);
                        Real scale_zeta_new = Evaluate_Metric_zeta_AtIface(i, j, k, dxInv, z_node_new);
                        stage_acc[InteriorVarIds::xmom](i,j,k) = ( scale_zeta_old *  sold[InteriorVarIds::xmom](i,j,k)
                                                     + slow_stage_dt * slow_forcing_arr[InteriorVarIds::xmom](i,j,k) ) / scale_zeta_new;
                    },
                    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                        Real scale_zeta_old = Evaluate_Metric_zeta_AtJface(i, j, k, dxInv, z_node_old);
                        Real scale_zeta_new = Evaluate_Metric_zeta_AtJface(i, j, k, dxInv, z_node_new);
                        stage_acc[InteriorVarIds::ymom](i,j,k) = ( scale_zeta_old *  sold[InteriorVarIds::ymom](i,j,k)
                                                     + slow_stage_dt * slow_forcing_arr[InteriorVarIds::ymom](i,j,k) ) / scale_zeta_new;
                    });
                    ParallelFor(tbz,
                    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                        if (k == 0) {
                            Real dens_on_face =  stage_acc[InteriorVarIds::cons](i,j,k,ConsDensity_comp);
                            stage_acc[InteriorVarIds::zmom](i,j,k) = OmegaToWind(i,j,k,dens_on_face*z_height_arr(i,j,k),
                                                                    stage_acc[InteriorVarIds::xmom], stage_acc[InteriorVarIds::ymom],
                                                                    map_factor_u, mf_v, z_node_new,dxInv);
                        } else {
                            Real metric_jac_old_kface = half_value * (jac_old(i,j,k) + jac_old(i,j,k-1));
                            Real metric_jac_new_kface = half_value * (jac_new(i,j,k) + jac_new(i,j,k-1));
                            stage_acc[InteriorVarIds::zmom](i,j,k) = ( metric_jac_old_kface *  sold[InteriorVarIds::zmom](i,j,k)
                                                         + slow_stage_dt * slow_forcing_arr[InteriorVarIds::zmom](i,j,k) ) / metric_jac_new_kface;
                        }
                    });

                } else if (solveConfig.terrain_mode != TerrainKind::EB) {
                    const Array4<const Real>& jac_old = jacobian_cc[level]->const_array(mfi);
                    ParallelFor(bx, fast_comp_count[InteriorVarIds::cons],
                    [=] AMREX_GPU_DEVICE (int i, int j, int k, int nn) {
                        const int n = fast_comp_start[InteriorVarIds::cons] + nn;
                        if (jac_old(i,j,k) > zero) {
                            stage_acc[InteriorVarIds::cons](i,j,k,n) = sold[InteriorVarIds::cons](i,j,k,n) + slow_stage_dt *
                               ( slow_forcing_arr[InteriorVarIds::cons](i,j,k,n) );
                        } else {
                            stage_acc[InteriorVarIds::cons](i,j,k,n) = sold[InteriorVarIds::cons](i,j,k,n);
                        }
                    });

                    ParallelFor(tbx, tby, tbz,
                    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                        stage_acc[InteriorVarIds::xmom](i,j,k) = sold[InteriorVarIds::xmom](i,j,k)
                                                   + slow_stage_dt * slow_forcing_arr[InteriorVarIds::xmom](i,j,k);
                    },
                    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                        stage_acc[InteriorVarIds::ymom](i,j,k) = sold[InteriorVarIds::ymom](i,j,k)
                                                   + slow_stage_dt * slow_forcing_arr[InteriorVarIds::ymom](i,j,k);
                    },
                    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                        stage_acc[InteriorVarIds::zmom](i,j,k) = sold[InteriorVarIds::zmom](i,j,k)
                                                   + slow_stage_dt * slow_forcing_arr[InteriorVarIds::zmom](i,j,k);
                    });
                }
            }
        }

        if (solveConfig.terrain_mode == TerrainKind::EB)
        {
            BL_PROFILE("no_substep_fun_redistribute");

            Vector<MultiFab> dUdt(InteriorVarIds::NumTypes);
            dUdt[InteriorVarIds::cons].define(ba, dm, slow_forcing[InteriorVarIds::cons].nComp(), slow_forcing[InteriorVarIds::cons].nGrow(), MFInfo(), EBFactory(level));
            for (int i = 1; i <= AMREX_SPACEDIM; ++i) {
                dUdt[i].define(slow_forcing[i].boxArray(), slow_forcing[i].DistributionMap(), slow_forcing[i].nComp(), slow_forcing[i].nGrow(), MFInfo());
            }
            for (int i = 0; i <= AMREX_SPACEDIM; ++i) {
                MultiFab::Copy(dUdt[i], slow_forcing[i], 0, 0, slow_forcing[i].nComp(), slow_forcing[i].nGrow());
                dUdt[i].setDomainBndry(sentinel_value_d, 0, fast_comp_count[i], fine_geom);
            }

            BCRec const* dev_bnd_ptr = domain_bc_records_d.data();
            IntVect pert_grow_vect = S_old[InteriorVarIds::cons].nGrowVect();

            MultiFab S_cons_perturb(ba, dm, S_old[InteriorVarIds::cons].nComp(), pert_grow_vect, MFInfo(), EBFactory(level));
            MultiFab rt0(ba, dm, 1, pert_grow_vect, MFInfo(), EBFactory(level));

            MultiFab::Copy(S_cons_perturb, S_old[InteriorVarIds::cons],0,0,S_cons_perturb.nComp(), pert_grow_vect);

            MultiFab::Copy(rt0,background_state[level],ReferenceProfile::base_theta_comp,0,1,pert_grow_vect);

            MultiFab::Multiply(rt0,background_state[level],ReferenceProfile::base_density_comp,0,1,pert_grow_vect);

            MultiFab::Subtract(S_cons_perturb, background_state[level], ReferenceProfile::base_density_comp,0,1,pert_grow_vect);
            MultiFab::Subtract(S_cons_perturb, rt0              ,                  0,1,1,pert_grow_vect);

            spread_excess_term(fast_comp_count[InteriorVarIds::cons], fine_geom, slow_forcing[InteriorVarIds::cons], dUdt[InteriorVarIds::cons],
                              S_cons_perturb, EBFactory(level), dev_bnd_ptr, slow_stage_dt);

            spread_excess_term(fast_comp_count[InteriorVarIds::xmom], fine_geom, slow_forcing[InteriorVarIds::xmom], dUdt[InteriorVarIds::xmom],
                              S_old[InteriorVarIds::xmom], *(get_level_embedded_boundary(level).get_xface_factory()), dev_bnd_ptr, slow_stage_dt, InteriorVarIds::xmom);
            spread_excess_term(fast_comp_count[InteriorVarIds::ymom], fine_geom, slow_forcing[InteriorVarIds::ymom], dUdt[InteriorVarIds::ymom],
                              S_old[InteriorVarIds::ymom], *(get_level_embedded_boundary(level).get_yface_factory()), dev_bnd_ptr, slow_stage_dt, InteriorVarIds::ymom);
            spread_excess_term(fast_comp_count[InteriorVarIds::zmom], fine_geom, slow_forcing[InteriorVarIds::zmom], dUdt[InteriorVarIds::zmom],
                              S_old[InteriorVarIds::zmom], *(get_level_embedded_boundary(level).fetch_w_face_factory()), dev_bnd_ptr, slow_stage_dt, InteriorVarIds::zmom);


#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for ( MFIter mfi(state_sum[InteriorVarIds::cons],TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                const Box bx = mfi.tilebox();
                Box tbx = mfi.nodaltilebox(0);
                Box tby = mfi.nodaltilebox(1);
                Box tbz = mfi.nodaltilebox(2);

                const Array4<Real      >& state_sum_c  =  state_sum[InteriorVarIds::cons].array(mfi);
                const Array4<Real      >& state_sum_u  =  state_sum[InteriorVarIds::xmom].array(mfi);
                const Array4<Real      >& state_sum_v  =  state_sum[InteriorVarIds::ymom].array(mfi);
                const Array4<Real      >& state_sum_w  =  state_sum[InteriorVarIds::zmom].array(mfi);
                const Array4<const Real>& old_state_c  =  S_old[InteriorVarIds::cons].const_array(mfi);
                const Array4<const Real>& old_state_u  =  S_old[InteriorVarIds::xmom].const_array(mfi);
                const Array4<const Real>& old_state_v  =  S_old[InteriorVarIds::ymom].const_array(mfi);
                const Array4<const Real>& old_state_w  =  S_old[InteriorVarIds::zmom].const_array(mfi);
                const Array4<const Real>& slow_tendency_c = slow_forcing[InteriorVarIds::cons].const_array(mfi);
                const Array4<const Real>& slow_tendency_u = slow_forcing[InteriorVarIds::xmom].const_array(mfi);
                const Array4<const Real>& slow_tendency_v = slow_forcing[InteriorVarIds::ymom].const_array(mfi);
                const Array4<const Real>& slow_tendency_w = slow_forcing[InteriorVarIds::zmom].const_array(mfi);

                const Array4<const Real>& vol_frac_c = (get_level_embedded_boundary(level).get_readonly_eb_factory())->getVolFrac().const_array(mfi);
                const Array4<const Real>& vol_frac_u = (get_level_embedded_boundary(level).get_xface_factory())->getVolFrac().const_array(mfi);
                const Array4<const Real>& vol_frac_v = (get_level_embedded_boundary(level).get_yface_factory())->getVolFrac().const_array(mfi);
                const Array4<const Real>& vol_frac_w = (get_level_embedded_boundary(level).fetch_w_face_factory())->getVolFrac().const_array(mfi);

                ParallelFor(bx, fast_comp_count[InteriorVarIds::cons], [=] AMREX_GPU_DEVICE (int i, int j, int k, int nn)
                {
                    const int n = fast_comp_start[InteriorVarIds::cons] + nn;
                    state_sum_c(i,j,k,n) = (vol_frac_c(i,j,k) > zero) ? old_state_c(i,j,k,n) + slow_stage_dt * slow_tendency_c(i,j,k,n)
                                                              : old_state_c(i,j,k,n);
                });

                ParallelFor(tbx, tby, tbz,
                [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    state_sum_u(i,j,k) = (vol_frac_u(i,j,k) > zero) ? old_state_u(i,j,k) + slow_stage_dt * slow_tendency_u(i,j,k)
                                                            : old_state_u(i,j,k);
                },
                [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    state_sum_v(i,j,k) = (vol_frac_v(i,j,k) > zero) ? old_state_v(i,j,k) + slow_stage_dt * slow_tendency_v(i,j,k)
                                                            : old_state_v(i,j,k);
                },
                [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    state_sum_w(i,j,k) = (vol_frac_w(i,j,k) > zero) ? old_state_w(i,j,k) + slow_stage_dt * slow_tendency_w(i,j,k)
                                                            : old_state_w(i,j,k);
                });
            }
        }

        if (solveConfig.relax_slow_implicit_w(level))
        {
            const Real damp_strength = solveConfig.dampingSettings.damp_rate;
            const Real* damp_profile_w = d_damp_weight_stag_at_lev;
            const Real* w_bar_prof        = d_damp_target_ptrs_at_lev[RelaxComp::w_bar_prof];
            const int klo = fine_geom.Domain().smallEnd(2);
            const int khi = fine_geom.Domain().bigEnd(2);
            const bool is_eb = (solveConfig.terrain_mode == TerrainKind::EB);
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for (MFIter mfi(state_sum[InteriorVarIds::zmom],TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                const Box tbz = mfi.tilebox();
                const Array4<Real      >& rho_zface_store = state_sum[InteriorVarIds::zmom].array(mfi);
                const Array4<const Real>& cons  = S_old[InteriorVarIds::cons].const_array(mfi);
                const Array4<const Real>  vfrac = is_eb ?
                    (get_level_embedded_boundary(level).fetch_w_face_factory())->getVolFrac().const_array(mfi) : Array4<const Real>{};
                ParallelFor(tbz, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    if (k <= klo || k > khi) { return; }
                    if (is_eb && vfrac(i,j,k) <= zero) { return; }
                    const Real a = slow_stage_dt * damp_strength * damp_profile_w[k];
                    const Real density_on_w_face = half_value * (cons(i,j,k,ConsDensity_comp) + cons(i,j,k-1,ConsDensity_comp));
                    rho_zface_store(i,j,k) = (rho_zface_store(i,j,k) + a * density_on_w_face * w_bar_prof[k]) / (one + a);
                });
            }
        }

        if (StageBlendWeight(nrk, level, solveConfig) > Real(0) && iface_momentum_enabled(level+1)) {
            iface_momentum_log(level, 0, 1, fill_time - slow_interval_d, fill_time,
                                    S_old[InteriorVarIds::cons], state_sum[InteriorVarIds::cons], false);
        }

        apply_boundaries(state_sum, fill_time, state_sum[InteriorVarIds::cons].nGrow(), state_sum[InteriorVarIds::xmom].nGrow(),
                  fast_bcs_only=true, vel_mom_in_sync=false);

        if (solveConfig.compressibility_mode[level] != CompressionMode::DensityEvolving) {
            bool have_blanking = (shell_xforce_mf[level] || shell_yforce_mf[level] || shell_zforce_mf[level]);
            if (have_blanking) {
                project_velocity_thin_body(level, slow_stage_dt, state_sum);
            } else {
                apply_momentum_projection(level, fill_time, slow_stage_dt, state_sum, true);
            }
        }
    };

#include "ATMSIM_SourceTermHeaders.H"

auto run_acoustic_substeps = [&,one_dev=one,zero_dev=zero](int acoustic_step_index, int n_inner_steps, int nrk,
                                    Vector<MultiFab>& state_slow_rhs,
                                    const Vector<MultiFab>& S_old,
                                    Vector<MultiFab>& stage_state,
                                    Vector<MultiFab>& S_data,
                                    const double fast_timestep,
                                    const double  ,
                                    const Real inv_inner_steps,
                                    const double substep_begin_old,
                                    const double substep_end_new)
{
        BL_PROFILE("run_acoustic_substeps");
        if (verbose) amrex::Print() << "Fast time integration at level " << level
                                    << std::setprecision(time_fmt_digits)
                                    << " from " << substep_begin_old << " to " << substep_end_new
                                    << " with dt = " << fast_timestep << std::endl;

        Real acoustic_offcenter;
        bool beta_s_field_flag;
        if (solveConfig.stepping_scheme[level] == IntegratorKind::Split_Implicit) {
            acoustic_offcenter = solveConfig.acoustic_offcenter;
            beta_s_field_flag = solveConfig.use_variable_offcenter;
        } else {
            acoustic_offcenter = -one_dev;
            beta_s_field_flag = false;
        }

        const bool moving_mesh_active = (solveConfig.terrain_mode == TerrainKind::DeformingMesh);

        const GpuArray<Real, AMREX_SPACEDIM> dxInv = fine_geom.InvCellSizeArray();

        MultiFab* canopy_drag_mf = (solveConfig.forest_drag_enabled) ?
            m_canopy_drag[level]->fetch_drag_field() : nullptr;

        MultiFab* terrain_mask_mf = (solveConfig.terrain_mode == TerrainKind::BodyForcing ||
                                   solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing ) ?
            blank_mf_list[level].get() : nullptr;
        MultiFab* mf_blank_xface = (solveConfig.terrain_mode == TerrainKind::BodyForcing ||
                                         solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing ) ?
            blank_xface_list[level].get() : nullptr;
        MultiFab* mf_blank_yface = (solveConfig.terrain_mode == TerrainKind::BodyForcing ||
                                         solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing ) ?
            blank_yface_list[level].get() : nullptr;
        MultiFab* mf_blank_zface = (solveConfig.terrain_mode == TerrainKind::BodyForcing ||
                                         solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing ) ?
            blank_zface_list[level].get() : nullptr;

        Vector<MultiFab> Alias_state_to_use;
        if (acoustic_step_index == 0) {
            Alias_state_to_use.push_back(MultiFab(S_old[InteriorVarIds::cons],make_alias,0,S_old[InteriorVarIds::cons].nComp()));
            Alias_state_to_use.push_back(MultiFab(S_old[InteriorVarIds::xmom],make_alias,0,1));
            Alias_state_to_use.push_back(MultiFab(S_old[InteriorVarIds::ymom],make_alias,0,1));
            Alias_state_to_use.push_back(MultiFab(S_old[InteriorVarIds::zmom],make_alias,0,1));
        } else {
            Alias_state_to_use.push_back(MultiFab(S_data[InteriorVarIds::cons],make_alias,0,S_data[InteriorVarIds::cons].nComp()));
            Alias_state_to_use.push_back(MultiFab(S_data[InteriorVarIds::xmom],make_alias,0,1));
            Alias_state_to_use.push_back(MultiFab(S_data[InteriorVarIds::ymom],make_alias,0,1));
            Alias_state_to_use.push_back(MultiFab(S_data[InteriorVarIds::zmom],make_alias,0,1));
        }

        bool l_use_immersed = (solveConfig.terrain_mode == TerrainKind::BodyForcing ||
                         solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing);
        Table1D<Real> plane_rho_to_pass = l_use_immersed ? density_plane_avg[level].table() : Table1D<Real>();
        Table1D<Real> plane_theta_to_pass = l_use_immersed ? temp_horiz_mean[level].table() : Table1D<Real>();

        assemble_source_terms(level, nrk, fast_timestep, substep_begin_old,
                     Alias_state_to_use, primitive_state, center_source, background_state[level], z_phys_center[level].get(),
                     xvel_next, yvel_next, zvel_next,
                     heat_rate_mf[level].get(),
                     terrain_mask_mf, fine_geom, solveConfig,
                     mapfac[level],
                     rhotheta_forcing[level].get(), rhoqt_forcing[level].get(),
                     dptr_zvel_base_sub, d_damp_target_ptrs_at_lev,
                     d_damp_weight_at_lev,
                     turb_pert_obj,
                     plane_rho_to_pass, plane_theta_to_pass,
                     canopy_drag_mf, &S_old[InteriorVarIds::cons],
                     false);

        const bool l_flux_corr = IsFluxRegisterStage(nrk, level, finest_level, solveConfig);

        YAFluxRegister* fr_as_crse = nullptr;
        YAFluxRegister* fr_as_fine = nullptr;
        if (l_flux_corr) {
            if (level < finest_level) {
                fr_as_crse = getRefluxLedger(level+1);
            }
            if (level > 0) {
                fr_as_fine = getRefluxLedger(level);
            }
        }

        MultiFab base_state_alias;
        if ( solveConfig.terrain_mode == TerrainKind::DeformingMesh ) {
            base_state_alias = MultiFab(reference_state_new[level], make_alias, 0, ReferenceProfile::num_comps);
        } else {
            base_state_alias = MultiFab(background_state[level], make_alias, 0, ReferenceProfile::num_comps);
        }

        make_momentum_sources(level, substep_begin_old, fast_timestep, Alias_state_to_use,
                         z_phys_nd[level].get(), z_phys_center[level].get(), stretch_dz_host[level],
                         xvel_next, yvel_next, zvel_next,
                         xmom_forcing, ymom_forcing, zmom_forcing,
                         base_state_alias, canopy_drag_mf, terrain_mask_mf,
                         mf_blank_xface, mf_blank_yface, mf_blank_zface,
                         latCosine_m[level].get(), sinLatMap_m[level].get(), fine_geom, solveConfig,
                         mapfac[level],
                         (solveConfig.have_balanced_wind_profile) ? dev_geo_wind_u[level].data() : nullptr,
                         (solveConfig.have_balanced_wind_profile) ? dev_geo_wind_v[level].data() : nullptr,
                         dptr_zvel_base_sub, d_damp_target_ptrs_at_lev,
                         d_damp_weight_at_lev, d_damp_weight_stag_at_lev, device_sponge_pointers_at_lev,
                         (solveConfig.packed_input_lateral_forcing? &forecast_buffer_interp[level] : nullptr),
                         snd_profile_lev(level), lsforce_at_level(level), lsforce_data[level],
                         get_level_embedded_boundary(level), false, level_birth_time[level]);

        std::unique_ptr<MultiFab> z_pert_mf;
        if ( solveConfig.terrain_mode == TerrainKind::DeformingMesh )
        {
            z_pert_mf = std::make_unique<MultiFab>(S_data[InteriorVarIds::zmom].boxArray(), S_data[InteriorVarIds::zmom].DistributionMap(), 1, 1);
            advance_terrain_substep(level, substep_begin_old, substep_end_new, fast_timestep, S_data, z_pert_mf);
        }

        bool l_vapor_active = ( solveConfig.moist_physics_kind != MoistureScheme::None );

        if ( (acoustic_step_index == 0) || (solveConfig.terrain_mode == TerrainKind::DeformingMesh) )
        {
            fill_fast_terms(level, fast_terms, stage_state, primitive_state, pi_rk, fine_geom,
                             l_vapor_active, SolverSettings::grid_kind, solveConfig.gravity, solveConfig.c_p,
                             (moving_mesh_active ? jacobian_cc_new[level] : jacobian_cc[level]), fast_timestep, acoustic_offcenter,
                             z_phys_center[level].get(), z_phys_nd[level].get(),
                             !moving_mesh_active && solveConfig.cell_center_metric_on(level),
                             beta_s_field_flag, solveConfig.acoustic_offcenter_margin, physical_bc_kind);
        }

        bool rayleigh_w_is_implicit = solveConfig.relax_implicit_w(level);
        Real l_sponge_rate         = solveConfig.dampingSettings.damp_rate;

        CoarseFineFaceFluxes amr_face_fluxes;
        Array<MultiFab, AMREX_SPACEDIM> record_faces;
        MultiFab coarse_fine_w_flux, coarse_fine_w_flux_old;
        const bool coarse_fine_terrain = (solveConfig.grid_kind == MeshType::VaryingSpacing);
        const bool coarse_fine_stage   = (StageBlendWeight(nrk, level, solveConfig) > Real(0));
        const bool coarse_fine_record  = coarse_fine_stage && iface_flux_log_on(level);
        const bool coarse_fine_impose  = coarse_fine_stage && (level > 0) && iface_flux_log_on(level-1);
        if (coarse_fine_record) {
            const int mom[AMREX_SPACEDIM] = {AMREX_D_DECL(InteriorVarIds::xmom, InteriorVarIds::ymom, InteriorVarIds::zmom)};
            const int first_flux_dir = iface_momentum_enabled(level+1) ? 2 : 0;
            for (int dir = first_flux_dir; dir < AMREX_SPACEDIM; ++dir) {
                record_faces[dir].define(S_data[mom[dir]].boxArray(), S_data[mom[dir]].DistributionMap(), 1, 0);
                amr_face_fluxes.rec[dir] = &record_faces[dir];
            }
            if (coarse_fine_terrain) {
                coarse_fine_w_flux.define(S_data[InteriorVarIds::zmom].boxArray(), S_data[InteriorVarIds::zmom].DistributionMap(), 1, 0);
                amr_face_fluxes.recorded_omega = &coarse_fine_w_flux;
                if (acoustic_step_index == 0) {
                    coarse_fine_w_flux_old.define(S_data[InteriorVarIds::zmom].boxArray(), S_data[InteriorVarIds::zmom].DistributionMap(), 1, 0);
                    amr_face_fluxes.recorded_omega_old = &coarse_fine_w_flux_old;
                }
            }
        }
        if (coarse_fine_impose) {
            iface_flux_log_targets(level, static_cast<Real>(substep_begin_old),
                                           static_cast<Real>(substep_end_new));
            CoarseFineFluxArchive& H = iface_flux_log(level);
            for (int dir = iface_momentum_enabled(level) ? 2 : 0; dir < AMREX_SPACEDIM; ++dir) {
                amr_face_fluxes.tgt[dir] = &H.tgt[dir];
            }
            amr_face_fluxes.tgt_vface_mf = &H.tgt_vface_mf;
        }

        const bool coarse_fine_mom_on     = (level > 0) && iface_momentum_enabled(level);
        const bool coarse_fine_record_cells = coarse_fine_stage && iface_momentum_enabled(level+1);
        if (coarse_fine_mom_on) {
            if (nrk > 0 || acoustic_step_index > 0) {
                iface_momentum_target_set(level, coarse_fine_stage_time, substep_begin_old, fast_timestep,
                                         acoustic_step_index > 0, solveConfig.damp_coef, coarse_fine_stage);
                CoarseFineFluxArchive& H = iface_flux_log(level);
                const IntVect rr = refRatio(level-1);
                for (int dir = 0; dir < 2; ++dir) {
                    amr_face_fluxes.cmp[dir]     = &H.cmp[dir];
                    amr_face_fluxes.mismatch_fac[dir] = Real(2) / Real(rr[dir] + 1);
                }
            }
        }

        auto is_wall_bc = [&] (int ori) {
            const ATMSIM_BC bc = physical_bc_kind[ori];
            return bc == ATMSIM_BC::inviscid_wall || bc == ATMSIM_BC::viscous_wall || bc == ATMSIM_BC::symmetry ||
                   bc == ATMSIM_BC::sfc_layer;
        };
        const GpuArray<bool,4> side_wall_flags{is_wall_bc(Orientation::xlo()), is_wall_bc(Orientation::xhi()),
                                             is_wall_bc(Orientation::ylo()), is_wall_bc(Orientation::yhi())};

        if ( solveConfig.terrain_mode == TerrainKind::DeformingMesh )
        {
            atmsim_substep_MT(acoustic_step_index, nrk, level, finest_level,
                           state_slow_rhs, Alias_state_to_use, stage_state, primitive_state, qt, pi_rk, stage_pressure, fast_terms,
                           S_data, lagged_rt_increment[level], mean_xmom[level], mean_ymom[level], mean_zmom[level],
                           center_source, xmom_forcing, ymom_forcing, zmom_forcing,
                           fine_geom,
                           solveConfig.gravity, solveConfig.use_lagged_rt_delta,
                           z_t_rk_mf[level], z_pert_mf.get(),
                           z_phys_nd[level], z_node_new_mf[level], z_node_src_mf[level],
                             jacobian_cc[level],   jacobian_cc_new[level],   jacobian_cc_src[level],
                           fast_timestep, inv_inner_steps, mapfac[level],
                           fr_as_crse, fr_as_fine, l_vapor_active, l_flux_corr, solveConfig.use_file_driven_bcs,
                           (rayleigh_w_is_implicit) ? d_sinesq_staggered_profiles[level].data() : nullptr, l_sponge_rate,
                           solveConfig.damp_coef, side_wall_flags);

        } else if (coarse_fine_terrain) {

            atmsim_substep_T(acoustic_step_index, nrk, level, finest_level,
                          state_slow_rhs, Alias_state_to_use, stage_state, primitive_state, qt, pi_rk, fast_terms,
                          S_data, lagged_rt_increment[level], mean_xmom[level], mean_ymom[level], mean_zmom[level],
                          center_source, xmom_forcing, ymom_forcing, zmom_forcing,
                          fine_geom, solveConfig.gravity,
                          z_phys_nd[level], jacobian_cc[level], *ax[level], *ay[level], fast_timestep, inv_inner_steps,
                          mapfac[level],
                          fr_as_crse, fr_as_fine, l_vapor_active, l_flux_corr, solveConfig.use_file_driven_bcs,
                          (rayleigh_w_is_implicit) ? d_sinesq_staggered_profiles[level].data() : nullptr, l_sponge_rate,
                          solveConfig.damp_coef, amr_face_fluxes, side_wall_flags);

        } else {

            atmsim_substep_NS(acoustic_step_index, nrk, level, finest_level,
                           state_slow_rhs, Alias_state_to_use, stage_state, primitive_state, qt, pi_rk, fast_terms,
                           S_data, lagged_rt_increment[level], mean_xmom[level], mean_ymom[level], mean_zmom[level],
                           center_source, xmom_forcing, ymom_forcing, zmom_forcing,
                           fine_geom, solveConfig.gravity, stretch_dz_dev[level],
                           fast_timestep, inv_inner_steps, mapfac[level],
                           fr_as_crse, fr_as_fine, l_vapor_active, l_flux_corr, solveConfig.use_file_driven_bcs,
                           (rayleigh_w_is_implicit) ? d_sinesq_staggered_profiles[level].data() : nullptr, l_sponge_rate,
                           solveConfig.damp_coef, amr_face_fluxes, side_wall_flags);
        }

        if (coarse_fine_record) {
            const MultiFab& swe_prev = (coarse_fine_terrain) ? ((acoustic_step_index == 0) ? coarse_fine_w_flux_old : coarse_fine_w_flux)
                                                 : Alias_state_to_use[InteriorVarIds::zmom];
            const MultiFab& swe_next = (coarse_fine_terrain) ? coarse_fine_w_flux : S_data[InteriorVarIds::zmom];
            iface_flux_log_add(level, acoustic_step_index, n_inner_steps,
                                   static_cast<Real>(substep_begin_old), static_cast<Real>(substep_end_new),
                                   record_faces, swe_prev, swe_next);
        }


        int cons_grow_width = S_data[InteriorVarIds::cons].nGrowVect().max() - 1;
        int vel_grow_width  = S_data[InteriorVarIds::xmom].nGrowVect().max();
        if (!solveConfig.use_numeric_mixing) {
            cons_grow_width = 1;
            vel_grow_width  = 1;
        }

        if ( (solveConfig.vert_implicit_factor[level][nrk] > zero_dev) &&
             !solveConfig.implicit_before_subcycle                 &&
             (acoustic_step_index == n_inner_steps-1) )
        {
            apply_boundaries(S_data, substep_end_new, cons_grow_width, vel_grow_width, fast_bcs_only=true, vel_mom_in_sync=false);

            const Real stage_interval = static_cast<Real>(n_inner_steps * fast_timestep);
            MultiFab scratch(S_data[InteriorVarIds::cons], make_alias, 0, 2);
            MultiFab xmom_buffer(S_data[InteriorVarIds::xmom], make_alias, 0, 1);
            MultiFab ymom_buffer(S_data[InteriorVarIds::ymom], make_alias, 0, 1);
#include "ATMSIM_ImplicitPre.H"

            if (solveConfig.run_implicit_thermal_mixing(level)) {
                AccumulateImplicitVerticalFluxes(level, nrk, stage_interval, scratch,
                                                     {RhoPotTemp_comp}, fr_as_crse, fr_as_fine);
            }
        }

        if ( (solveConfig.dampingSettings.cfl_w_damp_enabled) &&
             (nrk == 2) &&
             (acoustic_step_index == n_inner_steps-1))
        {
            amrex::Real cfl_w_damp_const = solveConfig.dampingSettings.cfl_w_damp_const;
            amrex::Real cfl_w_damp_coeff = solveConfig.dampingSettings.cfl_w_damp_coeff;
            amrex::Real courant_w_limit        = solveConfig.dampingSettings.cfl_w_damp_threshold;

#ifndef AMREX_USE_GPU
            amrex::Vector<std::string> w_damping_messages(
                MFIter(S_data[InteriorVarIds::cons],TilingIfNotGPU()).length());
#endif

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for ( MFIter mfi(S_data[InteriorVarIds::cons],TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                Box tbz = mfi.nodaltilebox(2);
#ifndef AMREX_USE_GPU
                std::string* tile_messages = &w_damping_messages[mfi.tileIndex()];
#endif

                const Array4<const Real>& z_node_arr  = z_phys_nd[level]->const_array(mfi);

                const Array4<const Real>& cell_values = S_data[InteriorVarIds::cons].const_array(mfi);
                const Array4<      Real>& rho_zface_store     = S_data[InteriorVarIds::zmom].array(mfi);

                ParallelFor(tbz, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    Real invSpacingZ;
                    if (z_node_arr) {
                        if (k == domain.smallEnd(2)) {
                            invSpacingZ = amrex::Real(4.0) / (
                                z_node_arr(i  ,j  ,k+1) - z_node_arr(i  ,j  ,k)
                              + z_node_arr(i+1,j  ,k+1) - z_node_arr(i+1,j  ,k)
                              + z_node_arr(i  ,j+1,k+1) - z_node_arr(i  ,j+1,k)
                              + z_node_arr(i+1,j+1,k+1) - z_node_arr(i+1,j+1,k) );
                        } else if (k == domain.bigEnd(2)+1) {
                            invSpacingZ = amrex::Real(4.0) / (
                                z_node_arr(i  ,j  ,k) - z_node_arr(i  ,j  ,k-1)
                              + z_node_arr(i+1,j  ,k) - z_node_arr(i+1,j  ,k-1)
                              + z_node_arr(i  ,j+1,k) - z_node_arr(i  ,j+1,k-1)
                              + z_node_arr(i+1,j+1,k) - z_node_arr(i+1,j+1,k-1) );
                        } else {
                            invSpacingZ = amrex::Real(8.0) / (
                                z_node_arr(i  ,j  ,k+1) - z_node_arr(i  ,j  ,k-1)
                              + z_node_arr(i+1,j  ,k+1) - z_node_arr(i+1,j  ,k-1)
                              + z_node_arr(i  ,j+1,k+1) - z_node_arr(i  ,j+1,k-1)
                              + z_node_arr(i+1,j+1,k+1) - z_node_arr(i+1,j+1,k-1) );
                        }
                    } else {
                        invSpacingZ = dxInv[2];
                    }

                    Real advance_dt = static_cast<Real>(advance_timestep);

                    Real damp_strength = (cfl_w_damp_const > 0) ? cfl_w_damp_const
                                  : cfl_w_damp_coeff / (invSpacingZ * advance_dt * advance_dt);

                    Real density_on_w_face = half_value * ( cell_values(i,j,k,ConsDensity_comp) + cell_values(i,j,k-1,ConsDensity_comp) );
                    Real w_speed = std::abs(rho_zface_store(i,j,k) / density_on_w_face);

                    Real courant_w = w_speed * advance_dt * invSpacingZ;

                    if (courant_w > courant_w_limit) {
                        Real w_direction = (rho_zface_store(i,j,k) > 0) ? one : -one;
                        rho_zface_store(i, j, k) -= density_on_w_face * w_direction * damp_strength * (courant_w - courant_w_limit) * advance_dt;
#ifdef AMREX_USE_GPU
                        AMREX_DEVICE_PRINTF("t=%f w-damping applied at (%d,%d,%d) for w-CFL = %f > %f : %f --> %f\n",
                               old_time+advance_dt, i,j,k, courant_w, courant_w_limit, w_direction*w_speed, rho_zface_store(i,j,k)/density_on_w_face);
#else
                        char msg[256];
                        std::snprintf(msg, sizeof(msg),
                               "t=%f w-damping applied at (%d,%d,%d) for w-CFL = %f > %f : %f --> %f\n",
                               old_time+advance_dt, i,j,k, courant_w, courant_w_limit, w_direction*w_speed, rho_zface_store(i,j,k)/density_on_w_face);
                        tile_messages->append(msg);
#endif
                    }
                });
            }
#ifndef AMREX_USE_GPU
            for (const auto& tile_messages : w_damping_messages) {
                if (!tile_messages.empty()) { std::fputs(tile_messages.c_str(), stdout); }
            }
#endif
        }

        if (coarse_fine_record_cells) {
            iface_momentum_log(level, acoustic_step_index, n_inner_steps, substep_begin_old, substep_end_new,
                                    Alias_state_to_use[InteriorVarIds::cons], S_data[InteriorVarIds::cons], true);
        }

        apply_boundaries(S_data, substep_end_new, cons_grow_width, vel_grow_width, fast_bcs_only=true, vel_mom_in_sync=false);
};
