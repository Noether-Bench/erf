#include "ATMSIM_SourceTermHeaders.H"


    auto slow_rhs_prepare = [&,zero_dev=zero,one_dev=one](Vector<MultiFab>& S_rhs,
                                Vector<MultiFab>& S_old,
                                Vector<MultiFab>& S_data,
                                const double step_start_time,
                                const double stage_start_time,
                                const double stage_end_time,
                                const int nrk)
    {
        BL_PROFILE("slow_rhs_prepare");
        if (nrk > 0) {
            int cons_grow_width = S_data[InteriorVarIds::cons].nGrow();
            conserved_to_primitive(S_data[InteriorVarIds::cons], primitive_state, cons_grow_width);
            make_exner_stage(S_data[InteriorVarIds::cons]);
        }

        if (verbose) Print() << std::setprecision(time_fmt_digits)
                             << "Making slow rhs at time " << stage_start_time
                             << " for fast variables advancing from " << step_start_time
                             << " to " << stage_end_time << std::endl;

        double slow_stage_dt = stage_end_time - step_start_time;

        coarse_fine_stage_time = stage_start_time;

        const GpuArray<Real, AMREX_SPACEDIM> dxInv = fine_geom.InvCellSizeArray();

        YAFluxRegister* fr_as_crse = nullptr;
        YAFluxRegister* fr_as_fine = nullptr;
        if (solveConfig.coupling_mode == FeedbackMode::Feedback && finest_level > 0) {
            if (level < finest_level) {
                fr_as_crse = getRefluxLedger(level+1);
                if (nrk == 0) { fr_as_crse->reset(); }
            }
            if (level > 0) {
                fr_as_fine = getRefluxLedger(level);
            }
        }


        MultiFab* canopy_drag_mf = (solveConfig.forest_drag_enabled) ?
            m_canopy_drag[level]->fetch_drag_field() : nullptr;
        MultiFab* leaf_area_field = (solveConfig.forest_drag_enabled) ?
            m_canopy_drag[level]->fetch_leaf_area_field() : nullptr;

        MultiFab* terrain_mask_mf = (solveConfig.terrain_mode == TerrainKind::BodyForcing ||
                                   solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing) ?
            blank_mf_list[level].get() : nullptr;
        MultiFab* mf_blank_xface = (solveConfig.terrain_mode == TerrainKind::BodyForcing ||
                                         solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing) ?
            blank_xface_list[level].get() : nullptr;
        MultiFab* mf_blank_yface = (solveConfig.terrain_mode == TerrainKind::BodyForcing ||
                                         solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing) ?
            blank_yface_list[level].get() : nullptr;
        MultiFab* mf_blank_zface = (solveConfig.terrain_mode == TerrainKind::BodyForcing ||
                                         solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing) ?
            blank_zface_list[level].get() : nullptr;

        if (solveConfig.moist_physics_kind != MoistureScheme::None) {
            int n_moist_total_comps = micro->Get_Field_Moist_Size() - micro->Get_Field_Moist_NumConc_Size();
            make_total_water(S_data[InteriorVarIds::cons], qt, n_moist_total_comps);
        }

        MultiFab base_press_to_use, base_state_alias;
        MultiFab *height_nd_to_use, *height_cc_to_use, *area_x_to_use, *area_y_to_use, *area_z_to_use, *jac_to_use;

        std::unique_ptr<MultiFab> z_pert_mf;
        if ( solveConfig.terrain_mode == TerrainKind::DeformingMesh )
        {
            z_pert_mf = std::make_unique<MultiFab>(S_data[InteriorVarIds::zmom].boxArray(), S_data[InteriorVarIds::zmom].DistributionMap(), 1, 1);
            advance_terrain_stage(level, step_start_time, stage_start_time, stage_end_time, slow_stage_dt);

              base_press_to_use = MultiFab(reference_state_new[level], make_alias, ReferenceProfile::pbase_comp, 1);
            base_state_alias = MultiFab(reference_state_new[level], make_alias, 0, ReferenceProfile::num_comps);
             height_nd_to_use =   z_node_src_mf[level].get();
             height_cc_to_use =   z_cc_src_mf[level].get();
              area_x_to_use =      xarea_src[level].get();
              area_y_to_use =      yarea_src[level].get();
              area_z_to_use =      zarea_src[level].get();
              jac_to_use = jacobian_cc_src[level].get();

        } else {
              base_press_to_use = MultiFab(background_state[level], make_alias, ReferenceProfile::pbase_comp, 1);
            base_state_alias = MultiFab(background_state[level], make_alias, 0, ReferenceProfile::num_comps);
             height_nd_to_use = z_phys_nd[level].get();
             height_cc_to_use = z_phys_center[level].get();
              area_x_to_use =        ax[level].get();
              area_y_to_use =        ay[level].get();
              area_z_to_use =        az[level].get();
              jac_to_use =   jacobian_cc[level].get();
        }

        bool l_use_immersed = (solveConfig.terrain_mode == TerrainKind::BodyForcing ||
                         solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing);
        Table1D<Real> plane_rho_to_pass = l_use_immersed ? density_plane_avg[level].table() : Table1D<Real>();
        Table1D<Real> plane_theta_to_pass = l_use_immersed ? temp_horiz_mean[level].table() : Table1D<Real>();

        assemble_source_terms(level, nrk, slow_stage_dt, stage_start_time,
                     S_data, primitive_state, center_source, background_state[level], height_cc_to_use,
                     xvel_next, yvel_next, zvel_next,
                     heat_rate_mf[level].get(),
                     terrain_mask_mf, fine_geom, solveConfig,
                     mapfac[level],
                     rhotheta_forcing[level].get(), rhoqt_forcing[level].get(),
                     dptr_zvel_base_sub, d_damp_target_ptrs_at_lev, d_damp_weight_at_lev,
                     turb_pert_obj,
                     plane_rho_to_pass, plane_theta_to_pass,
                     canopy_drag_mf, &S_old[InteriorVarIds::cons],
                     true, immersed_wall_heat_flux[level].get(), immersed_wall_tke_target[level].get(), immersed_wall_moisture_flux[level].get());

        if (solveConfig.user_scalar_forcing) {
            prob->add_scalar_forcing(level, stage_start_time, S_data[InteriorVarIds::cons], center_source, fine_geom);
        }

        if (solveConfig.lagged_microphys_heating) {
            MultiFab::Add(center_source, *microphys_heating[level], 0, RhoPotTemp_comp, 1, 0);
        }


        if (m_mass_injector) {
            Vector<const MultiFab*> mf_scale_x(finest_level+1), mf_scale_y(finest_level+1);
            for (int lev = 0; lev <= finest_level; ++lev) {
                mf_scale_x[lev] = mapfac[lev][MapFactorField::m_x].get();
                mf_scale_y[lev] = mapfac[lev][MapFactorField::m_y].get();
            }
            m_mass_injector->refresh_level_geom(finest_level, Geom(), grids, dmap, ref_ratio,
                                           z_phys_nd, jacobian_cc, mf_scale_x, mf_scale_y,
                                           [this] (int lev, MultiFab& slab) { fill_ground_nodes(lev, slab); });
            m_mass_injector->add_tendencies(level, center_source, S_data[InteriorVarIds::cons], height_nd_to_use,
                                       fine_geom, stage_start_time);
        }


        if (ibebal_params.enable && ibebal_params.heat_coupled &&
            level < static_cast<int>(m_ibebal.size()) && m_ibebal[level]) {
            m_ibebal[level]->add_surface_heat_source(center_source, S_data[InteriorVarIds::cons], fine_geom,
                                                    solveConfig.c_p, solveConfig.rdOverCp,
                                                    jacobian_cc[level].get());
        }

        if (solveConfig.relax_from_observations && obs_relax) {
            obs_relax->accum_theta_source(level, stage_start_time, static_cast<Real>(slow_stage_dt), fine_geom,
                                          S_data[InteriorVarIds::cons], center_source, height_nd_to_use, terrain_mask_mf);
        }


        if (solveConfig.forest_drag_enabled && solveConfig.canopy_biophysics &&
            solveConfig.canopy_biophysics_heat && leaf_area_field) {
            AddLeafExchangeSources(center_source,
                                           S_data[InteriorVarIds::cons],
                                           xvel_next, yvel_next, zvel_next,
                                           leaf_area_field, base_state_alias,
                                           solveConfig);
        }

        make_pressure_grad_pert(level, solveConfig, fine_geom, S_data,
                        base_state_alias, qt, *height_cc_to_use,
                        mapfac[level],
                        get_level_embedded_boundary(level), pressure_grad[level]);

        const bool coarse_fine_last_stage = (StageBlendWeight(nrk, level, solveConfig) > Real(0));
        const bool coarse_fine_substeps   = (solveConfig.stepping_scheme[level] != IntegratorKind::RK3_NoSubcycle);
        if (coarse_fine_last_stage && !coarse_fine_substeps && iface_momentum_enabled(level+1)) {
            iface_momentum_applied_log(level, S_data[InteriorVarIds::cons]);
        }
        if (iface_momentum_enabled(level)) {
            iface_momentum_pressure_grad(level, stage_start_time, S_data[InteriorVarIds::cons],
                                   base_state_alias, pressure_grad[level], coarse_fine_last_stage, coarse_fine_substeps,
                                   step_start_time, slow_stage_dt);
        }

        int num_moist = micro->Get_Field_Moist_Size() - micro->Get_Field_Moist_NumConc_Size();
        build_buoyancy(level, S_data, primitive_state, qt, buoy_force, fine_geom, solveConfig, base_state_alias,
                      num_moist, get_level_embedded_boundary(level), solveConfig.compressibility_mode[level] == CompressionMode::BaseDensityWeighted);

        make_momentum_sources(level, stage_start_time, slow_stage_dt,
                         S_data, height_nd_to_use, height_cc_to_use, stretch_dz_host[level],
                         xvel_next, yvel_next, zvel_next,
                         xmom_forcing, ymom_forcing, zmom_forcing,
                         base_state_alias, canopy_drag_mf, terrain_mask_mf,
                         mf_blank_xface, mf_blank_yface, mf_blank_zface,
                         latCosine_m[level].get(), sinLatMap_m[level].get(), fine_geom, solveConfig,
                         mapfac[level],
                         (solveConfig.have_balanced_wind_profile) ? dev_geo_wind_u[level].data(): nullptr,
                         (solveConfig.have_balanced_wind_profile) ? dev_geo_wind_v[level].data(): nullptr,
                         dptr_zvel_base_sub, d_damp_target_ptrs_at_lev, d_damp_weight_at_lev, d_damp_weight_stag_at_lev,
                         device_sponge_pointers_at_lev,
                         (solveConfig.packed_input_lateral_forcing? &forecast_buffer_interp[level] : nullptr),
                         snd_profile_lev(level), lsforce_at_level(level), lsforce_data[level],
                         get_level_embedded_boundary(level), true, level_birth_time[level]);

        if (solveConfig.user_momentum_forcing) {
            prob->add_momentum_forcing(level, stage_start_time, S_data[InteriorVarIds::cons],
                                              xvel_next, yvel_next, zvel_next,
                                              xmom_forcing, ymom_forcing, zmom_forcing, fine_geom);
        }


        if (solveConfig.relax_from_observations && obs_relax) {
            obs_relax->accum_momentum_sources(level, stage_start_time, static_cast<Real>(slow_stage_dt), fine_geom,
                                              S_data[InteriorVarIds::cons], xvel_next, yvel_next, zvel_next,
                                              xmom_forcing, ymom_forcing, zmom_forcing, height_nd_to_use,
                                              mf_blank_xface, mf_blank_yface,
                                              mf_blank_zface);
        }

        apply_thin_body_forcing(xmom_forcing, ymom_forcing, zmom_forcing,
                              xflux_mask_mf[level], yflux_mask_mf[level], zflux_mask_mf[level],
                              shell_xforce_mf[level], shell_yforce_mf[level], shell_zforce_mf[level]);

        Array<const MultiFab*,AMREX_SPACEDIM> upwind_dir_mfs{AMREX_D_DECL(nullptr,nullptr,nullptr)};
        const bool l_pi_source = (solveConfig.compressibility_mode[level] == CompressionMode::BasePressureWeighted &&
                               solveConfig.terrain_mode != TerrainKind::EB);
        if (l_pi_source) {
            for (auto* m : {&exner_adv_rt[level], &exner_src[level]}) {
                if (!*m || (*m)->boxArray() != grids[level] || (*m)->DistributionMap() != dmap[level]) {
                    *m = std::make_unique<MultiFab>(grids[level], dmap[level], 1, 0);
                    (*m)->setVal(zero_dev);
                }
            }
        }
        if (l_pi_source) {
            setup_upwind_direction(level);
            for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
                MultiFab::Copy(*exner_upw_dir_stage[level][idim], *exner_upw_dir[level][idim], 0, 0, 1, 0);
                upwind_dir_mfs[idim] = exner_upw_dir_stage[level][idim].get();
            }
        }

        atmsim_slow_rhs_pre(level, finest_level, nrk, slow_stage_dt, S_rhs, S_old, S_data,
                         primitive_state, qt, mean_xmom[level], mean_ymom[level], mean_zmom[level], upwind_dir_mfs,
                         l_pi_source ? exner_adv_rt[level].get() : nullptr,
                         xvel_next, yvel_next, zvel_next,
                         z_t_rk_mf[level], center_source, xmom_forcing, ymom_forcing, zmom_forcing, buoy_force,
                         (level > 0) ? &zmom_crse_mf[level] : nullptr,
                         Tau[level], Stress_adjust[level], embedded_stress[level],
                         StrainRateSq, turbDiffusivity, HeatFluxX, HeatFluxY, HeatFluxZ, sfs_vapor_xflux, sfs_vapor_yflux, sfs_vapor_zflux, sfs_cloud_zflux, TkeSinkMF, mf_face_flux_out,
                         Heatflux3_EB, fine_geom, solveConfig, m_SurfaceLayer, domain_bc_records_d, domain_bc_records,
                         *height_nd_to_use, *height_cc_to_use, *area_x_to_use, *area_y_to_use, *area_z_to_use, *jac_to_use,
                         stretch_dz_dev[level], pressure_grad[level],
                         mapfac[level], get_level_embedded_boundary(level), phys_boundary_mask,
                         shoc_level_drivers[level].get(),
                         fr_as_crse, fr_as_fine, &base_state_alias,
                         chamber_setup.active ? &chamber_setup : nullptr,
                         chamber_budget_tracker.get(),
                         immersed_wall_xzface[level].get(), immersed_wall_yzface[level].get(),
                         immersed_wall_zface[level].get(), immersed_wall_heat_flux[level].get(),
                         wall_dist_mf[level].get());

        if (solveConfig.compressibility_mode[level] != CompressionMode::DensityEvolving) {
            if (level < finest_level) { seam_anelastic_record(level, nrk); }
            if (level > 0)            { seam_anelastic_stage_registration(level, nrk); }
        }

        if ((solveConfig.vert_implicit_factor[level][nrk] > zero_dev) && solveConfig.implicit_before_subcycle) {
            const Real stage_interval = static_cast<Real>(slow_stage_dt);
            MultiFab scratch(S_data[InteriorVarIds::cons].boxArray(),S_data[InteriorVarIds::cons].DistributionMap(), 2,
                             S_data[InteriorVarIds::cons].nGrowVect());
            MultiFab::Copy(scratch, S_old[InteriorVarIds::cons], 0, 0, 2, S_data[InteriorVarIds::cons].nGrowVect());
            MultiFab::Saxpy(scratch, stage_interval, S_rhs[InteriorVarIds::cons], 0, 0, 2, 0);
            scratch.FillBoundary(geom[level].periodicity());

            MultiFab xmom_buffer(S_data[InteriorVarIds::xmom].boxArray(),
                                  S_data[InteriorVarIds::xmom].DistributionMap(), 1,
                                  S_data[InteriorVarIds::xmom].nGrowVect());
            MultiFab ymom_buffer(S_data[InteriorVarIds::ymom].boxArray(),
                                  S_data[InteriorVarIds::ymom].DistributionMap(), 1,
                                  S_data[InteriorVarIds::ymom].nGrowVect());
            const bool l_impl_mom = solveConfig.run_implicit_momentum_mixing(level);
            if (l_impl_mom) {
                MultiFab::Copy(xmom_buffer, S_old[InteriorVarIds::xmom], 0, 0, 1,  S_data[InteriorVarIds::xmom].nGrowVect());
                MultiFab::Saxpy(xmom_buffer, stage_interval, S_rhs[InteriorVarIds::xmom], 0, 0, 1, 0);
                xmom_buffer.FillBoundary(geom[level].periodicity());

                MultiFab::Copy(ymom_buffer, S_old[InteriorVarIds::ymom], 0, 0, 1,  S_data[InteriorVarIds::ymom].nGrowVect());
                MultiFab::Saxpy(ymom_buffer, stage_interval, S_rhs[InteriorVarIds::ymom], 0, 0, 1, 0);
                ymom_buffer.FillBoundary(geom[level].periodicity());
            }

            if (level > 0) {
                Vector<MultiFab*> mom_buffers = {l_impl_mom ? &xmom_buffer : nullptr,
                                                 l_impl_mom ? &ymom_buffer : nullptr,
                                                 nullptr};
                PopulateCoarseFineHaloForImplicit(level, stage_end_time, scratch, {RhoPotTemp_comp}, mom_buffers);
            }

#include "ATMSIM_ImplicitPre.H"

            if (solveConfig.run_implicit_thermal_mixing(level)) {
                AccumulateImplicitVerticalFluxes(level, nrk, static_cast<Real>(slow_stage_dt), scratch,
                                                     {RhoPotTemp_comp}, fr_as_crse, fr_as_fine);
            }

            MultiFab::Saxpy(scratch, -one_dev, S_old[InteriorVarIds::cons], 1, 1, 1, 0);
            scratch.mult(one_dev / stage_interval);
            MultiFab::Copy(S_rhs[InteriorVarIds::cons], scratch, 1, 1, 1, 0);

            if (l_impl_mom) {
                MultiFab::Saxpy(xmom_buffer, -one_dev, S_old[InteriorVarIds::xmom], 0, 0, 1, 0);
                xmom_buffer.mult(one_dev / stage_interval);
                MultiFab::Copy(S_rhs[InteriorVarIds::xmom], xmom_buffer, 0, 0, 1, 0);

                MultiFab::Saxpy(ymom_buffer, -one_dev, S_old[InteriorVarIds::ymom], 0, 0, 1, 0);
                ymom_buffer.mult(one_dev / stage_interval);
                MultiFab::Copy(S_rhs[InteriorVarIds::ymom], ymom_buffer, 0, 0, 1, 0);
            }
        }

        if (solveConfig.turbSettings[level].uses_native_closure() && shoc_level_drivers[level]) {
        }

        if (l_pi_source) {
            MultiFab::Copy    (*exner_src[level], S_rhs[InteriorVarIds::cons], RhoPotTemp_comp, 0, 1, 0);
            MultiFab::Subtract(*exner_src[level], *exner_adv_rt[level], 0, 0, 1, 0);
        }

        if ( solveConfig.terrain_mode == TerrainKind::DeformingMesh )
        {

            MultiFab  hse_rho_new (reference_state_new[level], make_alias, ReferenceProfile::base_density_comp, 1);
            MultiFab  hse_press_new (reference_state_new[level], make_alias, ReferenceProfile::pbase_comp, 1);
            MultiFab hse_exner_new (reference_state_new[level], make_alias, ReferenceProfile::ref_exner_comp, 1);
            MultiFab hse_theta_new (reference_state_new[level], make_alias, ReferenceProfile::base_theta_comp, 1);

            MultiFab* base_rho_new  = &hse_rho_new;
            MultiFab* base_pres_new  = &hse_press_new;
            MultiFab* base_exner_new = &hse_exner_new;
            MultiFab* base_theta_new = &hse_theta_new;

            MultiFab rt0(p0->boxArray(),p0->DistributionMap(),1,1);
            MultiFab base_rhotheta_new(p0->boxArray(),p0->DistributionMap(),1,1);
            MultiFab base_rho_temp(p0->boxArray(),p0->DistributionMap(),1,1);

            AMREX_ALWAYS_ASSERT(solveConfig.advectionSettings.dynamics_horizontal_scheme == AdvectionMethod::Symmetric_2nd);
            AMREX_ALWAYS_ASSERT(solveConfig.advectionSettings.dynamics_vertical_scheme  == AdvectionMethod::Symmetric_2nd);

            double step_interval = stage_end_time - step_start_time;

            const Real rd_cp_ratio   = solveConfig.rdOverCp;

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
           for ( MFIter mfi(*p0,TileXYOnly()); mfi.isValid(); ++mfi)
           {
               const Array4<Real      > base_rhotheta_arr     = rt0.array(mfi);
               const Array4<Real      > base_rhotheta_tmp_arr = base_rhotheta_new.array(mfi);

               const Array4<Real const>  ref_density_arr     = r0->const_array(mfi);
               const Array4<Real      >  base_rho_new_arr = base_rho_new->array(mfi);
               const Array4<Real      >  base_rho_tmp_arr = base_rho_temp.array(mfi);

               const Array4<Real const>  ref_pressure_arr     =  p0->const_array(mfi);
               const Array4<Real      >  base_press_new_arr =  base_pres_new->array(mfi);
               const Array4<Real      > base_exner_new_arr = base_exner_new->array(mfi);
               const Array4<Real      > base_theta_new_arr = base_theta_new->array(mfi);

               const Array4<Real      >& z_height_arr    =  z_t_rk_mf[level]->array(mfi);

               const Array4<Real const>& jac_old_arr = jacobian_cc[level]->const_array(mfi);
               const Array4<Real const>& jac_new_arr = jacobian_cc_new[level]->const_array(mfi);
               const Array4<Real const>& jac_src_arr = jacobian_cc_src[level]->const_array(mfi);

               Box gbx = mfi.tilebox(); gbx.grow(2,1);
               amrex::ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
               {
                   base_rhotheta_arr(i,j,k)     = getRhoThetaFromPressure(ref_pressure_arr(i,j,k));
                   base_rhotheta_tmp_arr(i,j,k) = getRhoThetaFromPressure(base_press_new_arr(i,j,k));
                   base_rho_tmp_arr(i,j,k)  = base_rho_new_arr(i,j,k);
               });

               const int fine_bottom_k = fine_geom.Domain().smallEnd(2);
               Box tile_region2 = mfi.tilebox();
               amrex::ParallelFor(tile_region2, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
               {
                   Real zflux_rho_lo = -z_height_arr(i,j,k  ) * half_value * (base_rho_tmp_arr(i,j,k) + base_rho_tmp_arr(i,j,k-1));
                   Real zflux_rho_hi = -z_height_arr(i,j,k+1) * half_value * (base_rho_tmp_arr(i,j,k) + base_rho_tmp_arr(i,j,k+1));
                   if (k == fine_bottom_k) {
                       zflux_rho_lo = -z_height_arr(i,j,k) *
                           ( Real(1.875)*base_rho_tmp_arr(i,j,k) - Real(1.25)*base_rho_tmp_arr(i,j,k+1)
                            + Real(0.375)*base_rho_tmp_arr(i,j,k+2) );
                   }

                   Real zflux_rhotheta_lo = zflux_rho_lo * half_value * (base_rhotheta_tmp_arr(i,j,k)/base_rho_tmp_arr(i,j,k) + base_rhotheta_tmp_arr(i,j,k-1)/base_rho_tmp_arr(i,j,k-1));
                   Real zflux_rhotheta_hi = zflux_rho_hi * half_value * (base_rhotheta_tmp_arr(i,j,k)/base_rho_tmp_arr(i,j,k) + base_rhotheta_tmp_arr(i,j,k+1)/base_rho_tmp_arr(i,j,k+1));
                   if (k == fine_bottom_k) {
                       zflux_rhotheta_lo = zflux_rho_lo *
                           ( Real(1.875)*(base_rhotheta_tmp_arr(i,j,k  )/base_rho_tmp_arr(i,j,k  ))
                            - Real(1.25)*(base_rhotheta_tmp_arr(i,j,k+1)/base_rho_tmp_arr(i,j,k+1))
                           + Real(0.375)*(base_rhotheta_tmp_arr(i,j,k+2)/base_rho_tmp_arr(i,j,k+2)) );
                   }

                   Real recip_metric = one / jac_src_arr(i,j,k);

                   Real src_rho  = - recip_metric * ( zflux_rho_hi  - zflux_rho_lo  ) * dxInv[2];
                   Real src_rhotheta = - recip_metric * ( zflux_rhotheta_hi - zflux_rhotheta_lo ) * dxInv[2];

                   Real real_base_timestep = static_cast<Real>(step_interval);
                   Real weighted_rho_new     = jac_old_arr(i,j,k) *  ref_density_arr(i,j,k) + real_base_timestep * jac_src_arr(i,j,k) * src_rho;
                   Real base_rhotheta_tmp_new  = jac_old_arr(i,j,k) * base_rhotheta_arr(i,j,k) + real_base_timestep * jac_src_arr(i,j,k) * src_rhotheta;

                   base_rho_new_arr(i,j,k) = weighted_rho_new / jac_new_arr(i,j,k);
                   base_rhotheta_tmp_new      /=            jac_new_arr(i,j,k);

                    base_press_new_arr(i,j,k) = getPressureFromRhoTheta(base_rhotheta_tmp_new);
                   base_exner_new_arr(i,j,k) = getExnerFromRhoTheta(base_rhotheta_tmp_new, rd_cp_ratio);
                   base_theta_new_arr(i,j,k) = base_rhotheta_tmp_new / base_rho_new_arr(i,j,k);
               });
            }
            (*bcfuncs_base_new[level])(reference_state_new[level],0,ReferenceProfile::num_comps,reference_state_new[level].nGrowVect());
        }

    };

    auto slow_rhs_fun_post = [&,sentinel_value_d=sentinel_large_value](Vector<MultiFab>& S_rhs,
                                 Vector<MultiFab>& S_old,
                                 Vector<MultiFab>& S_new,
                                 Vector<MultiFab>& S_data,
                                 const double step_start_time,
                                 const double stage_start_time,
                                 const double stage_end_time,
                                 const int nrk)
    {
        double slow_stage_dt = stage_end_time - step_start_time;

        if (verbose) amrex::Print() << "Time integration of scalars at level " << level
                                    << std::setprecision(time_fmt_digits)
                                    << " from " << step_start_time << " to " << stage_end_time
                                    << " with dt = " << slow_stage_dt
                                    << " using RHS created at " << stage_start_time << std::endl;

        const GpuArray<Real, AMREX_SPACEDIM> dxInv = fine_geom.InvCellSizeArray();

        YAFluxRegister* fr_as_crse = nullptr;
        YAFluxRegister* fr_as_fine = nullptr;
        if (solveConfig.coupling_mode == FeedbackMode::Feedback && finest_level > 0)
        {
            if (level < finest_level) {
                fr_as_crse = getRefluxLedger(level+1);
            }
            if (level > 0) {
                fr_as_fine = getRefluxLedger(level);
            }
        }

        MultiFab* new_jac =
           (solveConfig.terrain_mode == TerrainKind::DeformingMesh) ? (jacobian_cc_new[level].get()) : (jacobian_cc[level].get());

        MultiFab* terrain_mask_mf = (solveConfig.terrain_mode == TerrainKind::BodyForcing ||
                                   solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing) ?
            blank_mf_list[level].get() : nullptr;
        MultiFab* mf_blank_xface = (solveConfig.terrain_mode == TerrainKind::BodyForcing ||
                                         solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing) ?
            blank_xface_list[level].get() : nullptr;
        MultiFab* mf_blank_yface = (solveConfig.terrain_mode == TerrainKind::BodyForcing ||
                                         solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing) ?
            blank_yface_list[level].get() : nullptr;
        MultiFab* mf_blank_zface = (solveConfig.terrain_mode == TerrainKind::BodyForcing ||
                                         solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing) ?
            blank_zface_list[level].get() : nullptr;

        atmsim_sbm::SBMAMRCoarseSnapshot bin_micro_parent_stage;
        const atmsim_sbm::SBMAMRCoarseSnapshot* sbm_parent_ptr = nullptr;
        if (sbm_state_mgr != nullptr && level > 0) {
            bin_micro_parent_stage.coarse_cons_old =
                &vars_prev[level - 1][Vars::cons];
            bin_micro_parent_stage.parent_state_new =
                &vars_next[level - 1][Vars::cons];
            bin_micro_parent_stage.old_time = t_old[level - 1];
            bin_micro_parent_stage.new_time = t_new[level - 1];
            bin_micro_parent_stage.fine_step_interval = advance_timestep;
            bin_micro_parent_stage.refinement_ratio = refRatio(level - 1);
            bin_micro_parent_stage.timed_coarse_fill =
                solveConfig.sbm_amr_check_enable;
            bin_micro_parent_stage.check_split_ghost_values =
                solveConfig.sbm_amr_check_expect_split;
            bin_micro_parent_stage.inject_coarse_store_fault =
                solveConfig.sbm_amr_check_parent_store_fault;
            sbm_parent_ptr = &bin_micro_parent_stage;
        }

        Array<const MultiFab*,AMREX_SPACEDIM> upwind_dir_mfs{AMREX_D_DECL(nullptr,nullptr,nullptr)};
        if (solveConfig.compressibility_mode[level] == CompressionMode::BasePressureWeighted &&
            solveConfig.terrain_mode != TerrainKind::EB) {
            for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
                upwind_dir_mfs[idim] = exner_upw_dir_stage[level][idim].get();
            }
        }

        atmsim_slow_rhs_post(level, finest_level, nrk,
                          step_start_time, stage_start_time, stage_end_time, slow_stage_dt,
                          micro->Get_Field_Moist_Size(),
                          S_rhs, S_old, S_new, S_data, primitive_state, mean_xmom[level], mean_ymom[level], mean_zmom[level],
                          upwind_dir_mfs,
                          xvel_next, yvel_next, zvel_next, center_source, terrain_mask_mf,
                          mf_blank_xface, mf_blank_yface, mf_blank_zface,
                          StrainRateSq, turbDiffusivity,
                          HeatFluxX, HeatFluxY, HeatFluxZ, sfs_vapor_xflux, sfs_vapor_yflux, sfs_vapor_zflux, sfs_cloud_zflux, TkeSinkMF,
                          Tau[level][StressIndex::stress13_mf].get(), Tau[level][StressIndex::stress23_mf].get(),
                          fine_geom, solveConfig, m_SurfaceLayer, domain_bc_records_d, domain_bc_records,
                          z_phys_nd[level], z_phys_center[level], ax[level], ay[level], az[level],
                          jacobian_cc[level], new_jac, stretch_dz_dev[level], mapfac[level], get_level_embedded_boundary(level),
                          phys_boundary_mask[InteriorVarIds::cons],
                          shoc_level_drivers[level].get(),
                          fr_as_crse, fr_as_fine,
                          m_plane_reader, &background_state[level],
                          chamber_setup.active ? &chamber_setup : nullptr,
                          chamber_budget_tracker.get(), passive_tracer_model.get(),
                          sbm_state_mgr.get(), sbm_transport_obj.get(),
                          immersed_wall_zface[level].get(), immersed_wall_tke_target[level].get(), immersed_wall_moisture_flux[level].get(),
                          sbm_parent_ptr);

        Vector<int> diffused_comps;
        if (solveConfig.vert_implicit_factor[level][nrk] > zero) {
            if (solveConfig.run_implicit_ke_mixing(level) && solveConfig.turbSettings[level].has_tke_field) {
                diffused_comps.push_back(RhoTurbEnergy_comp);
            }
            if (solveConfig.run_implicit_moisture_mixing(level) && solveConfig.moist_physics_kind != MoistureScheme::None) {
                const int moist_end = (solveConfig.moist_physics_kind == MoistureScheme::SBM) ?
                    RhoMoist1_comp + 1 : S_new[InteriorVarIds::cons].nComp();
                for (int n = RhoMoist1_comp; n < moist_end; ++n) {
                    if (solveConfig.diffusionSettings.is_implicit_species(n)) {
                        diffused_comps.push_back(n);
                    }
                }
            }
        }

        if (level > 0 && !diffused_comps.empty()) {
            PopulateCoarseFineHaloForImplicit(level, stage_end_time, S_new[InteriorVarIds::cons], diffused_comps,
                                            {nullptr, nullptr, nullptr});
        }

        #include "ATMSIM_ImplicitPost.H"

        AccumulateImplicitVerticalFluxes(level, nrk, static_cast<Real>(slow_stage_dt),
                                             S_new[InteriorVarIds::cons], diffused_comps,
                                             fr_as_crse, fr_as_fine);


        if (solveConfig.terrain_mode == TerrainKind::EB)
        {
            Vector<int> slow_var_mask; slow_var_mask.resize(RhoMoist1_comp+1,0);
            if (solveConfig.turbSettings[level].has_tke_field) {slow_var_mask[    RhoTurbEnergy_comp] = 1;}
                                                         slow_var_mask[RhoTracer_comp] = 1;
            if (solveConfig.moist_physics_kind != MoistureScheme::None) {
                slow_var_mask[RhoMoist1_comp] = 1;
            }
            const int total_comp_count = S_rhs[InteriorVarIds::cons].nComp();
            const int num_grow       = S_rhs[InteriorVarIds::cons].nGrow();
            const int nvars          = S_data[InteriorVarIds::cons].nComp();
            const DiffusionSettings l_diffusion_settings = solveConfig.diffusionSettings;

            MultiFab tend_work(ba, dm, total_comp_count, num_grow, MFInfo(), EBFactory(level));
            tend_work.setVal(0, 0, total_comp_count, num_grow);

            int start_comp;
            int num_comp;

            for (int ivar(RhoTurbEnergy_comp); ivar<= RhoMoist1_comp; ++ivar)
            {
                if (slow_var_mask[ivar])
                {
                    start_comp = ivar;
                    num_comp   = 1;
                    if (ivar == RhoMoist1_comp) {
                        num_comp = nvars - RhoMoist1_comp;
                    } else if (ivar == RhoTracer_comp) {
                        num_comp = NTRACERS;
                    }
                    MultiFab::Copy(tend_work, S_rhs[InteriorVarIds::cons], start_comp, start_comp, num_comp, 0);
                }
            }
            tend_work.FillBoundary(fine_geom.periodicity());
            tend_work.setDomainBndry(sentinel_value_d, 0, total_comp_count, fine_geom);

            const BCRec* dev_bnd_ptr = domain_bc_records_d.data();

            spread_excess_term ( total_comp_count, fine_geom, S_rhs[InteriorVarIds::cons], tend_work,
                                S_old[InteriorVarIds::cons], EBFactory(level), dev_bnd_ptr, slow_stage_dt);

            const Real stage_blend = (solveConfig.compressibility_mode[level] != CompressionMode::DensityEvolving &&
                                   solveConfig.stepping_scheme[level] == IntegratorKind::RK2 &&
                                   nrk == 1) ? half_value : one;
            for ( MFIter mfi(S_new[InteriorVarIds::cons],TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                Box tbx  = mfi.tilebox();
                const Array4<Real>& snew = S_new[InteriorVarIds::cons].array(mfi);
                const Array4<const Real>& srhs = S_rhs[InteriorVarIds::cons].const_array(mfi);
                const Array4<const Real>& slow_rhs_nonredist = tend_work.const_array(mfi);
                Array4<const Real> jac_arr = EBFactory(level).getVolFrac().const_array(mfi);

                for (int ivar(RhoTurbEnergy_comp); ivar<= RhoMoist1_comp; ++ivar)
                {
                    if (slow_var_mask[ivar])
                    {
                        start_comp = ivar;
                        num_comp   = 1;
                        if (ivar == RhoMoist1_comp) {
                            num_comp = nvars - RhoMoist1_comp;
                        } else if (ivar == RhoTracer_comp) {
                            num_comp = NTRACERS;
                        }
                        Real wdt = stage_blend * static_cast<Real>(slow_stage_dt);
                        ParallelFor(tbx, num_comp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int nn)
                        {
                            if (jac_arr(i,j,k) > zero) {
                                const int n = start_comp + nn;
                                if (l_diffusion_settings.is_host_transported(n)) {
                                    snew(i,j,k,n) += wdt * (srhs(i,j,k,n) - slow_rhs_nonredist(i,j,k,n));
                                }
                            }
                        });
                    }
                }
            }
        }

        #include "ATMSIM_ScalarLimitPost.H"

        apply_boundaries(S_new, stage_end_time, S_new[InteriorVarIds::cons].nGrow(), S_new[InteriorVarIds::xmom].nGrow(),
                  fast_bcs_only=false, vel_mom_in_sync=false);

        if (solveConfig.moisture_strict_coupling) {
            advance_cloud_processes(level, S_new[0], slow_stage_dt, 123456789, step_start_time);
        }
    };
