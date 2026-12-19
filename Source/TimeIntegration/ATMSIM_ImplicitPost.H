        const bool l_implicit_ke_on    = solveConfig.run_implicit_ke_mixing(level);
        const bool l_implicit_moist_on = solveConfig.run_implicit_moisture_mixing(level);
        const Real l_vert_implicit_weight = solveConfig.vert_implicit_factor[level][nrk];
        if ( l_vert_implicit_weight > zero ) {

            const bool l_use_turbulence         = solveConfig.turbSettings[level].use_eddy_diffusivity;
            const bool l_use_stretched_grid = (solveConfig.grid_kind == MeshType::GradedSpacing);

            if ( (l_implicit_ke_on) &&
                 (solveConfig.turbSettings[level].has_tke_field)) {

                const BCRec* bc_host_ptr = domain_bc_records.data();
                GpuArray<Real, AMREX_SPACEDIM*2> neumann_vals_d;
                for (int ori = 0; ori < 2*AMREX_SPACEDIM; ori++) {
                    neumann_vals_d[ori] = m_bc_gradient_vals[RhoTurbEnergy_comp][ori];
                }
                const bool l_use_monin_obukhov = false;

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
                for ( MFIter mfi(S_new[InteriorVarIds::cons],TileXYOnly()); mfi.isValid(); ++mfi)
                {
                    Box bx  = mfi.tilebox();

                    const Array4<      Real>& cell_values  = S_new[InteriorVarIds::cons].array(mfi);

                    const Array4<const Real>& z_node_arr = z_phys_nd[level]->const_array(mfi);
                    const Array4<const Real>& jac_arr = jacobian_cc[level]->const_array(mfi);
                    const Array4<const Real> mf_scale_x = mapfac[level][MapFactorField::m_x]->const_array(mfi);
                    const Array4<const Real> mf_scale_y = mapfac[level][MapFactorField::m_y]->const_array(mfi);
                    const bool l_metric_terms_implicit = solveConfig.implicit_terrain_coupling &&
                                                   uses_fitted_terrain;

                    const Array4<const Real>& visc_turb = l_use_turbulence ? turbDiffusivity->const_array(mfi) :
                                                                     Array4<const Real>{};

                    if (l_use_stretched_grid) {
                        SolveImplicitScalarDiffusion_S(bx, fine_geom.Domain(), level, RhoTurbEnergy_comp,
                                                 slow_stage_dt, neumann_vals_d, cell_values,
                                                 stretch_dz_dev[level], Array4<const Real>{},
                                                 visc_turb, solveConfig,
                                                 bc_host_ptr, l_use_monin_obukhov, l_vert_implicit_weight);
                    } else if (uses_fitted_terrain) {
                        SolveImplicitScalarDiffusion_T(bx, fine_geom.Domain(), level, RhoTurbEnergy_comp,
                                                 slow_stage_dt, neumann_vals_d, cell_values,
                                                 z_node_arr, jac_arr, dxInv, Array4<const Real>{},
                                                 visc_turb, solveConfig,
                                                 bc_host_ptr, l_use_monin_obukhov, l_vert_implicit_weight,
                                                 mf_scale_x, mf_scale_y, l_metric_terms_implicit);
                    } else {
                        SolveImplicitScalarDiffusion_N(bx, fine_geom.Domain(), level, RhoTurbEnergy_comp,
                                                 slow_stage_dt, neumann_vals_d, cell_values,
                                                 dxInv, Array4<const Real>{}, visc_turb, solveConfig,
                                                 bc_host_ptr, l_use_monin_obukhov, l_vert_implicit_weight,
                                                 (immersed_wall_zface[level]) ? immersed_wall_zface[level]->const_array(mfi)
                                                                         : Array4<const Real>{},
                                                 (immersed_wall_tke_target[level] && solveConfig.immersed_wall_tke_time_factor <= one)
                                                     ? immersed_wall_tke_target[level]->const_array(mfi) : Array4<const Real>{});
                    }
                }
            }

            if ( (l_implicit_moist_on) &&
                 (solveConfig.moist_physics_kind != MoistureScheme::None) ) {

                const BCRec* bc_host_ptr = domain_bc_records.data();
                const bool l_use_monin_obukhov = (m_SurfaceLayer[Orientation(Direction::z, Orientation::low)] != nullptr);

                const bool l_sbm_enabled = (solveConfig.moist_physics_kind == MoistureScheme::SBM);

                Vector<int> moist_comp_list;
                Vector<GpuArray<Real, AMREX_SPACEDIM*2>> moist_neumann_values;
                for (int moist_comp_id : diffused_comps) {
                    if (moist_comp_id < RhoMoist1_comp) { continue; }
                    AMREX_ALWAYS_ASSERT(moist_comp_id < S_new[InteriorVarIds::cons].nComp());
                    atmsim_sbm::require_state_write_range_allowed(
                        l_sbm_enabled, moist_comp_id, 1, atmsim_sbm::StateWriteOrigin::Diffusion);
                    const int l_bc_scalar_index =
                        ResolveQuantityDiffusionPolicy(moist_comp_id, solveConfig.diffusionSettings).edge_comp;
                    GpuArray<Real, AMREX_SPACEDIM*2> neumann_vals_d;
                    for (int ori = 0; ori < 2*AMREX_SPACEDIM; ori++) {
                        neumann_vals_d[ori] = m_bc_gradient_vals[l_bc_scalar_index][ori];
                    }
                    moist_comp_list.push_back(moist_comp_id);
                    moist_neumann_values.push_back(neumann_vals_d);
                }

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
                for ( MFIter mfi(S_new[InteriorVarIds::cons],TileXYOnly()); mfi.isValid(); ++mfi)
                {
                    Box bx  = mfi.tilebox();

                    const Array4<      Real>& cell_values  = S_new[InteriorVarIds::cons].array(mfi);

                    const Array4<const Real>& z_node_arr = z_phys_nd[level]->const_array(mfi);
                    const Array4<const Real>& jac_arr = jacobian_cc[level]->const_array(mfi);
                    const Array4<const Real> mf_scale_x = mapfac[level][MapFactorField::m_x]->const_array(mfi);
                    const Array4<const Real> mf_scale_y = mapfac[level][MapFactorField::m_y]->const_array(mfi);
                    const bool l_metric_terms_implicit = solveConfig.implicit_terrain_coupling &&
                                                   uses_fitted_terrain;

                    const Array4<const Real>& visc_turb = l_use_turbulence ? turbDiffusivity->const_array(mfi) :
                                                                     Array4<const Real>{};
                    for (int n = 0; n < static_cast<int>(moist_comp_list.size()); ++n) {
                        const int moist_comp_id = moist_comp_list[n];
                        const auto& neumann_vals_d = moist_neumann_values[n];

                        const bool is_first_moist_comp = (moist_comp_id == RhoMoist1_comp);
                        const Array4<const Real>& q1_xflux_z = (is_first_moist_comp && sfs_vapor_zflux) ? sfs_vapor_zflux->const_array(mfi)
                                                                           : Array4<const Real> {};
                        if (l_use_stretched_grid) {
                            SolveImplicitScalarDiffusion_S(bx, fine_geom.Domain(), level, moist_comp_id,
                                                     slow_stage_dt, neumann_vals_d, cell_values,
                                                     stretch_dz_dev[level], q1_xflux_z,
                                                     visc_turb, solveConfig,
                                                     bc_host_ptr, l_use_monin_obukhov, l_vert_implicit_weight);
                        } else if (uses_fitted_terrain) {
                            SolveImplicitScalarDiffusion_T(bx, fine_geom.Domain(), level, moist_comp_id,
                                                     slow_stage_dt, neumann_vals_d, cell_values,
                                                     z_node_arr, jac_arr, dxInv, q1_xflux_z,
                                                     visc_turb, solveConfig,
                                                     bc_host_ptr, l_use_monin_obukhov, l_vert_implicit_weight,
                                                     mf_scale_x, mf_scale_y, l_metric_terms_implicit);
                        } else {
                            SolveImplicitScalarDiffusion_N(bx, fine_geom.Domain(), level, moist_comp_id,
                                                     slow_stage_dt, neumann_vals_d, cell_values,
                                                     dxInv, q1_xflux_z, visc_turb, solveConfig,
                                                     bc_host_ptr, l_use_monin_obukhov, l_vert_implicit_weight,
                                                     (immersed_wall_zface[level]) ? immersed_wall_zface[level]->const_array(mfi)
                                                                             : Array4<const Real>{},
                                                     Array4<const Real>{});
                        }
                    }
                }

                if (solveConfig.immersed_fraction_stress && terrain_mask_mf) {
                    const DiffusionSettings l_diffusion_settings = solveConfig.diffusionSettings;
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
                    for ( MFIter mfi(S_new[InteriorVarIds::cons],TileXYOnly()); mfi.isValid(); ++mfi)
                    {
                        const Box bx = mfi.tilebox();
                        const Array4<      Real>& cell_values = S_new[InteriorVarIds::cons].array(mfi);
                        const Array4<const Real>& prior_cons_arr  = S_old[InteriorVarIds::cons].const_array(mfi);
                        const Array4<const Real>& blank_value   = terrain_mask_mf->const_array(mfi);
                        for (int moist_comp_id : diffused_comps) {
                            if (moist_comp_id < RhoMoist1_comp || !l_diffusion_settings.is_host_transported(moist_comp_id)) { continue; }
                            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                            {
                                if (blank_value(i,j,k) == one) {
                                    cell_values(i,j,k,moist_comp_id) = prior_cons_arr(i,j,k,moist_comp_id);
                                }
                            });
                        }
                    }
                }
            }
        }
