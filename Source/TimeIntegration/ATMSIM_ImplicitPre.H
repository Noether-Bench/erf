        {
            const Real l_vert_implicit_weight = solveConfig.vert_implicit_factor[level][nrk];

            if (l_vert_implicit_weight > zero) {

                const bool l_implicit_theta_on = solveConfig.run_implicit_thermal_mixing(level);
                const bool l_implicit_mom_on   = solveConfig.run_implicit_momentum_mixing(level);

                MultiFab* Stress13Correction = (l_implicit_mom_on) ? Stress_adjust[level][0].get() : nullptr;
                MultiFab* Stress23Correction = (l_implicit_mom_on) ? Stress_adjust[level][1].get() : nullptr;

                const BCRec* bc_host_ptr = domain_bc_records.data();
                GpuArray<Real, AMREX_SPACEDIM*2> neumann_vals_d;
                for (int ori = 0; ori < 2*AMREX_SPACEDIM; ori++) {
                    neumann_vals_d[ori] = m_bc_gradient_vals[RhoPotTemp_comp][ori];
                }
                const bool l_use_monin_obukhov = (m_SurfaceLayer[Orientation(Direction::z, Orientation::low)] != nullptr);

                const bool l_use_turbulence       = solveConfig.turbSettings[level].use_eddy_diffusivity;

                const bool l_use_stretched_grid = (solveConfig.grid_kind == MeshType::GradedSpacing);

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
                for ( MFIter mfi(S_old[InteriorVarIds::cons],TileXYOnly()); mfi.isValid(); ++mfi)
                {
                    Box bx  = mfi.tilebox();
                    Box tbx = mfi.nodaltilebox(0);
                    Box tby = mfi.nodaltilebox(1);

                    const Array4<      Real>& cell_values  = scratch.array(mfi);

                    const Array4<      Real>& x_momentum_arr      = (l_implicit_mom_on) ? xmom_buffer.array(mfi) : Array4<Real>{};
                    const Array4<      Real>& y_momentum_arr      = (l_implicit_mom_on) ? ymom_buffer.array(mfi) : Array4<Real>{};
                    const Array4<const Real>& stress13_correction = (l_implicit_mom_on) ? Stress13Correction->array(mfi) : Array4<Real>{};
                    const Array4<const Real>& stress23_correction = (l_implicit_mom_on) ? Stress23Correction->array(mfi) : Array4<Real>{};


                    const Array4<const Real>& z_node_arr = z_phys_nd[level]->const_array(mfi);
                    const Array4<const Real>& jac_arr = jacobian_cc[level]->const_array(mfi);

                    const bool l_metric_terms_implicit = solveConfig.implicit_terrain_coupling &&
                                                   uses_fitted_terrain;
                    const Array4<const Real> mf_scale_x = mapfac[level][MapFactorField::m_x]->const_array(mfi);
                    const Array4<const Real> mf_scale_y = mapfac[level][MapFactorField::m_y]->const_array(mfi);
                    const Array4<const Real> mapfac_ux = mapfac[level][MapFactorField::u_x]->const_array(mfi);
                    const Array4<const Real> mf_u_yface = mapfac[level][MapFactorField::u_y]->const_array(mfi);
                    const Array4<const Real> mf_v_xface = mapfac[level][MapFactorField::v_x]->const_array(mfi);
                    const Array4<const Real> mapfac_vy = mapfac[level][MapFactorField::v_y]->const_array(mfi);

                    const Array4<const Real>& visc_turb = l_use_turbulence ? turbDiffusivity->const_array(mfi) : Array4<const Real>{};

                    const Array4<const int>& column_extent_arr = column_k_range[level]->const_array(mfi);

                    const Array4<const Real> stress13_mf  = Tau[level][StressIndex::stress13_mf]->array(mfi);
                    const Array4<const Real> stress23_mf  = Tau[level][StressIndex::stress23_mf]->array(mfi);
                    [[maybe_unused]] const Array4<const Real> stress_zz  = Tau[level][StressIndex::stress_zz]->array(mfi);
                    const Array4<const Real>& heat_flux_z_arr = HeatFluxZ->const_array(mfi);
                    if (l_use_stretched_grid) {
                        if (l_implicit_theta_on) {

                            SolveImplicitScalarDiffusion_S(bx, fine_geom.Domain(), level, RhoPotTemp_comp,
                                                     stage_interval, neumann_vals_d, cell_values,
                                                     stretch_dz_dev[level], heat_flux_z_arr,
                                                     visc_turb, solveConfig,
                                                     bc_host_ptr, l_use_monin_obukhov, l_vert_implicit_weight);
                        }
                        if (l_implicit_mom_on) {
                            SolveImplicitMomentumDiffusion_S<0>(tbx, fine_geom.Domain(), level, stage_interval,
                                                      column_extent_arr,
                                                      cell_values, x_momentum_arr, stress13_mf, stress13_correction,
                                                      stretch_dz_dev[level],
                                                      visc_turb, solveConfig,
                                                      bc_host_ptr, l_use_monin_obukhov, l_vert_implicit_weight);

                            SolveImplicitMomentumDiffusion_S<1>(tby, fine_geom.Domain(), level, stage_interval,
                                                      column_extent_arr,
                                                      cell_values, y_momentum_arr, stress23_mf, stress23_correction,
                                                      stretch_dz_dev[level],
                                                      visc_turb, solveConfig,
                                                      bc_host_ptr, l_use_monin_obukhov, l_vert_implicit_weight);
                        }
                    } else if (uses_fitted_terrain) {
                        if (l_implicit_theta_on) {
                            SolveImplicitScalarDiffusion_T(bx, fine_geom.Domain(), level, RhoPotTemp_comp,
                                                     stage_interval, neumann_vals_d, cell_values,
                                                     z_node_arr, jac_arr, dxInv, heat_flux_z_arr,
                                                     visc_turb, solveConfig,
                                                     bc_host_ptr, l_use_monin_obukhov, l_vert_implicit_weight,
                                                     mf_scale_x, mf_scale_y, l_metric_terms_implicit);
                        }
                        if (l_implicit_mom_on) {
                            SolveImplicitMomentumDiffusion_T<0>(tbx, fine_geom.Domain(), level, stage_interval,
                                                      column_extent_arr,
                                                      cell_values, x_momentum_arr, stress13_mf, stress13_correction,
                                                      z_node_arr, jac_arr, dxInv,
                                                      visc_turb, solveConfig,
                                                      bc_host_ptr, l_use_monin_obukhov, l_vert_implicit_weight,
                                                      mapfac_ux, mf_u_yface, l_metric_terms_implicit);

                            SolveImplicitMomentumDiffusion_T<1>(tby, fine_geom.Domain(), level, stage_interval,
                                                      column_extent_arr,
                                                      cell_values, y_momentum_arr, stress23_mf, stress23_correction,
                                                      z_node_arr, jac_arr, dxInv,
                                                      visc_turb, solveConfig,
                                                      bc_host_ptr, l_use_monin_obukhov, l_vert_implicit_weight,
                                                      mf_v_xface, mapfac_vy, l_metric_terms_implicit);
                        }
                    } else {
                        if (l_implicit_theta_on) {
                            SolveImplicitScalarDiffusion_N(bx, fine_geom.Domain(), level, RhoPotTemp_comp,
                                                     stage_interval, neumann_vals_d, cell_values,
                                                     dxInv, heat_flux_z_arr, visc_turb, solveConfig,
                                                     bc_host_ptr, l_use_monin_obukhov, l_vert_implicit_weight,
                                                     (immersed_wall_zface[level]) ? immersed_wall_zface[level]->const_array(mfi)
                                                                             : Array4<const Real>{});
                        }
                        if (l_implicit_mom_on) {
                            const Array4<const Real> wall_stress13 = (immersed_wall_xzface[level])
                                ? immersed_wall_xzface[level]->const_array(mfi) : Array4<const Real>{};
                            const Array4<const Real> wall_stress23 = (immersed_wall_yzface[level])
                                ? immersed_wall_yzface[level]->const_array(mfi) : Array4<const Real>{};
                            SolveImplicitMomentumDiffusion_N<0>(tbx, fine_geom.Domain(), level, stage_interval,
                                                      column_extent_arr,
                                                      cell_values, x_momentum_arr, stress13_mf, stress13_correction,
                                                      dxInv,
                                                      visc_turb, solveConfig,
                                                      bc_host_ptr, l_use_monin_obukhov, l_vert_implicit_weight,
                                                      wall_stress13);

                            SolveImplicitMomentumDiffusion_N<1>(tby, fine_geom.Domain(), level, stage_interval,
                                                      column_extent_arr,
                                                      cell_values, y_momentum_arr, stress23_mf, stress23_correction,
                                                      dxInv,
                                                      visc_turb, solveConfig,
                                                      bc_host_ptr, l_use_monin_obukhov, l_vert_implicit_weight,
                                                      wall_stress23);
                        }
                    }
                }

            }
        }
