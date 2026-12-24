        {
            BL_PROFILE("slow_rhs_post_limit");

            const TurbulenceConfig& turb_opts = solveConfig.turbSettings[level];

            const bool l_clamp_energy = turb_opts.has_tke_field;
            const bool l_clamp_moisture  = (solveConfig.moist_physics_kind != MoistureScheme::None);
            const bool l_sbm_enabled      = (solveConfig.moist_physics_kind == MoistureScheme::SBM);
            const DiffusionSettings l_diffusion_settings = solveConfig.diffusionSettings;

            const bool l_fixed_energy_surf = ( turb_opts.rans_model == ClosureType::tkeTransport && turb_opts.k_fixed_value_bc &&
                                         (m_SurfaceLayer[Orientation(Direction::z, Orientation::low)] != nullptr) );
            const int  l_lowest_k         = fine_geom.Domain().smallEnd(2);

            const Real l_energy_floor = turb_opts.tke_lower_bound;
            const Real l_epsilon       = std::numeric_limits<Real>::epsilon();

            const int l_n_moist = (l_sbm_enabled) ? 1 : S_new[InteriorVarIds::cons].nComp() - RhoMoist1_comp;

            if (l_clamp_moisture) {
                atmsim_sbm::require_state_write_range_allowed(
                    l_sbm_enabled, RhoMoist1_comp, l_n_moist, atmsim_sbm::StateWriteOrigin::NonNegClamp);
            }

            if (l_clamp_energy || l_clamp_moisture) {
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
                for ( MFIter mfi(S_new[InteriorVarIds::cons],TilingIfNotGPU()); mfi.isValid(); ++mfi)
                {
                    const Box& tbx = mfi.tilebox();
                    const Array4<Real>& cons = S_new[InteriorVarIds::cons].array(mfi);

                    if (l_clamp_energy) {
                        const bool skip_lowest_k = l_fixed_energy_surf && (tbx.smallEnd(2) <= l_lowest_k);
                        ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                        {
                            if (skip_lowest_k && k == l_lowest_k) { return; }
                            const Real rho_energy_floor = (l_energy_floor > zero) ? cons(i,j,k,ConsDensity_comp) * l_energy_floor : l_epsilon;
                            cons(i,j,k,RhoTurbEnergy_comp) = amrex::max(cons(i,j,k,RhoTurbEnergy_comp), rho_energy_floor);
                        });
                    }

                    if (l_clamp_moisture) {
                        ParallelFor(tbx, l_n_moist, [=,zero_dev=zero] AMREX_GPU_DEVICE (int i, int j, int k, int nn) noexcept
                        {
                            const int n = RhoMoist1_comp + nn;
                            if (!l_diffusion_settings.is_host_transported(n)) { return; }
                            cons(i,j,k,n) = amrex::max(cons(i,j,k,n), zero_dev);
                        });
                    }
                }
            }
        }
