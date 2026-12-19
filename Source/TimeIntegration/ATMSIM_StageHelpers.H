    auto make_exner_stage = [&](const MultiFab& q_cell_state)
    {
        BL_PROFILE("make_exner_stage()");

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
      for (MFIter mfi(q_cell_state,TilingIfNotGPU()); mfi.isValid(); ++mfi)
      {
          const Box& halo_region1 = mfi.growntilebox(1);

          const Array4<const Real>& cell_state_arr = q_cell_state.const_array(mfi);
          const Array4<      Real>& exner_stage_arr = pi_rk.array(mfi);
          const Real rdOverCp = solveConfig.rdOverCp;
          const bool l_vapor_active  = (solveConfig.moist_physics_kind != MoistureScheme::None);

          amrex::ParallelFor(halo_region1, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
          {
              auto vapor_mix_for_pressure = (l_vapor_active) ? cell_state_arr(i,j,k,RhoMoist1_comp)/cell_state_arr(i,j,k,ConsDensity_comp) : zero;
              exner_stage_arr(i,j,k) = getExnerFromRhoTheta(cell_state_arr(i,j,k,RhoPotTemp_comp), rdOverCp, vapor_mix_for_pressure);
          });

          if (l_use_p_stage_buffer) {
              const Array4<Real>& pressure_stage_arr = stage_pressure.array(mfi);
              amrex::ParallelFor(halo_region1, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
              {
                  auto vapor_mix_for_pressure = (l_vapor_active) ? cell_state_arr(i,j,k,RhoMoist1_comp)/cell_state_arr(i,j,k,ConsDensity_comp) : zero;
                  pressure_stage_arr(i,j,k) = getPressureFromRhoTheta(cell_state_arr(i,j,k,RhoPotTemp_comp), vapor_mix_for_pressure);
              });
          }
      }
    };

    auto apply_boundaries = [&](Vector<MultiFab>& S_data,
                         const double fill_time, int cons_grow_width, int vel_grow_width,
                         bool fast_bcs_only, bool vel_mom_in_sync)
    {
        BL_PROFILE("apply_boundaries()");

        int cons_first_comp;
        int state_ncomp;
        bool state_only;

        int cons_halo_width;

        if (!vel_mom_in_sync) {


            AMREX_ALWAYS_ASSERT (cons_grow_width >= 1);

            cons_halo_width = std::max(cons_grow_width, vel_grow_width+1);

            cons_first_comp = 0;
            state_ncomp = 1;
            state_only  = true;
            PopulateIntermediatePatch(level, fill_time,
                                  {&S_data[InteriorVarIds::cons], &xvel_next, &yvel_next, &zvel_next},
                                  {&S_data[InteriorVarIds::cons], &S_data[InteriorVarIds::xmom],
                                   &S_data[InteriorVarIds::ymom], &S_data[InteriorVarIds::zmom]},
                                  cons_halo_width, 0, state_only, cons_first_comp, state_ncomp);
        }

        if (vel_mom_in_sync) {
            if (fast_bcs_only) {
                cons_first_comp = 0;
                state_ncomp = 2;
            } else {
                cons_first_comp = 0;
                state_ncomp = S_data[InteriorVarIds::cons].nComp();
            }
            cons_halo_width = std::max(cons_grow_width, vel_grow_width+1);

        } else {
            if (fast_bcs_only) {
                cons_first_comp = 1;
                state_ncomp = 1;
            } else {
                cons_first_comp = 1;
                state_ncomp = S_data[InteriorVarIds::cons].nComp()-1;
            }
            cons_halo_width = cons_grow_width;
        }

        state_only = false;
        PopulateIntermediatePatch(level, fill_time,
                              {&S_data[InteriorVarIds::cons], &xvel_next, &yvel_next, &zvel_next},
                              {&S_data[InteriorVarIds::cons], &S_data[InteriorVarIds::xmom],
                               &S_data[InteriorVarIds::ymom], &S_data[InteriorVarIds::zmom]},
                              cons_halo_width, vel_grow_width, state_only, cons_first_comp, state_ncomp);
    };

    auto advance_terrain_stage = [&,one_dev=one](int lev, const double step_start_time,
                                             const double stage_start_time,
                                             const double stage_end_time,
                                             const double slow_stage_dt)
    {


            if (verbose) Print() << "Re-making old geometry at old time   : " << step_start_time << std::endl;

            Box terrain_extent_box(surroundingNodes(fine_geom.Domain())); terrain_extent_box.grow(z_phys_nd[lev]->nGrow());
            FArrayBox terrain_surface_old(makeSlab(terrain_extent_box,2,0),1);
            FArrayBox terrain_surface_src(makeSlab(terrain_extent_box,2,0),1);
            FArrayBox terrain_surface_new(makeSlab(terrain_extent_box,2,0),1);

            prob->set_terrain_height(fine_geom,terrain_surface_old,step_start_time);
            prob->set_terrain_height(fine_geom,terrain_surface_src,stage_start_time);
            prob->set_terrain_height(fine_geom,terrain_surface_new,stage_end_time);

            for (MFIter mfi(*z_phys_nd[lev],false); mfi.isValid(); ++mfi)
            {
                Box isect = terrain_surface_old.box() & (*z_phys_nd[lev])[mfi].box();
                (    *z_phys_nd[lev])[mfi].template copy<RunOn::Device>(terrain_surface_old,isect,0,isect,0,1);
                (*z_node_src_mf[lev])[mfi].template copy<RunOn::Device>(terrain_surface_src,isect,0,isect,0,1);
                (*z_node_new_mf[lev])[mfi].template copy<RunOn::Device>(terrain_surface_new,isect,0,isect,0,1);
            }

            build_fitted_heights(lev,fine_geom,*z_phys_nd[lev], level_heights_stag[lev], physical_bc_kind,
                                       FineGridMode::None, nullptr,  true);
            build_jacobian             (fine_geom, *z_phys_nd[lev], *jacobian_cc[lev]);
            build_face_areas         (fine_geom, *z_phys_nd[lev], *ax[lev], *ay[lev], *az[lev]);

            if (verbose) Print() << "Making src geometry at stage_start_time:  "
                                 << std::setprecision(time_fmt_digits) << stage_start_time << std::endl;
            build_fitted_heights(lev,fine_geom,*z_node_src_mf[lev], level_heights_stag[lev], physical_bc_kind,
                                       FineGridMode::None, nullptr,  true);
            build_jacobian             (fine_geom, *z_node_src_mf[lev], *jacobian_cc_src[lev]);
            build_face_areas         (fine_geom, *z_node_src_mf[lev], *xarea_src[lev], *yarea_src[lev], *zarea_src[lev]);
            build_cell_z           (fine_geom, *z_node_src_mf[lev], *z_cc_src_mf[lev]);

            if (verbose) Print() << "Making new geometry at stage_end_time: "
                                 << std::setprecision(time_fmt_digits) << stage_end_time << std::endl;
            build_fitted_heights(lev,fine_geom,*z_node_new_mf[lev], level_heights_stag[lev], physical_bc_kind,
                                       FineGridMode::None, nullptr,  true);
            build_jacobian             (fine_geom, *z_node_new_mf[lev], *jacobian_cc_new[lev]);

            Real inv_dt  = one_dev/static_cast<Real>(slow_stage_dt);

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for (MFIter mfi(*z_t_rk_mf[lev],TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                Box gbx = mfi.growntilebox(IntVect(1,1,0));

                const Array4<Real      >& z_height_arr      =  z_t_rk_mf[lev]->array(mfi);
                const Array4<Real const>& z_node_new_arr =  z_node_new_mf[lev]->const_array(mfi);
                const Array4<Real const>& z_node_old_arr =  z_phys_nd[lev]->const_array(mfi);

                amrex::ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    z_height_arr(i,j,k) = fourth * inv_dt * (z_node_new_arr(i+1,j+1,k) - z_node_old_arr(i+1,j+1,k)
                                                     +z_node_new_arr(i  ,j+1,k) - z_node_old_arr(  i,j+1,k)
                                                     +z_node_new_arr(i+1,j  ,k) - z_node_old_arr(i+1,j  ,k)
                                                     +z_node_new_arr(i  ,j  ,k) - z_node_old_arr(i  ,j  ,k));
                });

            }
    };

    auto advance_terrain_substep = [&,one_dev=one](int lev, const double substep_begin_old, const double substep_end_new, const double fast_timestep,
                                      Vector<MultiFab>& S_data, std::unique_ptr<MultiFab>& z_pert_mf)
    {
        Box terrain_extent_box(surroundingNodes(fine_geom.Domain())); terrain_extent_box.grow(z_phys_nd[lev]->nGrow());

        if (verbose) Print() << "Making geometry at start of substep time: "
                             << std::setprecision(time_fmt_digits) << substep_begin_old << std::endl;
        FArrayBox terrain_surface_old(makeSlab(terrain_extent_box,2,0),1);
        prob->set_terrain_height(fine_geom,terrain_surface_old,substep_begin_old);

        if (verbose) Print() << "Making geometry for end of substep time :"
                             << std::setprecision(time_fmt_digits) << substep_end_new << std::endl;
        FArrayBox terrain_surface_new(makeSlab(terrain_extent_box,2,0),1);
        prob->set_terrain_height(fine_geom,terrain_surface_new,substep_end_new);

        for (MFIter mfi(*z_phys_nd[lev],false); mfi.isValid(); ++mfi)
        {
            Box isect = terrain_surface_old.box() & (*z_phys_nd[lev])[mfi].box();
            (    *z_phys_nd[lev])[mfi].template copy<RunOn::Device>(terrain_surface_old,isect,0,isect,0,1);
            (*z_node_new_mf[lev])[mfi].template copy<RunOn::Device>(terrain_surface_new,isect,0,isect,0,1);
        }

        build_fitted_heights(lev,fine_geom,*z_phys_nd[lev], level_heights_stag[lev], physical_bc_kind,
                                       FineGridMode::None, nullptr,  true);
        build_jacobian             (fine_geom,*z_phys_nd[lev], *jacobian_cc[lev]);

        build_fitted_heights(lev,fine_geom,*z_node_new_mf[lev], level_heights_stag[lev], physical_bc_kind,
                                       FineGridMode::None, nullptr,  true);
        build_jacobian             (fine_geom,*z_node_new_mf[lev], *jacobian_cc_new[lev]);

        Real inv_dt   = one_dev/static_cast<Real>(fast_timestep);

        z_pert_mf = std::make_unique<MultiFab>(S_data[InteriorVarIds::zmom].boxArray(), S_data[InteriorVarIds::zmom].DistributionMap(), 1, 1);

        for (MFIter mfi(*z_t_rk_mf[lev],TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            Box gbx = mfi.growntilebox(IntVect(1,1,0));

            const Array4<Real      >& z_height_arr      =  z_t_rk_mf[lev]->array(mfi);
            const Array4<Real      >& z_pert_arr     =  z_pert_mf->array(mfi);

            const Array4<Real const>& z_node_new_arr =  z_node_new_mf[lev]->const_array(mfi);
            const Array4<Real const>& z_node_old_arr =  z_phys_nd[lev]->const_array(mfi);

            amrex::ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                z_pert_arr(i,j,k) = fourth * inv_dt * (z_node_new_arr(i+1,j+1,k) - z_node_old_arr(i+1,j+1,k)
                                                  +z_node_new_arr(i  ,j+1,k) - z_node_old_arr(  i,j+1,k)
                                                  +z_node_new_arr(i+1,j  ,k) - z_node_old_arr(i+1,j  ,k)
                                                  +z_node_new_arr(i  ,j  ,k) - z_node_old_arr(i  ,j  ,k));
                z_pert_arr(i,j,k) -= z_height_arr(i,j,k);
            });
        }
    };
