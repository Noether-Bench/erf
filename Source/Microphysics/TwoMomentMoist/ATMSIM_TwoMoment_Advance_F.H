          double unused_radar_value = Real(0);
          double* unused_radar_ptr = &unused_radar_value;

          set_two_moment_droplet_numconc_c(m_drop_number);

          const int ilom = fab_box.loVect()[0];
          const int jlom = fab_box.loVect()[1];
          const int klom = fab_box.loVect()[2];
          const int ihim = fab_box.hiVect()[0];
          const int jhim = fab_box.hiVect()[1];
          const int khim = fab_box.hiVect()[2];

    Arena* Chosen_Arena = The_Arena();

          FArrayBox rain_cumulus_tend_fab(fab_box, 1, Chosen_Arena);
          FArrayBox snow_cumulus_tend_fab(fab_box, 1, Chosen_Arena);
          FArrayBox ice_cumulus_tend_fab(fab_box, 1, Chosen_Arena);
          auto const& rain_cumulus_tend_arr = rain_cumulus_tend_fab.array();
          auto const& snow_cumulus_tend_arr = snow_cumulus_tend_fab.array();
          auto const& ice_cumulus_tend_arr = ice_cumulus_tend_fab.array();

          ParallelFor(fab_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            rain_cumulus_tend_arr(i,j,k) = Real(0);
            snow_cumulus_tend_arr(i,j,k) = Real(0);
            ice_cumulus_tend_arr(i,j,k) = Real(0);
          });

          bool droplet_numconc_flag = false;

          FArrayBox rain_production_fab(fab_box, 1, Chosen_Arena);
          FArrayBox evap_production_fab(fab_box, 1, Chosen_Arena);
          FArrayBox cloud_liquid_sink_fab(fab_box, 1, Chosen_Arena);
          FArrayBox pcoefr_fab(fab_box, 1, Chosen_Arena);
          FArrayBox ice_precip_rate_fab(fab_box, 1, Chosen_Arena);
          FArrayBox pcoefs_fab(fab_box, 1, Chosen_Arena);
          FArrayBox pcoefg_fab(fab_box, 1, Chosen_Arena);

          auto const& rain_production_arr = rain_production_fab.array();
          auto const& evap_production_arr = evap_production_fab.array();
          auto const& cloud_liquid_sink_arr = cloud_liquid_sink_fab.array();
          auto const& pcoefr_arr = pcoefr_fab.array();
          auto const& ice_precip_rate_arr = ice_precip_rate_fab.array();
          auto const& pcoefs_arr = pcoefs_fab.array();
          auto const& pcoefg_arr = pcoefg_fab.array();

          ParallelFor(fab_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            rain_production_arr(i,j,k) = Real(0);
            evap_production_arr(i,j,k) = Real(0);
            cloud_liquid_sink_arr(i,j,k)   = Real(0);
            pcoefr_arr(i,j,k)    = Real(0);
            ice_precip_rate_arr(i,j,k)    = Real(0);
            pcoefs_arr(i,j,k)    = Real(0);
            pcoefg_arr(i,j,k)    = Real(0);
          });

#ifdef AMREX_USE_GPU
          amrex::Gpu::streamSynchronize();
#endif
          mp_two_moment_step_c
          (
              1,

              pot_temp_arr.dataPtr(),
              vapor_arr.dataPtr(),
              cloud_liq_arr.dataPtr(),
              rain_mass_arr.dataPtr(),
              ice_mass_arr.dataPtr(),
              snow_mass_arr.dataPtr(),
              graup_mass_arr.dataPtr(),
              ice_num_arr.dataPtr(),
              snow_num_arr.dataPtr(),
              rain_num_arr.dataPtr(),
              graup_num_arr.dataPtr(),

              rho_fab_view.dataPtr(),
              exner_scratch_arr.dataPtr(),
              pres_arr.dataPtr(),
              dt,
              cell_dz_arr.dataPtr(),
              w_comp_view.dataPtr(),

              precip_total_arr.dataPtr(),
              rain_step_arr.dataPtr(),
              snow_frac_arr.dataPtr(),
              snow_total_arr.dataPtr(),
              snow_step_arr.dataPtr(),
              graupel_total_arr.dataPtr(),
              graupel_step_arr.dataPtr(),
              rain_acc_view.dataPtr(),

              unused_radar_ptr,
              true,
              0,

              rain_cumulus_tend_arr.dataPtr(),
              snow_cumulus_tend_arr.dataPtr(),
              ice_cumulus_tend_arr.dataPtr(),

              droplet_numconc_flag,
              cloud_num_arr.dataPtr(),

              ilo, ihi, jlo, jhi, klo, khi,
              ilom, ihim, jlom, jhim, klom, khim,
              ilo, ihi, jlo, jhi, klo, khi,

              false,
              rain_production_arr.dataPtr(),
              evap_production_arr.dataPtr(),
              cloud_liquid_sink_arr.dataPtr(),
              pcoefr_arr.dataPtr(),
              ice_precip_rate_arr.dataPtr(),
              pcoefs_arr.dataPtr(),
              pcoefg_arr.dataPtr()
          );
