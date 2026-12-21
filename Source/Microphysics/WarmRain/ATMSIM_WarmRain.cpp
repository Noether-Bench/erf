#include <ATMSIM_STATE_LAW.H>
#include <ATMSIM_HorizontalTiles.H>

#include "AtmSim_StateData.H"
#include "ATMSIM_WarmRain.H"
#include "ATMSIM_WarmRainUtils.H"

#include <cmath>
#include <sstream>

using namespace amrex;


void WarmRain::AdvanceWarmRain (const SolverSettings &solveConfig)
{
    bool enable_condensation = m_allow_cond;
    const SaturationFormula saturation_formula = solveConfig.saturation_scheme;
    auto tabs    = mic_field_ptrs[MicField_WarmRain::tabs];
    auto domain  = m_geom.Domain();
    int zbox_lo = domain.smallEnd(2);
    int zbox_hi = domain.bigEnd(2);
    if (solveConfig.moist_physics_kind == MoistureScheme::WarmRain)
    {
        MultiFab fz;
        auto ba    = tabs->boxArray();
        auto dm    = tabs->DistributionMap();
        fz.define(convert(ba, IntVect(0,0,1)), dm, 1, 0);

        Real dtn  = dt;
        Real coef = dtn * m_geom.InvCellSize(2);

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for ( MFIter mfi(*tabs,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            auto vapor_array    = mic_field_ptrs[MicField_WarmRain::qv]->array(mfi);
            auto cloud_liq_array    = mic_field_ptrs[MicField_WarmRain::qcl]->array(mfi);
            auto qprec_array    = mic_field_ptrs[MicField_WarmRain::qp]->array(mfi);
            auto total_water_array    = mic_field_ptrs[MicField_WarmRain::qt]->array(mfi);
            auto abs_temp_array  = mic_field_ptrs[MicField_WarmRain::tabs]->array(mfi);
            auto ref_pressure_view  = mic_field_ptrs[MicField_WarmRain::pres]->array(mfi);
            auto pot_temp_array = mic_field_ptrs[MicField_WarmRain::pottemp]->array(mfi);
            auto density_array   = mic_field_ptrs[MicField_WarmRain::rho]->array(mfi);

            auto tbx = mfi.tilebox();

            Real device_cond_factor = m_cond_factor;

            ParallelFor(tbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                vapor_array(i,j,k) = std::max(Real(0), vapor_array(i,j,k));
                cloud_liq_array(i,j,k) = std::max(Real(0), cloud_liq_array(i,j,k));
                qprec_array(i,j,k) = std::max(Real(0), qprec_array(i,j,k));

                Real pressure = ref_pressure_view(i,j,k);
                const SatMixRatioDeriv sat = atmsim_satq_water_slope(abs_temp_array(i,j,k), pressure, saturation_formula);
                Real sat_vapor_local = sat.mix_ratio;
                const Real sat_slope_local = sat.dmix_dt;

                if (sat_vapor_local <= Real(0)) {
                    amrex::Warning("saturation_mix computed as non-positive; setting to Real(0)!");
                    sat_vapor_local = Real(0);
                }

                const WarmRainSourceTerms rain_sources = compute_rain_sources(
                    vapor_array(i,j,k), cloud_liq_array(i,j,k), qprec_array(i,j,k), density_array(i,j,k),
                    pressure, sat_vapor_local, sat_slope_local, dtn, enable_condensation, device_cond_factor);

                vapor_array(i,j,k) += -rain_sources.vapor_to_cloud_change
                                 +  rain_sources.cloud_to_vapor_change
                                 +  rain_sources.rain_to_vapor_change;
                cloud_liq_array(i,j,k) +=  rain_sources.vapor_to_cloud_change
                                 -  rain_sources.cloud_to_vapor_change
                                 -  rain_sources.cloud_to_rain_change;
                qprec_array(i,j,k) +=  rain_sources.cloud_to_rain_change
                                 -  rain_sources.rain_to_vapor_change;

                Real theta_per_temp = pot_temp_array(i,j,k)/abs_temp_array(i,j,k);
                pot_temp_array(i,j,k) += theta_per_temp * device_cond_factor
                    * (rain_sources.vapor_to_cloud_change
                       - rain_sources.cloud_to_vapor_change
                       - rain_sources.rain_to_vapor_change);

                vapor_array(i,j,k) = std::max(Real(0), vapor_array(i,j,k));
                cloud_liq_array(i,j,k) = std::max(Real(0), cloud_liq_array(i,j,k));
                qprec_array(i,j,k) = std::max(Real(0), qprec_array(i,j,k));

                total_water_array(i,j,k) = vapor_array(i,j,k) + cloud_liq_array(i,j,k);
            });
        }

        const bool precip_z_ghost_fill = settling_needs_z_ghost_fill(ba, zbox_lo, zbox_hi);
        if (precip_z_ghost_fill) {
            mic_field_ptrs[MicField_WarmRain::qp]->FillBoundary(IntVect(0,0,1), m_geom.periodicity());
        }

        auto const& ma_air_density_arr = mic_field_ptrs[MicField_WarmRain::rho]->const_arrays();
        auto const& ma_precip_arr = mic_field_ptrs[MicField_WarmRain::qp]->const_arrays();
        const auto ma_jacobian = (m_jac_det_cc && solveConfig.terrain_mode != TerrainKind::EB)
                         ? m_jac_det_cc->const_arrays() : MultiArray4<const Real>{};
        const Real ref_cell_height = m_geom.CellSize(2);
        const Real full_timestep = dt;
        GpuTuple<Real> max_cfl_tuple = ParReduce(TypeList<ReduceOpMax>{},
                                                         TypeList<Real>{},
                                                         fz, IntVect(0),
                                                         [=] AMREX_GPU_DEVICE (int box_no, int i, int j, int k) noexcept
                                                         -> GpuTuple<Real>
                                                         {
                                                             const auto& rho_fab_view = ma_air_density_arr[box_no];
                                                             const auto& qprec_view = ma_precip_arr[box_no];
                                                             const Real air_density_lower = (k == zbox_lo) ? rho_fab_view(i,j,k) : rho_fab_view(i,j,k-1);
                                                             const Real air_density_k = (k == zbox_hi+1) ? rho_fab_view(i,j,k-1) : rho_fab_view(i,j,k);
                                                             const Real precip_lower = (k == zbox_lo) ? qprec_view(i,j,k) : qprec_view(i,j,k-1);
                                                             const Real precip_upper = (k == zbox_hi+1) ? qprec_view(i,j,k-1) : qprec_view(i,j,k);
                                                             const WarmRainFaceState face_avg_state =
                                                                 warm_rain_face_average(k, zbox_lo, zbox_hi, air_density_lower, air_density_k, precip_lower, precip_upper);
                                                             const int source_level = warm_rain_face_donor_k(k, zbox_hi);
                                                             const Real jacobian_at_donor = (ma_jacobian) ? ma_jacobian[box_no](i,j,source_level) : Real(1);
                                                             const Real jacobian_below = (ma_jacobian && k > zbox_lo) ? ma_jacobian[box_no](i,j,k-1) : jacobian_at_donor;
                                                             return { warm_rain_fall_cfl(
                                                                 warm_rain_fall_speed(face_avg_state.rho, face_avg_state.qp),
                                                                 full_timestep, ref_cell_height,
                                                                 warm_rain_sizing_jacobian(k, zbox_lo, zbox_hi, jacobian_at_donor, jacobian_below)) };
                                                         });
        Real max_cfl_number = get<0>(max_cfl_tuple);
        ParallelDescriptor::ReduceRealMax(max_cfl_number);

        if (!std::isfinite(max_cfl_number) ||
            max_cfl_number > warm_rain_cfl_limit * Real(warm_rain_max_substeps)) {
            std::ostringstream message;
            message.precision(17);
            message << "WarmRain: cannot size the rainfall_src gravity_collision_kernel substeps: the largest fall"
                    << " Courant number is " << max_cfl_number << " (dt=" << dt
                    << ", dz=" << ref_cell_height << "), which would need more than "
                    << warm_rain_max_substeps << " substeps."
                    << " The rainfall_src or density handed to the gravity_collision_kernel is not usable.";
            Abort(message.str());
        }

        int num_sed_substeps = warm_rain_num_substeps(max_cfl_number);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(num_sed_substeps >= 1,
                                         "WarmRain: Number of precipitation substeps must be greater than 0!");
        coef /= Real(num_sed_substeps);
        dtn  /= Real(num_sed_substeps);

        for (int nsub(0); nsub<num_sed_substeps; ++nsub)
        {
            if (precip_z_ghost_fill && nsub > 0) {
                mic_field_ptrs[MicField_WarmRain::qp]->FillBoundary(IntVect(0,0,1), m_geom.periodicity());
            }

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for ( MFIter mfi(*tabs, TileXYOnly()); mfi.isValid(); ++mfi ){
                auto density_array = mic_field_ptrs[MicField_WarmRain::rho]->array(mfi);
                auto qprec_array  = mic_field_ptrs[MicField_WarmRain::qp]->array(mfi);
                auto rain_tally_arr = mic_field_ptrs[MicField_WarmRain::rain_precip_sum]->array(mfi);
                auto vert_precip_flux_arr  = fz.array(mfi);
                auto sedimented_mass_arr = m_settling_flux.down->array(mfi);
                const auto precip_inflow_window = (m_sedimentation_inflow) ? m_sedimentation_inflow->const_array(mfi)
                                                         : Array4<const Real>{};
                const int sed_inflow_switch = m_settling_flux.sedim_comp_total();
                const Real inv_dt = Real(1) / dt;

                const auto cell_jacobian_arr = (m_jac_det_cc) ? m_jac_det_cc->const_array(mfi) : Array4<const Real>{};

                const Box& tbx = mfi.tilebox();
                const Box& tbz = mfi.tilebox(IntVect(0,0,1),IntVect(0));

                ParallelFor(tbz, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                {
                    const Real air_density_lower = (k == zbox_lo) ? density_array(i,j,k) : density_array(i,j,k-1);
                    const Real air_density_k = (k == zbox_hi+1) ? density_array(i,j,k-1) : density_array(i,j,k);
                    const Real precip_lower = (k == zbox_lo) ? qprec_array(i,j,k) : qprec_array(i,j,k-1);
                    const Real precip_upper = (k == zbox_hi+1) ? qprec_array(i,j,k-1) : qprec_array(i,j,k);
                    const int source_level = warm_rain_face_donor_k(k, zbox_hi);
                    const WarmRainFaceState face_avg_state =
                        warm_rain_face_average(k, zbox_lo, zbox_hi, air_density_lower, air_density_k, precip_lower, precip_upper);

                    const Real term_fall_vel = warm_rain_fall_speed(face_avg_state.rho, face_avg_state.qp);
                    const Real donor_air_density = density_array(i,j,source_level);
                    const Real donor_precip_mix = std::max(Real(0), qprec_array(i,j,source_level));
                    const Real donor_jacobian = (cell_jacobian_arr) ? cell_jacobian_arr(i,j,source_level) : Real(1);
                    vert_precip_flux_arr(i,j,k) = warm_rain_capped_flux(
                        warm_rain_precip_flux(face_avg_state.rho, term_fall_vel, face_avg_state.qp),
                        donor_air_density, donor_precip_mix, donor_jacobian, coef);

                    if (precip_inflow_window && precip_inflow_window(i,j,k,sed_inflow_switch) > Real(0.5)) {
                        vert_precip_flux_arr(i,j,k) = precip_inflow_window(i,j,k,0) * inv_dt;
                    }

                    if (!warm_rain_is_negligible(vert_precip_flux_arr(i,j,k))) {
                        sedimented_mass_arr(i,j,k,0) += vert_precip_flux_arr(i,j,k) * dtn;
                    }

                    if(k==zbox_lo){
                        rain_tally_arr(i,j,k) = rain_tally_arr(i,j,k)
                                                + warm_rain_depth_increment(vert_precip_flux_arr(i,j,k) * dtn);
                    }
                });

                ParallelFor(tbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                {
                    Real cell_inv_jacobian = (cell_jacobian_arr) ? Real(1)/cell_jacobian_arr(i,j,k) : Real(1);

                    Real f_hi = vert_precip_flux_arr(i,j,k+1);
                    Real f_lo = vert_precip_flux_arr(i,j,k  );

                    if (warm_rain_is_negligible(f_hi)) {
                        f_hi = Real(0);
                    }
                    if (warm_rain_is_negligible(f_lo)) {
                        f_lo = Real(0);
                    }
                    Real sed_precip_change = warm_rain_sed_change(
                        f_hi, f_lo, density_array(i,j,k), cell_inv_jacobian, coef);
                    if (warm_rain_is_negligible(sed_precip_change)) {
                        sed_precip_change = Real(0);
                    }

                    qprec_array(i,j,k) +=  sed_precip_change;
                    qprec_array(i,j,k)  = std::max(Real(0), qprec_array(i,j,k));
                });
            }
        }
    }

    if (solveConfig.moist_physics_kind == MoistureScheme::WarmCloud) {
        if (!enable_condensation) { return; }
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for ( MFIter mfi(*tabs,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            auto vapor_array    = mic_field_ptrs[MicField_WarmRain::qv]->array(mfi);
            auto cloud_liq_array    = mic_field_ptrs[MicField_WarmRain::qcl]->array(mfi);
            auto total_water_array    = mic_field_ptrs[MicField_WarmRain::qt]->array(mfi);
            auto abs_temp_array  = mic_field_ptrs[MicField_WarmRain::tabs]->array(mfi);
            auto pot_temp_array = mic_field_ptrs[MicField_WarmRain::pottemp]->array(mfi);
            auto ref_pressure_view  = mic_field_ptrs[MicField_WarmRain::pres]->array(mfi);

            auto tbx = mfi.tilebox();

            Real device_cond_factor = m_cond_factor;

            ParallelFor(tbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                cloud_liq_array(i,j,k) = std::max(Real(0), cloud_liq_array(i,j,k));

                Real pressure = ref_pressure_view(i,j,k);
                const auto [saturation_mix, sat_mix_dtemp] =
                    atmsim_satq_water_slope(abs_temp_array(i,j,k), pressure, saturation_formula);

                const WarmRainSatAdjustment sat_adjust_tendency =
                    warm_rain_sat_adjust(vapor_array(i,j,k), cloud_liq_array(i,j,k), saturation_mix, sat_mix_dtemp,
                                                  enable_condensation, device_cond_factor);

                vapor_array(i,j,k) += -sat_adjust_tendency.vapor_to_cloud_change
                                 +  sat_adjust_tendency.cloud_to_vapor_change;
                cloud_liq_array(i,j,k) +=  sat_adjust_tendency.vapor_to_cloud_change
                                 -  sat_adjust_tendency.cloud_to_vapor_change;

                Real theta_per_temp = pot_temp_array(i,j,k)/abs_temp_array(i,j,k);
                pot_temp_array(i,j,k) += theta_per_temp * device_cond_factor
                    * (sat_adjust_tendency.vapor_to_cloud_change - sat_adjust_tendency.cloud_to_vapor_change);

                vapor_array(i,j,k) = std::max(Real(0), vapor_array(i,j,k));
                cloud_liq_array(i,j,k) = std::max(Real(0), cloud_liq_array(i,j,k));

                total_water_array(i,j,k) = vapor_array(i,j,k) + cloud_liq_array(i,j,k);
            });
        }
    }
}
