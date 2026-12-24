#include "AtmSim_NumConst.H"
#include "AtmSim_MicrophysicsConstants.H"
#include "ATMSIM_MicroModel.H"
#include "ATMSIM_SAMUtils.H"
#include "ATMSIM_HorizontalTiles.H"
#include <cmath>

using namespace amrex;

void
SAM::Sediment_Update (const SolverSettings& sc)
{
    if (sam_precip_disabled(sc.moist_physics_kind)) return;


    Real ref_density = Real(1.29);

    Real gamma_rain3 = atmsim_gamma_fn(Real(4.0)+vel_exp_rain);
    Real gamma_snow3 = atmsim_gamma_fn(Real(4.0)+vel_exp_snow);
    Real gamma_grau3 = atmsim_gamma_fn(Real(4.0)+vel_exp_graupel);

    Real rain_fall_spd = (vel_coef_rain*gamma_rain3/Real(6.0))*std::pow((PI*bulk_dens_rain*intercept_rain),-mix_exp_rain);
    Real snow_fall_spd = (vel_coef_snow*gamma_snow3/Real(6.0))*std::pow((PI*bulk_dens_snow*intercept_snow),-mix_exp_snow);
    Real graup_fall_spd = (vel_coef_graupel*gamma_grau3/Real(6.0))*std::pow((PI*bulk_dens_graupel*intercept_graupel),-mix_exp_graupel);

    Real dtn  = dt;
    Real coef = dtn * m_geom.InvCellSize(2);

    auto domain = m_geom.Domain();
    int zbox_lo = domain.smallEnd(2);
    int zbox_hi = domain.bigEnd(2);

    auto qpr   = mic_field_ptrs[MicSlot::qpr];
    auto qps   = mic_field_ptrs[MicSlot::qps];
    auto qpg   = mic_field_ptrs[MicSlot::qpg];
    auto qp    = mic_field_ptrs[MicSlot::qp];
    auto rho   = mic_field_ptrs[MicSlot::rho];
    auto tabs  = mic_field_ptrs[MicSlot::tabs];
    auto rain_precip_sum = mic_field_ptrs[MicSlot::rain_precip_sum];
    auto snow_precip_sum = mic_field_ptrs[MicSlot::snow_precip_sum];
    auto graupel_precip_sum = mic_field_ptrs[MicSlot::graupel_precip_sum];
    auto total_precip_sum = mic_field_ptrs[MicSlot::total_precip_sum];

    auto ba    = tabs->boxArray();
    auto dm    = tabs->DistributionMap();
    auto ngrow = tabs->nGrowVect();

    MultiFab fz;
    fz.define(convert(ba, IntVect(0,0,1)), dm, 3, ngrow);

    const bool need_z_ghost_fill = settling_needs_z_ghost_fill(ba, zbox_lo, zbox_hi);
    const IntVect ng_vert(0,0,1);
    if (need_z_ghost_fill) {
        tabs->FillBoundary(ng_vert, m_geom.periodicity());
        rho->FillBoundary(ng_vert, m_geom.periodicity());
        qpr->FillBoundary(ng_vert, m_geom.periodicity());
        qps->FillBoundary(ng_vert, m_geom.periodicity());
        qpg->FillBoundary(ng_vert, m_geom.periodicity());
    }

    int num_sed_substeps;
    {
        auto const& ma_density_views  = rho->const_arrays();
        auto const& ma_temp = tabs->const_arrays();
        auto const& ma_rain_q  = qpr->const_arrays();
        auto const& ma_snow_q  = qps->const_arrays();
        auto const& ma_grau_q  = qpg->const_arrays();
        const auto ma_jacobian = (m_jac_det_cc && sc.terrain_mode != TerrainKind::EB)
                         ? m_jac_det_cc->const_arrays() : MultiArray4<const Real>{};
        const Real ref_cell_height = m_geom.CellSize(2);
        GpuTuple<Real> max = ParReduce(TypeList<ReduceOpMax>{},
                                       TypeList<Real>{},
                                       fz, IntVect(0),
                             [=] AMREX_GPU_DEVICE (int box_no, int i, int j, int k) noexcept
                             -> GpuTuple<Real>
                             {
                                 const SAMSpeciesFaceMean face_avg_state =
                                     sam_species_face_mean(ma_density_views[box_no], ma_temp[box_no],
                                                                     ma_rain_q[box_no], ma_snow_q[box_no],
                                                                     ma_grau_q[box_no],
                                                                     i, j, k, zbox_lo, zbox_hi);
                                 const int source_level = sam_donor_level(k, zbox_lo, zbox_hi);
                                 const int landing_level = sam_receiver_level(k, zbox_lo, zbox_hi);
                                 const Real jacobian_size_factor = (ma_jacobian)
                                     ? sam_sizing_jacobian(ma_jacobian[box_no](i,j,source_level),
                                                            ma_jacobian[box_no](i,j,landing_level))
                                     : one;
                                 return { sam_sed_courant(sam_species_max_sed_vel(face_avg_state,
                                                                                               rain_fall_spd, snow_fall_spd, graup_fall_spd,
                                                                                               ref_density),
                                                           dtn, ref_cell_height, jacobian_size_factor) };
                             });
        Real max_cfl_number = get<0>(max);
        ParallelDescriptor::ReduceRealMax(max_cfl_number);
        sam_check_settle_substeps("SAM::Sediment_Update", max_cfl_number);
        num_sed_substeps = sam_substep_count(max_cfl_number);
    }
    AMREX_ALWAYS_ASSERT(num_sed_substeps >= 1);
    coef /= Real(num_sed_substeps);
    dtn  /= Real(num_sed_substeps);

    for (int nsub(0); nsub<num_sed_substeps; ++nsub)
    {
        if (need_z_ghost_fill && nsub > 0) {
            qpr->FillBoundary(ng_vert, m_geom.periodicity());
            qps->FillBoundary(ng_vert, m_geom.periodicity());
            qpg->FillBoundary(ng_vert, m_geom.periodicity());
        }

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(*qp, TileXYOnly()); mfi.isValid(); ++mfi) {
            auto rain_precip_array    = qpr->array(mfi);
            auto snow_precip_array    = qps->array(mfi);
            auto graupel_precip_array    = qpg->array(mfi);
            auto qprec_array     = qp->array(mfi);
            auto density_array    = rho->const_array(mfi);
            auto abs_temp_array   = tabs->const_array(mfi);
            auto vert_precip_flux_arr     = fz.array(mfi);

            auto rain_tally_arr = rain_precip_sum->array(mfi);
            auto snow_tally_array = snow_precip_sum->array(mfi);
            auto graupel_tally_array = graupel_precip_sum->array(mfi);
            auto surface_precip_array = total_precip_sum->array(mfi);
            auto sedimented_mass_arr = m_settling_flux.down->array(mfi);
            const auto precip_inflow_window = (m_sedimentation_inflow) ? m_sedimentation_inflow->const_array(mfi)
                                                     : Array4<const Real>{};
            const int sed_inflow_switch = m_settling_flux.sedim_comp_total();
            const Real inv_dt = one / dt;

            const auto cell_jacobian_arr = (m_jac_det_cc) ? m_jac_det_cc->const_array(mfi) : Array4<const Real>{};

            const auto& tbx = mfi.tilebox();
            const auto& tbz = mfi.tilebox(IntVect(0,0,1),IntVect(0));

            ParallelFor(tbz, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                const SAMSpeciesFaceMean face_avg_state =
                    sam_species_face_mean(density_array, abs_temp_array,
                                                    rain_precip_array, snow_precip_array, graupel_precip_array,
                                                    i, j, k, zbox_lo, zbox_hi);
                const SAMSpeciesFluxes unadjusted_fluxes =
                    sam_species_fluxes_from_mean(face_avg_state,
                                                                rain_fall_spd, snow_fall_spd, graup_fall_spd);
                const SAMSpeciesFluxes adjusted_fluxes =
                    sam_species_fluxes_rescaled(unadjusted_fluxes,
                                                                 ref_density,
                                                                 face_avg_state.density_avg);
                const int source_level = sam_donor_level(k, zbox_lo, zbox_hi);
                const Real jacobian_at_donor = (cell_jacobian_arr) ? cell_jacobian_arr(i,j,source_level) : one;

                vert_precip_flux_arr(i,j,k,0) = sam_cap_species_flux(adjusted_fluxes.rainfall_src,
                                                                    density_array(i,j,source_level),
                                                                    rain_precip_array(i,j,source_level),
                                                                    jacobian_at_donor,
                                                                    coef);
                vert_precip_flux_arr(i,j,k,1) = sam_cap_species_flux(adjusted_fluxes.snowfall_src,
                                                                    density_array(i,j,source_level),
                                                                    snow_precip_array(i,j,source_level),
                                                                    jacobian_at_donor,
                                                                    coef);
                vert_precip_flux_arr(i,j,k,2) = sam_cap_species_flux(adjusted_fluxes.soft_ice,
                                                                    density_array(i,j,source_level),
                                                                    graupel_precip_array(i,j,source_level),
                                                                    jacobian_at_donor,
                                                                    coef);

                if (precip_inflow_window && precip_inflow_window(i,j,k,sed_inflow_switch) > Real(0.5)) {
                    vert_precip_flux_arr(i,j,k,0) = precip_inflow_window(i,j,k,0) * inv_dt;
                    vert_precip_flux_arr(i,j,k,1) = precip_inflow_window(i,j,k,1) * inv_dt;
                    vert_precip_flux_arr(i,j,k,2) = precip_inflow_window(i,j,k,2) * inv_dt;
                }

                sedimented_mass_arr(i,j,k,0) += vert_precip_flux_arr(i,j,k,0) * dtn;
                sedimented_mass_arr(i,j,k,1) += vert_precip_flux_arr(i,j,k,1) * dtn;
                sedimented_mass_arr(i,j,k,2) += vert_precip_flux_arr(i,j,k,2) * dtn;

                if (k == zbox_lo) {
                    const SAMSurfaceTotals surface_tally =
                        sam_surface_totals_from_fluxes(
                            {vert_precip_flux_arr(i,j,k,0), vert_precip_flux_arr(i,j,k,1), vert_precip_flux_arr(i,j,k,2)},
                            dtn);
                    rain_tally_arr(i,j,k)  = rain_tally_arr(i,j,k)  + surface_tally.rainfall_src;
                    snow_tally_array(i,j,k)  = snow_tally_array(i,j,k)  + surface_tally.snowfall_src;
                    graupel_tally_array(i,j,k) = graupel_tally_array(i,j,k) + surface_tally.soft_ice;
                    surface_precip_array(i,j,k) += (vert_precip_flux_arr(i,j,k,0) + vert_precip_flux_arr(i,j,k,1) + vert_precip_flux_arr(i,j,k,2))
                                               * dtn / bulk_dens_rain * Real(1000.0);
                }
            });

            ParallelFor(tbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                Real cell_inv_jacobian = (cell_jacobian_arr) ? one/cell_jacobian_arr(i,j,k) : one;

                const Real dq_rain = sam_sed_tendency(vert_precip_flux_arr(i,j,k+1,0), vert_precip_flux_arr(i,j,k,0),
                                                             density_array(i,j,k), cell_inv_jacobian, coef);
                const Real dq_snow = sam_sed_tendency(vert_precip_flux_arr(i,j,k+1,1), vert_precip_flux_arr(i,j,k,1),
                                                             density_array(i,j,k), cell_inv_jacobian, coef);
                const Real dq_grau = sam_sed_tendency(vert_precip_flux_arr(i,j,k+1,2), vert_precip_flux_arr(i,j,k,2),
                                                             density_array(i,j,k), cell_inv_jacobian, coef);

                rain_precip_array(i,j,k) = std::max(Real(0.0), rain_precip_array(i,j,k) + dq_rain);
                snow_precip_array(i,j,k) = std::max(Real(0.0), snow_precip_array(i,j,k) + dq_snow);
                graupel_precip_array(i,j,k) = std::max(Real(0.0), graupel_precip_array(i,j,k) + dq_grau);
                 qprec_array(i,j,k) = rain_precip_array(i,j,k) + snow_precip_array(i,j,k) + graupel_precip_array(i,j,k);

            });
        }
    }
}
