#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>
#include "ATMSIM_MicroModel.H"
#include "ATMSIM_SAMUtils.H"
#include "ATMSIM_HorizontalTiles.H"
#include <cmath>

using namespace amrex;

void SAM::IceSettle (const SolverSettings& sc) {

    if (sam_ice_disabled(sc.moist_physics_kind))
      return;

    Real dtn  = dt;
    Real coef = dtn * m_geom.InvCellSize(2);

    auto domain = m_geom.Domain();
    int zbox_lo = domain.smallEnd(2);
    int zbox_hi = domain.bigEnd(2);

    auto qcl   = mic_field_ptrs[MicSlot::qcl];
    auto qci   = mic_field_ptrs[MicSlot::qci];
    auto qn    = mic_field_ptrs[MicSlot::qn];
    auto qt    = mic_field_ptrs[MicSlot::qt];
    auto rho   = mic_field_ptrs[MicSlot::rho];
    auto tabs  = mic_field_ptrs[MicSlot::tabs];

    auto total_precip_sum = mic_field_ptrs[MicSlot::total_precip_sum];

    MultiFab fz;
    IntVect  ng = qcl->nGrowVect();
    BoxArray ba = qcl->boxArray();
    DistributionMapping dm = qcl->DistributionMap();
    fz.define(convert(ba, IntVect(0,0,1)), dm, 1, ng);
    fz.setVal(0.);

    const bool need_z_ghost_fill = settling_needs_z_ghost_fill(ba, zbox_lo, zbox_hi);
    const IntVect ng_vert(0,0,1);
    if (need_z_ghost_fill) {
        qci->FillBoundary(ng_vert, m_geom.periodicity());
    }

    int num_sed_substeps;
    {
        auto const& ma_density_views = rho->const_arrays();
        auto const& ma_cloud_ice_views = qci->const_arrays();
        const auto ma_jacobian = (m_jac_det_cc && sc.terrain_mode != TerrainKind::EB)
                         ? m_jac_det_cc->const_arrays() : MultiArray4<const Real>{};
        const Real ref_cell_height = m_geom.CellSize(2);
        GpuTuple<Real> max = ParReduce(TypeList<ReduceOpMax>{},
                                       TypeList<Real>{},
                                       fz, IntVect(0),
                             [=] AMREX_GPU_DEVICE (int box_no, int i, int j, int k) noexcept
                             -> GpuTuple<Real>
                             {
                                 const auto& density_array = ma_density_views[box_no];
                                 const auto& cloud_ice_mixratio_array = ma_cloud_ice_views[box_no];
                                 const Real air_density_lower = (k == zbox_lo) ? density_array(i,j,k) : density_array(i,j,k-1);
                                 const Real air_density_k = (k == zbox_hi + 1) ? density_array(i,j,k-1) : density_array(i,j,k);
                                 const Real ice_face_value_below = (k == zbox_lo) ? cloud_ice_mixratio_array(i,j,k) : cloud_ice_mixratio_array(i,j,k-1);
                                 const Real ice_face_value = (k == zbox_hi + 1) ? cloud_ice_mixratio_array(i,j,k-1) : cloud_ice_mixratio_array(i,j,k);
                                 const SAMInterfaceMean face_avg_state = sam_face_mean(k, zbox_lo, zbox_hi,
                                                                                        air_density_lower, air_density_k,
                                                                                        zero, zero,
                                                                                        ice_face_value_below, ice_face_value,
                                                                                        zero, zero);
                                 const int source_level = sam_donor_level(k, zbox_lo, zbox_hi);
                                 const int landing_level = sam_receiver_level(k, zbox_lo, zbox_hi);
                                 const Real jacobian_size_factor = (ma_jacobian)
                                     ? sam_sizing_jacobian(ma_jacobian[box_no](i,j,source_level),
                                                            ma_jacobian[box_no](i,j,landing_level))
                                     : one;
                                 const Real ice_term_spd = (face_avg_state.cloud_ice_avg > zero)
                                     ? sam_ice_fall_speed(face_avg_state.cloud_ice_avg) : zero;
                                 return { sam_sed_courant(ice_term_spd, dtn, ref_cell_height, jacobian_size_factor) };
                             });
        Real max_cfl_number = get<0>(max);
        ParallelDescriptor::ReduceRealMax(max_cfl_number);
        sam_check_settle_substeps("SAM::IceSettle", max_cfl_number);
        num_sed_substeps = sam_substep_count(max_cfl_number);
    }
    AMREX_ALWAYS_ASSERT(num_sed_substeps >= 1);
    coef /= Real(num_sed_substeps);
    dtn  /= Real(num_sed_substeps);

    for (int nsub(0); nsub<num_sed_substeps; ++nsub) {
        if (need_z_ghost_fill && nsub > 0) {
            qci->FillBoundary(ng_vert, m_geom.periodicity());
        }

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(*qci, TileXYOnly()); mfi.isValid(); ++mfi) {
            auto cloud_ice_mixratio_array   = qci->array(mfi);
            auto cloud_condensate_array    = qn->array(mfi);
            auto total_water_array    = qt->array(mfi);
            auto density_array   = rho->array(mfi);
            auto vert_precip_flux_arr    = fz.array(mfi);
            auto sedimented_mass_arr   = m_settling_flux.down->array(mfi);
            auto surface_precip_array = total_precip_sum->array(mfi);
            const auto precip_inflow_window = (m_sedimentation_inflow) ? m_sedimentation_inflow->const_array(mfi)
                                                     : Array4<const Real>{};
            const int sed_inflow_switch = m_settling_flux.sedim_comp_total();
            const Real inv_dt = one / dt;

            const auto cell_jacobian_arr = (m_jac_det_cc) ? m_jac_det_cc->const_array(mfi) : Array4<const Real>{};

            const auto& tbx  = mfi.tilebox();
            const auto& tbz = mfi.tilebox(IntVect(0,0,1),IntVect(0));

            ParallelFor(tbz, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                const Real air_density_lower = (k == zbox_lo) ? density_array(i,j,k) : density_array(i,j,k-1);
                const Real air_density_k = (k == zbox_hi + 1) ? density_array(i,j,k-1) : density_array(i,j,k);
                const Real ice_face_value_below = (k == zbox_lo) ? cloud_ice_mixratio_array(i,j,k) : cloud_ice_mixratio_array(i,j,k-1);
                const Real ice_face_value = (k == zbox_hi + 1) ? cloud_ice_mixratio_array(i,j,k-1) : cloud_ice_mixratio_array(i,j,k);
                const SAMInterfaceMean face_avg_state = sam_face_mean(k, zbox_lo, zbox_hi,
                                                                       air_density_lower, air_density_k,
                                                                       zero, zero,
                                                                       ice_face_value_below, ice_face_value,
                                                                       zero, zero);
                const Real ice_term_spd = sam_ice_fall_speed(face_avg_state.cloud_ice_avg);
                const int source_level = sam_donor_level(k, zbox_lo, zbox_hi);
                const Real jacobian_at_donor = (cell_jacobian_arr) ? cell_jacobian_arr(i,j,source_level) : one;

                vert_precip_flux_arr(i,j,k) = sam_cap_species_flux(face_avg_state.density_avg * ice_term_spd * face_avg_state.cloud_ice_avg,
                                                                  density_array(i,j,source_level),
                                                                  cloud_ice_mixratio_array(i,j,source_level),
                                                                  jacobian_at_donor,
                                                                  coef);
                if (precip_inflow_window && precip_inflow_window(i,j,k,sed_inflow_switch) > Real(0.5)) {
                    vert_precip_flux_arr(i,j,k) = precip_inflow_window(i,j,k,3) * inv_dt;
                }
                sedimented_mass_arr(i,j,k,3) += vert_precip_flux_arr(i,j,k) * dtn;

                if (k == zbox_lo) {
                    surface_precip_array(i,j,k) += vert_precip_flux_arr(i,j,k) * dtn / bulk_dens_rain * Real(1000.0);
                }
            });

            ParallelFor(tbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                Real cell_inv_jacobian = (cell_jacobian_arr) ? one/cell_jacobian_arr(i,j,k) : one;

                Real dqi  = sam_sed_tendency(vert_precip_flux_arr(i,j,k+1), vert_precip_flux_arr(i,j,k),
                                                       density_array(i,j,k), cell_inv_jacobian, coef);
                dqi = std::max(-cloud_ice_mixratio_array(i,j,k), dqi);

                cloud_ice_mixratio_array(i,j,k) += dqi;
                 cloud_condensate_array(i,j,k) += dqi;
                 total_water_array(i,j,k) += dqi;

            });
        }
    }
}
