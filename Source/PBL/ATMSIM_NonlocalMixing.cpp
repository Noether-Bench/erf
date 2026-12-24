#include <algorithm>
#include <AMReX_Math.H>

#include "AtmSim_SurfaceFluxLayer.H"
#include "AtmSim_DirectionSelector.H"
#include "AtmSim_Diffusion.H"
#include "AtmSim_Constants.H"
#include "ATMSIM_TurbulenceState.H"
#include "ATMSIM_PBLModels.H"
#include "ATMSIM_PBLRibCrossing.H"
#include "ATMSIM_PBLScaleAwareBlending.H"
#include "AtmSim_LengthScaleCellSize.H"
#include "ATMSIM_HorizontalTiles.H"
#include "AtmSim_MoistUtils.H"

#include <cmath>

#include "ATMSIM_WindPark.H"

using namespace amrex;

namespace {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real stability_profile (Real mo_len, Real stab_param, Real unstable_exponent)
{
    return (mo_len > 0)
           ? (1 + 5 * stab_param)
           : std::pow(amrex::max(1 - 16 * stab_param, Real(0.01)), unstable_exponent);
}

}


void
ComputeDiffusivityNonlocalK (const MultiFab& xvel,
                       const MultiFab& yvel,
                       const MultiFab& state_working,
                       MultiFab& mixCoeffMf,
                       const Geometry& geom,
                       const TurbulenceConfig& turbSettings,
                       std::unique_ptr<SurfaceBoundary>& FaceLayers,
                       bool on_fitted_terrain,
                       bool moisture_active,
                       int level,
                       const BCRec* edge_rec_ptr,
                       bool  ,
                       const std::unique_ptr<MultiFab>& z_phys_nd,
                       const std::unique_ptr<MultiFab>& z_surface_node,
                       const std::unique_ptr<MultiFab>& z_phys_center,
                       const MoistureSlots& humid_indices,
                       const MultiFab* heat_rate_mf,
                       const MultiFab* terrain_mask_mf,
                       GpuArray<const MultiFab*, 2> mf_m)
{
    const BuoyancyTempKind bl_strat = turbSettings.pbl_buoyancy_temp_kind;

    int klo = geom.Domain().smallEnd(2);
    int khi = geom.Domain().bigEnd(2);
    const int dom_k_min = klo;
    const int dom_k_max = khi;

    const Real dz     = geom.CellSize(2);
    const Real inv_stretched_dz = geom.InvCellSize(2);
    const auto& dxInv = geom.InvCellSizeArray();
    const auto l_width_arr        = CellSpacingArray(geom);
    const Real l_width_nl   = std::sqrt(l_width_arr[0] * l_width_arr[1]);
    const Real l_width_blend      = l_width_arr[0];
    const bool l_use_nonlocal  = turbSettings.enable_ysu_scale_aware;
    const bool l_nonlocal_entrain = turbSettings.enable_ysu_scale_inversion_mix;
    const Real pbl_blend_extent  = turbSettings.pbl_blend_scale;
    const Real blend_c_limit    = turbSettings.pbl_blend_coeff_cap;
    const bool has_map_factor        = (l_use_nonlocal || (pbl_blend_extent > zero))
                              && (mf_m[0] != nullptr && mf_m[1] != nullptr);

    MultiFab bl_depth_mf(mixCoeffMf.boxArray(), mixCoeffMf.DistributionMap(), 1, 0);
    bl_depth_mf.setVal(0.0);

    const int pblh_ng = (turbSettings.enable_pblh_filter)
                      ? std::max(1, turbSettings.pblh_filter_passes) : 1;

    const auto needs_halo_grow = [&] (const MultiFab* mf) {
        return mf != nullptr && std::min(mf->nGrowVect()[0], mf->nGrowVect()[1]) < pblh_ng;
    };
    const auto expand_sfc = [&] (const MultiFab* mf) -> std::unique_ptr<MultiFab> {
        if (!needs_halo_grow(mf)) { return nullptr; }
        return ExpandGhostHalo(*mf, pblh_ng,
                            [&] (MultiFab& wide) { FaceLayers->fill_plane_edges(level, wide); });
    };
    const std::unique_ptr<MultiFab> ustar_expanded = expand_sfc(FaceLayers->get_u_scale(level));
    const std::unique_ptr<MultiFab> tstar_expanded = expand_sfc(FaceLayers->get_t_scale(level));
    const std::unique_ptr<MultiFab> qstar_expanded = expand_sfc(FaceLayers->get_q_scale(level));
    const std::unique_ptr<MultiFab> mo_len_expanded   = expand_sfc(FaceLayers->get_mo_len(level));
    const std::unique_ptr<MultiFab> roughness_wide     = expand_sfc(FaceLayers->get_rough(level));
    const std::unique_ptr<MultiFab> heat_rate_wide  = (needs_halo_grow(heat_rate_mf))
        ? ExpandGhostHalo(*heat_rate_mf, pblh_ng,
                       [&] (MultiFab& wide) { wide.FillBoundary(geom.periodicity()); })
        : nullptr;
    const MultiFab* ustar_source = (ustar_expanded) ? ustar_expanded.get() : FaceLayers->get_u_scale(level);
    const stability_funcs l_sim_funcs = FaceLayers->stability_functions();
    const MultiFab* tstar_source = (tstar_expanded) ? tstar_expanded.get() : FaceLayers->get_t_scale(level);
    const MultiFab* qstar_source = (qstar_expanded) ? qstar_expanded.get() : FaceLayers->get_q_scale(level);
    const MultiFab* mo_len_src   = (mo_len_expanded)   ? mo_len_expanded.get()   : FaceLayers->get_mo_len(level);
    const MultiFab* roughness_src     = (roughness_wide)     ? roughness_wide.get()     : FaceLayers->get_rough(level);
    const MultiFab* heat_rate_src  = (heat_rate_wide)  ? heat_rate_wide.get()  : heat_rate_mf;

    if (pblh_ng > 1) {
        int ghost_avail = std::min({state_working.nGrowVect()[0], state_working.nGrowVect()[1],
                                 xvel.nGrowVect()[0],    xvel.nGrowVect()[1],
                                 yvel.nGrowVect()[0],    yvel.nGrowVect()[1],
                                 ustar_source->nGrowVect()[0], ustar_source->nGrowVect()[1],
                                 mo_len_src->nGrowVect()[0],   mo_len_src->nGrowVect()[1],
                                 (terrain_mask_mf) ? terrain_mask_mf->nGrowVect()[0] : 1000,
                                 (terrain_mask_mf) ? terrain_mask_mf->nGrowVect()[1] : 1000});
        auto limit_ghosts = [&ghost_avail] (const auto* mf) {
            if (mf) { ghost_avail = std::min({ghost_avail, mf->nGrowVect()[0], mf->nGrowVect()[1]}); }
        };
        limit_ghosts(tstar_source);
        limit_ghosts(qstar_source);
        limit_ghosts(FaceLayers->get_surface_mean(level, 3));
        limit_ghosts(FaceLayers->get_surface_mean(level, 4));
        limit_ghosts(FaceLayers->get_surface_mean(level, 6));
        limit_ghosts(roughness_src);
        limit_ghosts(FaceLayers->get_land_mask(level));
        limit_ghosts(z_phys_nd.get());
        limit_ghosts(z_surface_node.get());
        limit_ghosts(heat_rate_src);
        if (pblh_ng > ghost_avail) {
            amrex::Abort("sim.pblh_filter_passes = " + std::to_string(turbSettings.pblh_filter_passes)
                       + " needs " + std::to_string(pblh_ng) + " halo columns, but the fields the "
                         "BL_HEIGHT passes read carry only " + std::to_string(ghost_avail)
                       + "; reduce sim.pblh_filter_passes to at most " + std::to_string(ghost_avail));
        }
    }

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif

    for (MFIter mfi(mixCoeffMf, TileXYOnly()); mfi.isValid(); ++mfi) {

        const Box& gbx = mfi.growntilebox(IntVect(1,1,0));
        AMREX_ALWAYS_ASSERT( gbx.smallEnd(2) == klo &&
                             gbx.bigEnd(2)   == khi );


        const Box column_region = XyPlaneBox<AxisZ>(gbx, IntVect{0, 0, 0});

        const Box grown_work_box  = (turbSettings.enable_pblh_filter)
                            ? amrex::grow(mfi.tilebox(), IntVect(pblh_ng,pblh_ng,0)) : gbx;
        const Box xy_work_box = XyPlaneBox<AxisZ>(grown_work_box, IntVect{0, 0, 0});
        const Box xy_tile_box = XyPlaneBox<AxisZ>(mfi.tilebox(), IntVect{0, 0, 0});
        FArrayBox bltop_corr_fab(xy_work_box, 1, The_Async_Arena());
        IArrayBox bltop_idx_fab(xy_work_box, 1, The_Async_Arena());
        IArrayBox bltop_idx_zero_fab(xy_work_box, 1, The_Async_Arena());
        FArrayBox cgrad_t_fab(xy_work_box, 1, The_Async_Arena());
        FArrayBox cgrad_q_fab(xy_work_box, 1, The_Async_Arena());
        FArrayBox countergrad_u_fab(xy_work_box, 1, The_Async_Arena());
        FArrayBox countergrad_v_fab(xy_work_box, 1, The_Async_Arena());
        FArrayBox vel_scale_fab(xy_work_box, 1, The_Async_Arena());
        FArrayBox thetav_pert_fab(xy_work_box, 1, The_Async_Arena());
        FArrayBox entrain_fab(xy_work_box, 1, The_Async_Arena());
        IArrayBox cloud_ceiling_fab(xy_work_box, 1, The_Async_Arena());
        FArrayBox conv_vel_cubed_down_fab(xy_work_box, 1, The_Async_Arena());
        FArrayBox sfc_buoy_flux_fab(xy_work_box, 1, The_Async_Arena());
        FArrayBox conv_vel_cubed_fab(xy_work_box, 1, The_Async_Arena());
        FArrayBox stab_param_fab(xy_work_box, 1, The_Async_Arena());
        FArrayBox is_sfc_unstable_fab(xy_work_box, 1, The_Async_Arena());
        FArrayBox nl_factor_theta_fab(column_region, 1, The_Async_Arena());
        FArrayBox nl_factor_q_fab(column_region, 1, The_Async_Arena());
        FArrayBox nl_factor_u_fab(column_region, 1, The_Async_Arena());
        thetav_pert_fab.setVal<RunOn::Device>(zero);
        sfc_buoy_flux_fab.setVal<RunOn::Device>(zero);
        conv_vel_cubed_fab.setVal<RunOn::Device>(zero);
        conv_vel_cubed_down_fab.setVal<RunOn::Device>(zero);
        is_sfc_unstable_fab.setVal<RunOn::Device>(zero);
        nl_factor_theta_fab.setVal<RunOn::Device>(one);
        nl_factor_q_fab.setVal<RunOn::Device>(one);
        nl_factor_u_fab.setVal<RunOn::Device>(one);
        cgrad_t_fab.setVal<RunOn::Device>(zero);
        cgrad_q_fab.setVal<RunOn::Device>(zero);
        countergrad_u_fab.setVal<RunOn::Device>(zero);
        countergrad_v_fab.setVal<RunOn::Device>(zero);
        vel_scale_fab.setVal<RunOn::Device>(zero);
        entrain_fab.setVal<RunOn::Device>(zero);
        bltop_corr_fab.setVal<RunOn::Device>(zero);
        const auto& bltop_corr_arr   = bltop_corr_fab.array();
        const auto& bltop_idx_arr        = bltop_idx_fab.array();
        const auto& bltop_idx_zero_arr   = bltop_idx_zero_fab.array();
        const auto& cgrad_t_arr       = cgrad_t_fab.array();
        const auto& cgrad_q_arr       = cgrad_q_fab.array();
        const auto& countergrad_u_arr       = countergrad_u_fab.array();
        const auto& countergrad_v_arr       = countergrad_v_fab.array();
        const auto& vel_scale_arr       = vel_scale_fab.array();
        const auto& thetav_pert_arr       = thetav_pert_fab.array();
        const auto& entrain_arr        = entrain_fab.array();
        const auto& cloud_ceiling_arr   = cloud_ceiling_fab.array();
        const auto& conv_vel_cubed_down_arr = conv_vel_cubed_down_fab.array();
        const auto& sfc_buoy_flux_arr       = sfc_buoy_flux_fab.array();
        const auto& conv_vel_cubed_arr      = conv_vel_cubed_fab.array();
        const auto& stab_param_arr        = stab_param_fab.array();
        const auto& is_sfc_unstable_arr      = is_sfc_unstable_fab.array();
        const auto& nl_factor_theta_arr       = nl_factor_theta_fab.array();
        const auto& nl_factor_q_arr        = nl_factor_q_fab.array();
        const auto& nl_factor_u_arr        = nl_factor_u_fab.array();
        const Array4<Real const> mf_scale_x = has_map_factor ? mf_m[0]->const_array(mfi) : Array4<Real const>{};
        const Array4<Real const> mf_scale_y = has_map_factor ? mf_m[1]->const_array(mfi) : Array4<Real const>{};
        auto width_phys_at = [=] AMREX_GPU_DEVICE (int i, int j, Real width_nom) noexcept {
            return has_map_factor ? pbl_map_corrected_dx(width_nom, mf_scale_x(i, j, 0), mf_scale_y(i, j, 0)) : width_nom;
        };

        const auto& cell_values = state_working.const_array(mfi);
        const auto& ucomp_fab = xvel.const_array(mfi);
        const auto& vcomp_fab = yvel.const_array(mfi);

        const auto& sfc_ustar_view = ustar_source->const_array(mfi);
        const auto& temp_star_arr = tstar_source->const_array(mfi);
        const auto& moist_star_arr = qstar_source->const_array(mfi);
        const auto& mol_length_arr = mo_len_src->const_array(mfi);
        const auto& temp10_avg_arr  = FaceLayers->get_surface_mean(level, 3)->const_array(mfi);
        const auto& moist10_avg_arr  = FaceLayers->get_surface_mean(level, 4)->const_array(mfi);
        const auto& wind10_avg_arr = FaceLayers->get_surface_mean(level, 6)->const_array(mfi);
        const auto& rough_arr     = roughness_src->const_array(mfi);
        const auto& land_cell_mask_arr = (FaceLayers->get_land_mask(level)) ?
                                FaceLayers->get_land_mask(level)->const_array(mfi) :
                                Array4<int>{};

        const bool ib_aware = turbSettings.pbl_immersed_aware && (terrain_mask_mf != nullptr);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!(ib_aware && on_fitted_terrain),
            "sim.pbl_immersed_aware is not supported with terrain-fitted coordinates");
        const Array4<Real const> ib_solid_arr = ib_aware ? terrain_mask_mf->const_array(mfi) : Array4<Real const>{};
        IArrayBox k_sfc_fab(xy_work_box, 1, The_Async_Arena());
        FArrayBox ib_z_fab(xy_work_box, 1, The_Async_Arena());
        FArrayBox bltop_floor_fab(xy_work_box, 1, The_Async_Arena());
        IArrayBox pbl_no_cross_fab(xy_work_box, 1, The_Async_Arena());
        FArrayBox ustar_eff_fab(xy_work_box, 1, The_Async_Arena()), tstar_eff_fab(xy_work_box, 1, The_Async_Arena());
        FArrayBox qstar_eff_fab(xy_work_box, 1, The_Async_Arena()), mo_len_eff_fab(xy_work_box, 1, The_Async_Arena());
        FArrayBox temp10_eff_fab(xy_work_box, 1, The_Async_Arena()), moist10_eff_fab(xy_work_box, 1, The_Async_Arena());
        FArrayBox wind10_eff_fab(xy_work_box, 1, The_Async_Arena()), roughness_eff_fab(xy_work_box, 1, The_Async_Arena());
        const auto& k_sfc_arr = k_sfc_fab.array();
        const auto& ib_z_arr   = ib_z_fab.array();
        const auto& bltop_floor_arr = bltop_floor_fab.array();
        const auto& pbl_no_cross_arr   = pbl_no_cross_fab.array();
        const auto& ustar_eff_arr = ustar_eff_fab.array();  const auto& tstar_eff_arr = tstar_eff_fab.array();
        const auto& qstar_eff_arr = qstar_eff_fab.array();  const auto& mo_len_eff_arr = mo_len_eff_fab.array();
        const auto& temp10_eff_arr = temp10_eff_fab.array(); const auto& moist10_eff_arr = moist10_eff_fab.array();
        const auto& wind10_eff_arr = wind10_eff_fab.array(); const auto& roughness_eff_arr = roughness_eff_fab.array();
        {
            const Real vert_spacing_ib = geom.CellSize(2);
            const Real rough_ib = turbSettings.pbl_immersed_z0;
            ParallelFor(xy_work_box, [=] AMREX_GPU_DEVICE(int i, int j, int) noexcept
            {
                int ks = klo;
                if (ib_aware) {
                    for (int kk = klo; kk <= khi; ++kk) { if (ib_solid_arr(i, j, kk) >= Real(0.5)) { ks = kk + 1; } }
                    if (ks > khi) { ks = khi; }
                }
                k_sfc_arr(i, j, 0) = ks;
                ib_z_arr(i, j, 0)   = (ks - klo) * vert_spacing_ib;
                if (ks > klo) {
                    const Real u_at_ks = half_value * (ucomp_fab(i, j, ks) + ucomp_fab(i + 1, j, ks));
                    const Real v_at_ks = half_value * (vcomp_fab(i, j, ks) + vcomp_fab(i, j + 1, ks));
                    const Real wspd_at_ks = std::sqrt(u_at_ks * u_at_ks + v_at_ks * v_at_ks);
                    ustar_eff_arr(i, j, 0)   = amrex::max(VON_KARMAN * wspd_at_ks / std::log(half_value * vert_spacing_ib / rough_ib), Real(1.0e-3));
                    tstar_eff_arr(i, j, 0)   = Real(0);
                    qstar_eff_arr(i, j, 0)   = Real(0);
                    mo_len_eff_arr(i, j, 0)   = immersed_neutral_mo_len;
                    temp10_eff_arr(i, j, 0)  = cell_values(i, j, ks, RhoPotTemp_comp) / cell_values(i, j, ks, ConsDensity_comp);
                    moist10_eff_arr(i, j, 0)  = (moisture_active && humid_indices.qv >= 0)
                                          ? cell_values(i, j, ks, humid_indices.qv) / cell_values(i, j, ks, ConsDensity_comp) : Real(0);
                    wind10_eff_arr(i, j, 0) = wspd_at_ks;
                    roughness_eff_arr(i, j, 0)   = rough_ib;
                } else {
                    ustar_eff_arr(i, j, 0)   = sfc_ustar_view(i, j, 0);
                    tstar_eff_arr(i, j, 0)   = temp_star_arr(i, j, 0);
                    qstar_eff_arr(i, j, 0)   = moist_star_arr(i, j, 0);
                    mo_len_eff_arr(i, j, 0)   = mol_length_arr(i, j, 0);
                    temp10_eff_arr(i, j, 0)  = temp10_avg_arr(i, j, 0);
                    moist10_eff_arr(i, j, 0)  = moist10_avg_arr(i, j, 0);
                    wind10_eff_arr(i, j, 0) = wind10_avg_arr(i, j, 0);
                    roughness_eff_arr(i, j, 0)   = rough_arr(i, j, 0);
                }
            });
        }
        const Array4<Real const> z_node_arr = z_phys_nd->array(mfi);
        const Array4<Real const> surface_height_arr = z_surface_node->const_array(mfi);
        const PBLRecipSpacing_T boundary_layer_dz_inv{z_phys_center->const_array(mfi)};
        const Array4<Real const> heat_rate_arr = (heat_rate_src != nullptr)
                                             ? heat_rate_src->const_array(mfi)
                                             : Array4<Real const>{};
        const bool have_heat_tendency = (heat_rate_mf != nullptr);


        FArrayBox richardson_base_fab(grown_work_box, 1, The_Async_Arena());
        FArrayBox richardson_pert_fab(grown_work_box, 1, The_Async_Arena());
        const auto& richardson_base_arr  = richardson_base_fab.array();
        const auto& richardson_pert_arr = richardson_pert_fab.array();

        BL_PROFILE_VAR("YSU_Rib_Precompute", prof_rib_prep);
        ParallelFor(grown_work_box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            const int  surf_k = k_sfc_arr(i, j, 0);
            const Real zib  = ib_z_arr(i, j, 0);
          const amrex::Real temp_layer   = temp10_eff_arr(i, j, 0);
          const amrex::Real qvap_weight    = moisture_active ? moist10_eff_arr(i, j, 0) : zero;
          const amrex::Real tvirt_layer = temp_layer * (one + virtual_temp_coef * qvap_weight);
          const amrex::Real t_enhanced     = tvirt_layer + thetav_pert_arr(i,j,0);
          const amrex::Real z_sfc_val     = zib;
          const amrex::Real k_frac      = (on_fitted_terrain)
                                      ? Compute_AGL_AtCellCenter(i,j,k,surface_height_arr,z_node_arr)
                                      : (k + half_value) * dz;
          const amrex::Real z_rel_val      = amrex::max(k_frac - z_sfc_val, amrex::Real(1.0e-4));
          const amrex::Real theta_virtual   = CellVirtualTheta(i,j,k,cell_values,humid_indices);
          const amrex::Real thetav_sfc = CellVirtualTheta(i,j,surf_k,cell_values,humid_indices);
          const amrex::Real wspd2_raw   = fourth * ((ucomp_fab(i,j,k)+ucomp_fab(i+1,j,k))*(ucomp_fab(i,j,k)+ucomp_fab(i+1,j,k))
                                      + (vcomp_fab(i,j,k)+vcomp_fab(i,j+1,k))*(vcomp_fab(i,j,k)+vcomp_fab(i,j+1,k)));
          const amrex::Real ws2       = (turbSettings.enable_bulk_shear_correction)
                                      ? (wspd2_raw + turbSettings.bulk_shear_coeff * ustar_eff_arr(i,j,0) * ustar_eff_arr(i,j,0))
                                      : amrex::max(wspd2_raw, amrex::Real(1.0));
          richardson_base_arr(i,j,k)  = GRAVITY_ACCEL * z_rel_val * (theta_virtual - tvirt_layer) / (ws2 * thetav_sfc);
          richardson_pert_arr(i,j,k) = GRAVITY_ACCEL * z_rel_val * (theta_virtual - t_enhanced)     / (ws2 * thetav_sfc);
        });
        BL_PROFILE_VAR_STOP(prof_rib_prep);

        BL_PROFILE_VAR("YSU_SurfFlux_Precompute", prof_sfc_flux_prep);
        ParallelFor(xy_work_box, [=, zero_dev=zero] AMREX_GPU_DEVICE(int i, int j, int) noexcept
        {
            const int  surf_k = k_sfc_arr(i, j, 0);
            const Real rho_sfc_cell  = cell_values(i, j, surf_k, ConsDensity_comp);
            const Real temp_layer  = temp10_eff_arr(i, j, 0);

            const Real dens_sfc = rho_sfc_cell;

            constexpr Real ep1 = amrex::Real(0.608);
            constexpr Real spec_heat_air = amrex::Real(1004.0);

            const Real ustar  = ustar_eff_arr(i, j, 0);
            const Real temp_star  = tstar_eff_arr(i, j, 0);
            const Real moist_star  = moisture_active ? qstar_eff_arr(i, j, 0) : zero;
            const Real hfx    = -dens_sfc * spec_heat_air * ustar * temp_star;
            const Real qfx    = -dens_sfc * ustar * moist_star;
            const Real surf_flux_val  = hfx / (dens_sfc * spec_heat_air) + qfx / dens_sfc * ep1 * temp_layer;
            sfc_buoy_flux_arr(i, j, 0) = surf_flux_val;

            const Real sfc_buoy_flux_roundoff = Real(64.0) * machine_epsilon * ustar * temp_layer;
            const bool is_sfc_unstable = (surf_flux_val >= -sfc_buoy_flux_roundoff);
            is_sfc_unstable_arr(i, j, 0) = is_sfc_unstable ? one : zero;

            const Real grav_over_theta = GRAVITY_ACCEL / temp_layer;

            const Real pbl_height_guess = amrex::Real(500.0);
            const Real buoy_flux_pos   = amrex::max(surf_flux_val, zero_dev);
            const Real conv_vel_cubed = grav_over_theta * buoy_flux_pos * pbl_height_guess;
            conv_vel_cubed_arr(i, j, 0) = conv_vel_cubed;

            constexpr Real wscale_coef = amrex::Real(8.0);
            const Real ustar_cubed   = ustar * ustar * ustar;
            Real vel_scale = std::cbrt(ustar_cubed + wscale_coef * VON_KARMAN * conv_vel_cubed * amrex::Real(0.5));
            vel_scale = amrex::min(vel_scale, ustar * amrex::Real(16.0));
            vel_scale = amrex::max(vel_scale, ustar / amrex::Real(5.0));
            vel_scale_arr(i, j, 0) = vel_scale;

            Real mo_len_val = mo_len_eff_arr(i, j, 0);
            if (std::abs(mo_len_val) < amrex::Real(1.0e-10)) {
                mo_len_val = (mo_len_val >= zero) ? amrex::Real(1.0e-10) : amrex::Real(-1.0e-10);
            }
            const Real zl1 = (on_fitted_terrain)
                           ? Compute_AGL_AtCellCenter(i, j, surf_k, surface_height_arr, z_node_arr)
                           : (surf_k + half_value) * dz;
            Real stab_param = zl1 / mo_len_val;
            stab_param = amrex::max(stab_param, amrex::Real(-100.0));
            if (is_sfc_unstable) {
                stab_param = amrex::min(stab_param, amrex::Real(-1.0e-8));
            } else {
                stab_param = amrex::max(stab_param, amrex::Real(1.0e-8));
            }
            stab_param_arr(i, j, 0) = stab_param;
        });
        BL_PROFILE_VAR_STOP(prof_sfc_flux_prep);


        BL_PROFILE_VAR("YSU_PBLH_Passes", prof_pbl_height);
        ParallelFor(xy_work_box, [=] AMREX_GPU_DEVICE(int i, int j, int) noexcept
        {
            const int  surf_k = k_sfc_arr(i, j, 0);
            Real RichCrit;
            {
                bool is_land_point = (!land_cell_mask_arr) || (land_cell_mask_arr(i, j, 0) == 1);
                if (is_land_point) {
                    RichCrit = turbSettings.pbl_ysu_land_critical_richardson;
                } else {
                    const Real z0 = roughness_eff_arr(i, j, 0);
                    const Real wind_layer = wind10_eff_arr(i, j, 0);
                    const Real coriolis_ratio = wind_layer / (turbSettings.pbl_ysu_inertial_freq * amrex::max(z0, Real(1.0e-4)));
                    RichCrit = amrex::min(Real(0.16) * std::pow(Real(1.0e-7) * coriolis_ratio, -Real(0.18)), Real(0.3));
                }
            }

            int k_bltop = surf_k;
            Real Rib = richardson_base_arr(i,j,surf_k);
            bool crit_reached = (Rib >= RichCrit);

            for (int kk = surf_k+1; !crit_reached && kk <= khi; ++kk) {
                if (richardson_base_arr(i,j,kk) >= RichCrit) {
                    k_bltop = kk;
                    crit_reached = true;
                    break;
                }
                k_bltop = kk;
            }
            bltop_idx_arr(i, j, 0) = k_bltop;
        });
        BL_PROFILE_VAR_STOP(prof_pbl_height);



        const Real cgrad_coef = turbSettings.pbl_mrf_stab_const;
        const Real sf = turbSettings.pbl_mrf_scale_factor;
        constexpr Real CGRAD_T_MAX = Real(3.0);
        constexpr Real CGRAD_Q_MAX = Real(2.e-3);
        const bool enable_ysu_nonlocal_flux = turbSettings.enable_ysu_nonlocal_flux;
        const bool enable_pbl_unbounded_vpert = turbSettings.enable_mrf_unclamped_perturb;
        ParallelFor(xy_work_box, [=] AMREX_GPU_DEVICE(int i, int j, int) noexcept
        {
            const int  surf_k = k_sfc_arr(i, j, 0);
            const Real zib  = ib_z_arr(i, j, 0);
            Real RichCrit;
            {
                bool is_land_point = (!land_cell_mask_arr) || (land_cell_mask_arr(i, j, 0) == 1);
                if (is_land_point) {
                    RichCrit = turbSettings.pbl_ysu_land_critical_richardson;
                } else {
                    const Real z0 = roughness_eff_arr(i, j, 0);
                    const Real wind_layer = wind10_eff_arr(i, j, 0);
                    const Real coriolis_ratio = wind_layer / (turbSettings.pbl_ysu_inertial_freq * amrex::max(z0, Real(1.0e-4)));
                    RichCrit = amrex::min(Real(0.16) * std::pow(Real(1.0e-7) * coriolis_ratio, -Real(0.18)), Real(0.3));
                }
            }


            const Real zl1 = (on_fitted_terrain)
                           ? Compute_AGL_AtCellCenter(i, j, surf_k, surface_height_arr, z_node_arr)
                           : zib + half_value * dz;
            const Real dz1 = (on_fitted_terrain)
                           ? Evaluate_Metric_zeta_AtCellCenter(i, j, surf_k, dxInv, z_node_arr) / inv_stretched_dz
                           : dz;
            const Real z_max = (on_fitted_terrain)
                             ? Compute_AGL_AtCellCenter(i, j, khi, surface_height_arr, z_node_arr)
                             : (khi + half_value) * dz;
            const Real bltop_max = Real(0.9) * z_max;
            const Real bltop_min = bltop_floor(zl1, dz1);

            auto richardson_at = [=] (int kk) { return richardson_pert_arr(i,j,kk); };
            auto height_at   = [=] (int kk) {
                return (on_fitted_terrain) ? Compute_AGL_AtCellCenter(i,j,kk,surface_height_arr,z_node_arr)
                                                   : (kk + half_value) * dz;
            };
            const CrossingResult pbl = scan_threshold_crossing(surf_k, khi, RichCrit, richardson_at, height_at, bltop_min, bltop_max);
            bltop_corr_arr(i, j, 0) = pbl.bl_height;
            bltop_idx_arr(i, j, 0) = pbl.k_bltop;

            cgrad_t_arr(i, j, 0) = zero;
            cgrad_q_arr(i, j, 0) = zero;
            vel_scale_arr(i, j, 0) = zero;

        });

        const bool enable_ysu_saturation_clamp = turbSettings.enable_ysu_saturation_clamp;
        const bool enable_ysu_rad_tend_clamp = turbSettings.enable_ysu_rad_tend_clamp;
        const amrex::Real ysu_rad_tend_bound = turbSettings.ysu_rad_tend_bound;

        const bool enable_ysu_downward_mix = turbSettings.enable_ysu_downward_mix;
        const amrex::Real ysu_cloud_water_thresh = turbSettings.ysu_cloud_water_thresh;

        if (enable_ysu_downward_mix && moisture_active) {
            ParallelFor(xy_work_box, [=] AMREX_GPU_DEVICE(int i, int j, int) noexcept
            {
                const int  surf_k = k_sfc_arr(i, j, 0);
                cloud_ceiling_arr(i, j, 0) = -1;

                int k_bltop = bltop_idx_arr(i, j, 0);
                for (int kk = k_bltop - 1; kk >= surf_k; --kk) {
                    amrex::Real cldwat_kk = zero, icewat_kk = zero;
                    if (humid_indices.qc >= 0)
                        cldwat_kk = cell_values(i, j, kk, humid_indices.qc) / cell_values(i, j, kk, ConsDensity_comp);
                    if (humid_indices.qi >= 0)
                        icewat_kk = cell_values(i, j, kk, humid_indices.qi) / cell_values(i, j, kk, ConsDensity_comp);

                    if (cldwat_kk + icewat_kk > ysu_cloud_water_thresh) {
                        cloud_ceiling_arr(i, j, 0) = kk;
                        break;
                    }
                }
            });
        } else {
            ParallelFor(xy_work_box, [=] AMREX_GPU_DEVICE(int i, int j, int) noexcept
            {
                cloud_ceiling_arr(i, j, 0) = -1;
            });
        }

        const SaturationFormula saturation_formula = SolverSettings::saturation_scheme;
        ParallelFor(xy_work_box, [=, zero_dev=zero, one_dev=one, gravity_accel_d=GRAVITY_ACCEL] AMREX_GPU_DEVICE(int i, int j, int) noexcept
        {
            const int  surf_k = k_sfc_arr(i, j, 0);
            const Real temp_layer  = temp10_eff_arr(i, j, 0);
            Real mo_len_val = mo_len_eff_arr(i, j, 0);
            if (std::abs(mo_len_val) < amrex::Real(1.0e-10)) {
                mo_len_val = (mo_len_val >= zero) ? amrex::Real(1.0e-10) : amrex::Real(-1.0e-10);
            }

            const Real HOL = sf * bltop_corr_arr(i, j, 0) / mo_len_val;
            const Real STAB_bounded = amrex::max(amrex::min(HOL, Real(100.0)), Real(-100.0));
            const Real quarter_exp = Real(1.0) / Real(4.0);
            const Real phi_mom = stability_profile(mo_len_val, STAB_bounded, -quarter_exp);
            const Real phi_mom_safe = amrex::max(phi_mom, Real(0.01));

            Real vel_scale = ustar_eff_arr(i, j, 0) / phi_mom_safe;
            vel_scale = amrex::max(vel_scale, ustar_eff_arr(i, j, 0) / Real(5.0));
            vel_scale = amrex::min(vel_scale, Real(16.0) * ustar_eff_arr(i, j, 0));

            amrex::Real conv_vel_cubed_down = zero;
            if (enable_ysu_downward_mix && cloud_ceiling_arr(i, j, 0) >= surf_k) {
                int k_cloud_ceiling = cloud_ceiling_arr(i, j, 0);

                amrex::Real RAD_HEAT = zero;
                if (have_heat_tendency) {
                    for (int kk = surf_k; kk <= k_cloud_ceiling; ++kk) {
                        amrex::Real ldz = (on_fitted_terrain)
                                        ? (z_node_arr(i, j, kk+1) - z_node_arr(i, j, kk))
                                        : dz;
                        RAD_HEAT += -heat_rate_arr(i, j, kk, 1) * ldz;
                    }
                }

                amrex::Real RAD_HEAT_raw = RAD_HEAT;
                amrex::Real RAD_HEAT_limited = RAD_HEAT;

                if (enable_ysu_rad_tend_clamp && have_heat_tendency) {
                    if (!amrex::Math::isfinite(RAD_HEAT_raw)) {
                        RAD_HEAT_limited = zero;
                    } else {
                        const amrex::Real limit_mag = ysu_rad_tend_bound;
                        RAD_HEAT_limited = amrex::min(RAD_HEAT_raw,  limit_mag);
                        RAD_HEAT_limited = amrex::max(RAD_HEAT_limited, -limit_mag);
                    }
                    RAD_HEAT = RAD_HEAT_limited;
                }

                const amrex::Real temp_ceiling = cell_values(i, j, k_cloud_ceiling, RhoPotTemp_comp)
                                          / cell_values(i, j, k_cloud_ceiling, ConsDensity_comp);
                const amrex::Real dens_top  = cell_values(i, j, k_cloud_ceiling, ConsDensity_comp);
                conv_vel_cubed_down = amrex::max(gravity_accel_d / temp_ceiling * RAD_HEAT
                                        / (dens_top * amrex::Real(1004.0))
                                        * bltop_corr_arr(i, j, 0), zero_dev);
            }
            conv_vel_cubed_down_arr(i, j, 0) = conv_vel_cubed_down;

            const Real buoy_flux_pos_corr = amrex::max(sfc_buoy_flux_arr(i, j, 0), zero_dev);
            const Real temp_dry = temp10_eff_arr(i, j, 0);
            const Real conv_vel_cubed_corr = (GRAVITY_ACCEL / temp_dry) * buoy_flux_pos_corr * bltop_corr_arr(i, j, 0);
            conv_vel_cubed_arr(i, j, 0) = conv_vel_cubed_corr;

            const Real ustar_cubed = ustar_eff_arr(i, j, 0) * ustar_eff_arr(i, j, 0) * ustar_eff_arr(i, j, 0);
            Real vel_scale_corr = std::cbrt(ustar_cubed + amrex::Real(8.0) * VON_KARMAN * conv_vel_cubed_corr * amrex::Real(0.5));
            vel_scale_corr = amrex::min(vel_scale_corr, ustar_eff_arr(i, j, 0) * amrex::Real(16.0));
            vel_scale_corr = amrex::max(vel_scale_corr, ustar_eff_arr(i, j, 0) / amrex::Real(5.0));
            vel_scale_arr(i, j, 0) = vel_scale_corr;

            bool UNSTABLE_SFC = (is_sfc_unstable_arr(i, j, 0) > zero);
            const Real rho_sfc_cell = cell_values(i, j, surf_k, ConsDensity_comp);
            const Real sens_flux_col = -rho_sfc_cell * amrex::Real(1004.0) * ustar_eff_arr(i, j, 0) * tstar_eff_arr(i, j, 0);
            const Real countergrad_factor = cgrad_coef / (rho_sfc_cell * vel_scale_corr);
            const Real CGRAD_T = (UNSTABLE_SFC && enable_ysu_nonlocal_flux)
                             ? amrex::min(countergrad_factor * sens_flux_col / amrex::Real(1004.0), CGRAD_T_MAX)
                             : zero;

            const Real moist_flux_col  = -rho_sfc_cell * ustar_eff_arr(i, j, 0) * qstar_eff_arr(i, j, 0);
            const Real countergrad_q_raw = (UNSTABLE_SFC && moisture_active && enable_ysu_nonlocal_flux)
                                  ? countergrad_factor * moist_flux_col
                                  : zero;
            Real CGRAD_Q = amrex::min(amrex::max(countergrad_q_raw, zero_dev), CGRAD_Q_MAX);

            if (land_cell_mask_arr && UNSTABLE_SFC && moisture_active && enable_ysu_nonlocal_flux) {
                bool on_land = (land_cell_mask_arr(i,j,0) == 1);
                if (!on_land) CGRAD_Q = zero;
            }

            if (enable_ysu_saturation_clamp && humid_indices.qv >= 0 && UNSTABLE_SFC && moisture_active && enable_ysu_nonlocal_flux) {
                Real qv_sfc_lev = cell_values(i, j, surf_k, humid_indices.qv) / cell_values(i, j, surf_k, ConsDensity_comp);
                Real T_sfc_lev = getTempFromRhoRhoTheta(cell_values(i, j, surf_k, ConsDensity_comp),
                                              cell_values(i, j, surf_k, RhoPotTemp_comp),
                                              qv_sfc_lev);
                Real p_sfc_lev = getPressureFromRhoTheta(cell_values(i, j, surf_k, RhoPotTemp_comp), qv_sfc_lev) * Real(0.01);
                Real qsat_sfc_lev = zero;
                atmsim_satq_water(T_sfc_lev, p_sfc_lev, qsat_sfc_lev, saturation_formula);
                Real rh_sfc_lev = (qsat_sfc_lev > Real(1.0e-10)) ? (qv_sfc_lev / qsat_sfc_lev) : zero;
                if (rh_sfc_lev > Real(0.95)) {
                    Real rh_damp = amrex::max(zero_dev, (one - rh_sfc_lev) / Real(0.05));
                    CGRAD_Q *= rh_damp;
                }
            }
            if (bltop_idx_arr(i, j, 0) <= surf_k + 1) {
                cgrad_t_arr(i, j, 0) = zero;
                cgrad_q_arr(i, j, 0) = zero;
                countergrad_u_arr(i, j, 0) = zero;
                countergrad_v_arr(i, j, 0) = zero;
                thetav_pert_arr(i, j, 0) = zero;
            } else {
                const Real bl_height = bltop_corr_arr(i, j, 0);
                cgrad_t_arr(i, j, 0) = (enable_ysu_nonlocal_flux) ? CGRAD_T / bl_height : zero;
                cgrad_q_arr(i, j, 0) = zero;

                countergrad_u_arr(i, j, 0) = zero;
                countergrad_v_arr(i, j, 0) = zero;
                if (UNSTABLE_SFC && enable_ysu_nonlocal_flux) {
                    const Real wind_sfc = wind10_eff_arr(i, j, 0);
                    const Real ustar    = ustar_eff_arr(i, j, 0);
                               vel_scale   = vel_scale_arr(i, j, 0);
                    const Real conv_vel_cubed   = conv_vel_cubed_arr(i, j, 0);

                    const Real vel_scale4 = amrex::max(vel_scale * vel_scale * vel_scale * vel_scale,
                                                    amrex::Real(1.0e-10));
                    const Real countergrad_mom = amrex::Real(-15.9) * ustar * ustar
                                      / amrex::max(wind_sfc, amrex::Real(1.0e-4))
                                      * conv_vel_cubed / vel_scale4;

                    const Real u_at_ksrf = half_value * (ucomp_fab(i, j, surf_k) + ucomp_fab(i+1, j, surf_k));
                    const Real v_at_ksrf = half_value * (vcomp_fab(i, j, surf_k) + vcomp_fab(i, j+1, surf_k));
                    countergrad_u_arr(i, j, 0) = countergrad_mom * u_at_ksrf / bl_height;
                    countergrad_v_arr(i, j, 0) = countergrad_mom * v_at_ksrf / bl_height;
                }

                if (enable_ysu_nonlocal_flux) {
                    const Real z_first_col = (on_fitted_terrain)
                                       ? Compute_AGL_AtCellCenter(i, j, surf_k, surface_height_arr, z_node_arr)
                                       : (surf_k + half_value) * dz;
                    constexpr Real sfc_frac_h = amrex::Real(0.1);
                    const Real height_limiter = amrex::min(z_first_col / (sfc_frac_h * bl_height), one_dev);

                    const Real THETAV_PERT_raw = CGRAD_T + amrex::Real(0.61) * temp_layer * CGRAD_Q;
                    const Real THETAV_PERT_capped = enable_pbl_unbounded_vpert
                                            ? THETAV_PERT_raw
                                            : amrex::min(THETAV_PERT_raw, CGRAD_T_MAX);
                    thetav_pert_arr(i, j, 0) = amrex::max(THETAV_PERT_capped, zero_dev) * height_limiter;
                } else {
                    thetav_pert_arr(i, j, 0) = zero;
                }
            }

        });

        BL_PROFILE_VAR("YSU_Rib_Recompute", prof_rib_redo);
        ParallelFor(grown_work_box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            const int  surf_k = k_sfc_arr(i, j, 0);
            const Real zib  = ib_z_arr(i, j, 0);
          const amrex::Real temp_layer   = temp10_eff_arr(i, j, 0);
          const amrex::Real qvap_weight    = moisture_active ? moist10_eff_arr(i, j, 0) : zero;
          const amrex::Real tvirt_layer = temp_layer * (one + virtual_temp_coef * qvap_weight);
          const amrex::Real t_enhanced     = tvirt_layer + thetav_pert_arr(i,j,0);
          const amrex::Real z_sfc_val     = zib;
          const amrex::Real k_frac      = (on_fitted_terrain)
                                      ? Compute_AGL_AtCellCenter(i,j,k,surface_height_arr,z_node_arr)
                                      : (k + half_value) * dz;
          const amrex::Real z_rel_val      = amrex::max(k_frac - z_sfc_val, amrex::Real(1.0e-4));
          const amrex::Real theta_virtual   = CellVirtualTheta(i,j,k,cell_values,humid_indices);
          const amrex::Real thetav_sfc = CellVirtualTheta(i,j,surf_k,cell_values,humid_indices);
          const amrex::Real wspd2_raw   = fourth * ((ucomp_fab(i,j,k)+ucomp_fab(i+1,j,k))*(ucomp_fab(i,j,k)+ucomp_fab(i+1,j,k))
                                      + (vcomp_fab(i,j,k)+vcomp_fab(i,j+1,k))*(vcomp_fab(i,j,k)+vcomp_fab(i,j+1,k)));
          const amrex::Real ws2       = (turbSettings.enable_bulk_shear_correction)
                                      ? (wspd2_raw + turbSettings.bulk_shear_coeff * ustar_eff_arr(i,j,0) * ustar_eff_arr(i,j,0))
                                      : amrex::max(wspd2_raw, amrex::Real(1.0));
          richardson_pert_arr(i,j,k) = GRAVITY_ACCEL * z_rel_val * (theta_virtual - t_enhanced) / (ws2 * thetav_sfc);
        });
        BL_PROFILE_VAR_STOP(prof_rib_redo);

        ParallelFor(xy_work_box, [=] AMREX_GPU_DEVICE(int i, int j, int) noexcept
        {
            const int  surf_k = k_sfc_arr(i, j, 0);
            const Real zib  = ib_z_arr(i, j, 0);
            Real RichCrit;
            {
                bool is_land_point = (!land_cell_mask_arr) || (land_cell_mask_arr(i, j, 0) == 1);
                if (is_land_point) {
                    RichCrit = turbSettings.pbl_ysu_land_critical_richardson;
                } else {
                    const Real z0 = roughness_eff_arr(i, j, 0);
                    const Real wind_layer = wind10_eff_arr(i, j, 0);
                    const Real coriolis_ratio = wind_layer / (turbSettings.pbl_ysu_inertial_freq * amrex::max(z0, Real(1.0e-4)));
                    RichCrit = amrex::min(Real(0.16) * std::pow(Real(1.0e-7) * coriolis_ratio, -Real(0.18)), Real(0.3));
                }
            }

            const Real zl1 = (on_fitted_terrain)
                           ? Compute_AGL_AtCellCenter(i, j, surf_k, surface_height_arr, z_node_arr)
                           : zib + half_value * dz;
            const Real dz1 = (on_fitted_terrain)
                           ? Evaluate_Metric_zeta_AtCellCenter(i, j, surf_k, dxInv, z_node_arr) / inv_stretched_dz
                           : dz;
            const Real z_max = (on_fitted_terrain)
                             ? Compute_AGL_AtCellCenter(i, j, khi, surface_height_arr, z_node_arr)
                             : (khi + half_value) * dz;
            const Real bltop_max = Real(0.9) * z_max;
            const Real bltop_min = bltop_floor(zl1, dz1);
            bltop_floor_arr(i, j, 0) = bltop_min;

            auto richardson_at = [=] (int kk) { return richardson_pert_arr(i,j,kk); };
            auto height_at   = [=] (int kk) {
                return (on_fitted_terrain) ? Compute_AGL_AtCellCenter(i,j,kk,surface_height_arr,z_node_arr)
                                                   : (kk + half_value) * dz;
            };
            const CrossingResult pbl = scan_threshold_crossing(surf_k, khi, RichCrit, richardson_at, height_at, bltop_min, bltop_max);
            bltop_corr_arr(i, j, 0) = pbl.bl_height;
            bltop_idx_arr(i, j, 0) = pbl.k_bltop;
            pbl_no_cross_arr(i, j, 0) = pbl.crossed ? 0 : 1;
        });

        if (turbSettings.enable_pblh_filter) {
        SmoothBlTopField(bltop_corr_fab, xy_tile_box,
                         turbSettings.pblh_filter_weight,
                         turbSettings.pblh_filter_passes,
                         geom.Domain(), geom.periodicity());
        ParallelFor(xy_work_box, [=] AMREX_GPU_DEVICE(int i, int j, int) noexcept {
            bltop_corr_arr(i, j, 0) = amrex::max(bltop_corr_arr(i, j, 0), bltop_floor_arr(i, j, 0));
        });
        }

        if (l_use_nonlocal) {
            ParallelFor(column_region, [=, zero_dev=zero] AMREX_GPU_DEVICE(int i, int j, int) noexcept {
                if (is_sfc_unstable_arr(i, j, 0) <= zero_dev) {
                    return;
                }
                const Real width_nl      = width_phys_at(i, j, l_width_nl);
                const Real pbl_height_agl   = amrex::max(bltop_corr_arr(i, j, 0) - ib_z_arr(i, j, 0), amrex::Real(10.0));
                const Real buoy_flux_pos_sfc   = amrex::max(sfc_buoy_flux_arr(i, j, 0), zero_dev);
                const Real temp_sfc_dry  = temp10_eff_arr(i, j, 0);
                const Real conv_vel_cubed_sfc = (GRAVITY_ACCEL / temp_sfc_dry) * buoy_flux_pos_sfc * pbl_height_agl;
                const Real conv_vel_sfc  = (conv_vel_cubed_sfc > zero_dev) ? std::cbrt(conv_vel_cubed_sfc) : zero_dev;
                const Real len_coef       = scale_mix_coeff(ustar_eff_arr(i, j, 0), conv_vel_sfc);
                const Real nonlocal_len      = len_coef * pbl_height_agl;
                const Real nl_factor_theta     = scale_nonlocal_theta_wt(width_nl, nonlocal_len);
                const Real nl_factor_q      = scale_moisture_wt(width_nl, nonlocal_len);
                const Real nl_factor_u      = scale_momentum_wt(width_nl, nonlocal_len);
                nl_factor_theta_arr(i, j, 0)    = nl_factor_theta;
                nl_factor_q_arr(i, j, 0)     = nl_factor_q;
                nl_factor_u_arr(i, j, 0)     = nl_factor_u;
                cgrad_t_arr(i, j, 0)   *= nl_factor_theta;
                cgrad_q_arr(i, j, 0)   *= nl_factor_q;
                countergrad_u_arr(i, j, 0)   *= nl_factor_u;
                countergrad_v_arr(i, j, 0)   *= nl_factor_u;
            });
        }

        {
            auto bltop_out = bl_depth_mf.array(mfi);
            const Box& tbx = mfi.tilebox();
            ParallelFor(tbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                bltop_out(i, j, k) = bltop_corr_arr(i, j, 0);
            });
        }
        if (enable_ysu_downward_mix && moisture_active) {
            ParallelFor(column_region, [=] AMREX_GPU_DEVICE(int i, int j, int) noexcept
            {
                const int  surf_k = k_sfc_arr(i, j, 0);
                const Real zib  = ib_z_arr(i, j, 0);
                const int kpbl_prior = bltop_idx_arr(i,j,0);
                bool pbl_top_pending = false;

                const Real liqpot_surf = GetLiquidWaterPotTemp(i, j, surf_k, cell_values, humid_indices);

                for (int kk = kpbl_prior; kk < khi; ++kk) {
                    const Real wspd2_raw = fourth * ((ucomp_fab(i,j,kk)+ucomp_fab(i+1,j,kk))*(ucomp_fab(i,j,kk)+ucomp_fab(i+1,j,kk))
                                                 + (vcomp_fab(i,j,kk)+vcomp_fab(i,j+1,kk))*(vcomp_fab(i,j,kk)+vcomp_fab(i,j+1,kk)));
                    const Real ws2 = (turbSettings.enable_bulk_shear_correction)
                                   ? (wspd2_raw + turbSettings.bulk_shear_coeff * ustar_eff_arr(i,j,0) * ustar_eff_arr(i,j,0))
                                   : amrex::max(wspd2_raw, amrex::Real(1.0));

                    const Real z_sfc_val = zib;
                    const Real z_center_kk = (on_fitted_terrain)
                                       ? Compute_AGL_AtCellCenter(i, j, kk, surface_height_arr, z_node_arr)
                                       : (kk + half_value) * dz;
                    const Real z_agl_kk = amrex::max(z_center_kk - z_sfc_val, amrex::Real(1.0e-4));

                    const Real liqpot_kk = GetLiquidWaterPotTemp(i, j, kk, cell_values, humid_indices);
                    const Real liqpot_lo = GetLiquidWaterPotTemp(i, j, surf_k, cell_values, humid_indices);

                    const Real bulk_rib_trial = GRAVITY_ACCEL * z_agl_kk * (liqpot_kk - liqpot_surf) / (ws2 * liqpot_lo);

                    const bool stable = (bulk_rib_trial >= zero);

                    if (pbl_top_pending) {
                        bltop_idx_arr(i,j,0) = kk;
                        pbl_top_pending = false;
                    }

                    if (!stable) {
                        pbl_top_pending = true;
                    }
                }

                bltop_idx_arr(i,j,0) = amrex::min(bltop_idx_arr(i,j,0), dom_k_max);
            });
        }

        constexpr Real RichCrit_zero = zero;
        ParallelFor(column_region, [=] AMREX_GPU_DEVICE(int i, int j, int) noexcept
        {
            const int  surf_k = k_sfc_arr(i, j, 0);
            int k_bltop_zero = surf_k;
            Real Rib = richardson_pert_arr(i,j,surf_k);
            bool crit_reached = (Rib >= RichCrit_zero);

            for (int kk = surf_k+1; !crit_reached && kk <= khi; ++kk) {
                if (richardson_pert_arr(i,j,kk) >= RichCrit_zero) { k_bltop_zero = kk; crit_reached = true; break; }
                k_bltop_zero = kk;
            }
            bltop_idx_zero_arr(i, j, 0) = k_bltop_zero;
        });
        BL_PROFILE_VAR_STOP(prof_pbl_height);

        {
            const bool enable_ysu_inversion_mix = turbSettings.enable_ysu_inversion_mix;
            const bool enable_ysu_cloud_pbl_depth = turbSettings.enable_ysu_cloud_pbl_depth;

            ParallelFor(column_region, [=, zero_dev=zero] AMREX_GPU_DEVICE(int i, int j, int) noexcept
            {
                const int  surf_k = k_sfc_arr(i, j, 0);
                entrain_arr(i,j,0) = zero;
                if (!enable_ysu_inversion_mix) return;
                if (pbl_no_cross_arr(i,j,0) != 0) return;

                const int k_bltop     = bltop_idx_arr(i,j,0);
                const Real dens_kpbl = cell_values(i, j, k_bltop, ConsDensity_comp);
                const Real bl_height     = bltop_corr_arr(i,j,0);
                const Real vel_scale   = vel_scale_arr(i,j,0);
                const Real ustar    = ustar_eff_arr(i, j, 0);
                const Real ustar_cubed_col   = ustar * ustar * ustar;

                const Real conv_vel_cubed_col = conv_vel_cubed_arr(i,j,0);
                const Real wm3   = conv_vel_cubed_col + amrex::Real(5.0) * ustar_cubed_col;
                const Real wm2   = std::pow(wm3, amrex::Real(2.0) / amrex::Real(3.0));

                const Real theta_virt_lo = CellVirtualTheta(i, j, surf_k, cell_values, humid_indices);
                const Real pbl_buoy_flux = amrex::Real(-0.15) * theta_virt_lo / GRAVITY_ACCEL * wm3 / bl_height;

                const int kpbl_above = amrex::min(k_bltop + 1, dom_k_max);
                const Real theta_virt_kpbl   = CellVirtualTheta(i, j, k_bltop,   cell_values, humid_indices);
                const Real theta_virt_above = CellVirtualTheta(i, j, kpbl_above, cell_values, humid_indices);
                const Real dtheta_virt = amrex::max(theta_virt_above - theta_virt_kpbl, amrex::Real(1.0e-2));

                const Real we = amrex::max(pbl_buoy_flux / dtheta_virt, -std::sqrt(wm2));

                const Real metric_h  = (on_fitted_terrain)
                                   ? Evaluate_Metric_zeta_AtCellCenter(i, j, k_bltop, dxInv, z_node_arr) : one;
                const Real depth_kpbl = metric_h / inv_stretched_dz;

                const Real diffus_cap      = Real(5.0) * dens_kpbl * vel_scale * VON_KARMAN * bl_height * Real(0.01);

                Real entrain_vel_final = we;
                Real diffus_entrain_final = (we < zero) ? dens_kpbl * (-we) * depth_kpbl : zero;

                if (enable_ysu_downward_mix && moisture_active) {
                    const int k_under = amrex::max(k_bltop - 1, surf_k);
                    const Real air_density_k = cell_values(i, j, k_under, ConsDensity_comp);
                    Real cldwat_under = (humid_indices.qc >= 0)
                                    ? cell_values(i, j, k_under, humid_indices.qc) / air_density_k : zero;
                    Real icewat_under = (humid_indices.qi >= 0)
                                    ? cell_values(i, j, k_under, humid_indices.qi) / air_density_k : zero;

                    constexpr Real cldwat_thresh_entrain = amrex::Real(0.01e-3);

                    if ((cldwat_under + icewat_under) > cldwat_thresh_entrain && k_bltop >= surf_k + 2) {


                        const int k_above  = amrex::min(k_bltop + 1, dom_k_max);
                        auto liqpot_fn = [=] (int kk) {
                            const Real dens_kk   = cell_values(i, j, kk, ConsDensity_comp);
                            const Real pot_temp_kk = cell_values(i, j, kk, RhoPotTemp_comp) / dens_kk;
                            const Real vapor_kk = (humid_indices.qv >= 0)
                                             ? cell_values(i, j, kk, humid_indices.qv) / dens_kk : zero;
                            const Real cldwat_kk = (humid_indices.qc >= 0)
                                             ? cell_values(i, j, kk, humid_indices.qc) / dens_kk : zero;
                            return GetLiquidWaterPotTemp(i, j, kk, cell_values, humid_indices)
                                 + pot_temp_kk * virtual_temp_coef * (vapor_kk + cldwat_kk);
                        };
                        const Real liqpot_under = liqpot_fn(k_under);
                        const Real liqpot_above    = liqpot_fn(k_above);

                        const Real dtheta_liq = amrex::max(liqpot_above - liqpot_under, amrex::Real(0.1));

                        constexpr Real lv_over_cp_k = amrex::Real(2.5e6) / amrex::Real(1004.0);
                        const Real entrain_eff = amrex::min(amrex::Real(0.2) * amrex::Real(8.0)
                                                        * lv_over_cp_k * cldwat_under / dtheta_liq,
                                                        amrex::Real(0.4));

                        const Real entrain_vel_cloud = amrex::max(pbl_buoy_flux / dtheta_liq, -std::sqrt(wm2));

                        const Real buoy_flux_pos_cloud = amrex::max(sfc_buoy_flux_arr(i, j, 0), zero_dev);
                        const Real pbl_buoy_flux_cloud = -entrain_eff * buoy_flux_pos_cloud;
                        const Real entrain_vel_ceiling = amrex::max(pbl_buoy_flux_cloud / dtheta_liq,
                                                             -std::sqrt(std::pow(wm3, amrex::Real(2.0)/amrex::Real(3.0))));

                        entrain_vel_final = entrain_vel_cloud + entrain_vel_ceiling;

                        diffus_entrain_final = (entrain_vel_final < zero) ? dens_kpbl * (-entrain_vel_final) * depth_kpbl : zero;

                    }
                }

                entrain_arr(i,j,0) = amrex::min(diffus_entrain_final, diffus_cap);
            });

            if (enable_ysu_cloud_pbl_depth && moisture_active) {
                ParallelFor(column_region, [=] AMREX_GPU_DEVICE(int i, int j, int) noexcept
                {
                    const int kpbl_before = bltop_idx_arr(i, j, 0);

                    amrex::Real cldwat_kpbl = zero, icewat_kpbl = zero;
                    if (humid_indices.qc >= 0)
                        cldwat_kpbl = cell_values(i, j, kpbl_before, humid_indices.qc) / cell_values(i, j, kpbl_before, ConsDensity_comp);
                    if (humid_indices.qi >= 0)
                        icewat_kpbl = cell_values(i, j, kpbl_before, humid_indices.qi) / cell_values(i, j, kpbl_before, ConsDensity_comp);

                    if ((cldwat_kpbl + icewat_kpbl) > ysu_cloud_water_thresh) {
                        bltop_idx_arr(i, j, 0) = amrex::min(kpbl_before + 1, dom_k_max);
                    }
                });
            }
        }

        FArrayBox diffus_down_fab(gbx, 1, The_Async_Arena());
        diffus_down_fab.setVal<RunOn::Device>(zero);
        const auto& diffus_down_arr = diffus_down_fab.array();

        if (enable_ysu_downward_mix) {
            ParallelFor(gbx, [=, zero_dev=zero] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                const int  surf_k = k_sfc_arr(i, j, 0);
                const Real zib  = ib_z_arr(i, j, 0);
                diffus_down_arr(i,j,k) = zero;
                if (k >= bltop_idx_arr(i,j,0) || k < surf_k) return;

                const amrex::Real rho   = cell_values(i,j,k,ConsDensity_comp);
                const amrex::Real bl_height  = bltop_corr_arr(i,j,0);
                const amrex::Real k_frac  = (on_fitted_terrain)
                                        ? Compute_AGL_AtCellCenter(i,j,k,surface_height_arr,z_node_arr)
                                        : (k + half_value) * dz;
                const amrex::Real z_sfc_val = zib;
                const amrex::Real z_rel_val  = k_frac - z_sfc_val;
                const amrex::Real bltop_rel = amrex::max(bl_height - z_sfc_val, amrex::Real(1.0e-4));

                const amrex::Real conv_vel_cubed_down_col = conv_vel_cubed_down_arr(i,j,0);
                const amrex::Real conv_vel_down_eff  = (conv_vel_cubed_down_col > zero)
                                                   ? std::cbrt(conv_vel_cubed_down_col)
                                                   : zero;
                const amrex::Real height_frac_up = amrex::max(z_rel_val / bltop_rel, zero_dev);
                diffus_down_arr(i,j,k) = rho * conv_vel_down_eff * VON_KARMAN
                                    * amrex::max(bltop_rel - z_rel_val, zero_dev)
                                    * height_frac_up * height_frac_up;
            });
        }


        const Array4<Real>& eddy_k_arr = mixCoeffMf.array(mfi);

        bool cons_dirichlet_bottom = ((edge_rec_ptr[BoundaryFieldIds::state_bc].lo(2) == AtmSimBCType::ext_dir));
        bool cons_dirichlet_top = ((edge_rec_ptr[BoundaryFieldIds::state_bc].hi(2) == AtmSimBCType::ext_dir));
        bool xvel_dirichlet_bottom = ((edge_rec_ptr[BoundaryFieldIds::x_vel_bc].lo(2) == AtmSimBCType::ext_dir));
        bool xvel_dirichlet_top = ((edge_rec_ptr[BoundaryFieldIds::x_vel_bc].hi(2) == AtmSimBCType::ext_dir));
        bool yvel_dirichlet_bottom = ((edge_rec_ptr[BoundaryFieldIds::y_vel_bc].lo(2) == AtmSimBCType::ext_dir));
        bool yvel_dirichlet_top = ((edge_rec_ptr[BoundaryFieldIds::y_vel_bc].hi(2) == AtmSimBCType::ext_dir));


        BL_PROFILE_VAR("YSU_Kprofile", prof_diffus);
        ParallelFor(gbx, [=, conv_vel_cubed_cap=conv_vel_cubed_arr, stab_param_cap=stab_param_arr, is_sfc_unstable_cap=is_sfc_unstable_arr,
                          zero_dev=zero, one_dev=one, two_dev=two] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            const int  surf_k = k_sfc_arr(i, j, 0);
            const Real zib  = ib_z_arr(i, j, 0);
            const Real dens_check = cell_values(i, j, k, ConsDensity_comp);
            if (dens_check <= Real(0)) {
                eddy_k_arr(i, j, k, EddyCoeffIds::Viscosity_v)   = Real(0);
                eddy_k_arr(i, j, k, EddyCoeffIds::PotTemp_v) = Real(0);
                eddy_k_arr(i, j, k, EddyCoeffIds::Q_v)     = Real(0);
                eddy_k_arr(i, j, k, EddyCoeffIds::CountergradPotTemp_v) = Real(0);
                eddy_k_arr(i, j, k, EddyCoeffIds::CountergradMoist_v) = Real(0);
                eddy_k_arr(i, j, k, EddyCoeffIds::CountergradU_v) = Real(0);
                eddy_k_arr(i, j, k, EddyCoeffIds::CountergradV_v) = Real(0);
                eddy_k_arr(i, j, k, EddyCoeffIds::MixingLength) = Real(0);
                return;
            }

            Real mo_len_val = mo_len_eff_arr(i, j, 0);
            if (std::abs(mo_len_val) < amrex::Real(1.0e-10)) {
                mo_len_val = (mo_len_val >= zero) ? amrex::Real(1.0e-10) : amrex::Real(-1.0e-10);
            }

            const Real k_frac = (on_fitted_terrain)
                            ? Compute_AGL_AtCellCenter(i, j, k, surface_height_arr, z_node_arr)
                            : (k + half_value) * dz;
            const Real rho = cell_values(i, j, k, ConsDensity_comp);
            if (k < surf_k) {
                eddy_k_arr(i, j, k, EddyCoeffIds::Viscosity_v)   = zero_dev;
                eddy_k_arr(i, j, k, EddyCoeffIds::PotTemp_v) = zero_dev;
                eddy_k_arr(i, j, k, EddyCoeffIds::Q_v)     = zero_dev;
                eddy_k_arr(i, j, k, EddyCoeffIds::CountergradPotTemp_v) = zero_dev;
                eddy_k_arr(i, j, k, EddyCoeffIds::CountergradMoist_v) = zero_dev;
                eddy_k_arr(i, j, k, EddyCoeffIds::CountergradU_v) = zero_dev;
                eddy_k_arr(i, j, k, EddyCoeffIds::CountergradV_v) = zero_dev;
                eddy_k_arr(i, j, k, EddyCoeffIds::MixingLength) = zero_dev;
                return;
            }
            const Real metric_zeta = (on_fitted_terrain)
                                  ? Evaluate_Metric_zeta_AtCellCenter(i, j, k, dxInv, z_node_arr) : one;
            const Real dz_metric = metric_zeta / inv_stretched_dz;

            constexpr Real liq_thresh = Real(1.0e-5);
            Real liq_mix = zero;
            Real ice_mix = zero;
            if (moisture_active) {
                if (humid_indices.qc >= 0) {
                    liq_mix = cell_values(i, j, k, humid_indices.qc) / rho;
                }
                if (humid_indices.qi >= 0) {
                    ice_mix = cell_values(i, j, k, humid_indices.qi) / rho;
                }
            }
            const Real total_cloud = liq_mix + ice_mix;
            const bool cloud_present = (total_cloud > liq_thresh);

            const int bltop_idx_extent = turbSettings.pbl_mrf_alt_extent_index ? bltop_idx_zero_arr(i, j, 0) : bltop_idx_arr(i, j, 0);
            Real diffus_mom_unscaled   = zero_dev;
            Real diffus_theta_unscaled = zero_dev;
            Real diffus_q_unscaled     = zero_dev;

            if (k < bltop_idx_extent) {
                bool UNSTABLE_SFC = (is_sfc_unstable_cap(i, j, 0) > zero);

                const Real HOL = sf * bltop_corr_arr(i, j, 0) / mo_len_val;
                const Real STAB_bounded = amrex::max(amrex::min(HOL, Real(100.0)), Real(-100.0));

                const Real quarter_exp = Real(1.0) / Real(4.0);
                const Real phi_mom = stability_profile(mo_len_val, STAB_bounded, -quarter_exp);

                const Real phit = stability_profile(mo_len_val, STAB_bounded, -one / two);

                Real phi_heat_cloud = phit;
                Real phi_mom_cloud = phi_mom;
                if (cloud_present && mo_len_val > zero) {
                    Real cloud_damp = one - Real(0.15) * amrex::min(total_cloud / liq_thresh, one_dev);
                    phi_mom_cloud = one + Real(5.0) * cloud_damp * sf * bltop_corr_arr(i, j, 0) / mo_len_val;
                    phi_heat_cloud = one + Real(5.0) * cloud_damp * sf * bltop_corr_arr(i, j, 0) / mo_len_val;
                } else if (cloud_present && mo_len_val <= zero) {
                    Real cloud_stab_factor = Real(1.0) + Real(0.05) * amrex::min(total_cloud / liq_thresh, one_dev);
                    phi_mom_cloud = std::pow(
                        amrex::max(one_dev - Real(16.0) * STAB_bounded / cloud_stab_factor, Real(0.01)),
                        -quarter_exp);
                    phi_heat_cloud = std::pow(
                        amrex::max(one_dev - Real(16.0) * STAB_bounded / cloud_stab_factor, Real(0.01)),
                        -one_dev / two_dev);
                }

                const Real phi_mom_eff = phi_mom_cloud;
                const Real phi_heat_eff = phi_heat_cloud;


                constexpr Real conv_coef    = amrex::Real(6.8);
                constexpr Real sfc_frac = amrex::Real(0.1);
                const Real prandtl_conv = conv_coef * VON_KARMAN * sfc_frac;

                const Real z_face_prandtl = k_frac + half_value * dz_metric;

                const Real prandtl_add = UNSTABLE_SFC ? prandtl_conv : zero;

                const Real conv_vel_cubed_col = conv_vel_cubed_cap(i, j, 0);
                const Real ustar_cubed = ustar_eff_arr(i, j, 0) * ustar_eff_arr(i, j, 0) * ustar_eff_arr(i, j, 0);
                const Real conv_vel_cubed_dn = conv_vel_cubed_down_arr(i, j, 0);

                Real prandtl_wstar = zero;
                if (UNSTABLE_SFC && ustar_cubed > amrex::Real(1.0e-10)) {
                    const Real conv_vel_cube_sum = conv_vel_cubed_col + conv_vel_cubed_dn;
                    prandtl_wstar = amrex::Real(15.9) * conv_vel_cube_sum / ustar_cubed
                           / (one + amrex::Real(4.0) * VON_KARMAN * conv_vel_cube_sum / ustar_cubed);
                }

                const Real bl_height = bltop_corr_arr(i, j, 0);
                const Real sfc_depth = sfc_frac * bl_height;
                const Real z_excess = amrex::max(z_face_prandtl - sfc_depth, zero_dev);
                const Real prandtl_exp = amrex::Real(-3.0) * z_excess * z_excess / (bl_height * bl_height);

                constexpr Real prmin_meso = amrex::Real(0.25);
                constexpr Real prmax_meso = amrex::Real(4.0);
                Real prandtl_base = (phi_heat_eff / phi_mom_eff) + prandtl_add;
                prandtl_base = amrex::min(amrex::max(prandtl_base, prmin_meso), prmax_meso);

                Real prandtl_heat = prandtl_base / (one + prandtl_wstar * VON_KARMAN * sfc_frac);
                prandtl_heat = amrex::min(amrex::max(prandtl_heat, prmin_meso), prmax_meso);
                const Real Prt = one + (prandtl_heat - one) * std::exp(prandtl_exp);

                const Real prandtl_q = one + (prandtl_base - one) * std::exp(prandtl_exp);


                if (UNSTABLE_SFC) {

                    const Real z_face_kp1 = k_frac + half_value * dz_metric;

                    const Real zl1 = (on_fitted_terrain)
                                   ? Compute_AGL_AtCellCenter(i, j, surf_k, surface_height_arr, z_node_arr)
                                   : (surf_k + half_value) * dz;

                    constexpr Real height_frac_min = amrex::Real(1.0e-8);
                    const Real bltop_rel    = amrex::max(bltop_corr_arr(i, j, 0) - zl1, amrex::Real(1.0e-4));
                    const Real zfac_val        = amrex::min(
                        amrex::max(one_dev - (z_face_kp1 - zl1) / bltop_rel, height_frac_min), one_dev);

                    const Real ustar_cubed_ws = ustar_eff_arr(i, j, 0) * ustar_eff_arr(i, j, 0) * ustar_eff_arr(i, j, 0);

                    Real vel_scale_k_val;
                    vel_scale_k_val = std::cbrt(ustar_cubed_ws + amrex::Real(8.0) * VON_KARMAN * conv_vel_cubed_col * (one - zfac_val));

                    constexpr Real diffus_base_coef = Real(0.001);
                    const Real diffus_base   = diffus_base_coef * dz_metric * rho;
                    constexpr Real pfac = amrex::Real(2.0);
                    const Real diffus_prof_m = rho * vel_scale_k_val * VON_KARMAN * (z_face_kp1 - zib) * std::pow(zfac_val, pfac);

                    diffus_mom_unscaled   = diffus_base + diffus_prof_m;
                    diffus_theta_unscaled = diffus_mom_unscaled / Prt;
                    if (turbSettings.ysu_moist_mixing) {
                        diffus_q_unscaled = diffus_mom_unscaled / prandtl_q;
                    } else {
                        diffus_q_unscaled = diffus_theta_unscaled;
                    }

                    if (enable_ysu_downward_mix && k < bltop_idx_arr(i, j, 0)) {
                        diffus_mom_unscaled   += diffus_down_arr(i, j, k);
                        diffus_theta_unscaled += diffus_down_arr(i, j, k);
                    }

                    if (l_use_nonlocal) {
                        const Real width_nl    = width_phys_at(i, j, l_width_nl);
                        const Real pbl_height_agl = amrex::max(bltop_corr_arr(i, j, 0) - zib, amrex::Real(10.0));
                        const Real width_loc   = scale_local_dx(width_nl, pbl_height_agl, z_face_kp1 - zib);
                        const Real loc_factor_u  = scale_momentum_wt(width_loc, pbl_height_agl);
                        const Real loc_factor_theta = scale_local_theta_wt(width_loc, pbl_height_agl);
                        const Real loc_factor_q  = scale_moisture_wt(width_loc, pbl_height_agl);

                        const Real diffus_prof_t = diffus_prof_m / Prt;
                        const Real diffus_prof_q = turbSettings.ysu_moist_mixing ? (diffus_prof_m / prandtl_q) : diffus_prof_t;
                        const Real diffus_base_t = diffus_base / Prt;
                        const Real diffus_base_q = turbSettings.ysu_moist_mixing ? (diffus_base / prandtl_q) : diffus_base_t;
                        const Real diffus_down_k = (enable_ysu_downward_mix && k < bltop_idx_arr(i, j, 0))
                                            ? diffus_down_arr(i, j, k) : zero_dev;

                        eddy_k_arr(i, j, k, EddyCoeffIds::Viscosity_v)   = diffus_base   + loc_factor_u  * diffus_prof_m + diffus_down_k;
                        eddy_k_arr(i, j, k, EddyCoeffIds::PotTemp_v) = diffus_base_t + loc_factor_theta * diffus_prof_t + diffus_down_k;
                        eddy_k_arr(i, j, k, EddyCoeffIds::Q_v)     = diffus_base_q + loc_factor_q  * diffus_prof_q;
                    } else {
                        eddy_k_arr(i, j, k, EddyCoeffIds::Viscosity_v)   = diffus_mom_unscaled;
                        eddy_k_arr(i, j, k, EddyCoeffIds::PotTemp_v) = diffus_theta_unscaled;
                        eddy_k_arr(i, j, k, EddyCoeffIds::Q_v)     = diffus_q_unscaled;
                    }
                } else {

                    const Real z_face_stable = k_frac + half_value * dz_metric;

                    const Real z_first_stable = (on_fitted_terrain)
                                          ? Compute_AGL_AtCellCenter(i, j, surf_k, surface_height_arr, z_node_arr)
                                          : (surf_k + half_value) * dz;

                    constexpr Real height_frac_min_stable = amrex::Real(1.0e-8);
                    const Real pbl_height_rel_stable = amrex::max(bltop_corr_arr(i, j, 0) - z_first_stable, amrex::Real(1.0e-4));
                    const Real height_frac_stable = amrex::min(
                        amrex::max(one_dev - (z_face_stable - z_first_stable) / pbl_height_rel_stable, height_frac_min_stable), one_dev);

                    const Real stab_param_stable = stab_param_cap(i, j, 0);
                    const Real stab_ratio = (z_face_stable - zib) / (z_first_stable - zib);
                    const Real stable_mom_arg = stab_param_stable * stab_ratio;
                    const Real qnse_stable_flag = (turbSettings.enable_qnse_stability_fns) ? Real(1.0) : Real(0.0);
                    const Real qnse_mom_a_d = turbSettings.qnse_stab_a_mom;
                    const Real qnse_mom_b_d = turbSettings.qnse_stab_b_mom;
                    const Real stable_mom_fn = (qnse_stable_flag > Real(0.5))
                                           ? ((one + qnse_mom_a_d * stable_mom_arg) / (one + qnse_mom_b_d * stable_mom_arg))
                                           : (one + amrex::Real(5.0) * stable_mom_arg);
                    const Real vel_scale_k_stable = amrex::max(
                        ustar_eff_arr(i, j, 0) / amrex::max(stable_mom_fn, amrex::Real(0.01)),
                        amrex::Real(0.001));

                    constexpr Real diffus_base_coef_stable = Real(0.001);
                    const Real diffus_base_stable = diffus_base_coef_stable * dz_metric * rho;
                    constexpr Real prof_pow_stable = amrex::Real(2.0);
                    eddy_k_arr(i, j, k, EddyCoeffIds::Viscosity_v) = diffus_base_stable + rho * vel_scale_k_stable * VON_KARMAN * (z_face_stable - zib) * std::pow(height_frac_stable, prof_pow_stable);

                    const Real prandtl_stable = one + (prandtl_base - one) * std::exp(prandtl_exp);
                    eddy_k_arr(i, j, k, EddyCoeffIds::PotTemp_v) = eddy_k_arr(i, j, k, EddyCoeffIds::Viscosity_v) / prandtl_stable;

                    if (turbSettings.ysu_moist_mixing) {
                        eddy_k_arr(i, j, k, EddyCoeffIds::Q_v) = eddy_k_arr(i, j, k, EddyCoeffIds::Viscosity_v) / prandtl_q;
                    } else {
                        eddy_k_arr(i, j, k, EddyCoeffIds::Q_v) = eddy_k_arr(i, j, k, EddyCoeffIds::PotTemp_v);
                    }
                    diffus_mom_unscaled   = eddy_k_arr(i, j, k, EddyCoeffIds::Viscosity_v);
                    diffus_theta_unscaled = eddy_k_arr(i, j, k, EddyCoeffIds::PotTemp_v);
                    diffus_q_unscaled     = eddy_k_arr(i, j, k, EddyCoeffIds::Q_v);
                }
            } else if (k >= bltop_idx_extent) {
                const Real lambda_min = Real(30.0);
                const Real lambda_max = Real(300.0);
                const Real mix_len_dz = amrex::min(amrex::max(Real(0.1) * dz_metric, lambda_min), lambda_max);
                const Real mix_len = (mix_len_dz * VON_KARMAN * k_frac) / (mix_len_dz + VON_KARMAN * k_frac);
                Real vert_grad_theta, dudz, dvdz;
                ColumnVerticalGradients(i, j, k, ucomp_fab, vcomp_fab, cell_values, dom_k_min, dom_k_max, boundary_layer_dz_inv(i,j,k),
                                              cons_dirichlet_bottom, cons_dirichlet_top, xvel_dirichlet_bottom,
                                              xvel_dirichlet_top, yvel_dirichlet_bottom, yvel_dirichlet_top, vert_grad_theta,
                                              dudz, dvdz, humid_indices, bl_strat);

                if (k == surf_k) {
                    const Real z_agl_sl = amrex::max(k_frac - zib, Real(1.0e-4));
                    const Real pottemp   = cell_values(i, j, k, RhoPotTemp_comp) / rho;
                    const Real qv      = (humid_indices.qv >= 0) ?
                                         cell_values(i, j, k, humid_indices.qv) / rho : zero;
                    PBLSimilarityInputs sl;
                    sl.u_scale  = ustar_eff_arr(i, j, 0);
                    sl.virt_temp_scale = ComputeVirtualTempScalePBL(tstar_eff_arr(i, j, 0),
                                                        moisture_active ? qstar_eff_arr(i, j, 0) : zero,
                                                        pottemp, qv, moisture_active);
                    sl.k_frac    = z_agl_sl;
                    sl.zeta    = z_agl_sl / mo_len_val;
                    sl.stab_fns   = l_sim_funcs;
                    AdjustGradientsForSurfaceLayer(sl, vert_grad_theta, dudz, dvdz);
                }

                const Real u_shear_safe = (k < dom_k_max) ? dudz : zero;
                const Real v_shear_safe = (k < dom_k_max) ? dvdz : zero;

                const Real shear_sq = u_shear_safe * u_shear_safe + v_shear_safe * v_shear_safe;
                const Real shear_sq_safe = std::max(shear_sq, Real(1.0e-8));

                const Real theta_virtual = CellVirtualTheta(i, j, k, cell_values, humid_indices);
                const Real thetav_grad_z = vert_grad_theta;

                Real grad_rich = GRAVITY_ACCEL / theta_virtual * thetav_grad_z / shear_sq_safe;
                grad_rich = std::max(std::min(grad_rich, Real(100.0)), -Real(100.0));

                if (moisture_active && humid_indices.qc >= 0 && k < dom_k_max) {
                    const Real air_density_k    = cell_values(i,j,k,  ConsDensity_comp);
                    const Real dens_kp1  = cell_values(i,j,k+1,ConsDensity_comp);
                    Real cldwat_k   = (humid_indices.qc >= 0) ? cell_values(i,j,k,  humid_indices.qc)/air_density_k   : zero;
                    Real cldwat_kp1 = (humid_indices.qc >= 0) ? cell_values(i,j,k+1,humid_indices.qc)/dens_kp1 : zero;
                    Real icewat_k   = (humid_indices.qi >= 0) ? cell_values(i,j,k,  humid_indices.qi)/air_density_k   : zero;
                    Real icewat_kp1 = (humid_indices.qi >= 0) ? cell_values(i,j,k+1,humid_indices.qi)/dens_kp1 : zero;

                    constexpr Real cldwat_thresh = amrex::Real(0.01e-3);
                    if ((cldwat_k + icewat_k) > cldwat_thresh && (cldwat_kp1 + icewat_kp1) > cldwat_thresh) {
                        const Real vapor_k_mix   = (humid_indices.qv >= 0)
                                                ? cell_values(i,j,k,  humid_indices.qv) / air_density_k   : zero;
                        const Real vapor_kp1_mix = (humid_indices.qv >= 0)
                                                ? cell_values(i,j,k+1,humid_indices.qv) / dens_kp1 : zero;
                        const Real T_k   = getTempFromRhoRhoTheta(air_density_k,   cell_values(i,j,k,  RhoPotTemp_comp), vapor_k_mix);
                        const Real temp_kp1 = getTempFromRhoRhoTheta(dens_kp1, cell_values(i,j,k+1,RhoPotTemp_comp), vapor_kp1_mix);
                        const Real bldg_skin_temp_avg  = half_value * (T_k + temp_kp1);
                        const Real moist_mean  = half_value * (vapor_k_mix + vapor_kp1_mix);
                        constexpr Real xlv = amrex::Real(2.5e6);
                        constexpr Real rd  = amrex::Real(287.0);
                        constexpr Real rv  = amrex::Real(461.5);
                        constexpr Real cp  = amrex::Real(1004.0);
                        const Real alpha   = xlv * moist_mean / (rd * bldg_skin_temp_avg);
                        const Real chi     = xlv * xlv * moist_mean / (cp * rv * bldg_skin_temp_avg * bldg_skin_temp_avg);
                        grad_rich = (one + alpha) * (grad_rich
                                - GRAVITY_ACCEL * GRAVITY_ACCEL / shear_sq_safe / bldg_skin_temp_avg / cp
                                * (chi - alpha) / (one + chi));
                        grad_rich = amrex::max(amrex::min(grad_rich, amrex::Real(100.0)), amrex::Real(-100.0));
                    }
                }

                const Real grad_rich_safe = amrex::max(grad_rich, -Real(100.0));
                const Real fm = (grad_rich_safe > 0)
                              ? one / ((one + Real(5.0) * grad_rich_safe) * (one + Real(5.0) * grad_rich_safe))
                              : 1 - 8 * grad_rich_safe / (1 + Real(1.746) * std::sqrt(amrex::max(-grad_rich_safe, zero_dev)));
                const Real ft = (grad_rich_safe > 0)
                              ? one / ((one + Real(5.0) * grad_rich_safe) * (one + Real(5.0) * grad_rich_safe))
                              : 1 - 8 * grad_rich_safe / (1 + Real(1.286) * std::sqrt(amrex::max(-grad_rich_safe, zero_dev)));
                const Real mix_shear = rho * mix_len * mix_len * std::sqrt(shear_sq);

                eddy_k_arr(i, j, k, EddyCoeffIds::Viscosity_v)   = mix_shear * fm;
                if (grad_rich_safe > 0) {
                    Real Pr = amrex::min(amrex::max(one + Real(2.1) * grad_rich, Real(0.25)), Real(4.0));
                    eddy_k_arr(i, j, k, EddyCoeffIds::PotTemp_v) = eddy_k_arr(i, j, k, EddyCoeffIds::Viscosity_v) / Pr;
                } else {
                    eddy_k_arr(i, j, k, EddyCoeffIds::PotTemp_v) = mix_shear * ft;
                }
                eddy_k_arr(i, j, k, EddyCoeffIds::Q_v) = eddy_k_arr(i, j, k, EddyCoeffIds::PotTemp_v);
            }

            if (k == bltop_idx_arr(i,j,0)) {
                const bool scale_entrain = l_use_nonlocal && l_nonlocal_entrain && (is_sfc_unstable_cap(i, j, 0) > zero_dev);
                const Real entrain_base  = entrain_arr(i,j,0);
                eddy_k_arr(i,j,k,EddyCoeffIds::Viscosity_v)   += scale_entrain ? (entrain_base * nl_factor_u_arr(i, j, 0))  : entrain_base;
                eddy_k_arr(i,j,k,EddyCoeffIds::PotTemp_v) += scale_entrain ? (entrain_base * nl_factor_theta_arr(i, j, 0)) : entrain_base;
                if (turbSettings.ysu_moist_mixing) {
                    eddy_k_arr(i,j,k,EddyCoeffIds::Q_v) += scale_entrain ? (entrain_base * nl_factor_q_arr(i, j, 0))  : entrain_base;
                }
                if (k < bltop_idx_extent) {
                    diffus_mom_unscaled   += entrain_base;
                    diffus_theta_unscaled += entrain_base;
                    if (turbSettings.ysu_moist_mixing) {
                        diffus_q_unscaled += entrain_base;
                    }
                }
            }

            Real rhoDiffMin, rhoDiffMax;
            if (turbSettings.pbl_ysurevised_fine_bounds) {
                constexpr Real ckz  = Real(0.001);
                constexpr Real DiffMax = Real(1000.0);
                rhoDiffMin  = ckz * dz_metric * rho;
                rhoDiffMax  = rho * DiffMax;
            } else {
                constexpr Real DiffMin = Real(0.1);
                constexpr Real DiffMax = Real(300.0);
                rhoDiffMin  = rho * DiffMin;
                rhoDiffMax  = rho * DiffMax;
            }


            if (pbl_blend_extent > zero) {
                const Real rho_recip = one / rho;
                const Real width_phys = width_phys_at(i, j, l_width_blend);
                eddy_k_arr(i, j, k, EddyCoeffIds::PotTemp_v) = rho * pbl_blend_capped(
                    eddy_k_arr(i, j, k, EddyCoeffIds::PotTemp_v) * rho_recip,
                    width_phys, pbl_blend_extent, zero_dev, blend_c_limit,
                    amrex::Real(-1.0), BlendCeiling::PowerLaw);
                eddy_k_arr(i, j, k, EddyCoeffIds::Q_v) = rho * pbl_blend_capped(
                    eddy_k_arr(i, j, k, EddyCoeffIds::Q_v) * rho_recip,
                    width_phys, pbl_blend_extent, zero_dev, blend_c_limit,
                    amrex::Real(-1.0), BlendCeiling::PowerLaw);
            }

            if (k < bltop_idx_extent) {
                constexpr Real diffus_min_mom = amrex::Real(0.1);
                constexpr Real diffus_min_heat = amrex::Real(0.01);
                eddy_k_arr(i, j, k, EddyCoeffIds::Viscosity_v)   += rho * diffus_min_mom;
                eddy_k_arr(i, j, k, EddyCoeffIds::PotTemp_v) += rho * diffus_min_heat;
                eddy_k_arr(i, j, k, EddyCoeffIds::Q_v)     += rho * diffus_min_heat;
                if (l_use_nonlocal) {
                    diffus_mom_unscaled   = std::max(std::min(diffus_mom_unscaled   + rho * diffus_min_mom, rhoDiffMax), rhoDiffMin);
                    diffus_theta_unscaled = std::max(std::min(diffus_theta_unscaled + rho * diffus_min_heat, rhoDiffMax), rhoDiffMin);
                    diffus_q_unscaled     = std::max(std::min(diffus_q_unscaled     + rho * diffus_min_heat, rhoDiffMax), rhoDiffMin);
                }
            }

            eddy_k_arr(i, j, k, EddyCoeffIds::Viscosity_v) = std::max(
                std::min(eddy_k_arr(i, j, k, EddyCoeffIds::Viscosity_v), rhoDiffMax), rhoDiffMin);
            eddy_k_arr(i, j, k, EddyCoeffIds::PotTemp_v) = std::max(
                std::min(eddy_k_arr(i, j, k, EddyCoeffIds::PotTemp_v), rhoDiffMax), rhoDiffMin);
            eddy_k_arr(i, j, k, EddyCoeffIds::Q_v) = std::max(
                std::min(eddy_k_arr(i, j, k, EddyCoeffIds::Q_v), rhoDiffMax), rhoDiffMin);
            eddy_k_arr(i, j, k, EddyCoeffIds::MixingLength) = bltop_corr_arr(i, j, 0);

            if (k < bltop_idx_extent) {
                if (l_use_nonlocal) {
                    eddy_k_arr(i, j, k, EddyCoeffIds::CountergradPotTemp_v) = cgrad_t_arr(i, j, 0)
                        * (diffus_theta_unscaled / eddy_k_arr(i, j, k, EddyCoeffIds::PotTemp_v));
                    eddy_k_arr(i, j, k, EddyCoeffIds::CountergradMoist_v) = cgrad_q_arr(i, j, 0)
                        * (diffus_q_unscaled     / eddy_k_arr(i, j, k, EddyCoeffIds::Q_v));
                    eddy_k_arr(i, j, k, EddyCoeffIds::CountergradU_v) = countergrad_u_arr(i, j, 0)
                        * (diffus_mom_unscaled   / eddy_k_arr(i, j, k, EddyCoeffIds::Viscosity_v));
                    eddy_k_arr(i, j, k, EddyCoeffIds::CountergradV_v) = countergrad_v_arr(i, j, 0)
                        * (diffus_mom_unscaled   / eddy_k_arr(i, j, k, EddyCoeffIds::Viscosity_v));
                } else {
                    eddy_k_arr(i, j, k, EddyCoeffIds::CountergradPotTemp_v) = cgrad_t_arr(i, j, 0);
                    eddy_k_arr(i, j, k, EddyCoeffIds::CountergradMoist_v) = cgrad_q_arr(i, j, 0);
                    eddy_k_arr(i, j, k, EddyCoeffIds::CountergradU_v) = countergrad_u_arr(i, j, 0);
                    eddy_k_arr(i, j, k, EddyCoeffIds::CountergradV_v) = countergrad_v_arr(i, j, 0);
                }
            } else {
                eddy_k_arr(i, j, k, EddyCoeffIds::CountergradPotTemp_v) = zero;
                eddy_k_arr(i, j, k, EddyCoeffIds::CountergradMoist_v) = zero;
                eddy_k_arr(i, j, k, EddyCoeffIds::CountergradU_v) = zero;
                eddy_k_arr(i, j, k, EddyCoeffIds::CountergradV_v) = zero;
            }
        });
        BL_PROFILE_VAR_STOP(prof_diffus);
        ParallelFor(column_region, [=] AMREX_GPU_DEVICE(int i, int j, int ) noexcept
        {
            eddy_k_arr(i, j, klo-1, EddyCoeffIds::Viscosity_v  ) = eddy_k_arr(i, j, klo, EddyCoeffIds::Viscosity_v  );
            eddy_k_arr(i, j, klo-1, EddyCoeffIds::PotTemp_v) = eddy_k_arr(i, j, klo, EddyCoeffIds::PotTemp_v);
            eddy_k_arr(i, j, klo-1, EddyCoeffIds::Q_v    ) = eddy_k_arr(i, j, klo, EddyCoeffIds::Q_v    );
            eddy_k_arr(i, j, klo-1, EddyCoeffIds::CountergradPotTemp_v) = eddy_k_arr(i, j, klo, EddyCoeffIds::CountergradPotTemp_v);
            eddy_k_arr(i, j, klo-1, EddyCoeffIds::CountergradMoist_v) = eddy_k_arr(i, j, klo, EddyCoeffIds::CountergradMoist_v);
            eddy_k_arr(i, j, klo-1, EddyCoeffIds::CountergradU_v) = eddy_k_arr(i, j, klo, EddyCoeffIds::CountergradU_v);
            eddy_k_arr(i, j, klo-1, EddyCoeffIds::CountergradV_v) = eddy_k_arr(i, j, klo, EddyCoeffIds::CountergradV_v);
            eddy_k_arr(i, j, klo-1, EddyCoeffIds::MixingLength) = eddy_k_arr(i, j, klo, EddyCoeffIds::MixingLength);
            eddy_k_arr(i, j, khi+1, EddyCoeffIds::Viscosity_v  ) = eddy_k_arr(i, j, khi, EddyCoeffIds::Viscosity_v  );
            eddy_k_arr(i, j, khi+1, EddyCoeffIds::PotTemp_v) = eddy_k_arr(i, j, khi, EddyCoeffIds::PotTemp_v);
            eddy_k_arr(i, j, khi+1, EddyCoeffIds::Q_v    ) = eddy_k_arr(i, j, khi, EddyCoeffIds::Q_v    );
            eddy_k_arr(i, j, khi+1, EddyCoeffIds::CountergradPotTemp_v) = eddy_k_arr(i, j, khi, EddyCoeffIds::CountergradPotTemp_v);
            eddy_k_arr(i, j, khi+1, EddyCoeffIds::CountergradMoist_v) = eddy_k_arr(i, j, khi, EddyCoeffIds::CountergradMoist_v);
            eddy_k_arr(i, j, khi+1, EddyCoeffIds::CountergradU_v) = eddy_k_arr(i, j, khi, EddyCoeffIds::CountergradU_v);
            eddy_k_arr(i, j, khi+1, EddyCoeffIds::CountergradV_v) = eddy_k_arr(i, j, khi, EddyCoeffIds::CountergradV_v);
            eddy_k_arr(i, j, khi+1, EddyCoeffIds::MixingLength) = eddy_k_arr(i, j, khi, EddyCoeffIds::MixingLength);
        });
    }
    FaceLayers->set_bl_height(level, bl_depth_mf);
}
