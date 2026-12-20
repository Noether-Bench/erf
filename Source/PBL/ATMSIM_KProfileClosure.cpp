#include <algorithm>

#include "AtmSim_SurfaceFluxLayer.H"
#include "AtmSim_DirectionSelector.H"
#include "AtmSim_Diffusion.H"
#include "AtmSim_Constants.H"
#include "ATMSIM_TurbulenceState.H"
#include "ATMSIM_PBLModels.H"
#include "ATMSIM_HorizontalTiles.H"
#include "AtmSim_MoistUtils.H"
#include "ATMSIM_PBLScaleAwareBlending.H"
#include "AtmSim_LengthScaleCellSize.H"
#include "ATMSIM_PBLRibCrossing.H"

using namespace amrex;

namespace {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real bulk_layer_wind_sq (const Array4<const Real>& u, const Array4<const Real>& v,
                         int i, int j, int k, Real surface_ustar,
                         bool shear_correction, Real shear_coeff, Real speed_sq_floor)
{
    const Real wspd2_raw = fourth * ( (u(i, j, k) + u(i + 1, j, k)) *
                                    (u(i, j, k) + u(i + 1, j, k)) +
                                    (v(i, j, k) + v(i, j + 1, k)) *
                                    (v(i, j, k) + v(i, j + 1, k)) );
    return (shear_correction)
           ? (wspd2_raw + shear_coeff * surface_ustar * surface_ustar)
           : amrex::max(wspd2_raw, speed_sq_floor);
}

}

void
ComputeDiffusivityKProfile (const MultiFab& xvel,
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
                       const MultiFab* terrain_mask_mf,
                       const MultiFab* Fire_heat_atm,
                       GpuArray<const MultiFab*, 2> mf_m)
{
    const BuoyancyTempKind bl_strat = turbSettings.pbl_buoyancy_temp_kind;

    int klo = geom.Domain().smallEnd(2);
    int khi = geom.Domain().bigEnd(2);



MultiFab bl_depth_mf(mixCoeffMf.boxArray(), mixCoeffMf.DistributionMap(), 1, 0);
bl_depth_mf.setVal(0.0);

const int pblh_ng = (turbSettings.enable_pblh_filter)
                  ? std::max(1, turbSettings.pblh_filter_passes) : 1;

const auto expand_sfc = [&] (const MultiFab* mf) -> std::unique_ptr<MultiFab> {
    if (mf == nullptr || std::min(mf->nGrowVect()[0], mf->nGrowVect()[1]) >= pblh_ng) {
        return nullptr;
    }
    return ExpandGhostHalo(*mf, pblh_ng,
                        [&] (MultiFab& wide) { FaceLayers->fill_plane_edges(level, wide); });
};
const std::unique_ptr<MultiFab> ustar_expanded = expand_sfc(FaceLayers->get_u_scale(level));
const std::unique_ptr<MultiFab> tstar_expanded = expand_sfc(FaceLayers->get_t_scale(level));
const std::unique_ptr<MultiFab> qstar_expanded = expand_sfc(FaceLayers->get_q_scale(level));
const std::unique_ptr<MultiFab> mo_len_expanded   = expand_sfc(FaceLayers->get_mo_len(level));
const MultiFab* ustar_source = (ustar_expanded) ? ustar_expanded.get() : FaceLayers->get_u_scale(level);
const MultiFab* tstar_source = (tstar_expanded) ? tstar_expanded.get() : FaceLayers->get_t_scale(level);
const MultiFab* qstar_source = (qstar_expanded) ? qstar_expanded.get() : FaceLayers->get_q_scale(level);
const MultiFab* mo_len_src   = (mo_len_expanded)   ? mo_len_expanded.get()   : FaceLayers->get_mo_len(level);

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
    limit_ghosts(FaceLayers->get_land_mask(level));
    limit_ghosts((on_fitted_terrain) ? z_phys_nd.get() : nullptr);
    limit_ghosts((on_fitted_terrain) ? z_surface_node.get() : nullptr);
    if (pblh_ng > ghost_avail) {
        amrex::Abort("sim.pblh_filter_passes = " + std::to_string(turbSettings.pblh_filter_passes)
                   + " needs " + std::to_string(pblh_ng) + " halo columns, but the fields the "
                     "BL_HEIGHT passes read carry only " + std::to_string(ghost_avail)
                   + "; reduce sim.pblh_filter_passes to at most " + std::to_string(ghost_avail));
    }
}
if (Fire_heat_atm != nullptr && turbSettings.mrf_fire_heating_on) {
    const int ghost_fire = std::min(Fire_heat_atm->nGrowVect()[0], Fire_heat_atm->nGrowVect()[1]);
    if (ghost_fire < pblh_ng) {
        amrex::Abort("sim.pbl_mrf_fire_thermal_excess reads the fire heat flux in "
                   + std::to_string(pblh_ng) + " halo columns, but the flux carries only "
                   + std::to_string(ghost_fire) + "; reduce sim.pblh_filter_passes to at most "
                   + std::to_string(ghost_fire));
    }
}

const GeometryData geom_data = geom.data();
const GpuArray<Real, AMREX_SPACEDIM> inv_cell_size_arr = geom.InvCellSizeArray();

const bool fire_corr_on = (Fire_heat_atm != nullptr) && turbSettings.mrf_fire_heating_on;
Real fire_bltop_max_pred = Real(0);
Real fire_bltop_max_corr = Real(0);
Real fire_scale_max     = Real(0);
Real fire_kin_flux_max      = Real(0);

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion()) \
    reduction(max:fire_bltop_max_pred,fire_bltop_max_corr,fire_scale_max,fire_kin_flux_max)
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

        FArrayBox bltop_pred_fab(xy_work_box, 1, The_Async_Arena());
        FArrayBox bltop_corr_fab(xy_work_box, 1, The_Async_Arena());
        IArrayBox bltop_idx_fab(xy_work_box, 1, The_Async_Arena());
        IArrayBox bltop_idx_zero_fab(xy_work_box, 1, The_Async_Arena());
        FArrayBox cgrad_t_fab(xy_work_box, 1, The_Async_Arena());
        FArrayBox cgrad_q_fab(xy_work_box, 1, The_Async_Arena());
        FArrayBox vel_scale_fab(xy_work_box, 1, The_Async_Arena());
        FArrayBox thetav_pert_fab(xy_work_box, 1, The_Async_Arena());
        FArrayBox fire_kin_flux_fab(xy_work_box, 1, The_Async_Arena());
        FArrayBox bltop_floor_fab(xy_work_box, 1, The_Async_Arena());
        const auto& bltop_pred_arr   = bltop_pred_fab.array();
        const auto& bltop_corr_arr   = bltop_corr_fab.array();
        const auto& bltop_floor_arr  = bltop_floor_fab.array();
        const auto& bltop_idx_arr        = bltop_idx_fab.array();
        const auto& bltop_idx_zero_arr   = bltop_idx_zero_fab.array();
        const auto& cgrad_t_arr       = cgrad_t_fab.array();
        const auto& cgrad_q_arr       = cgrad_q_fab.array();
        const auto& vel_scale_arr       = vel_scale_fab.array();
        const auto& thetav_pert_arr       = thetav_pert_fab.array();
        const auto& fire_kin_flux_arr   = fire_kin_flux_fab.array();

        const auto& cell_values = state_working.const_array(mfi);
        const auto& ucomp_fab = xvel.const_array(mfi);
        const auto& vcomp_fab = yvel.const_array(mfi);

        const Real RichCrit = turbSettings.pbl_mrf_critical_richardson;
        const auto& sfc_ustar_view = ustar_source->const_array(mfi);
        const auto& temp_star_arr = tstar_source->const_array(mfi);
        const auto& mol_length_arr = mo_len_src->const_array(mfi);
        const auto& temp10_avg_arr  = FaceLayers->get_surface_mean(level, 3)->const_array(mfi);
        const auto& moist10_avg_arr  = FaceLayers->get_surface_mean(level, 4)->const_array(mfi);
        const auto& land_cell_mask_arr = (FaceLayers->get_land_mask(level)) ?
                                FaceLayers->get_land_mask(level)->const_array(mfi) :
                                Array4<int>{};
        const Array4<Real const> z_node_arr = on_fitted_terrain ? z_phys_nd->array(mfi)
                                                                      : Array4<Real const>{};
        const Array4<Real const> surface_height_arr = on_fitted_terrain ? z_surface_node->const_array(mfi)
                                                                       : Array4<Real const>{};
        const PBLRecipSpacing_T boundary_layer_dz_inv{z_phys_center->const_array(mfi)};

        const Array4<Real const> fire_flux_arr = fire_corr_on
                                            ? Fire_heat_atm->const_array(mfi)
                                            : Array4<Real const>{};
        const Real fire_q_limit = turbSettings.mrf_fire_flux_threshold;

        const amrex::MultiFab* qstar_field = qstar_source;
        Array4<Real const> moist_star_arr = (qstar_field != nullptr) ? qstar_field->const_array(mfi)
                                                               : Array4<Real const>{};

        const bool ib_aware = turbSettings.pbl_immersed_aware && (terrain_mask_mf != nullptr);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!(ib_aware && on_fitted_terrain),
            "sim.pbl_immersed_aware is not supported with terrain-fitted coordinates");
        const Array4<Real const> ib_solid_arr = ib_aware ? terrain_mask_mf->const_array(mfi) : Array4<Real const>{};
        IArrayBox k_sfc_fab(xy_work_box, 1, The_Async_Arena());
        FArrayBox ib_z_fab(xy_work_box, 1, The_Async_Arena());
        FArrayBox ustar_eff_fab(xy_work_box, 1, The_Async_Arena()), tstar_eff_fab(xy_work_box, 1, The_Async_Arena());
        FArrayBox qstar_eff_fab(xy_work_box, 1, The_Async_Arena()), mo_len_eff_fab(xy_work_box, 1, The_Async_Arena());
        FArrayBox temp10_eff_fab(xy_work_box, 1, The_Async_Arena()), moist10_eff_fab(xy_work_box, 1, The_Async_Arena());
        const auto& k_sfc_arr = k_sfc_fab.array();
        const auto& ib_z_arr   = ib_z_fab.array();
        const auto& ustar_eff_arr = ustar_eff_fab.array();  const auto& tstar_eff_arr = tstar_eff_fab.array();
        const auto& qstar_eff_arr = qstar_eff_fab.array();  const auto& mo_len_eff_arr = mo_len_eff_fab.array();
        const auto& temp10_eff_arr = temp10_eff_fab.array(); const auto& moist10_eff_arr = moist10_eff_fab.array();
        {
            const Real vert_spacing_ib = geom.CellSize(2);
            const Real rough_ib = turbSettings.pbl_immersed_z0;
            const Array4<Real const>& u_ib = xvel.const_array(mfi);
            const Array4<Real const>& v_ib = yvel.const_array(mfi);
            const bool qstar_avail = (qstar_field != nullptr);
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
                    const Real u_at_ks = half_value * (u_ib(i, j, ks) + u_ib(i + 1, j, ks));
                    const Real v_at_ks = half_value * (v_ib(i, j, ks) + v_ib(i, j + 1, ks));
                    const Real wspd_at_ks = std::sqrt(u_at_ks * u_at_ks + v_at_ks * v_at_ks);
                    ustar_eff_arr(i, j, 0)  = amrex::max(VON_KARMAN * wspd_at_ks / std::log(half_value * vert_spacing_ib / rough_ib), Real(1.0e-3));
                    tstar_eff_arr(i, j, 0)  = Real(0);
                    qstar_eff_arr(i, j, 0)  = Real(0);
                    mo_len_eff_arr(i, j, 0)  = immersed_neutral_mo_len;
                    temp10_eff_arr(i, j, 0) = cell_values(i, j, ks, RhoPotTemp_comp) / cell_values(i, j, ks, ConsDensity_comp);
                    moist10_eff_arr(i, j, 0) = (moisture_active && humid_indices.qv >= 0)
                                         ? cell_values(i, j, ks, humid_indices.qv) / cell_values(i, j, ks, ConsDensity_comp) : Real(0);
                } else {
                    ustar_eff_arr(i, j, 0)  = sfc_ustar_view(i, j, 0);
                    tstar_eff_arr(i, j, 0)  = temp_star_arr(i, j, 0);
                    qstar_eff_arr(i, j, 0)  = qstar_avail ? moist_star_arr(i, j, 0) : Real(0);
                    mo_len_eff_arr(i, j, 0)  = mol_length_arr(i, j, 0);
                    temp10_eff_arr(i, j, 0) = temp10_avg_arr(i, j, 0);
                    moist10_eff_arr(i, j, 0) = moisture_active ? moist10_avg_arr(i, j, 0) : Real(0);
                }
            });
        }

        ParallelFor(xy_work_box, [=] AMREX_GPU_DEVICE(int i, int j, int) noexcept
        {
            const int  surf_k = k_sfc_arr(i, j, 0);
            const Real zib  = ib_z_arr(i, j, 0);
            amrex::ignore_unused(zib);
            const Real temp_layer = temp10_eff_arr(i, j, 0);
            const Real moist_frac = moisture_active ? moist10_eff_arr(i, j, 0) : Real(0);
            const Real tvirt_layer = temp_layer * (one + virtual_temp_coef * moist_frac);

            Real k_frac, Rib;
            int k_bltop = surf_k;

            {
                k_frac = (on_fitted_terrain)
                     ? Compute_AGL_AtCellCenter(i, j, k_bltop, surface_height_arr, z_node_arr)
                     : ((k_bltop + half_value) * geom_data.CellSize(2) - zib);
                const Real theta_virtual     = CellVirtualTheta(i, j, k_bltop, cell_values, humid_indices);
                const Real thetav_sfc = amrex::max(CellVirtualTheta(i, j, surf_k, cell_values, humid_indices), Real(1.0));
                const Real ws2 = bulk_layer_wind_sq(ucomp_fab, vcomp_fab, i, j, k_bltop, ustar_eff_arr(i,j,0),
                                                    turbSettings.enable_bulk_shear_correction,
                                                    turbSettings.bulk_shear_coeff, Real(1.0));
                Rib = GRAVITY_ACCEL * k_frac * (theta_virtual - tvirt_layer) / (ws2 * thetav_sfc);
            }

            Real zval_prev = k_frac, RichPrev = Rib;
            bool crit_reached = false;
            while (!crit_reached && ((k_bltop + 1) <= khi)) {
                zval_prev = k_frac;
                RichPrev  = Rib;
                k_bltop += 1;

                k_frac = (on_fitted_terrain)
                     ? Compute_AGL_AtCellCenter(i, j, k_bltop, surface_height_arr, z_node_arr)
                     : ((k_bltop + half_value) * geom_data.CellSize(2) - zib);
                const Real theta_virtual     = CellVirtualTheta(i, j, k_bltop, cell_values, humid_indices);
                const Real thetav_sfc = amrex::max(CellVirtualTheta(i, j, surf_k, cell_values, humid_indices), Real(1.0));
                const Real ws2 = bulk_layer_wind_sq(ucomp_fab, vcomp_fab, i, j, k_bltop, ustar_eff_arr(i,j,0),
                                                    turbSettings.enable_bulk_shear_correction,
                                                    turbSettings.bulk_shear_coeff, Real(1.0));
                Rib = GRAVITY_ACCEL * k_frac * (theta_virtual - tvirt_layer) / (ws2 * thetav_sfc);
                crit_reached = (Rib >= RichCrit);
            }

            const Real zl1 = (on_fitted_terrain)
                           ? Compute_AGL_AtCellCenter(i, j, surf_k, surface_height_arr, z_node_arr)
                           : half_value * geom_data.CellSize(2);
            const Real dz1 = (on_fitted_terrain)
                           ? Evaluate_Metric_zeta_AtCellCenter(i, j, surf_k, inv_cell_size_arr, z_node_arr) / inv_cell_size_arr[2]
                           : geom_data.CellSize(2);
            const Real z_max = (on_fitted_terrain)
                             ? Compute_AGL_AtCellCenter(i, j, khi, surface_height_arr, z_node_arr)
                             : ((khi + half_value) * geom_data.CellSize(2) - zib);
            const Real bltop_max = Real(0.9) * z_max;
            const Real bltop_min = bltop_floor(zl1, dz1);

            if (crit_reached) {
                Real bltop_interp;
                const Real rich_diff = Rib - RichPrev;
                if (RichPrev >= RichCrit) {
                    bltop_interp = zval_prev;
                } else if (std::abs(rich_diff) > Real(1.0e-10)) {
                    bltop_interp = zval_prev + (k_frac - zval_prev) / rich_diff * (RichCrit - RichPrev);
                } else {
                    bltop_interp = zval_prev;
                }
                bltop_pred_arr(i, j, 0) = amrex::max(amrex::min(bltop_interp, bltop_max), bltop_min);
                bltop_idx_arr(i, j, 0) = k_bltop;
            } else {
                bltop_pred_arr(i, j, 0) = amrex::max(amrex::min(k_frac, bltop_max), bltop_min);
                bltop_idx_arr(i, j, 0) = k_bltop;
            }
        });

        const Real cgrad_coef = turbSettings.pbl_mrf_stab_const;
        const Real sf = turbSettings.pbl_mrf_scale_factor;
        constexpr Real prt_min = Real(0.5);
        constexpr Real prt_max = Real(4.0);
        constexpr Real CGRAD_T_MAX = Real(3.0);
        constexpr Real CGRAD_Q_MAX = Real(2.e-3);
        const bool enable_mrf_nonlocal_flux = turbSettings.enable_mrf_nonlocal_flux;
        const bool enable_mrf_unclamped_perturb = turbSettings.enable_mrf_unclamped_perturb;

        const SaturationFormula saturation_formula = SolverSettings::saturation_scheme;
        ParallelFor(xy_work_box, [=,zero_dev=zero] AMREX_GPU_DEVICE(int i, int j, int) noexcept
        {
            const int  surf_k = k_sfc_arr(i, j, 0);
            const Real zib  = ib_z_arr(i, j, 0);
            amrex::ignore_unused(zib);
            const Real temp_layer  = temp10_eff_arr(i, j, 0);
            Real mo_len_val = mo_len_eff_arr(i, j, 0);
            if (std::abs(mo_len_val) < amrex::Real(1.0e-10)) {
                mo_len_val = (mo_len_val >= zero_dev) ? amrex::Real(1.0e-10) : amrex::Real(-1.0e-10);
            }

            const Real HOL = sf * bltop_pred_arr(i, j, 0) / mo_len_val;
            const Real STAB_bounded = amrex::max(amrex::min(HOL, Real(100.0)), Real(-100.0));
            const Real STAB_abs = std::abs(STAB_bounded);
            const Real quarter_exp = Real(0.25);
            const Real phi_mom = (mo_len_val > 0)
                            ? (1 + 5 * STAB_bounded)
                            : std::pow(1 + 16 * STAB_abs, -quarter_exp);
            const Real phi_mom_safe = amrex::max(phi_mom, Real(0.01));

            const Real thetav_ref = amrex::max(CellVirtualTheta(i, j, surf_k, cell_values, humid_indices), Real(1.0));
            const Real wthv_sfc = amrex::max(-ustar_eff_arr(i,j,0) * tstar_eff_arr(i,j,0), Real(0.0));
            const Real zi = amrex::max(bltop_pred_arr(i, j, 0), Real(10.0));
            const Real conv_scale = std::cbrt(GRAVITY_ACCEL / thetav_ref * zi * wthv_sfc);

            Real shear_scale = ustar_eff_arr(i, j, 0) / phi_mom_safe;

            Real conv_vel = std::cbrt(shear_scale*shear_scale*shear_scale +
                                conv_scale*conv_scale*conv_scale);

            conv_vel = amrex::max(conv_vel, Real(0.01));
            conv_vel = amrex::min(conv_vel, Real(5.0));

            constexpr Real fire_cp_dry = Real(1004.64);
            Real fire_kin_flux = zero_dev;
            if (fire_corr_on && fire_flux_arr) {
                const Real rho_sfc_cell = cell_values(i, j, surf_k, ConsDensity_comp);
                const Real fire_flux  = fire_flux_arr(i, j, 0);
                if (fire_flux > fire_q_limit && rho_sfc_cell > zero_dev) {
                    fire_kin_flux = fire_flux / (amrex::max(rho_sfc_cell, Real(1.0e-10)) * fire_cp_dry);
                }
            }
            fire_kin_flux_arr(i, j, 0) = fire_kin_flux;

            bool UNSTABLE_SFC = (mo_len_val <= zero_dev);
            const Real CGRAD_T = (UNSTABLE_SFC && enable_mrf_nonlocal_flux)
                             ? amrex::min(-cgrad_coef * ustar_eff_arr(i, j, 0) * tstar_eff_arr(i, j, 0) / conv_vel, CGRAD_T_MAX)
                             : zero_dev;

            Real CGRAD_Q = Real(0);
            if (UNSTABLE_SFC && moisture_active && enable_mrf_nonlocal_flux) {
                const Real moisture_scale = qstar_eff_arr(i, j, 0);
                const Real CGRAD_Q_uncap = -cgrad_coef * ustar_eff_arr(i, j, 0) * moisture_scale / conv_vel;
                CGRAD_Q = amrex::max(amrex::min(CGRAD_Q_uncap, CGRAD_Q_MAX), Real(0));

                if (land_cell_mask_arr) {
                    bool on_land = (land_cell_mask_arr(i,j,0) == 1);
                    if (!on_land) CGRAD_Q = zero_dev;
                }

                if (humid_indices.qv >= 0) {
                    Real qv_sfc_lev = cell_values(i, j, surf_k, humid_indices.qv) / cell_values(i, j, surf_k, ConsDensity_comp);
                    Real T_sfc_lev = getTempFromRhoRhoTheta(cell_values(i, j, surf_k, ConsDensity_comp),
                                                  cell_values(i, j, surf_k, RhoPotTemp_comp), qv_sfc_lev);
                    Real p_sfc_lev = getPressureFromRhoTheta(cell_values(i, j, surf_k, RhoPotTemp_comp), qv_sfc_lev) * Real(0.01);
                    Real qsat_sfc_lev = zero_dev;
                    atmsim_satq_water(T_sfc_lev, p_sfc_lev, qsat_sfc_lev, saturation_formula);
                    Real rh_sfc_lev = (qsat_sfc_lev > Real(1.0e-10)) ? (qv_sfc_lev / qsat_sfc_lev) : Real(0);
                    if (rh_sfc_lev > Real(0.95)) {
                        Real rh_damp = amrex::max(zero_dev, (Real(1) - rh_sfc_lev) / Real(0.05));
                        CGRAD_Q *= rh_damp;
                    }
                }
            }

            if (bltop_idx_arr(i, j, 0) <= surf_k + 1 || !enable_mrf_nonlocal_flux) {
                thetav_pert_arr(i, j, 0) = zero_dev;
            } else {
                const Real THETAV_PERT_raw = CGRAD_T + virtual_temp_coef * temp_layer * CGRAD_Q;
                const Real THETAV_PERT_capped = enable_mrf_unclamped_perturb
                                        ? THETAV_PERT_raw
                                        : amrex::min(THETAV_PERT_raw, CGRAD_T_MAX);
                thetav_pert_arr(i, j, 0) = amrex::max(THETAV_PERT_capped, zero_dev);
            }
        });

        ParallelFor(xy_work_box, [=,one_dev=one]
                    AMREX_GPU_DEVICE(int i, int j, int) noexcept
        {
            const int  surf_k = k_sfc_arr(i, j, 0);
            const Real zib  = ib_z_arr(i, j, 0);
            amrex::ignore_unused(zib);
            const Real temp_layer  = temp10_eff_arr(i, j, 0);
            const Real moist_frac = moisture_active ? moist10_eff_arr(i, j, 0) : Real(0);
            const Real tvirt_layer = temp_layer * (one + virtual_temp_coef * moist_frac)
                                 + thetav_pert_arr(i, j, 0);

            Real mo_len_val = mo_len_eff_arr(i, j, 0);
            if (std::abs(mo_len_val) < amrex::Real(1.0e-10)) {
                mo_len_val = (mo_len_val >= zero) ? amrex::Real(1.0e-10) : amrex::Real(-1.0e-10);
            }

            int k_bltop = surf_k;
            Real k_frac, Rib;
            {
                k_frac = (on_fitted_terrain)
                     ? Compute_AGL_AtCellCenter(i, j, k_bltop, surface_height_arr, z_node_arr)
                     : ((k_bltop + half_value) * geom_data.CellSize(2) - zib);
                const Real theta_virtual     = CellVirtualTheta(i, j, k_bltop, cell_values, humid_indices);
                const Real thetav_sfc = amrex::max(CellVirtualTheta(i, j, surf_k, cell_values, humid_indices), one_dev);
                const Real ws2 = bulk_layer_wind_sq(ucomp_fab, vcomp_fab, i, j, k_bltop, ustar_eff_arr(i,j,0),
                                                    turbSettings.enable_bulk_shear_correction,
                                                    turbSettings.bulk_shear_coeff, one_dev);
                Rib = GRAVITY_ACCEL * k_frac * (theta_virtual - tvirt_layer) / (ws2 * thetav_sfc);
            }
            Real zval_prev = k_frac, RichPrev = Rib;

            bool crit_reached = false;
            while (!crit_reached && ((k_bltop + 1) <= khi)) {
                zval_prev = k_frac;
                RichPrev  = Rib;
                k_bltop += 1;

                k_frac = (on_fitted_terrain)
                     ? Compute_AGL_AtCellCenter(i, j, k_bltop, surface_height_arr, z_node_arr)
                     : ((k_bltop + half_value) * geom_data.CellSize(2) - zib);
                const Real theta_virtual     = CellVirtualTheta(i, j, k_bltop, cell_values, humid_indices);
                const Real thetav_sfc = amrex::max(CellVirtualTheta(i, j, surf_k, cell_values, humid_indices), one_dev);
                const Real ws2 = bulk_layer_wind_sq(ucomp_fab, vcomp_fab, i, j, k_bltop, ustar_eff_arr(i,j,0),
                                                    turbSettings.enable_bulk_shear_correction,
                                                    turbSettings.bulk_shear_coeff, one_dev);
                Rib = GRAVITY_ACCEL * k_frac * (theta_virtual - tvirt_layer) / (ws2 * thetav_sfc);
                crit_reached = (Rib >= RichCrit);
            }

            const Real zl1 = (on_fitted_terrain)
                           ? Compute_AGL_AtCellCenter(i, j, surf_k, surface_height_arr, z_node_arr)
                           : half_value * geom_data.CellSize(2);
            const Real dz1 = (on_fitted_terrain)
                           ? Evaluate_Metric_zeta_AtCellCenter(i, j, surf_k, inv_cell_size_arr, z_node_arr) / inv_cell_size_arr[2]
                           : geom_data.CellSize(2);
            const Real z_max = (on_fitted_terrain)
                             ? Compute_AGL_AtCellCenter(i, j, khi, surface_height_arr, z_node_arr)
                             : ((khi + half_value) * geom_data.CellSize(2) - zib);
            const Real bltop_max = Real(0.9) * z_max;
            const Real bltop_min = bltop_floor(zl1, dz1);

            if (crit_reached) {
                Real bltop_interp;
                const Real rich_diff = Rib - RichPrev;
                if (RichPrev >= RichCrit) {
                    bltop_interp = zval_prev;
                } else if (std::abs(rich_diff) > Real(1.0e-10)) {
                    bltop_interp = zval_prev + (k_frac - zval_prev) / rich_diff * (RichCrit - RichPrev);
                } else {
                    bltop_interp = zval_prev;
                }
                bltop_corr_arr(i, j, 0) = amrex::max(amrex::min(bltop_interp, bltop_max), bltop_min);
                bltop_idx_arr(i, j, 0) = k_bltop;
            } else {
                bltop_corr_arr(i, j, 0) = amrex::max(amrex::min(k_frac, bltop_max), bltop_min);
                bltop_idx_arr(i, j, 0) = k_bltop;
            }
            bltop_floor_arr(i, j, 0) = bltop_min;
        });


        if (turbSettings.enable_pblh_filter) {
            ParallelFor(xy_work_box, [=] AMREX_GPU_DEVICE(int i, int j, int) noexcept {
                bltop_corr_arr(i, j, 0) += ib_z_arr(i, j, 0);
            });
            SmoothBlTopField(bltop_corr_fab, xy_tile_box,
                             turbSettings.pblh_filter_weight,
                             turbSettings.pblh_filter_passes,
                             geom.Domain(), geom.periodicity());
            ParallelFor(xy_work_box, [=] AMREX_GPU_DEVICE(int i, int j, int) noexcept {
                bltop_corr_arr(i, j, 0) = amrex::max(bltop_corr_arr(i, j, 0) - ib_z_arr(i, j, 0), bltop_floor_arr(i, j, 0));
            });
        }

        {
            auto bltop_out = bl_depth_mf.array(mfi);
            const Box& tbx = mfi.tilebox();
            ParallelFor(tbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                bltop_out(i, j, k) = bltop_corr_arr(i, j, 0) + ib_z_arr(i, j, 0);
            });
        }
        ParallelFor(column_region, [=] AMREX_GPU_DEVICE(int i, int j, int) noexcept
        {
            const int  surf_k = k_sfc_arr(i, j, 0);
            const Real zib  = ib_z_arr(i, j, 0);
            amrex::ignore_unused(zib);
            Real mo_len_val = mo_len_eff_arr(i, j, 0);
            if (std::abs(mo_len_val) < amrex::Real(1.0e-10)) {
                mo_len_val = (mo_len_val >= Real(0)) ? amrex::Real(1.0e-10) : amrex::Real(-1.0e-10);
            }

            const Real HOL = sf * bltop_corr_arr(i, j, 0) / mo_len_val;
            const Real STAB_bounded = amrex::max(amrex::min(HOL, Real(100.0)), Real(-100.0));
            const Real STAB_abs = std::abs(STAB_bounded);
            const Real quarter_exp = Real(0.25);
            const Real qnse_stable_flag = (turbSettings.enable_qnse_stability_fns) ? Real(1.0) : Real(0.0);
            const Real qnse_mom_a_d = turbSettings.qnse_stab_a_mom;
            const Real qnse_mom_b_d = turbSettings.qnse_stab_b_mom;
            const Real phi_mom = (mo_len_val > 0)
                            ? (qnse_stable_flag > Real(0.5)
                               ? (1 + qnse_mom_a_d * STAB_bounded) / (1 + qnse_mom_b_d * STAB_bounded)
                               : (1 + 5 * STAB_bounded))
                            : std::pow(1 + 16 * STAB_abs, -quarter_exp);
            const Real phi_mom_safe = amrex::max(phi_mom, Real(0.01));

            const Real thetav_ref = amrex::max(CellVirtualTheta(i, j, surf_k, cell_values, humid_indices), Real(1.0));
            const Real wthv_sfc = amrex::max(-ustar_eff_arr(i,j,0) * tstar_eff_arr(i,j,0), Real(0.0));
            const Real zi = amrex::max(bltop_corr_arr(i, j, 0), Real(10.0));
            const Real conv_scale = std::cbrt(GRAVITY_ACCEL / thetav_ref * zi * wthv_sfc);

            Real shear_scale = ustar_eff_arr(i, j, 0) / phi_mom_safe;

            Real conv_vel = std::cbrt(shear_scale*shear_scale*shear_scale +
                                conv_scale*conv_scale*conv_scale);
            conv_vel = amrex::max(conv_vel, Real(0.01));
            conv_vel = amrex::min(conv_vel, Real(5.0));

            const Real fire_kin_flux  = fire_kin_flux_arr(i, j, 0);
            const Real total_kin_flux = amrex::max(-ustar_eff_arr(i, j, 0) * tstar_eff_arr(i, j, 0) + fire_kin_flux,
                                               Real(0));
            const Real fire_scale = std::cbrt(GRAVITY_ACCEL / amrex::max(temp10_eff_arr(i, j, 0), Real(1.0))
                                              * total_kin_flux * bltop_corr_arr(i, j, 0));
            vel_scale_arr(i, j, 0) = (fire_kin_flux > Real(0)) ? amrex::max(fire_scale, conv_vel) : conv_vel;
            bool UNSTABLE_SFC = (mo_len_val <= Real(0));
            const Real CGRAD_T = (UNSTABLE_SFC && enable_mrf_nonlocal_flux)
                             ? amrex::max(amrex::min(-cgrad_coef * ustar_eff_arr(i, j, 0)
                                                     * tstar_eff_arr(i, j, 0) / conv_vel, CGRAD_T_MAX), Real(0))
                             : Real(0);

            Real CGRAD_Q = Real(0);
            if (UNSTABLE_SFC && moisture_active && enable_mrf_nonlocal_flux) {
                const Real moisture_scale = qstar_eff_arr(i, j, 0);
                const Real CGRAD_Q_uncap = -cgrad_coef * ustar_eff_arr(i, j, 0) * moisture_scale / conv_vel;
                CGRAD_Q = amrex::max(amrex::min(CGRAD_Q_uncap, CGRAD_Q_MAX), Real(0));

                if (land_cell_mask_arr) {
                    bool on_land = (land_cell_mask_arr(i,j,0) == 1);
                    if (!on_land) CGRAD_Q = Real(0);
                }

                if (humid_indices.qv >= 0) {
                    Real qv_sfc_lev = cell_values(i, j, surf_k, humid_indices.qv) / cell_values(i, j, surf_k, ConsDensity_comp);
                    Real T_sfc_lev = getTempFromRhoRhoTheta(cell_values(i, j, surf_k, ConsDensity_comp),
                                                  cell_values(i, j, surf_k, RhoPotTemp_comp), qv_sfc_lev);
                    Real p_sfc_lev = getPressureFromRhoTheta(cell_values(i, j, surf_k, RhoPotTemp_comp), qv_sfc_lev) * Real(0.01);
                    Real qsat_sfc_lev = Real(0);
                    atmsim_satq_water(T_sfc_lev, p_sfc_lev, qsat_sfc_lev, saturation_formula);
                    Real rh_sfc_lev = (qsat_sfc_lev > Real(1.0e-10)) ? (qv_sfc_lev / qsat_sfc_lev) : Real(0);
                    if (rh_sfc_lev > Real(0.95)) {
                        Real rh_damp = amrex::max(Real(0), (Real(1) - rh_sfc_lev) / Real(0.05));
                        CGRAD_Q *= rh_damp;
                    }
                }
            }

            if (bltop_idx_arr(i, j, 0) <= surf_k + 1) {
                cgrad_t_arr(i, j, 0) = Real(0);
                cgrad_q_arr(i, j, 0) = Real(0);
            } else {
                const Real bl_height = bltop_corr_arr(i, j, 0);
                if (bl_height > Real(1.0e-10)) {
                    cgrad_t_arr(i, j, 0) = (enable_mrf_nonlocal_flux) ? CGRAD_T / bl_height : Real(0);
                    cgrad_q_arr(i, j, 0) = (enable_mrf_nonlocal_flux && moisture_active) ? CGRAD_Q / bl_height : Real(0);
                } else {
                    cgrad_t_arr(i, j, 0) = Real(0);
                    cgrad_q_arr(i, j, 0) = Real(0);
                }
            }
        });
        constexpr Real RichCrit_zero = Real(0);
        ParallelFor(column_region, [=,one_dev=one]
                    AMREX_GPU_DEVICE(int i, int j, int) noexcept
        {
            const int  surf_k = k_sfc_arr(i, j, 0);
            const Real zib  = ib_z_arr(i, j, 0);
            amrex::ignore_unused(zib);
            const Real temp_layer  = temp10_eff_arr(i, j, 0);
            const Real moist_frac = moisture_active ? moist10_eff_arr(i, j, 0) : zero;
            const Real tvirt_layer = temp_layer * (one + virtual_temp_coef * moist_frac);
            const Real tvirt_layer_enh = tvirt_layer + thetav_pert_arr(i, j, 0);

            int k_bltop_zero = surf_k;
            Real z_zero_ri, Rich_zero;
            {
                z_zero_ri = (on_fitted_terrain)
                          ? Compute_AGL_AtCellCenter(i, j, k_bltop_zero, surface_height_arr, z_node_arr)
                          : ((k_bltop_zero + half_value) * geom_data.CellSize(2) - zib);
                const Real theta_virtual     = CellVirtualTheta(i, j, k_bltop_zero, cell_values, humid_indices);
                const Real thetav_sfc = amrex::max(CellVirtualTheta(i, j, surf_k, cell_values, humid_indices), one_dev);
                const Real ws2 = bulk_layer_wind_sq(ucomp_fab, vcomp_fab, i, j, k_bltop_zero, ustar_eff_arr(i,j,0),
                                                    turbSettings.enable_bulk_shear_correction,
                                                    turbSettings.bulk_shear_coeff, one_dev);
                Rich_zero = GRAVITY_ACCEL * z_zero_ri * (theta_virtual - tvirt_layer_enh) / (ws2 * thetav_sfc);
            }

            bool crit_reached_zero = false;
            while (!crit_reached_zero && ((k_bltop_zero + 1) <= khi)) {
                k_bltop_zero += 1;
                z_zero_ri = (on_fitted_terrain)
                          ? Compute_AGL_AtCellCenter(i, j, k_bltop_zero, surface_height_arr, z_node_arr)
                          : ((k_bltop_zero + half_value) * geom_data.CellSize(2) - zib);
                const Real theta_virtual     = CellVirtualTheta(i, j, k_bltop_zero, cell_values, humid_indices);
                const Real thetav_sfc = amrex::max(CellVirtualTheta(i, j, surf_k, cell_values, humid_indices), one_dev);
                const Real ws2 = bulk_layer_wind_sq(ucomp_fab, vcomp_fab, i, j, k_bltop_zero, ustar_eff_arr(i,j,0),
                                                    turbSettings.enable_bulk_shear_correction,
                                                    turbSettings.bulk_shear_coeff, one_dev);
                Rich_zero = GRAVITY_ACCEL * z_zero_ri * (theta_virtual - tvirt_layer_enh) / (ws2 * thetav_sfc);
                crit_reached_zero = (Rich_zero >= RichCrit_zero);
            }

            if (crit_reached_zero) {
                bltop_idx_zero_arr(i, j, 0) = k_bltop_zero;
            } else {
                bltop_idx_zero_arr(i, j, 0) = k_bltop_zero;
            }
        });

        if (fire_corr_on) {
            fire_bltop_max_pred = amrex::max(fire_bltop_max_pred, bltop_pred_fab.max<RunOn::Device>(0));
            fire_bltop_max_corr = amrex::max(fire_bltop_max_corr, bltop_corr_fab.max<RunOn::Device>(0));
            fire_scale_max     = amrex::max(fire_scale_max,     vel_scale_fab.max<RunOn::Device>(0));
            fire_kin_flux_max      = amrex::max(fire_kin_flux_max,      fire_kin_flux_fab.max<RunOn::Device>(0));
        }


        const Array4<Real>& eddy_k_arr = mixCoeffMf.array(mfi);

        bool cons_dirichlet_bottom = ((edge_rec_ptr[BoundaryFieldIds::state_bc].lo(2) == AtmSimBCType::ext_dir));
        bool cons_dirichlet_top = ((edge_rec_ptr[BoundaryFieldIds::state_bc].hi(2) == AtmSimBCType::ext_dir));
        bool xvel_dirichlet_bottom = ((edge_rec_ptr[BoundaryFieldIds::x_vel_bc].lo(2) == AtmSimBCType::ext_dir));
        bool xvel_dirichlet_top = ((edge_rec_ptr[BoundaryFieldIds::x_vel_bc].hi(2) == AtmSimBCType::ext_dir));
        bool yvel_dirichlet_bottom = ((edge_rec_ptr[BoundaryFieldIds::y_vel_bc].lo(2) == AtmSimBCType::ext_dir));
        bool yvel_dirichlet_top = ((edge_rec_ptr[BoundaryFieldIds::y_vel_bc].hi(2) == AtmSimBCType::ext_dir));

        const auto& dxInv = geom.InvCellSizeArray();
        const Real inv_stretched_dz = geom.InvCellSize(2);
        const int dom_k_min   = geom.Domain().smallEnd(2);
        const int dom_k_max   = geom.Domain().bigEnd(2);

        const amrex::Real pbl_blend_extent = turbSettings.pbl_blend_scale;
        const amrex::Real blend_cs_coef     = turbSettings.pbl_blend_smag_const;
        const amrex::Real blend_c_limit   = turbSettings.pbl_blend_coeff_cap;
        const amrex::Real scalar_schmidt = turbSettings.pbl_mrf_turb_schmidt_num;
        const amrex::Real prt_in     = turbSettings.turb_prandtl_num;
        const amrex::Real dx_len = CellSpacingArray(geom)[0];
        const bool has_map_factor = (mf_m[0] != nullptr && mf_m[1] != nullptr);
        const Array4<const Real> mf_scale_x = (has_map_factor) ? mf_m[0]->const_array(mfi) : Array4<const Real>{};
        const Array4<const Real> mf_scale_y = (has_map_factor) ? mf_m[1]->const_array(mfi) : Array4<const Real>{};

        ParallelFor(gbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            const int  surf_k = k_sfc_arr(i, j, 0);
            const Real zib  = ib_z_arr(i, j, 0);
            amrex::ignore_unused(zib);
            Real mo_len_val = mo_len_eff_arr(i, j, 0);
            if (std::abs(mo_len_val) < amrex::Real(1.0e-10)) {
                mo_len_val = (mo_len_val >= Real(0)) ? amrex::Real(1.0e-10) : amrex::Real(-1.0e-10);
            }

            const Real k_frac = (on_fitted_terrain)
                            ? Compute_AGL_AtCellCenter(i, j, k, surface_height_arr, z_node_arr)
                            : ((k + half_value) * geom_data.CellSize(2) - zib);
            const Real rho = cell_values(i, j, k, ConsDensity_comp);
            if (rho <= Real(0) || k < surf_k) {
                eddy_k_arr(i, j, k, EddyCoeffIds::Viscosity_v)   = Real(0);
                eddy_k_arr(i, j, k, EddyCoeffIds::PotTemp_v) = Real(0);
                eddy_k_arr(i, j, k, EddyCoeffIds::Q_v)     = Real(0);
                eddy_k_arr(i, j, k, EddyCoeffIds::Tracer_v) = Real(0);
                eddy_k_arr(i, j, k, EddyCoeffIds::CountergradPotTemp_v) = Real(0);
                eddy_k_arr(i, j, k, EddyCoeffIds::CountergradMoist_v) = Real(0);
                eddy_k_arr(i, j, k, EddyCoeffIds::MixingLength) = Real(0);
                return;
            }
            const Real metric_zeta = (on_fitted_terrain)
                                  ? Evaluate_Metric_zeta_AtCellCenter(i, j, k, dxInv, z_node_arr) : Real(1);
            const Real dz_metric = metric_zeta / inv_stretched_dz;

            constexpr Real liq_thresh = Real(1.0e-4);
            Real liq_mix = Real(0);
            Real ice_mix = Real(0);
            if (moisture_active) {
                if (humid_indices.qc >= 0) {
                    liq_mix = cell_values(i, j, k, humid_indices.qc) / rho;
                }
                if (humid_indices.qi >= 0) {
                    ice_mix = cell_values(i, j, k, humid_indices.qi) / rho;
                }
            }
            const Real total_cloud = liq_mix + ice_mix;
            const bool cloud_present = turbSettings.enable_mrf_cloud_correction && (total_cloud > liq_thresh);

            const int bltop_idx_extent = turbSettings.pbl_mrf_alt_extent_index ? bltop_idx_zero_arr(i, j, 0) : bltop_idx_arr(i, j, 0);

            if (k < bltop_idx_extent) {
                const Real HOL = sf * bltop_corr_arr(i, j, 0) / mo_len_val;
                const Real STAB_bounded = amrex::max(amrex::min(HOL, Real(100.0)), Real(-100.0));
                const Real STAB_abs = std::abs(STAB_bounded);

                const Real quarter_exp = Real(0.25);
                const Real qnse_stable_flag = (turbSettings.enable_qnse_stability_fns) ? Real(1.0) : Real(0.0);
                const Real qnse_mom_a_d = turbSettings.qnse_stab_a_mom;
                const Real qnse_mom_b_d = turbSettings.qnse_stab_b_mom;
                const Real qnse_heat_a_d = turbSettings.qnse_stab_a_heat;
                const Real qnse_heat_b_d = turbSettings.qnse_stab_b_heat;
                const Real phi_mom = (mo_len_val > 0)
                                ? (qnse_stable_flag > Real(0.5)
                                   ? (1 + qnse_mom_a_d * STAB_bounded) / (1 + qnse_mom_b_d * STAB_bounded)
                                   : (1 + 5 * STAB_bounded))
                                : std::pow(1 + 16 * STAB_abs, -quarter_exp);
                const Real phit = (mo_len_val > 0)
                                ? (qnse_stable_flag > Real(0.5)
                                   ? (1 + qnse_heat_a_d * STAB_bounded) / (1 + qnse_heat_b_d * STAB_bounded)
                                   : (1 + 5 * STAB_bounded))
                                : std::pow(1 + 16 * STAB_abs, -Real(0.5));

                Real phi_heat_cloud = phit;
                Real phi_mom_cloud = phi_mom;
                if (cloud_present && mo_len_val > Real(0)) {
                    Real cloud_damp = Real(1) - Real(0.15) * amrex::min(total_cloud / liq_thresh, Real(1));
                    if (qnse_stable_flag > Real(0.5)) {
                        phi_mom_cloud = ((1 + qnse_mom_a_d * STAB_bounded * cloud_damp) / (1 + qnse_mom_b_d * STAB_bounded));
                        phi_heat_cloud = ((1 + qnse_heat_a_d * STAB_bounded * cloud_damp) / (1 + qnse_heat_b_d * STAB_bounded));
                    } else {
                        phi_mom_cloud = Real(1) + Real(5.0) * cloud_damp * sf * bltop_corr_arr(i, j, 0) / mo_len_val;
                        phi_heat_cloud = Real(1) + Real(5.0) * cloud_damp * sf * bltop_corr_arr(i, j, 0) / mo_len_val;
                    }
                } else if (cloud_present && mo_len_val <= Real(0)) {
                    Real cloud_stab_factor = Real(1.0) + Real(0.05) * amrex::min(total_cloud / liq_thresh, Real(1));
                    phi_mom_cloud = std::pow(Real(1) + Real(16.0) * STAB_abs / cloud_stab_factor, -quarter_exp);
                    phi_heat_cloud = std::pow(Real(1) + Real(16.0) * STAB_abs / cloud_stab_factor, -Real(0.5));
                }

                const Real phi_mom_eff = phi_mom_cloud;
                const Real phi_heat_eff = phi_heat_cloud;

                Real prt_ref = phi_heat_eff / phi_mom_eff;
                const Real Prt = amrex::min(amrex::max(prt_ref + cgrad_coef * VON_KARMAN * sf, prt_min), prt_max);

                const Real conv_vel = vel_scale_arr(i, j, 0);

                const Real zl1 = (on_fitted_terrain)
                               ? Compute_AGL_AtCellCenter(i, j, surf_k, surface_height_arr, z_node_arr)
                               : ((surf_k + half_value) * geom_data.CellSize(2) - zib);
                const Real bl_height = bltop_corr_arr(i, j, 0);
                const Real bltop_rel = amrex::max(bl_height - zl1, Real(1.0e-4));
                const Real zfac_val = amrex::max(Real(1) - (k_frac - zl1) / bltop_rel, Real(1.0e-8));

                eddy_k_arr(i, j, k, EddyCoeffIds::Viscosity_v)   = rho * conv_vel * VON_KARMAN * k_frac * zfac_val * zfac_val;
                eddy_k_arr(i, j, k, EddyCoeffIds::PotTemp_v) = eddy_k_arr(i, j, k, EddyCoeffIds::Viscosity_v) / Prt;
                eddy_k_arr(i, j, k, EddyCoeffIds::Q_v) = eddy_k_arr(i, j, k, EddyCoeffIds::PotTemp_v);
                eddy_k_arr(i, j, k, EddyCoeffIds::Tracer_v) = eddy_k_arr(i, j, k, EddyCoeffIds::PotTemp_v);
            } else if (k >= bltop_idx_extent) {
                const Real lambda = Real(150.0);
                const Real mix_len = (VON_KARMAN * k_frac * lambda) / (VON_KARMAN * k_frac + lambda);
                Real vert_grad_theta, dudz, dvdz;
                ColumnVerticalGradients(i, j, k, ucomp_fab, vcomp_fab, cell_values, dom_k_min, dom_k_max, boundary_layer_dz_inv(i,j,k),
                                              cons_dirichlet_bottom, cons_dirichlet_top, xvel_dirichlet_bottom,
                                              xvel_dirichlet_top, yvel_dirichlet_bottom, yvel_dirichlet_top, vert_grad_theta,
                                              dudz, dvdz, humid_indices, bl_strat);

                const Real u_shear_safe = (k < dom_k_max) ? dudz : Real(0);
                const Real v_shear_safe = (k < dom_k_max) ? dvdz : Real(0);
                const Real shear_sq = u_shear_safe * u_shear_safe + v_shear_safe * v_shear_safe;
                const Real shear_sq_safe = std::max(shear_sq, Real(1.0e-8));
                const Real theta_virtual     = amrex::max(CellVirtualTheta(i, j, k,   cell_values, humid_indices), Real(1.0));
                const Real thetav_grad_z = vert_grad_theta;

                Real grad_rich = GRAVITY_ACCEL / theta_virtual * thetav_grad_z / shear_sq_safe;
                grad_rich = std::max(std::min(grad_rich, Real(100.0)), -Real(100.0));

                const Real grad_rich_safe = amrex::max(grad_rich, -Real(100.0));
                const Real sqrt_neg_rich = std::sqrt(std::abs(grad_rich_safe));
                Real Pr = Real(1) + Real(2.1) * grad_rich;
                const Real fm = (grad_rich_safe > 0)
                              ? Real(1) / ((Real(1) + Real(5.0) * grad_rich_safe) * (Real(1) + Real(5.0) * grad_rich_safe))
                              : 1 - 8 * grad_rich_safe / (1 + Real(1.746) * sqrt_neg_rich);
                const Real ft = (grad_rich_safe > 0)
                              ? Real(1) / ((Real(1) + Real(5.0) * grad_rich_safe) * (Real(1) + Real(5.0) * grad_rich_safe))
                              : 1 - 8 * grad_rich_safe / (1 + Real(1.286) * sqrt_neg_rich);
                const Real mix_shear = rho * mix_len * mix_len * std::sqrt(shear_sq);

                Pr = std::max(amrex::Real(0.25), std::min(Pr, Real(4.0)));

                const Real prandtl_mom = (grad_rich_safe > 0) ? Pr : Real(1);

                eddy_k_arr(i, j, k, EddyCoeffIds::Viscosity_v)   = mix_shear * fm * prandtl_mom;
                eddy_k_arr(i, j, k, EddyCoeffIds::PotTemp_v) = mix_shear * ft;
                eddy_k_arr(i, j, k, EddyCoeffIds::Q_v)     = eddy_k_arr(i, j, k, EddyCoeffIds::PotTemp_v);
                eddy_k_arr(i, j, k, EddyCoeffIds::Tracer_v) = eddy_k_arr(i, j, k, EddyCoeffIds::PotTemp_v);
            }

            if (pbl_blend_extent > 0.0) {
                const Real rho_recip = Real(1.0) / rho;
                const Real dx_len_phys = (has_map_factor) ? dx_len / std::sqrt(mf_scale_x(i,j,0) * mf_scale_y(i,j,0)) : dx_len;

                eddy_k_arr(i, j, k, EddyCoeffIds::PotTemp_v) = rho * pbl_blend_capped(
                    eddy_k_arr(i, j, k, EddyCoeffIds::PotTemp_v) * rho_recip,
                    dx_len_phys, pbl_blend_extent, blend_cs_coef, blend_c_limit,
                    amrex::Real(-1.0), BlendCeiling::PowerLaw);

                eddy_k_arr(i, j, k, EddyCoeffIds::Q_v) = rho * pbl_blend_capped(
                    eddy_k_arr(i, j, k, EddyCoeffIds::Q_v) * rho_recip,
                    dx_len_phys, pbl_blend_extent, blend_cs_coef, blend_c_limit,
                    amrex::Real(-1.0), BlendCeiling::PowerLaw);

                eddy_k_arr(i, j, k, EddyCoeffIds::Tracer_v) = rho * pbl_blend_capped(
                    eddy_k_arr(i, j, k, EddyCoeffIds::Tracer_v) * rho_recip,
                    dx_len_phys, pbl_blend_extent, blend_cs_coef, blend_c_limit,
                    amrex::Real(-1.0), BlendCeiling::PowerLaw);
            }

            Real rhoDiffMin, rhoDiffMax;
            if (turbSettings.pbl_mrf_fine_bounds) {
                constexpr Real ckz  = Real(0.001);
                constexpr Real DiffMax = Real(1000.0);
                rhoDiffMin = ckz * dz_metric * rho;
                rhoDiffMax = rho * DiffMax;
            } else {
                constexpr Real DiffMin = Real(0.1);
                constexpr Real DiffMax = Real(300.0);
                rhoDiffMin = rho * DiffMin;
                rhoDiffMax = rho * DiffMax;
            }

            eddy_k_arr(i, j, k, EddyCoeffIds::Viscosity_v) = std::max(
                std::min(eddy_k_arr(i, j, k, EddyCoeffIds::Viscosity_v), rhoDiffMax), rhoDiffMin);
            eddy_k_arr(i, j, k, EddyCoeffIds::PotTemp_v) = std::max(
                std::min(eddy_k_arr(i, j, k, EddyCoeffIds::PotTemp_v), rhoDiffMax), rhoDiffMin);
            eddy_k_arr(i, j, k, EddyCoeffIds::Q_v) = std::max(
                std::min(eddy_k_arr(i, j, k, EddyCoeffIds::Q_v), rhoDiffMax), rhoDiffMin);
            eddy_k_arr(i, j, k, EddyCoeffIds::Tracer_v) = std::max(
                std::min(eddy_k_arr(i, j, k, EddyCoeffIds::Tracer_v), rhoDiffMax), rhoDiffMin);
            if (scalar_schmidt > Real(0)) {
                eddy_k_arr(i, j, k, EddyCoeffIds::Tracer_v) *= prt_in / scalar_schmidt;
            }
            eddy_k_arr(i, j, k, EddyCoeffIds::MixingLength) = bltop_corr_arr(i, j, 0) + zib;

            if (k < bltop_idx_extent) {
                eddy_k_arr(i, j, k, EddyCoeffIds::CountergradPotTemp_v) = cgrad_t_arr(i, j, 0);
                eddy_k_arr(i, j, k, EddyCoeffIds::CountergradMoist_v) = cgrad_q_arr(i, j, 0);
            } else {
                eddy_k_arr(i, j, k, EddyCoeffIds::CountergradPotTemp_v) = Real(0);
                eddy_k_arr(i, j, k, EddyCoeffIds::CountergradMoist_v) = Real(0);
            }
        });

        ParallelFor(column_region, [=] AMREX_GPU_DEVICE(int i, int j, int ) noexcept
        {
            eddy_k_arr(i, j, klo-1, EddyCoeffIds::Viscosity_v  ) = eddy_k_arr(i, j, klo, EddyCoeffIds::Viscosity_v  );
            eddy_k_arr(i, j, klo-1, EddyCoeffIds::PotTemp_v) = eddy_k_arr(i, j, klo, EddyCoeffIds::PotTemp_v);
            eddy_k_arr(i, j, klo-1, EddyCoeffIds::Q_v    ) = eddy_k_arr(i, j, klo, EddyCoeffIds::Q_v    );
            eddy_k_arr(i, j, klo-1, EddyCoeffIds::Tracer_v) = eddy_k_arr(i, j, klo, EddyCoeffIds::Tracer_v);
            eddy_k_arr(i, j, klo-1, EddyCoeffIds::CountergradPotTemp_v) = eddy_k_arr(i, j, klo, EddyCoeffIds::CountergradPotTemp_v);
            eddy_k_arr(i, j, klo-1, EddyCoeffIds::CountergradMoist_v) = eddy_k_arr(i, j, klo, EddyCoeffIds::CountergradMoist_v);
            eddy_k_arr(i, j, klo-1, EddyCoeffIds::MixingLength) = eddy_k_arr(i, j, klo, EddyCoeffIds::MixingLength);
            eddy_k_arr(i, j, khi+1, EddyCoeffIds::Viscosity_v  ) = eddy_k_arr(i, j, khi, EddyCoeffIds::Viscosity_v  );
            eddy_k_arr(i, j, khi+1, EddyCoeffIds::PotTemp_v) = eddy_k_arr(i, j, khi, EddyCoeffIds::PotTemp_v);
            eddy_k_arr(i, j, khi+1, EddyCoeffIds::Q_v    ) = eddy_k_arr(i, j, khi, EddyCoeffIds::Q_v    );
            eddy_k_arr(i, j, khi+1, EddyCoeffIds::Tracer_v) = eddy_k_arr(i, j, khi, EddyCoeffIds::Tracer_v);
            eddy_k_arr(i, j, khi+1, EddyCoeffIds::CountergradPotTemp_v) = eddy_k_arr(i, j, khi, EddyCoeffIds::CountergradPotTemp_v);
            eddy_k_arr(i, j, khi+1, EddyCoeffIds::CountergradMoist_v) = eddy_k_arr(i, j, khi, EddyCoeffIds::CountergradMoist_v);
            eddy_k_arr(i, j, khi+1, EddyCoeffIds::MixingLength) = eddy_k_arr(i, j, khi, EddyCoeffIds::MixingLength);
        });
    }

    if (fire_corr_on) {
        ParallelDescriptor::ReduceRealMax({fire_bltop_max_pred, fire_bltop_max_corr,
                                           fire_scale_max, fire_kin_flux_max});
        amrex::Print() << "[MRF FIRE] level " << level << " fire w* boost"
                       << "  pblh_predictor_max=" << fire_bltop_max_pred << " m"
                       << "  pblh_corrector_max=" << fire_bltop_max_corr << " m"
                       << "  wstar_max=" << fire_scale_max << " m/s"
                       << "  kbfs_fire_max=" << fire_kin_flux_max << " K m/s\n";
    }

    FaceLayers->set_bl_height(level, bl_depth_mf);
}
