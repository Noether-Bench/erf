#include <ATMSIM_SLAND.H>
#include <algorithm>
#include "ATMSIM_SLAND_DefaultParams.H"
#include "ATMSIM_STATE_LAW.H"
#include "ATMSIM_HorizontalTiles.H"
#include "AtmSim_Constants.H"
#include "AtmSim_PlanarBoundary.H"
#include "ATMSIM_SaturationUtils.H"
#include "ATMSIM_SurfaceKindInterp.H"
#include <AMReX_PlotFileUtil.H>
#include "ATMSIM.H"
#include <array>
#include <iomanip>
#include <limits>
#include <optional>
#include <set>
#include <sstream>
#include <AMReX_Math.H>

using namespace amrex;

void SLM::exchange_coeffs (const amrex::MFIter &mfi, SLandCellFailure* fail)
{
    const int d_top_layer = k_top_lsm;
    const Real dt = m_time_step;

    auto box = mfi.tilebox();

    auto land_mask_arr = is_land_field.const_array(mfi);

    auto t_sfc_view = t_sfc_mf.const_array(mfi);
    auto qsfc_view = q_topsoil.const_array(mfi);

    auto displace_hgt_arr = displacement_height.const_array(mfi);
    auto roughlen_surf_arr = roughlen_surf.const_array(mfi);

    auto mix_ratio_arr = lsm_var_fields[LsmVar_SLAND::ref_humidity_id]->const_array(mfi);

    auto ustar_cell_view = lsm_var_fields[LsmVar_SLAND::ustar]->array(mfi);
    auto temp_scale_arr = lsm_var_fields[LsmVar_SLAND::temp_star]->array(mfi);

    auto air_ref_temp_arr  = lsm_var_fields[LsmVar_SLAND::tref]->const_array(mfi);
    auto wind_u_ref_arr  = lsm_var_fields[LsmVar_SLAND::wind_ref_x]->const_array(mfi);
    auto wind_v_ref_arr  = lsm_var_fields[LsmVar_SLAND::ref_wind_y]->const_array(mfi);
    auto p_ref_arr  = lsm_var_fields[LsmVar_SLAND::pref]->const_array(mfi);

    auto res_a_arr = r_a.array(mfi);

    auto ref_dist_arr = ref_height_field.array(mfi);

    auto bnd_flux_u_arr  = lsm_var_fields[LsmVar_SLAND::bottom_flux_u]->array(mfi);
    auto bnd_flux_v_arr  = lsm_var_fields[LsmVar_SLAND::bottom_flux_v]->array(mfi);

    constexpr amrex::Real stab_m_const = -1.574;
    constexpr amrex::Real stab_h_const = -0.465;
    const amrex::Real xm = std::sqrt(std::sqrt(one - amrex::Real(16.0)*stab_m_const));
    const amrex::Real xh = std::sqrt(std::sqrt(one - amrex::Real(16.0)*stab_h_const));

    constexpr amrex::Real error_tol = 0.01;
    constexpr amrex::Real kk = 0.4;
    constexpr int max_iter_count = 10;

    auto potential_temp = [] AMREX_GPU_DEVICE (const amrex::Real &temp, const amrex::Real &pres) -> amrex::Real {
        return temp * std::pow(amrex::Real(1000.0)/pres, R_d / dry_spheat);
    };
    auto xx = [] AMREX_GPU_DEVICE (const amrex::Real &yy) -> amrex::Real {
        return std::sqrt(std::sqrt(one - amrex::Real(16.0) * yy));
    };
    auto stab_psi_m1 = [] AMREX_GPU_DEVICE (const amrex::Real &x, const amrex::Real &x0) -> amrex::Real {
        return two * std::log((one + x) / (one + x0)) + std::log((one + x*x) / (one + x0*x0)) - two*(std::atan(x)-std::atan(x0));
    };
    auto stab_psi_h1 = [] AMREX_GPU_DEVICE (const amrex::Real &x, const amrex::Real &x0) -> amrex::Real {
        return two * std::log((one + x*x) / (one + x0*x0));
    };
    auto const stab_psi_m2 = [=] AMREX_GPU_DEVICE (const amrex::Real &xsi, const amrex::Real &stab_m_ref, const amrex::Real &xm0) -> amrex::Real {
        return std::log(stab_m_const / stab_m_ref) - stab_psi_m1(xm, xm0) + amrex::Real(1.14)*(std::pow(-xsi, amrex::Real(0.3333)) - std::pow(-stab_m_const, amrex::Real(0.3333)));
    };
    auto const stab_psi_h2 = [=] AMREX_GPU_DEVICE (const amrex::Real &xsi, const amrex::Real &stab_h_ref, const amrex::Real &xh0) -> amrex::Real {
        return std::log(stab_h_const / stab_h_ref) - stab_psi_h1(xh, xh0) + amrex::Real(0.8)*(std::pow(-xsi, amrex::Real(0.3333)) - std::pow(-stab_h_const, amrex::Real(0.3333)));
    };
    auto stab_psi_m3 = [] AMREX_GPU_DEVICE (const amrex::Real &xsi, const amrex::Real &stab_m_ref) -> amrex::Real {
        return -amrex::Real(5.0) * (xsi - stab_m_ref);
    };
    auto stab_psi_h3 = [] AMREX_GPU_DEVICE (const amrex::Real &xsi, const amrex::Real &stab_h_ref) -> amrex::Real {
        return -amrex::Real(5.0) * (xsi - stab_h_ref);
    };
    auto stab_psi_m4 = [] AMREX_GPU_DEVICE (const amrex::Real &xsi, const amrex::Real &stab_m_ref) -> amrex::Real {
        return std::log(amrex::Math::powi<5>(xsi) / stab_m_ref) + amrex::Real(5.0) * (one - stab_m_ref) + xsi - one;
    };
    auto stab_psi_h4 = [] AMREX_GPU_DEVICE (const amrex::Real &xsi, const amrex::Real &stab_h_ref) -> amrex::Real {
        return std::log(amrex::Math::powi<5>(xsi) / stab_h_ref) + amrex::Real(5.0) * (one - stab_h_ref) + xsi - one;
    };

    ParallelFor( box, [=] AMREX_GPU_DEVICE (int i, int j, int)
    {
        if (land_mask_arr(i, j, 0) != 1) {
            return;
        }

        amrex::Real tsp = potential_temp(t_sfc_view(i, j, 0), p_ref_arr(i, j, 0));
        amrex::Real thp = potential_temp(air_ref_temp_arr(i, j, 0), p_ref_arr(i, j, 0));

        amrex::Real vel;
        if ((thp - tsp) >= zero)
        {
            vel = std::max(amrex::Real(half_value), std::sqrt(amrex::Math::powi<2>(wind_u_ref_arr(i, j, 0)) + amrex::Math::powi<2>(wind_v_ref_arr(i, j, 0))));
        }
        else
        {
            vel = std::max(amrex::Real(half_value), std::sqrt(amrex::Math::powi<2>(wind_u_ref_arr(i, j, 0)) + amrex::Math::powi<2>(wind_v_ref_arr(i, j, 0))));
        }
        const Real zref_dist = ref_dist_arr(i,j,0);

        amrex::Real r = 9.81 / tsp * (thp * (1.0 + virtual_temp_coef * mix_ratio_arr(i, j, 0)) - tsp * (1.0 + virtual_temp_coef * qsfc_view(i, j, 0))) * (zref_dist - displace_hgt_arr(i, j, 0)) / (vel*vel);
        r = std::max(amrex::Real(-10.0), std::min(r, amrex::Real(half_value)));
        amrex::Real xsi, fm, fh, stab_index_prev;
        amrex::Real stab_m_ref, stab_h_ref;
        amrex::Real mom_exch_coef, heat_exch_coef;

        amrex::Real roughlen_adj = roughlen_surf_arr(i, j, 0) * std::pow(one + vel/amrex::Real(10.0), amrex::Real(-0.6));
        amrex::Real zt0 = 0.135 * roughlen_adj;

        if (!(zref_dist - displace_hgt_arr(i, j, 0) > zero)) {
            sland_record_failure(fail, SLandCellFailure::ref_below_disp_height, i, j,
                               zref_dist, displace_hgt_arr(i, j, 0));
            return;
        }
        amrex::Real z0h = roughlen_adj / (zref_dist - displace_hgt_arr(i, j, 0));
        amrex::Real zTh = zt0 / (zref_dist - displace_hgt_arr(i, j, 0));

        amrex::Real log_inv_z0m = std::log(one / z0h);
        amrex::Real log_inv_z0h = std::log(one / zTh);

        if (r > zero)
        {
            xsi = r * log_inv_z0m / (one - amrex::Real(5.0) * std::min(amrex::Real(0.19),r));
        }
        else
        {
            xsi = r*log_inv_z0m;
        }

        int niter = 0;
        amrex::Real error = 1000.0;

        while (error > error_tol && niter < max_iter_count)
        {
            stab_index_prev = xsi;
            niter++;
            stab_m_ref = z0h * xsi;
            stab_h_ref = zTh * xsi;

            if (xsi < -0.01)
            {
                if (xsi >= stab_m_const)
                {
                    fm = log_inv_z0m - stab_psi_m1(xx(xsi), xx(stab_m_ref));
                }
                else
                {
                    fm = stab_psi_m2(xsi, stab_m_ref, xx(stab_m_ref));
                }

                if (xsi >= stab_h_const)
                {
                    fh = log_inv_z0h - stab_psi_h1(xx(xsi), xx(stab_h_ref));
                }
                else
                {
                    fh = stab_psi_h2(xsi, stab_h_ref, xx(stab_h_ref));
                }
            }
            else if (xsi > 0.01)
            {
                if (xsi <= one)
                {
                    fm = log_inv_z0m - stab_psi_m3(xsi, stab_m_ref);
                    fh = log_inv_z0h - stab_psi_h3(xsi, stab_h_ref);
                }
                else
                {
                    fm = stab_psi_m4(xsi, stab_m_ref);
                    fh = stab_psi_h4(xsi, stab_h_ref);
                }
            }
            else
            {
                fm = log_inv_z0m;
                fh = log_inv_z0h;
            }

            xsi = r * fm * fm / fh;
            error = std::abs(xsi - stab_index_prev);
        }

        amrex::Real fm0 = std::sqrt((kk*kk)*vel*dt / half_value / zref_dist);
        fm = std::max(fm0, fm);
        fh = std::max(fh, fh/fm*fm0);

        mom_exch_coef = (kk*kk) / (fm*fm);
        heat_exch_coef = (kk*kk) / fm / fh;
        ustar_cell_view(i, j, 0) = std::sqrt(mom_exch_coef) * vel;

        ustar_cell_view(i, j, 0) = std::sqrt(ustar_cell_view(i, j, 0) * ustar_cell_view(i, j, 0)+amrex::Real(0.05)*amrex::Real(0.05));
        temp_scale_arr(i, j, 0) = -kk * (thp - tsp) / fh;

        mom_exch_coef = amrex::Math::powi<2>(ustar_cell_view(i, j, 0)/vel);
        heat_exch_coef = (kk/fh) * (ustar_cell_view(i, j, 0)/vel);
        amrex::ignore_unused(heat_exch_coef);

        res_a_arr(i, j, 0) = fh / kk / ustar_cell_view(i, j, 0);

        amrex::Real wind_speed_copy = vel;
        auto surface_stress = [&] (amrex::Real wind_comp) -> amrex::Real {
            return -1.0 * mom_exch_coef * wind_speed_copy * wind_comp * (100.0 * p_ref_arr(i, j, 0) / 287.0 / air_ref_temp_arr(i, j, 0));
        };
        amrex::Real stress_x_sfc = surface_stress(wind_u_ref_arr(i, j, 0));
        amrex::Real stress_y_sfc = surface_stress(wind_v_ref_arr(i, j, 0));

        bnd_flux_u_arr(i, j, d_top_layer) = stress_x_sfc;
        bnd_flux_v_arr(i, j, d_top_layer) = stress_y_sfc;
        ustar_cell_view(i, j, d_top_layer) = ustar_cell_view(i, j, 0);
        temp_scale_arr(i, j, d_top_layer) = temp_scale_arr(i, j, 0);
    });
}

void SLM::compute_resistances (const amrex::MFIter &mfi)
{
    const int d_top_layer = k_top_lsm;
    const int d_num_layers = m_soil_layer_count;
    const Real d_roughlen_soil = soil_roughness_length;
    const Real d_temp_opt = optimal_temp;
    const Real d_max_stom_res = max_canopy_resist;

    auto box = mfi.tilebox();

    auto land_mask_arr = is_land_field.const_array(mfi);
    auto land_category_arr = land_category.const_array(mfi);
    auto veg_kind_arr = veg_category.const_array(mfi);

    auto soil_temp_arr = lsm_var_fields[LsmVar_SLAND::soil_temp]->const_array(mfi);
    auto soil_wet_arr = lsm_var_fields[LsmVar_SLAND::soil_moist]->const_array(mfi);
    auto soil_depth_view = lsm_var_fields[LsmVar_SLAND::soil_layer_depth]->const_array(mfi);
    auto p_ref_arr  = lsm_var_fields[LsmVar_SLAND::pref]->const_array(mfi);

    auto LEAF_AREA_IDX_arr = LAI.const_array(mfi);
    auto STEM_AREA_IDX_arr = SAI.const_array(mfi);
    auto t_canopy_air_arr = canopy_air_temp.const_array(mfi);
    auto q_canopy_air_arr = canopy_air_q.const_array(mfi);
    auto ustar_cell_view = lsm_var_fields[LsmVar_SLAND::ustar]->const_array(mfi);

    auto porosity_arr = lsm_var_fields[LsmVar_SLAND::soil_porosity]->const_array(mfi);
    auto field_cap_arr = lsm_var_fields[LsmVar_SLAND::theta_fc_mf]->const_array(mfi);
    auto wilt_pt_arr = lsm_var_fields[LsmVar_SLAND::theta_wp_mf]->const_array(mfi);
    auto soil_transp_share_arr = lsm_var_fields[LsmVar_SLAND::soil_transpiration_frac]->array(mfi);

    auto top_height_arr = ztop_val.const_array(mfi);
    auto displace_hgt_arr = displacement_height.const_array(mfi);
    auto roughlen_surf_arr = roughlen_surf.const_array(mfi);
    auto LightStomRes_arr = Rgl.const_array(mfi);
    auto MinStomatalRes_arr = min_canopy_resist.const_array(mfi);
    auto vpd_sens_arr = rc_scale_field.const_array(mfi);
    auto nroot_arr = root_layers.const_array(mfi);
    auto dleaf_arr = leaf_size.const_array(mfi);
    auto ref_height_arr = ref_height_field.const_array(mfi);
    auto rad_budget_arr = net_radiation_field.const_array(mfi);

    auto wind_u_ref_arr = lsm_var_fields[LsmVar_SLAND::wind_ref_x]->const_array(mfi);
    auto wind_v_ref_arr = lsm_var_fields[LsmVar_SLAND::ref_wind_y]->const_array(mfi);

    auto res_a_arr = r_a.const_array(mfi);
    auto res_b_arr = r_b.array(mfi);
    auto res_c_arr = r_c.array(mfi);
    auto res_d_arr = r_d.array(mfi);

    const amrex::Real* d_cwpvt = nullptr;
    if (d_vegetation_properties.find("canopy_water_per_lai") != d_vegetation_properties.end()) {
        d_cwpvt = d_vegetation_properties.at("canopy_water_per_lai")->data();
    }
    const amrex::Real d_wind_atten_default = one;

    const SaturationFormula saturation_formula = SolverSettings::saturation_scheme;
    ParallelFor( box, [=] AMREX_GPU_DEVICE (int i, int j, int)
    {
        if (land_mask_arr(i, j, 0) != 1) {
            return;
        }

        for (int k = 0; k < d_num_layers; k++) {
            soil_transp_share_arr(i, j, d_top_layer - k) = zero;
        }

        if (veg_kind_arr(i, j, 0) == 0)
        {
            res_d_arr(i, j, 0) = res_a_arr(i, j, 0);
        }
        else
        {
            amrex::Real stom_fac_rad, stom_fac_vpd, stom_fac_t, stom_fac_sw, d_root_depth, radf_term;

            const amrex::Real MPE = 1.0e-6;
            const amrex::Real SFC_LAYER_KAPPA = 0.4;
            amrex::Real canopy_soil_temp_gap = t_canopy_air_arr(i, j, 0) - soil_temp_arr(i, j, d_top_layer);

            int veg_cat_idx = land_category_arr(i, j, 0) - 1;
            amrex::Real WindAttenuationFac = (d_cwpvt != nullptr) ? d_cwpvt[veg_cat_idx] : d_wind_atten_default;

            amrex::Real StabilityCorrUnder = one;
            if (canopy_soil_temp_gap < zero) {
                amrex::Real zeta = std::min(amrex::Real(zero), amrex::Real(-0.1));
                StabilityCorrUnder = std::pow(one - amrex::Real(15.0) * zeta, -fourth);
            } else {
                amrex::Real zeta = std::min(amrex::Real(one), amrex::Real(0.1));
                StabilityCorrUnder = one + amrex::Real(4.7) * zeta;
            }

            amrex::Real TotalAreaIdxEff = std::min(amrex::Real(6.0), LEAF_AREA_IDX_arr(i, j, 0) + STEM_AREA_IDX_arr(i, j, 0));
            amrex::Real FoliageTopHeight = top_height_arr(i, j, 0);
            amrex::Real WindAttenCoef = std::sqrt(WindAttenuationFac * TotalAreaIdxEff * FoliageTopHeight * StabilityCorrUnder);

            amrex::Real UnderCanopyRoughLen = d_roughlen_soil;
            amrex::Real shrub_canopy_z0 = roughlen_surf_arr(i, j, 0);
            amrex::Real ZeroPlaneOffset = displace_hgt_arr(i, j, 0);

            amrex::Real DECAY_LO = std::exp(-WindAttenCoef * UnderCanopyRoughLen / FoliageTopHeight);
            amrex::Real DECAY_HI = std::exp(-WindAttenCoef * (shrub_canopy_z0 + ZeroPlaneOffset) / FoliageTopHeight);
            amrex::Real AERO_RES_TERM = FoliageTopHeight * std::exp(WindAttenCoef) / WindAttenCoef * (DECAY_LO - DECAY_HI);

            amrex::Real KH = std::max(SFC_LAYER_KAPPA * ustar_cell_view(i, j, 0) * (FoliageTopHeight - ZeroPlaneOffset), MPE);

            res_d_arr(i, j, 0) = AERO_RES_TERM / KH;

            const amrex::Real ref_wind_speed = std::max(
                std::sqrt(wind_u_ref_arr(i, j, 0) * wind_u_ref_arr(i, j, 0)
                          + wind_v_ref_arr(i, j, 0) * wind_v_ref_arr(i, j, 0)), MPE);
            const amrex::Real canopy_top_wind = std::max(
                ref_wind_speed
                    * std::log((FoliageTopHeight - ZeroPlaneOffset + shrub_canopy_z0)
                               / shrub_canopy_z0)
                    / std::log(ref_height_arr(i, j, 0) / shrub_canopy_z0),
                MPE);
            const amrex::Real rb_scale = WindAttenCoef * 50.0
                / std::max(one - std::exp(-WindAttenCoef / two), MPE);
            res_b_arr(i, j, 0) = std::min(amrex::Real(50.0), std::max(amrex::Real(5.0),
                rb_scale * std::sqrt(dleaf_arr(i, j, 0) / canopy_top_wind)));

            amrex::Real IrradianceFactor = 0.55 * rad_budget_arr(i, j, 0, SLAND_NetRad::net_swdn_canopy) * two / LightStomRes_arr(i, j, 0) / LEAF_AREA_IDX_arr(i, j, 0);
            stom_fac_rad = (MinStomatalRes_arr(i, j, 0) / d_max_stom_res + IrradianceFactor) / (one + IrradianceFactor);
            stom_fac_rad = std::max(stom_fac_rad, amrex::Real(0.0001));

            amrex::Real q_sat_water;
            atmsim_satq_water(t_canopy_air_arr(i, j, 0), p_ref_arr(i, j, 0), q_sat_water, saturation_formula);
            amrex::Real VAPOR_DEFICIT_mixratio = q_sat_water - q_canopy_air_arr(i, j, 0);
            stom_fac_vpd = one / (one + vpd_sens_arr(i, j, 0) * VAPOR_DEFICIT_mixratio);
            stom_fac_vpd = std::max(stom_fac_vpd, amrex::Real(0.01));

            stom_fac_t = std::max(amrex::Real(zero), one - amrex::Real(0.0016) * amrex::Math::powi<2>(d_temp_opt - t_canopy_air_arr(i, j, 0)));

            const int nroot_cell = nroot_arr(i, j, 0);
            d_root_depth = zero;
            for (int k = 0; k < nroot_cell; k++) {
                const int layer_idx = d_top_layer - k;
                d_root_depth += soil_depth_view(i, j, layer_idx);
            }

            stom_fac_sw = zero;
            amrex::Real transp_share_sum = zero;
            for (int k = 0; k < nroot_cell; k++) {
                const int layer_idx = d_top_layer - k;
                const amrex::Real liquid_water_frac = soil_wet_arr(i, j, layer_idx) * porosity_arr(i, j, layer_idx);
                const amrex::Real moisture_span = field_cap_arr(i, j, layer_idx) - wilt_pt_arr(i, j, layer_idx);
                const amrex::Real soil_wet_factor = std::min(amrex::Real(one), std::max(amrex::Real(zero),
                    (liquid_water_frac - wilt_pt_arr(i, j, layer_idx)) / moisture_span));
                const amrex::Real transp_share =
                    soil_depth_view(i, j, layer_idx) / std::max(amrex::Real(1.0e-6), d_root_depth) * soil_wet_factor;
                soil_transp_share_arr(i, j, layer_idx) = transp_share;
                transp_share_sum += transp_share;
                stom_fac_sw += std::max(amrex::Real(1.0e-6), transp_share);
            }

            stom_fac_sw = std::max(amrex::Real(1.0e-6), stom_fac_sw);
            for (int k = 0; k < nroot_cell; k++) {
                const int layer_idx = d_top_layer - k;
                if (transp_share_sum > zero) {
                    soil_transp_share_arr(i, j, layer_idx) /= transp_share_sum;
                }
            }

            radf_term = std::max(amrex::Real(1.0e-6), stom_fac_rad*stom_fac_vpd*stom_fac_t*stom_fac_sw);
            res_c_arr(i, j, 0) = std::min(d_max_stom_res, MinStomatalRes_arr(i, j, 0) / radf_term);

        }
    });
}

void SLM::compute_canopy_fluxes (const amrex::MFIter &mfi)
{
    const int d_top_layer = k_top_lsm;
    const int d_num_layers = m_soil_layer_count;
    const Real dt = m_time_step;
    const int niter = std::max(1, static_cast<int>(std::round(dt)));
    const Real sub_dt = dt/niter;

    auto box = mfi.tilebox();

    auto land_mask_arr = is_land_field.const_array(mfi);

    auto LEAF_AREA_IDX_arr = LAI.const_array(mfi);

    auto t_sfc_view = t_sfc_mf.const_array(mfi);
    auto qsfc_view = q_topsoil.const_array(mfi);

    auto soil_wet_arr            = lsm_var_fields[LsmVar_SLAND::soil_moist]->const_array(mfi);
    auto porosity_arr        = lsm_var_fields[LsmVar_SLAND::soil_porosity]->const_array(mfi);
    auto soil_depth_view          = lsm_var_fields[LsmVar_SLAND::soil_layer_depth]->const_array(mfi);
    auto soil_transp_share_arr = lsm_var_fields[LsmVar_SLAND::soil_transpiration_frac]->const_array(mfi);
    auto wilt_sat_arr         = lsm_var_fields[LsmVar_SLAND::wet_wilt_point]->const_array(mfi);
    auto p_ref_arr             = lsm_var_fields[LsmVar_SLAND::pref]->const_array(mfi);

    auto latent_canop_arr = latent_flux_canopy.array(mfi);
    auto evap_canop_arr = evap_canopy.array(mfi);
    auto sens_canop_arr = sensible_flux_canopy.array(mfi);

    auto veg_kind_arr = veg_category.const_array(mfi);
    auto veg_flag_arr = veg_present.const_array(mfi);

    auto canop_water_arr = mw.array(mfi);
    auto canop_water_max_arr = water_mass_max.const_array(mfi);
    auto canop_water_inc_arr = water_mass_inc.array(mfi);
    auto canopy_heat_cap_arr = veg_heat_capacity.const_array(mfi);

    auto reference_density_arr = lsm_var_fields[LsmVar_SLAND::dref]->const_array(mfi);
    auto air_ref_temp_const_arr = lsm_var_fields[LsmVar_SLAND::tref]->const_array(mfi);
    auto t_canopy_arr = canop_temp_mf.array(mfi);

    auto res_b_arr = r_b.const_array(mfi);
    auto res_c_arr = r_c.const_array(mfi);

    auto canop_wet_arr = canop_wet_frac.array(mfi);
    auto evap_dry_arr = evap_dry.array(mfi);

    auto sland_diag_view = sland_diag.array(mfi);

    auto rad_budget_arr = net_radiation_field.const_array(mfi);

    auto precip_sfc_arr  = lsm_var_fields[LsmVar_SLAND::precip_rate_surf]->array(mfi);

    const SaturationFormula saturation_formula = SolverSettings::saturation_scheme;
    ParallelFor( box, [=] AMREX_GPU_DEVICE (int i, int j, int)
    {
        if (land_mask_arr(i, j, 0) != 1) {
            return;
        }
        amrex::Real evap_wet_local;

        if (veg_kind_arr(i, j, 0) == 1)
        {
            amrex::Real sens_acc = zero;
            amrex::Real latent_acc = zero;
            amrex::Real evap_acc = zero;
            amrex::Real evap_wet_acc = zero;
            amrex::Real drain_acc = zero;
            const amrex::Real fluid_density = reference_density_arr(i, j, 0);
            amrex::Real q_sat_canopy;
            amrex::Real canopy_heat_cap_tot, t_canopy_inc;

            for (int iter = 0; iter < niter; iter++)
            {
                sens_canop_arr(i, j, 0) = (t_canopy_arr(i, j, 0) - t_sfc_view(i, j, 0)) * fluid_density * cp * two * LEAF_AREA_IDX_arr(i, j, 0) / res_b_arr(i, j, 0);
                sens_acc += sens_canop_arr(i, j, 0);

                atmsim_satq_water(t_canopy_arr(i, j, 0), p_ref_arr(i, j, 0), q_sat_canopy, saturation_formula);

                evap_wet_local = std::min(canop_water_arr(i, j, 0)/sub_dt, ((q_sat_canopy - qsfc_view(i, j, 0)) * fluid_density * LEAF_AREA_IDX_arr(i, j, 0) / (res_b_arr(i, j, 0))*veg_flag_arr(i, j, 0)));

                const amrex::Real canop_evap_inc = -sub_dt * evap_wet_local;
                canop_water_inc_arr(i, j, 0) += canop_evap_inc;
                canop_water_arr(i, j, 0) += canop_evap_inc;
                canop_wet_arr(i, j, 0) = std::min(amrex::Real(one), canop_water_arr(i, j, 0)/canop_water_max_arr(i, j, 0));

                evap_dry_arr(i, j, 0) = std::max(amrex::Real(zero),(q_sat_canopy - qsfc_view(i, j, 0))*fluid_density*(one - canop_wet_arr(i, j, 0))*LEAF_AREA_IDX_arr(i, j, 0)/(res_b_arr(i, j, 0) + res_c_arr(i, j, 0))*veg_flag_arr(i, j, 0));
                if (evap_dry_arr(i, j, 0) > zero) {
                    amrex::Real max_transp = 1.0e30;
                    bool has_transp_source = false;
                    for (int k = 0; k < d_num_layers; k++) {
                        const int layer_idx = d_top_layer - k;
                        const amrex::Real transp_share = std::max(amrex::Real(zero), soil_transp_share_arr(i, j, layer_idx));
                        if (transp_share > zero) {
                            has_transp_source = true;
                            const amrex::Real usable_water =
                                std::max(amrex::Real(zero), soil_wet_arr(i, j, layer_idx) - wilt_sat_arr(i, j, layer_idx)) *
                                porosity_arr(i, j, layer_idx) *
                                soil_depth_view(i, j, layer_idx) * 1.0e3;
                            max_transp = std::min(max_transp, usable_water / (transp_share * dt));
                        }
                    }
                    evap_dry_arr(i, j, 0) = has_transp_source
                        ? std::min(evap_dry_arr(i, j, 0), max_transp)
                        : 0.0;
                }

                latent_canop_arr(i, j, 0) = latent_cond*(evap_wet_local+evap_dry_arr(i, j, 0));
                evap_canop_arr(i, j, 0) = evap_wet_local + evap_dry_arr(i, j, 0);
                latent_acc += latent_canop_arr(i, j, 0);
                evap_acc += evap_canop_arr(i, j, 0);
                evap_wet_acc += evap_wet_local;

                if (canop_water_arr(i, j, 0) > canop_water_max_arr(i, j, 0))
                {
                    const amrex::Real canopy_excess = (canop_water_arr(i, j, 0) - canop_water_max_arr(i, j, 0)) / sub_dt;
                    drain_acc += canopy_excess;
                    canop_water_inc_arr(i, j, 0) -= sub_dt * canopy_excess;
                    canop_water_arr(i, j, 0) = canop_water_max_arr(i, j, 0);
                }

                canopy_heat_cap_tot = canopy_heat_cap_arr(i, j, 0) + canop_water_arr(i, j, 0) * 1.e-3 * water_heat_capacity;
                t_canopy_inc = sub_dt / std::max(amrex::Real(1.0e-3), canopy_heat_cap_tot)*(rad_budget_arr(i, j, 0, SLAND_NetRad::net_rad_canopy) - sens_canop_arr(i, j, 0) - latent_canop_arr(i, j, 0)) * veg_flag_arr(i, j, 0);
                t_canopy_arr(i, j, 0) = std::min(amrex::Real(canopy_temp_max), t_canopy_arr(i, j, 0) + t_canopy_inc);
            }
            sens_canop_arr(i, j, 0) = sens_acc / static_cast<amrex::Real>(niter);
            latent_canop_arr(i, j, 0) = latent_acc / static_cast<amrex::Real>(niter);
            evap_canop_arr(i, j, 0) = evap_acc / static_cast<amrex::Real>(niter);
            precip_sfc_arr(i, j, 0) += (drain_acc / static_cast<amrex::Real>(niter));
            sland_diag_view(i, j, 0, SLAND_Diag::surface_precip) = precip_sfc_arr(i, j, 0);
            sland_diag_view(i, j, 0, SLAND_Diag::evap_wet) = evap_wet_acc / static_cast<amrex::Real>(niter);
            sland_diag_view(i, j, 0, SLAND_Diag::drain) += (drain_acc/static_cast<amrex::Real>(niter));
        }
        else
        {
            sens_canop_arr(i, j, 0) = zero;
            latent_canop_arr(i, j, 0) = zero;
            evap_canop_arr(i, j, 0) = zero;
            canop_wet_arr(i, j, 0) = zero;
            canop_water_arr(i, j, 0) = zero;
            evap_wet_local = zero;
            evap_dry_arr(i, j, 0) = zero;
            t_canopy_arr(i, j, 0) = air_ref_temp_const_arr(i, j, 0);
        }
    });
}

void SLM::update_soil_water (const amrex::MFIter &mfi)
{
    const int d_top_layer = k_top_lsm;
    const int d_bottom_layer = k_bottom_lsm;
    const int d_num_layers = m_soil_layer_count;
    const Real dt = m_time_step;

    auto box = mfi.tilebox();

    auto land_mask_arr = is_land_field.const_array(mfi);
    auto land_category_arr = land_category.const_array(mfi);

    auto soil_temp_arr = lsm_var_fields[LsmVar_SLAND::soil_temp]->const_array(mfi);
    auto soil_wet_arr = lsm_var_fields[LsmVar_SLAND::soil_moist]->array(mfi);

    auto porosity_arr = lsm_var_fields[LsmVar_SLAND::soil_porosity]->const_array(mfi);
    auto soil_depth_view = lsm_var_fields[LsmVar_SLAND::soil_layer_depth]->const_array(mfi);

    auto SEALED_FRAC_arr = SEALED_FRAC.const_array(mfi);

    auto pond_water_arr = mws.array(mfi);
    auto pond_water_max_arr = water_sat_max.const_array(mfi);

    auto evap_soil_arr = evap_soil.const_array(mfi);
    auto evap_dry_arr = evap_dry.const_array(mfi);
    auto precip_sfc_arr  = lsm_var_fields[LsmVar_SLAND::precip_rate_surf]->array(mfi);
    auto sat_potential_arr = lsm_var_fields[LsmVar_SLAND::sat_potential]->const_array(mfi);
    auto sat_hydr_cond_arr = lsm_var_fields[LsmVar_SLAND::ks]->const_array(mfi);
    auto PoreIndex_arr = lsm_var_fields[LsmVar_SLAND::soil_clapp_b]->const_array(mfi);
    auto wilt_sat_arr = lsm_var_fields[LsmVar_SLAND::wet_wilt_point]->const_array(mfi);
    auto field_cap_sat_arr = lsm_var_fields[LsmVar_SLAND::wet_field_cap]->const_array(mfi);
    auto soil_transp_share_arr = lsm_var_fields[LsmVar_SLAND::soil_transpiration_frac]->const_array(mfi);

    auto sland_diag_view = sland_diag.array(mfi);

    auto soil_water_vars = soil_moist_vars.array(mfi);

    ParallelFor( box, [=] AMREX_GPU_DEVICE (int i, int j, int)
    {
        if (land_mask_arr(i, j, 0) != 1) {
            return;
        }

        amrex::Real aa, bb, cc, dd;
            amrex::Real precip_rate_in = zero;
        amrex::Real precip_surf_local = precip_sfc_arr(i, j, 0);

        if (land_category_arr(i, j, 0) == 15) {
            for (int k = 0; k < d_num_layers; k++) {
                const int layer_idx = d_top_layer - k;
                soil_wet_arr(i, j, layer_idx) = zero;
            }
        } else {
            for (int k = 0; k < d_num_layers; k++) {
                const int layer_idx = d_top_layer - k;
                soil_water_vars(i, j, layer_idx, SLAND_DSW::layer_depth_mm) = soil_depth_view(i, j, layer_idx) * 1.0e3;
            }
            const amrex::Real soil_evap_flux = evap_soil_arr(i, j, 0);
            const amrex::Real pond_evap = std::min(std::max(amrex::Real(zero), soil_evap_flux),
                std::max(amrex::Real(zero), pond_water_arr(i, j, 0)) / dt);
            const amrex::Real soil_evap =
                std::max(amrex::Real(zero), soil_evap_flux - pond_evap);
            pond_water_arr(i, j, 0) = std::max(amrex::Real(zero),
                pond_water_arr(i, j, 0) - pond_evap * dt
                - std::min(amrex::Real(zero), soil_evap_flux) * dt);

            bool any_soil_unsat = false;
            for (int k = 0; k < d_num_layers; k++) {
                const int layer_idx = d_top_layer - k;
                if(soil_wet_arr(i, j, layer_idx) < one) {
                    any_soil_unsat = true;
                    break;
                }
            }
            if (any_soil_unsat && soil_temp_arr(i, j, d_top_layer) >= frz_point_k)
            {
                precip_rate_in = (1.-SEALED_FRAC_arr(i, j, 0))*std::min(precip_surf_local + pond_water_arr(i, j, 0)/dt, sat_hydr_cond_arr(i, j, d_top_layer));
            } else {
                precip_rate_in = zero;
            }
            for (int k = 0; k < d_num_layers - 1; k++) {
                const int layer_idx = d_top_layer - k;

                if (soil_temp_arr(i, j, layer_idx) >= frz_point_k && soil_temp_arr(i, j, layer_idx-1) >= frz_point_k)
                {
                    const amrex::Real depth_mm_lo = soil_water_vars(i, j, layer_idx - 1, SLAND_DSW::layer_depth_mm);
                    const amrex::Real sd    = soil_water_vars(i, j, layer_idx    , SLAND_DSW::layer_depth_mm);
                    const amrex::Real dz = sd + depth_mm_lo;
                    const amrex::Real w    = std::max(amrex::Real(zero), soil_wet_arr(i, j, layer_idx));
                    const amrex::Real w_lo = std::max(amrex::Real(zero), soil_wet_arr(i, j, layer_idx - 1));

                    soil_water_vars(i, j, layer_idx, SLAND_DSW::shallow_eff_cond) =
                      (sd * std::pow(w, PoreIndex_arr(i, j, layer_idx) + two) +
                       depth_mm_lo * std::pow(w_lo, PoreIndex_arr(i, j, layer_idx) + two)) /
                      dz * sat_hydr_cond_arr(i, j, layer_idx) * PoreIndex_arr(i, j, layer_idx) *
                      std::abs(sat_potential_arr(i, j, layer_idx)) /
                      porosity_arr(i, j, layer_idx);

                    soil_water_vars(i, j, layer_idx, SLAND_DSW::shallow_eff_vel) =
                      (sd * std::pow(w, two * PoreIndex_arr(i, j, layer_idx) + two) +
                       depth_mm_lo * std::pow(w_lo, two * PoreIndex_arr(i, j, layer_idx) + two)) /
                      dz * sat_hydr_cond_arr(i, j, layer_idx) / porosity_arr(i, j, layer_idx);
                } else {
                    soil_water_vars(i, j, layer_idx, SLAND_DSW::shallow_eff_cond) = zero;
                    soil_water_vars(i, j, layer_idx, SLAND_DSW::shallow_eff_vel) = zero;
                }
            }

            if (land_category_arr(i, j, 0) == 11)
            {
                for (int k = 0; k < d_num_layers; k++) {
                    const int layer_idx = d_top_layer - k;
                    soil_wet_arr(i, j, layer_idx) = field_cap_sat_arr(i, j, layer_idx);
                }
            }

            for (int k = 0; k < d_num_layers; k++) {
                const int layer_idx = d_top_layer - k;
                if (soil_wet_arr(i, j, layer_idx) < wilt_sat_arr(i, j, layer_idx))
                {
                    soil_water_vars(i, j, layer_idx, SLAND_DSW::wetness_weight) = zero;
                } else {
                    soil_water_vars(i, j, layer_idx, SLAND_DSW::wetness_weight) = one;
                }
            }
            aa = zero;
            cc = -two * soil_water_vars(i, j, d_top_layer, SLAND_DSW::shallow_eff_cond)*dt/(soil_water_vars(i, j, d_top_layer, SLAND_DSW::layer_depth_mm)*(soil_water_vars(i, j, d_top_layer, SLAND_DSW::layer_depth_mm) + soil_water_vars(i, j, d_top_layer - 1, SLAND_DSW::layer_depth_mm)));
            bb = 1.0 - cc + soil_water_vars(i, j, d_top_layer, SLAND_DSW::shallow_eff_vel)*dt/soil_water_vars(i, j, d_top_layer, SLAND_DSW::layer_depth_mm);
            dd = soil_wet_arr(i, j, d_top_layer) - (soil_evap + soil_transp_share_arr(i, j, d_top_layer)*evap_dry_arr(i, j, 0) - precip_rate_in)*dt / porosity_arr(i, j, d_top_layer) / soil_water_vars(i, j, d_top_layer, SLAND_DSW::layer_depth_mm);

            soil_water_vars(i, j, d_top_layer, SLAND_DSW::alpha) = cc / bb;
            soil_water_vars(i, j, d_top_layer, SLAND_DSW::beta) = dd / bb;

            for (int k = 1; k < d_num_layers - 1; k++) {
                const int layer_idx = d_top_layer - k;

                const amrex::Real depth_mm_lo = soil_water_vars(i, j, layer_idx - 1, SLAND_DSW::layer_depth_mm);
                const amrex::Real sd    = soil_water_vars(i, j, layer_idx    , SLAND_DSW::layer_depth_mm);
                const amrex::Real depth_mm_up = soil_water_vars(i, j, layer_idx + 1, SLAND_DSW::layer_depth_mm);

                const amrex::Real shallow_eff_cond    = soil_water_vars(i, j, layer_idx    , SLAND_DSW::shallow_eff_cond);
                const amrex::Real shallow_eff_cond_up = soil_water_vars(i, j, layer_idx + 1, SLAND_DSW::shallow_eff_cond);

                const amrex::Real shallow_eff_vel    = soil_water_vars(i, j, layer_idx    , SLAND_DSW::shallow_eff_vel);
                const amrex::Real shallow_eff_vel_up = soil_water_vars(i, j, layer_idx + 1, SLAND_DSW::shallow_eff_vel);

                aa = -one * dt / sd * (shallow_eff_vel_up + shallow_eff_cond_up * two / (depth_mm_up + sd));
                cc = -one * dt / sd * two * shallow_eff_cond / (sd + depth_mm_lo);
                bb = one - cc + dt / sd * shallow_eff_vel + two * dt / sd * shallow_eff_cond_up / (depth_mm_up + sd);
                dd = soil_wet_arr(i, j, layer_idx) - soil_transp_share_arr(i, j, layer_idx) * evap_dry_arr(i, j, 0) * dt / porosity_arr(i, j, layer_idx) / sd;

                soil_water_vars(i, j, layer_idx, SLAND_DSW::alpha) = cc / (bb - aa * soil_water_vars(i, j, layer_idx + 1, SLAND_DSW::alpha));
                soil_water_vars(i, j, layer_idx, SLAND_DSW::beta) = (dd - aa * soil_water_vars(i, j, layer_idx + 1, SLAND_DSW::beta)) / (bb - aa * soil_water_vars(i, j, layer_idx + 1, SLAND_DSW::alpha));
            }

            aa = -1.0 * dt / soil_water_vars(i, j, d_bottom_layer, SLAND_DSW::layer_depth_mm) *
                 (soil_water_vars(i, j, d_bottom_layer + 1, SLAND_DSW::shallow_eff_vel) +
                  soil_water_vars(i, j, d_bottom_layer + 1, SLAND_DSW::shallow_eff_cond) * two /
                    (soil_water_vars(i, j, d_bottom_layer + 1, SLAND_DSW::layer_depth_mm) +
                     soil_water_vars(i, j, d_bottom_layer, SLAND_DSW::layer_depth_mm)));
            cc = zero;
            bb =
              one + (dt / soil_water_vars(i, j, d_bottom_layer, SLAND_DSW::layer_depth_mm) * two *
                     soil_water_vars(i, j, d_bottom_layer + 1, SLAND_DSW::shallow_eff_cond) /
                     (soil_water_vars(i, j, d_bottom_layer + 1, SLAND_DSW::layer_depth_mm) +
                      soil_water_vars(i, j, d_bottom_layer, SLAND_DSW::layer_depth_mm)));

            amrex::Real drain_flow = std::max(soil_wet_arr(i, j, d_bottom_layer) - one, amrex::Real(zero))*porosity_arr(i, j, d_bottom_layer)*soil_water_vars(i, j, d_bottom_layer, SLAND_DSW::layer_depth_mm)/dt;
            dd = soil_wet_arr(i, j, d_bottom_layer) - (soil_transp_share_arr(i, j, d_bottom_layer)*evap_dry_arr(i, j, 0) + drain_flow) * dt / porosity_arr(i, j, d_bottom_layer) / soil_water_vars(i, j, d_bottom_layer, SLAND_DSW::layer_depth_mm);

            sland_diag_view(i, j, 0, SLAND_Diag::bottom_drain_flux) = drain_flow;

            soil_water_vars(i, j, d_bottom_layer, SLAND_DSW::alpha) = zero;
            soil_water_vars(i, j, d_bottom_layer, SLAND_DSW::beta) = (dd - aa * soil_water_vars(i, j, d_bottom_layer + 1, SLAND_DSW::beta)) / (bb - aa * soil_water_vars(i, j, d_bottom_layer + 1, SLAND_DSW::alpha));

            const amrex::Real w_bottom = soil_water_vars(i, j, d_bottom_layer, SLAND_DSW::beta);
            soil_wet_arr(i, j, d_bottom_layer) = std::max(amrex::Real(zero), w_bottom);
            sland_diag_view(i, j, 0, SLAND_Diag::bottom_drain_flux) -= std::max(amrex::Real(zero), -w_bottom)
                * porosity_arr(i, j, d_bottom_layer) * soil_water_vars(i, j, d_bottom_layer, SLAND_DSW::layer_depth_mm) / dt;
            for (int k = d_num_layers - 2; k >= 0; k--) {
                const int layer_idx = d_top_layer - k;
                soil_wet_arr(i, j, layer_idx) = std::max(amrex::Real(zero), soil_water_vars(i, j, layer_idx, SLAND_DSW::beta) - soil_water_vars(i, j, layer_idx, SLAND_DSW::alpha) * soil_wet_arr(i, j, layer_idx - 1));
            }

            bool fix = false;
            for (int k = 0; k < d_num_layers; k++) {
                const int layer_idx = d_top_layer - k;
                if (soil_wet_arr(i, j, layer_idx) > one)
                {
                    fix = true;
                    break;
                }
            }

            amrex::Real surplus_water = zero;
            if (fix) {
                for (int kk = 0; kk < d_num_layers; kk++) {
                    const int layer_idx_b = d_top_layer - kk;
                    if (soil_wet_arr(i, j, layer_idx_b) > one)
                    {
                        surplus_water += (soil_wet_arr(i, j, layer_idx_b) - 1.0)*porosity_arr(i, j, layer_idx_b)*soil_water_vars(i, j, layer_idx_b, SLAND_DSW::layer_depth_mm);
                        soil_wet_arr(i, j, layer_idx_b) = one;
                    }
                }

                for (int kk = d_num_layers - 1; kk >= 0; kk--) {
                    const int layer_idx_b = d_top_layer - kk;
                    if (soil_wet_arr(i, j, layer_idx_b) < one)
                    {
                        cc = std::min(surplus_water, (one - soil_wet_arr(i, j, layer_idx_b))*porosity_arr(i, j, layer_idx_b)*soil_water_vars(i, j, layer_idx_b, SLAND_DSW::layer_depth_mm));
                        soil_wet_arr(i, j, layer_idx_b) += cc / (porosity_arr(i, j, layer_idx_b)*soil_water_vars(i, j, layer_idx_b, SLAND_DSW::layer_depth_mm));
                        surplus_water -= cc;
                        if (surplus_water <= zero)
                        {
                            break;
                        }
                    }
                }
            }
            if (surplus_water > zero) {
                precip_rate_in -= surplus_water/dt;
            }
            sland_diag_view(i, j, 0, SLAND_Diag::precip_rate_in) = precip_rate_in;
            pond_water_arr(i, j, 0) = std::max(amrex::Real(zero), pond_water_arr(i, j, 0) + (precip_surf_local - precip_rate_in)*dt);

            amrex::Real drain = zero;
            if(pond_water_arr(i, j, 0) > pond_water_max_arr(i, j, 0))
            {
                drain = (pond_water_arr(i, j, 0) - pond_water_max_arr(i, j, 0))/dt;
                pond_water_arr(i, j, 0) = pond_water_max_arr(i, j, 0);
            }
            else
            {
                drain = zero;
            }
            sland_diag_view(i, j, 0, SLAND_Diag::drain) = drain;

        }
    });
}

void SLM::update_soil_temp (const amrex::MFIter &mfi)
{
    const int d_top_layer = k_top_lsm;
    const int d_bottom_layer = k_bottom_lsm;
    const int d_num_layers = m_soil_layer_count;
    const Real dt = m_time_step;

    auto box = mfi.tilebox();

    auto land_mask_arr = is_land_field.const_array(mfi);
    auto land_category_arr = land_category.const_array(mfi);

    auto soil_temp_arr = lsm_var_fields[LsmVar_SLAND::soil_temp]->array(mfi);
    auto soil_wet_arr = lsm_var_fields[LsmVar_SLAND::soil_moist]->const_array(mfi);

    auto sst_heat_cap_arr = lsm_var_fields[LsmVar_SLAND::soil_heat_capacity]->const_array(mfi);
    auto sst_conduct_arr = lsm_var_fields[LsmVar_SLAND::soil_thermal_cond]->const_array(mfi);
    auto porosity_arr = lsm_var_fields[LsmVar_SLAND::soil_porosity]->const_array(mfi);

    auto soil_depth_view = lsm_var_fields[LsmVar_SLAND::soil_layer_depth]->const_array(mfi);

    auto sland_diag_view = sland_diag.array(mfi);

    auto thermal_vars_arr = soil_temp_vars.array(mfi);

    auto pond_water_arr = mws.array(mfi);

    ParallelFor( box, [=] AMREX_GPU_DEVICE (int i, int j, int)
    {
        if (land_mask_arr(i, j, 0) != 1) {
            return;
        }

        amrex::Real temp, dry_conduct, sat_conduct, Ke;

        amrex::Real ground_flux_acc = sland_diag_view(i, j, 0, SLAND_Diag::ground_heat_flux);
        sland_diag_view(i, j, 0, SLAND_Diag::ground_heat_flux) = ground_flux_acc;
        if (land_category_arr(i, j, 0) == 15) {
            for (int k = 0; k < d_num_layers; k++) {
                const int layer_idx = d_top_layer - k;
                thermal_vars_arr(i, j, layer_idx, SLAND_DST::therm_cond_idx) = 1.6;
                thermal_vars_arr(i, j, layer_idx, SLAND_DST::st_heat_cap) = 917.0 * 2030.0;
            }
        } else {
            for (int k = 0; k < d_num_layers; k++) {
                const int layer_idx = d_top_layer - k;

                temp = (1.0 - porosity_arr(i, j, layer_idx)) * 2700.0;

                dry_conduct = (0.135 * temp + 64.7) / (2700.0 - 0.947*temp);

                sat_conduct = std::pow(sst_conduct_arr(i, j, layer_idx), one - porosity_arr(i, j, layer_idx));
                if (soil_temp_arr(i, j, layer_idx) > frz_point_k) {
                    sat_conduct *= std::pow(amrex::Real(0.57), porosity_arr(i, j, layer_idx));
                }
                else {
                    sat_conduct *= std::pow(amrex::Real(1.60), porosity_arr(i, j, layer_idx));
                }

                Ke = std::log10(std::max(amrex::Real(0.1), soil_wet_arr(i, j, layer_idx))) + one;

                thermal_vars_arr(i, j, layer_idx, SLAND_DST::therm_cond_idx) = Ke * (sat_conduct - dry_conduct) + dry_conduct;

                if (soil_temp_arr(i, j, layer_idx) > frz_point_k) {
                    thermal_vars_arr(i, j, layer_idx, SLAND_DST::st_heat_cap) =
                        (1.0 - porosity_arr(i, j, layer_idx)) *
                        sst_heat_cap_arr(i, j, layer_idx) +
                        (998.0 * 4182.0) * soil_wet_arr(i, j, layer_idx) *
                        porosity_arr(i, j, layer_idx);
                } else {
                    thermal_vars_arr(i, j, layer_idx, SLAND_DST::st_heat_cap) =
                        (1.0 - porosity_arr(i, j, layer_idx)) *
                        sst_heat_cap_arr(i, j, layer_idx) +
                        (917.0 * 2030.0) * soil_wet_arr(i, j, layer_idx) *
                        porosity_arr(i, j, layer_idx);
                }
            }
        }

        for (int k = 0; k < d_num_layers - 1; k++) {
            const int layer_idx = d_top_layer - k;

            thermal_vars_arr(i, j, layer_idx, SLAND_DST::st_eff_conduct) =
                (thermal_vars_arr(i, j, layer_idx - 1, SLAND_DST::therm_cond_idx) * soil_depth_view(i, j, layer_idx - 1) +
                 thermal_vars_arr(i, j, layer_idx, SLAND_DST::therm_cond_idx) * soil_depth_view(i, j, layer_idx)) /
                 (soil_depth_view(i, j, layer_idx - 1) + soil_depth_view(i, j, layer_idx));
        }

        amrex::Real aa = zero;
        amrex::Real cc =
          -two * thermal_vars_arr(i, j, d_top_layer, SLAND_DST::st_eff_conduct) * dt /
          thermal_vars_arr(i, j, d_top_layer, SLAND_DST::st_heat_cap) /
          (soil_depth_view(i, j, d_top_layer) *
           (soil_depth_view(i, j, d_top_layer) + soil_depth_view(i, j, d_top_layer - 1)));
        amrex::Real bb = 1.0 - cc;
        amrex::Real dd = soil_temp_arr(i, j, d_top_layer) - ground_flux_acc * dt / soil_depth_view(i, j, d_top_layer) / thermal_vars_arr(i, j, d_top_layer, SLAND_DST::st_heat_cap);

        thermal_vars_arr(i, j, d_top_layer, SLAND_DST::alpha) = cc / bb;
        thermal_vars_arr(i, j, d_top_layer, SLAND_DST::beta) = dd / bb;

        for (int k = 1; k < d_num_layers - 1; k++) {
            const int layer_idx = d_top_layer - k;

            const amrex::Real st_eff_conduct_up = thermal_vars_arr(i, j, layer_idx + 1, SLAND_DST::st_eff_conduct);
            const amrex::Real st_eff_conduct    = thermal_vars_arr(i, j, layer_idx    , SLAND_DST::st_eff_conduct);
            const amrex::Real st_heat_cap        = thermal_vars_arr(i, j, layer_idx,     SLAND_DST::st_heat_cap);

            aa = -two * st_eff_conduct_up * dt / soil_depth_view(i, j, layer_idx) / st_heat_cap / (soil_depth_view(i, j, layer_idx+1) + soil_depth_view(i, j, layer_idx));
            cc = -two * st_eff_conduct * dt / soil_depth_view(i, j, layer_idx) / st_heat_cap / (soil_depth_view(i, j, layer_idx) + soil_depth_view(i, j, layer_idx-1));
            bb = 1.0 - cc - aa;
            dd = soil_temp_arr(i, j, layer_idx);

            thermal_vars_arr(i, j, layer_idx, SLAND_DST::alpha) = cc / (bb - aa * thermal_vars_arr(i, j, layer_idx + 1, SLAND_DST::alpha));
            thermal_vars_arr(i, j, layer_idx, SLAND_DST::beta) = (dd - aa * thermal_vars_arr(i, j, layer_idx + 1, SLAND_DST::beta)) / (bb - aa * thermal_vars_arr(i, j, layer_idx + 1, SLAND_DST::alpha));
        }

        aa = -two * thermal_vars_arr(i, j, d_bottom_layer + 1, SLAND_DST::st_eff_conduct) * dt / soil_depth_view(i, j, d_bottom_layer) / thermal_vars_arr(i, j, d_bottom_layer, SLAND_DST::st_heat_cap) / (soil_depth_view(i, j, d_bottom_layer + 1) + soil_depth_view(i, j, d_bottom_layer));
        cc = zero;
        bb = 1.0 - aa;
        dd = soil_temp_arr(i, j, d_bottom_layer);

        thermal_vars_arr(i, j, d_bottom_layer, SLAND_DST::alpha)  = zero;
        thermal_vars_arr(i, j, d_bottom_layer, SLAND_DST::beta) = (dd - aa * thermal_vars_arr(i, j, d_bottom_layer + 1, SLAND_DST::beta)) / (bb - aa * thermal_vars_arr(i, j, d_bottom_layer + 1, SLAND_DST::alpha));

        soil_temp_arr(i, j, d_bottom_layer) = thermal_vars_arr(i, j, d_bottom_layer, SLAND_DST::beta);
        for (int k = d_num_layers - 2; k >= 0; k--) {
            const int layer_idx = d_top_layer - k;
            soil_temp_arr(i, j, layer_idx) = thermal_vars_arr(i, j, layer_idx, SLAND_DST::beta) - thermal_vars_arr(i, j, layer_idx, SLAND_DST::alpha) * soil_temp_arr(i, j, layer_idx - 1);
        }

        if (land_category_arr(i, j, 0) == 11) {
            pond_water_arr(i, j, 0) = zero;
        }
    });
}

void SLM::nudge_soil (const amrex::MFIter &mfi_box)
{
    if (!soil_temp_nudging && !soil_moist_nudging) return;

    const Real dt = m_time_step;

    auto box = mfi_box.tilebox();

    auto land_mask_arr = is_land_field.const_array(mfi_box);

    auto soil_temp_arr = lsm_var_fields[LsmVar_SLAND::soil_temp]->array(mfi_box);
    auto soil_wet_arr = lsm_var_fields[LsmVar_SLAND::soil_moist]->array(mfi_box);

    auto soil_temp_nudge_arr = lsm_var_fields[LsmVar_SLAND::soil_temp_nudge]->array(mfi_box);
    auto soil_wet_nudge_arr = lsm_var_fields[LsmVar_SLAND::soil_moist_nudge]->array(mfi_box);
    auto soil_relax_depth_arr = lsm_var_fields[LsmVar_SLAND::soil_relax_height]->const_array(mfi_box);

    auto soil_temp_obs_arr = lsm_var_fields[LsmVar_SLAND::soil_temp_obs]->const_array(mfi_box);
    auto soil_wet_obs_arr = lsm_var_fields[LsmVar_SLAND::soil_moist_obs]->const_array(mfi_box);

    const Real d_relax_time = soil_nudge_time;
    if (soil_temp_nudging)
    {
        ParallelFor( box, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            if (land_mask_arr(i, j, 0) != 1) {
                return;
            }

            soil_temp_arr(i, j, k) -= (soil_temp_arr(i, j, k) - soil_temp_obs_arr(i, j, k))*dt/d_relax_time*soil_relax_depth_arr(i, j, k);
            soil_temp_nudge_arr(i, j, k) = (soil_temp_arr(i, j, k) - soil_temp_obs_arr(i, j, k))*soil_relax_depth_arr(i, j, k) / d_relax_time;
        });
    }

    if (soil_moist_nudging)
    {
        ParallelFor( box, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            if (land_mask_arr(i, j, 0) != 1) {
                return;
            }

            soil_wet_arr(i, j, k) -= (soil_wet_arr(i, j, k) - soil_wet_obs_arr(i, j, k))*dt/d_relax_time*soil_relax_depth_arr(i, j, k);
            soil_wet_nudge_arr(i, j, k) = (soil_wet_arr(i, j, k) - soil_wet_obs_arr(i, j, k))*soil_relax_depth_arr(i, j, k) / d_relax_time;
        });
    }
}
