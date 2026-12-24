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

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void SLM::update_snow_age (amrex::Real dt, amrex::Real tg, amrex::Real snow_water_eq_old, amrex::Real snow_water_eq,
                           amrex::Real aging_time_scale, amrex::Real grain_temp_coef, amrex::Real aging_coef_extra,
                           amrex::Real impurity_aging, amrex::Real snow_swe_max,
                           amrex::Real& snow_age_tau, amrex::Real& snow_age_factor)
{



    amrex::Real aging_total;
    amrex::Real aging_term1;
    amrex::Real aging_term2;
    amrex::Real aging_term3;
    amrex::Real aging_delta;
    amrex::Real sge;
    amrex::Real swe_frac;
    amrex::Real aging_delta0;
    amrex::Real arg;

    constexpr amrex::Real FREEZE_TEMP = 273.16;

    if(snow_water_eq <= zero) {
        snow_age_tau = zero;
    } else {
        aging_delta0 = dt/aging_time_scale;
        arg   = grain_temp_coef*(1.0/FREEZE_TEMP-1.0/tg);
        aging_term1  = std::exp(arg);
        aging_term2  = std::exp(std::min(amrex::Real(zero), aging_coef_extra*arg));
        aging_term3  = impurity_aging;
        aging_total  = aging_term1+aging_term2+aging_term3;
        aging_delta  = aging_delta0*aging_total;
        swe_frac  = std::max(amrex::Real(zero), snow_water_eq-snow_water_eq_old) / snow_swe_max;
        sge   = (snow_age_tau+aging_delta)*(1.0-swe_frac);
        snow_age_tau = std::max(amrex::Real(zero),sge);
    }

    snow_age_factor= snow_age_tau/(snow_age_tau+1.0);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void SLM::snow_albedo_bats (int  , amrex::Real  , amrex::Real cosz, amrex::Real snow_age_factor,
                               amrex::Real snowalb_cosz, amrex::Real snowalb_vis_fresh, amrex::Real snowalb_nir_fresh,
                               amrex::Real snowalb_vis_aging, amrex::Real snowalb_nir_aging,
                               amrex::Real snowalb_vis_direct, amrex::Real snowalb_nir_direct,
                               amrex::Real* snow_albedo_direct, amrex::Real* snow_albedo_diffuse)
{


    amrex::Real zen_factor;
    amrex::Real cf1;
    amrex::Real sl2;
    amrex::Real sl1;
    amrex::Real sl;

    snow_albedo_direct[0] = zero;
    snow_albedo_direct[1] = zero;
    snow_albedo_diffuse[0] = zero;
    snow_albedo_diffuse[1] = zero;


    sl=snowalb_cosz;
    sl1=1.0/sl;
    sl2=two*sl;
    cf1=((1.0+sl1)/(1.0+sl2*cosz)-sl1);
    zen_factor=std::max(cf1,amrex::Real(zero));

    snow_albedo_diffuse[0]=snowalb_vis_fresh*(1.0-snowalb_vis_aging*snow_age_factor);
    snow_albedo_diffuse[1]=snowalb_nir_fresh*(1.0-snowalb_nir_aging*snow_age_factor);

    snow_albedo_direct[0]=snow_albedo_diffuse[0]+snowalb_vis_direct*zen_factor*(1.0-snow_albedo_diffuse[0]);
    snow_albedo_direct[1]=snow_albedo_diffuse[1]+snowalb_nir_direct*zen_factor*(1.0-snow_albedo_diffuse[1]);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void SLM::ground_reflect_calc (int  , int band_count, int  , int ist, amrex::Real snow_cover_frac,
                            const amrex::Real* smc, const amrex::Real* snow_albedo_direct, const amrex::Real* snow_albedo_diffuse,
                            amrex::Real cosz, amrex::Real tg,
                            const amrex::Real* saturated_soil_albedo, const amrex::Real* dry_soil_albedo, const amrex::Real* lake_albedo,
                            amrex::Real* ground_albedo_direct, amrex::Real* ground_albedo_diffuse)
{


    amrex::Real inc;
    amrex::Real soil_direct_refl;
    amrex::Real soil_diffuse_refl;
    constexpr amrex::Real FREEZE_TEMP = 273.16;

    for (int ib = 0; ib < band_count; ib++) {
        inc = std::max(amrex::Real(0.11) - amrex::Real(0.40)*smc[0], amrex::Real(zero));
        if (ist == 1) {
            soil_direct_refl = std::min(saturated_soil_albedo[ib]+inc, dry_soil_albedo[ib]);
            soil_diffuse_refl = soil_direct_refl;
        } else if (tg > FREEZE_TEMP) {
            soil_direct_refl = 0.06/(std::max(amrex::Real(0.01),cosz)*std::max(amrex::Real(0.01),cosz)*std::max(amrex::Real(0.01),cosz)*
                           std::max(amrex::Real(0.01),cosz)*std::max(amrex::Real(0.01),cosz)*std::max(amrex::Real(0.01),cosz)*
                           std::max(amrex::Real(0.01),cosz) + 0.15);
            soil_diffuse_refl = 0.06;
        } else {
            soil_direct_refl = lake_albedo[ib];
            soil_diffuse_refl = soil_direct_refl;
        }

        ground_albedo_direct[ib] = soil_direct_refl*(1.0-snow_cover_frac) + snow_albedo_direct[ib]*snow_cover_frac;
        ground_albedo_diffuse[ib] = soil_diffuse_refl*(1.0-snow_cover_frac) + snow_albedo_diffuse[ib]*snow_cover_frac;
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void SLM::two_stream_calc (int ib, int ic, int  , amrex::Real cosz, amrex::Real vai,
                            amrex::Real wet_canopy_frac, amrex::Real t, const amrex::Real* ground_albedo_direct, const amrex::Real* ground_albedo_diffuse,
                            const amrex::Real* rho, const amrex::Real* tau, amrex::Real veg_cover, int  ,
                            amrex::Real xl, amrex::Real snow_single_scatter, amrex::Real snow_upscatter_direct, amrex::Real snow_upscatter_diffuse,
                            int radiation_option, amrex::Real rc, amrex::Real hvt, amrex::Real hvb, amrex::Real  ,
                            amrex::Real* fab, amrex::Real* fre, amrex::Real* ftd, amrex::Real* fti,
                            amrex::Real& leaf_proj_direct, amrex::Real* veg_refl, amrex::Real* ground_refl,
                            amrex::Real& between_gap_frac, amrex::Real& within_gap_frac,
                            amrex::Real& leaf_angle_xl_out, amrex::Real& leaf_orient_out, amrex::Real& leaf_angle_coef1_out, amrex::Real& leaf_angle_coef2_out)
{


    amrex::Real omega;
    amrex::Real single_scatter_leaf;
    amrex::Real iso_backscat;
    amrex::Real iso_backscat_lo;
    amrex::Real dir_backscat;
    amrex::Real dir_backscat_lo;
    amrex::Real ext;
    amrex::Real diffuse_mean_cos;
    amrex::Real cos_zenith_floor;
    amrex::Real asu;
    amrex::Real leaf_angle_fac;

    amrex::Real tmp0,tmp1,tmp2,scr3,scr4,scr5,scr6,scr7,scr8,scr9;
    amrex::Real p1,p2,p3,p4,s1,s2,u1,u2,u3;
    amrex::Real b,c,d,d1,d2,f,h,h1,h2,h3,h4,h5,h6,h7,h8,h9,h10;
    amrex::Real canopy_coef_a,canopy_coef_b,sigma_term;
    amrex::Real trans_ground_dir,trans_ground_dif,fres;
    amrex::Real veg_stem_density;
    amrex::Real veg_refl_term,gap_refl_term;

    constexpr amrex::Real PAI = 3.14159265;
    constexpr amrex::Real FREEZE_TEMP = 273.16;
    amrex::Real hd;
    amrex::Real bb;
    amrex::Real slant_angle;
    amrex::Real fa;
    amrex::Real new_veg_area;
    amrex::Real open_frac = one;
    amrex::Real gap   = one;

    if(vai == zero) {
            gap     = one;
            open_frac   = one;
    } else {
        if(radiation_option == 1) {
            veg_stem_density = -std::log(std::max(one-veg_cover,amrex::Real(0.01)))/(PAI*rc*rc);
            hd      = hvt - hvb;
            bb      = half_value * hd;
            slant_angle  = std::atan(bb/rc * std::tan(std::acos(std::max(amrex::Real(0.01),cosz))) );
            between_gap_frac    = std::exp(-veg_stem_density * PAI * rc*rc/std::cos(slant_angle) );
            fa      = vai/(1.33 * PAI * rc*rc*rc *(bb/rc)*veg_stem_density);
            new_veg_area  = hd*fa;
            within_gap_frac    = (one-between_gap_frac) * std::exp(-half_value*new_veg_area/cosz);
            gap     = std::min(one-veg_cover, between_gap_frac+within_gap_frac);

            open_frac   = 0.05;
        }

        if(radiation_option == 2) {
            gap     = zero;
            open_frac   = zero;
        }

        if(radiation_option == 3) {
            gap     = 1.0-veg_cover;
            open_frac   = 1.0-veg_cover;
        }
    }


    cos_zenith_floor  = std::max(amrex::Real(0.001), cosz);
    leaf_angle_fac   = std::min( std::max(xl, amrex::Real(-0.4)), amrex::Real(0.6));
    if (std::abs(leaf_angle_fac) <= 0.01) leaf_angle_fac = 0.01;
    canopy_coef_a   = half_value - 0.633*leaf_angle_fac - 0.330*leaf_angle_fac*leaf_angle_fac;
    canopy_coef_b   = 0.877 * (one-two*canopy_coef_a);
    leaf_proj_direct   = canopy_coef_a + canopy_coef_b*cos_zenith_floor;

    leaf_angle_xl_out = xl;
    leaf_orient_out = leaf_angle_fac;
    leaf_angle_coef1_out = canopy_coef_a;
    leaf_angle_coef2_out = canopy_coef_b;
    ext    = leaf_proj_direct/cos_zenith_floor;
    diffuse_mean_cos   = ( one - canopy_coef_a/canopy_coef_b * std::log((canopy_coef_a+canopy_coef_b)/canopy_coef_a) ) / canopy_coef_b;
    single_scatter_leaf = rho[ib] + tau[ib];
    tmp0   = leaf_proj_direct + canopy_coef_b*cos_zenith_floor;
    tmp1   = canopy_coef_a*cos_zenith_floor;
    asu    = half_value*single_scatter_leaf*leaf_proj_direct/tmp0 * ( one-tmp1/tmp0*std::log((tmp1+tmp0)/tmp1) );
    dir_backscat_lo = (1.0+diffuse_mean_cos*ext)/(single_scatter_leaf*diffuse_mean_cos*ext)*asu;
    iso_backscat_lo = half_value * ( rho[ib]+tau[ib] + (rho[ib]-tau[ib])
                    * ((one+leaf_angle_fac)/two)*((one+leaf_angle_fac)/two) ) / single_scatter_leaf;


    if (t > FREEZE_TEMP) {
        tmp0 = single_scatter_leaf;
        tmp1 = dir_backscat_lo;
        tmp2 = iso_backscat_lo;
    } else {
        tmp0 =   (1.0-wet_canopy_frac)*single_scatter_leaf        + wet_canopy_frac*snow_single_scatter;
        tmp1 = ( (1.0-wet_canopy_frac)*single_scatter_leaf*dir_backscat_lo + wet_canopy_frac*snow_single_scatter*snow_upscatter_direct ) / tmp0;
        tmp2 = ( (1.0-wet_canopy_frac)*single_scatter_leaf*iso_backscat_lo + wet_canopy_frac*snow_single_scatter*snow_upscatter_diffuse ) / tmp0;
    }

    omega = tmp0;
    dir_backscat = tmp1;
    iso_backscat = tmp2;


    b = 1.0 - omega + omega*iso_backscat;
    c = omega*iso_backscat;
    tmp0 = diffuse_mean_cos*ext;
    d = tmp0 * omega*dir_backscat;
    f = tmp0 * omega*(1.0-dir_backscat);
    tmp1 = b*b - c*c;
    h = std::sqrt(tmp1) / diffuse_mean_cos;
    sigma_term = tmp0*tmp0 - tmp1;
        if ( std::abs(sigma_term) < 1.0e-6 ) sigma_term = (sigma_term >= zero) ? 1.0e-6 : -1.0e-6;
    p1 = b + diffuse_mean_cos*h;
    p2 = b - diffuse_mean_cos*h;
    p3 = b + tmp0;
    p4 = b - tmp0;
    s1 = std::exp(-h*vai);
    s2 = std::exp(-ext*vai);
    if (ic == 0) {
        u1 = b - c/ground_albedo_direct[ib];
        u2 = b - c*ground_albedo_direct[ib];
        u3 = f + c*ground_albedo_direct[ib];
    } else {
        u1 = b - c/ground_albedo_diffuse[ib];
        u2 = b - c*ground_albedo_diffuse[ib];
        u3 = f + c*ground_albedo_diffuse[ib];
    }
    tmp2 = u1 - diffuse_mean_cos*h;
    scr3 = u1 + diffuse_mean_cos*h;
    d1 = p1*tmp2/s1 - p2*scr3*s1;
    scr4 = u2 + diffuse_mean_cos*h;
    scr5 = u2 - diffuse_mean_cos*h;
    d2 = scr4/s1 - scr5*s1;
    h1 = -d*p4 - c*f;
    scr6 = d - h1*p3/sigma_term;
    scr7 = ( d - c - h1/sigma_term*(u1+tmp0) ) * s2;
    h2 = ( scr6*tmp2/s1 - p2*scr7 ) / d1;
    h3 = - ( scr6*scr3*s1 - p1*scr7 ) / d1;
    h4 = -f*p3 - c*d;
    scr8 = h4/sigma_term;
    scr9 = ( u3 - scr8*(u2-tmp0) ) * s2;
    h5 = - ( scr8*scr4/s1 + scr9 ) / d2;
    h6 = ( scr8*scr5*s1 + scr9 ) / d2;
    h7 = (c*tmp2) / (d1*s1);
    h8 = (-c*scr3*s1) / d1;
    h9 = scr4 / (d2*s1);
    h10 = (-scr5*s1) / d2;


    if (ic == 0) {
        trans_ground_dir = s2                           *(1.0-gap) + gap;
        trans_ground_dif = (h4*s2/sigma_term + h5*s1 + h6/s1)*(1.0-gap);
    } else {
        trans_ground_dir = zero;
        trans_ground_dif = (h9*s1 + h10/s1)*(1.0-open_frac) + open_frac;
    }
    ftd[ib] = trans_ground_dir;
    fti[ib] = trans_ground_dif;


    if (ic == 0) {
        fres   = (h1/sigma_term + h2 + h3)*(1.0-gap  ) + ground_albedo_direct[ib]*gap;
        veg_refl_term = (h1/sigma_term + h2 + h3)*(1.0-gap  );
        gap_refl_term = ground_albedo_direct[ib]*gap;
    } else {
        fres   = (h7 + h8) *(1.0-open_frac) + ground_albedo_diffuse[ib]*open_frac;
        veg_refl_term = (h7 + h8) *(1.0-open_frac) + ground_albedo_diffuse[ib]*open_frac;
        gap_refl_term = zero;
    }
    fre[ib] = fres;

    veg_refl[ib] = veg_refl_term;
    ground_refl[ib] = gap_refl_term;


    fab[ib] = 1.0 - fre[ib] - (1.0-ground_albedo_direct[ib])*ftd[ib]
                            - (1.0-ground_albedo_diffuse[ib])*fti[ib];
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void SLM::surface_rad_calc (amrex::Real mpe, amrex::Real sunlit_frac, amrex::Real shaded_frac, amrex::Real eff_leaf_area, amrex::Real vai,
                         amrex::Real sunlit_leaf_area, amrex::Real shaded_leaf_area,
                         const amrex::GpuArray<amrex::Real,2>& solar_direct, const amrex::GpuArray<amrex::Real,2>& solar_diffuse,
                         const amrex::Real* canopy_absorb_direct, const amrex::Real* canopy_absorb_diffuse, const amrex::Real* trans_dir_dir,
                         const amrex::Real* trans_dir_dif, const amrex::Real* trans_dif_dif, const amrex::Real* ground_albedo_direct,
                         const amrex::Real* ground_albedo_diffuse, const amrex::Real* albedo_direct, const amrex::Real* albedo_diffuse,
                         const amrex::Real* veg_refl_direct, const amrex::Real* veg_refl_diffuse, const amrex::Real* ground_refl_direct, const amrex::Real* ground_refl_diffuse,
                         amrex::Real& par_sunlit, amrex::Real& par_shaded, amrex::Real& sav, amrex::Real& sag,
                         amrex::Real& fsa, amrex::Real& fsr, amrex::Real& veg_refl_sw, amrex::Real& ground_refl_sw)
{


    constexpr int NUM_BANDS = 2;

    amrex::Real abs;
    amrex::Real refl_nir;
    amrex::Real refl_vis;
    amrex::Real leaf_area_frac;
    amrex::Real trd;
    amrex::Real tri;
    amrex::Real cad[2];
    amrex::Real cai[2];


    sag = zero;
    sav = zero;
    fsa = zero;


    for (int ib = 0; ib < NUM_BANDS; ib++) {


        cad[ib] = solar_direct[ib]*canopy_absorb_direct[ib];
        cai[ib] = solar_diffuse[ib]*canopy_absorb_diffuse[ib];
        sav     = sav + cad[ib] + cai[ib];
        fsa     = fsa + cad[ib] + cai[ib];


        trd = solar_direct[ib]*trans_dir_dir[ib];
        tri = solar_direct[ib]*trans_dir_dif[ib] + solar_diffuse[ib]*trans_dif_dif[ib];


        abs = trd*(1.0-ground_albedo_direct[ib]) + tri*(1.0-ground_albedo_diffuse[ib]);
        sag = sag + abs;
        fsa = fsa + abs;
    }


    leaf_area_frac = eff_leaf_area / std::max(vai,mpe);
    if (sunlit_frac > zero) {
        par_sunlit = (cad[0]+sunlit_frac*cai[0]) * leaf_area_frac / std::max(sunlit_leaf_area,mpe);
        par_shaded = (shaded_frac*cai[0])*leaf_area_frac / std::max(shaded_leaf_area,mpe);
    } else {
        par_sunlit = zero;
        par_shaded = (cad[0]+cai[0])*leaf_area_frac / std::max(shaded_leaf_area,mpe);
    }


    refl_vis = albedo_direct[0]*solar_direct[0] + albedo_diffuse[0]*solar_diffuse[0];
    refl_nir = albedo_direct[1]*solar_direct[1] + albedo_diffuse[1]*solar_diffuse[1];
    fsr  = refl_vis + refl_nir;

    veg_refl_sw = veg_refl_direct[0]*solar_direct[0]+veg_refl_diffuse[0]*solar_diffuse[0]+veg_refl_direct[1]*solar_direct[1]+veg_refl_diffuse[1]*solar_diffuse[1];
    ground_refl_sw = ground_refl_direct[0]*solar_direct[0]+ground_refl_diffuse[0]*solar_diffuse[0]+ground_refl_direct[1]*solar_direct[1]+ground_refl_diffuse[1]*solar_diffuse[1];
}

void SLM::radiation_step (const amrex::MFIter &mfi)
{
    const int d_top_layer = k_top_lsm;
    const int d_radiation_mode = radiation_option;
    const int d_albedo_mode = albedo_option;

    auto box = mfi.tilebox();

    auto land_mask_arr = is_land_field.const_array(mfi);
    auto veg_type_arr = lsm_var_fields[LsmVar_SLAND::veg_kind]->const_array(mfi);
    auto veg_kind_arr = veg_category.const_array(mfi);

    auto dir_vis_xy_view  = lsm_var_fields[LsmVar_SLAND::ref_sw_dir_vis]->const_array(mfi);
    auto dir_nir_xy_view  = lsm_var_fields[LsmVar_SLAND::ref_sw_dir_nir]->const_array(mfi);
    auto dif_vis_xy_view = lsm_var_fields[LsmVar_SLAND::ref_sw_dif_vis]->const_array(mfi);
    auto dif_nir_xy_view = lsm_var_fields[LsmVar_SLAND::ref_sw_dif_nir]->const_array(mfi);
    auto cos_zenith_arr      = lsm_var_fields[LsmVar_SLAND::cos_solar_zenith]->const_array(mfi);
    auto precip_ref_arr     = lsm_var_fields[LsmVar_SLAND::ref_rain_rate]->const_array(mfi);

    auto LEAF_AREA_IDX_arr   = LAI.const_array(mfi);
    auto STEM_AREA_IDX_arr   = SAI.const_array(mfi);
    auto t_canopy_arr = canop_temp_mf.const_array(mfi);
    auto t_gsurf_arr = ground_skin_temp.const_array(mfi);
    auto soil_wet_arr = lsm_var_fields[LsmVar_SLAND::soil_moist]->const_array(mfi);
    auto porosity_arr = lsm_var_fields[LsmVar_SLAND::soil_porosity]->const_array(mfi);
    auto veg_cover_arr = lsm_var_fields[LsmVar_SLAND::cover_fraction]->const_array(mfi);

    auto LeafAngleParam_arr = mix_length_sfc.const_array(mfi);
    auto top_height_arr = ztop_val.const_array(mfi);

    auto tauss_view_arr  = snow_age_tau_field.array(mfi);

    auto rad_budget_arr = net_radiation_field.array(mfi);
    auto skin_t_arr  = t_skin_mf.array(mfi);

    auto lw_ref_arr = lsm_var_fields[LsmVar_SLAND::ref_lw_down]->const_array(mfi);

    auto LW_emissivity_surf_arr     = lsm_var_fields[LsmVar_SLAND::surface_emissivity]->array(mfi);
    auto nir_direct_refl_arr  = lsm_var_fields[LsmVar_SLAND::surface_albedo_nir]->array(mfi);
    auto vis_direct_refl_arr  = lsm_var_fields[LsmVar_SLAND::surface_albedo_vis]->array(mfi);
    auto nir_diffuse_albedo_arr  = lsm_var_fields[LsmVar_SLAND::surface_albedo_nir_diffuse]->array(mfi);
    auto vis_diffuse_albedo_arr  = lsm_var_fields[LsmVar_SLAND::surface_albedo_vis_diffuse]->array(mfi);

    amrex::Real snow_aging_timestep = m_time_step;

    const amrex::Real* d_leaf_reflect_vis = d_vegetation_properties.at("leaf_refl_visible")->data();
    const amrex::Real* d_leaf_reflect_nir = d_vegetation_properties.at("leaf_refl_near_ir")->data();
    const amrex::Real* d_stem_reflect_vis = d_vegetation_properties.at("stem_refl_visible")->data();
    const amrex::Real* d_stem_reflect_nir = d_vegetation_properties.at("stem_refl_near_ir")->data();
    const amrex::Real* d_leaf_transmit_vis = d_vegetation_properties.at("leaf_trans_visible")->data();
    const amrex::Real* d_leaf_transmit_nir = d_vegetation_properties.at("leaf_trans_near_ir")->data();
    const amrex::Real* d_stem_transmit_vis = d_vegetation_properties.at("stem_trans_visible")->data();
    const amrex::Real* d_stem_transmit_nir = d_vegetation_properties.at("stem_trans_near_ir")->data();
    const amrex::Real* d_stom_res_veg = d_vegetation_properties.at("rc")->data();
    const amrex::Real* d_canopy_base_hgt = d_vegetation_properties.at("hvb")->data();
    const amrex::Real* d_veg_density = d_vegetation_properties.at("den")->data();

    const amrex::Real* d_soil_saturated_albedo_vis = d_radiation_properties.at("sat_soil_vis_refl")->data();
    const amrex::Real* d_soil_saturated_albedo_nir = d_radiation_properties.at("sat_soil_nir_refl")->data();
    const amrex::Real* d_soil_dry_albedo_vis = d_radiation_properties.at("dry_soil_vis_refl")->data();
    const amrex::Real* d_soil_dry_albedo_nir = d_radiation_properties.at("dry_soil_nir_refl")->data();
    const amrex::Real* d_lake_reflect = d_radiation_properties.at("lake_albedo")->data();
    const amrex::Real* d_single_scatter = d_radiation_properties.at("single_scatter")->data();

    const amrex::Real d_soil_beta_dir = snow_upscatter_direct_rad;
    const amrex::Real d_soil_beta_diff = snow_upscatter_diffuse_rad;
    const amrex::Real d_aging_tau = aging_time_scale_rad;
    const amrex::Real d_grain_aging = grain_temp_coef_rad;
    const amrex::Real d_extra_aging = aging_coef_extra_rad;
    const amrex::Real d_impurity_factor = impurity_aging_rad;
    const amrex::Real d_swe_max = snow_swe_max_rad;
    const amrex::Real d_snowalb_cos_zenith = snowalb_cosz_rad;
    const amrex::Real d_snowalb_vis_fresh = snowalb_vis_fresh_rad;
    const amrex::Real d_snowalb_nir_fresh = snowalb_nir_fresh_rad;
    const amrex::Real d_snowalb_vis_aging = snowalb_vis_aging_rad;
    const amrex::Real d_snowalb_nir_aging = snowalb_nir_aging_rad;
    const amrex::Real d_snowalb_vis_direct = snowalb_vis_direct_rad;
    const amrex::Real d_snowalb_nir_direct = snowalb_nir_direct_rad;

    const amrex::Real d_snow_emissivity = snow_emissivity_rad;
    const amrex::Real d_soil_emissivity = soil_emissivity_rad;
    const amrex::Real d_lake_emissivity = lake_emissivity_rad;

    constexpr amrex::Real SB = 5.67e-08;

    ParallelFor( box, [=] AMREX_GPU_DEVICE (int i, int j, int)
    {
        if (land_mask_arr(i, j, 0) != 1) {
            return;
        }

        constexpr amrex::Real MPE = 1.0E-6;
        constexpr int NUM_BANDS = 2;
        amrex::Real snow_age_factor;
        amrex::Real ground_albedo_direct[2];
        amrex::Real ground_albedo_diffuse[2];
        amrex::Real albedo_direct[2];
        amrex::Real albedo_diffuse[2];
        amrex::Real canopy_absorb_direct[2];
        amrex::Real canopy_absorb_diffuse[2];
        amrex::Real trans_dir_dir[2];
        amrex::Real trans_dir_dif[2];
        amrex::Real trans_dif_dif[2];
        amrex::Real veg_refl_direct[2], veg_refl_diffuse[2], ground_refl_direct[2], ground_refl_diffuse[2];
        amrex::Real snow_albedo_direct[2];
        amrex::Real snow_albedo_diffuse[2];
        amrex::Real trans_dif_dir[2];

        amrex::Real shaded_frac;
        amrex::Real vai;
        amrex::Real sunlit_frac;
        amrex::Real sunlit_leaf_area;
        amrex::Real shaded_leaf_area;
        amrex::Real par_sunlit;
        amrex::Real par_shaded;
        amrex::Real sav;
        amrex::Real sag;
        amrex::Real fsa;
        amrex::Real fsr;
        amrex::Real veg_refl_sw;
        amrex::Real ground_refl_sw;
        amrex::Real between_gap_frac, within_gap_frac;
        amrex::Real leaf_proj_direct;
        amrex::Real ext;
        amrex::Real leaf_orient_diag, leaf_angle_diag, dist_coef_a_diag, dist_coef_b_diag;

        amrex::Real rho[2];
        amrex::Real tau[2];
        amrex::Real wl, ws;

        amrex::Real cosz = cos_zenith_arr(i, j, 0);
        amrex::Real eff_leaf_area = LEAF_AREA_IDX_arr(i, j, 0);
        amrex::Real eff_stem_area = STEM_AREA_IDX_arr(i, j, 0);
        amrex::Real tv = t_canopy_arr(i, j, 0);
        amrex::Real tg = t_gsurf_arr(i, j, 0);
        amrex::Real veg_cover = veg_cover_arr(i, j, d_top_layer);
        int veg_type_id = static_cast<int>(veg_type_arr(i, j, d_top_layer));
        int veg_cat_idx = veg_type_id - 1;

        const amrex::GpuArray<amrex::Real,2> solar_direct {dir_vis_xy_view(i, j, 0), dir_nir_xy_view(i, j, 0)};
        const amrex::GpuArray<amrex::Real,2> solar_diffuse {dif_vis_xy_view(i, j, 0), dif_nir_xy_view(i, j, 0)};

        amrex::Real snow_cover_frac = zero;
        amrex::Real snow_height = zero;
        amrex::Real snow_water_eq_old = zero;
        amrex::Real snow_water_eq = zero;
        amrex::Real snowfall_rate = zero;
        amrex::ignore_unused(snow_height, snowfall_rate);

        amrex::Real wet_canopy_frac = (precip_ref_arr(i, j, 0) > zero) ? 0.1 : zero;

        amrex::Real smc[1];
        smc[0] = soil_wet_arr(i, j, d_top_layer) * porosity_arr(i, j, d_top_layer);

        int soil_layer_total = 1;
        int ice = 0;
        int ist = 1;

        between_gap_frac = zero;
        within_gap_frac = zero;
        for (int ib = 0; ib < NUM_BANDS; ib++) {
            ground_albedo_direct[ib] = zero;
            ground_albedo_diffuse[ib] = zero;
            albedo_direct[ib] = zero;
            albedo_diffuse[ib] = zero;
            canopy_absorb_direct[ib] = zero;
            canopy_absorb_diffuse[ib] = zero;
            trans_dir_dir[ib] = zero;
            trans_dir_dif[ib] = zero;
            trans_dif_dif[ib] = zero;
            snow_albedo_direct[ib] = zero;
            snow_albedo_diffuse[ib] = zero;
            veg_refl_direct[ib] = zero;
            veg_refl_diffuse[ib] = zero;
            ground_refl_direct[ib] = zero;
            ground_refl_diffuse[ib] = zero;
            trans_dif_dir[ib] = zero;
        }
        sunlit_frac = zero;


        update_snow_age(snow_aging_timestep, tg, snow_water_eq_old, snow_water_eq, d_aging_tau, d_grain_aging, d_extra_aging,
                        d_impurity_factor, d_swe_max, tauss_view_arr(i,j,0), snow_age_factor);

        if (cosz > zero) {

            vai = eff_leaf_area + eff_stem_area;
            wl  = eff_leaf_area / std::max(vai,MPE);
            ws  = eff_stem_area / std::max(vai,MPE);

            if(d_albedo_mode == 1) {
                snow_albedo_bats(NUM_BANDS, snow_cover_frac, cosz, snow_age_factor,
                                   d_snowalb_cos_zenith, d_snowalb_vis_fresh, d_snowalb_nir_fresh,
                                   d_snowalb_vis_aging, d_snowalb_nir_aging,
                                   d_snowalb_vis_direct, d_snowalb_nir_direct,
                                   snow_albedo_direct, snow_albedo_diffuse);
            }

            int soil_color_class = 3;
            amrex::Real saturated_soil_albedo[2], dry_soil_albedo[2], lake_albedo[2];
            saturated_soil_albedo[0] = d_soil_saturated_albedo_vis[soil_color_class];
            saturated_soil_albedo[1] = d_soil_saturated_albedo_nir[soil_color_class];
            dry_soil_albedo[0] = d_soil_dry_albedo_vis[soil_color_class];
            dry_soil_albedo[1] = d_soil_dry_albedo_nir[soil_color_class];
            lake_albedo[0] = d_lake_reflect[0];
            lake_albedo[1] = d_lake_reflect[1];

            ground_reflect_calc(soil_layer_total, NUM_BANDS, ice, ist, snow_cover_frac, smc, snow_albedo_direct, snow_albedo_diffuse, cosz, tg,
                            saturated_soil_albedo, dry_soil_albedo, lake_albedo, ground_albedo_direct, ground_albedo_diffuse);

            const bool has_veg_canopy = veg_kind_arr(i, j, 0) == 1 && veg_cover > zero && vai > zero;
            if (has_veg_canopy) {
                for (int ib = 0; ib < NUM_BANDS; ib++) {
                    amrex::Real leaf_refl_val = (ib == 0) ? d_leaf_reflect_vis[veg_cat_idx] : d_leaf_reflect_nir[veg_cat_idx];
                    amrex::Real stem_refl_val = (ib == 0) ? d_stem_reflect_vis[veg_cat_idx] : d_stem_reflect_nir[veg_cat_idx];
                    amrex::Real leaf_trans_val = (ib == 0) ? d_leaf_transmit_vis[veg_cat_idx] : d_leaf_transmit_nir[veg_cat_idx];
                    amrex::Real stem_trans_val = (ib == 0) ? d_stem_transmit_vis[veg_cat_idx] : d_stem_transmit_nir[veg_cat_idx];
                    rho[ib] = std::max(leaf_refl_val*wl + stem_refl_val*ws, MPE);
                    tau[ib] = std::max(leaf_trans_val*wl + stem_trans_val*ws, MPE);
                }


                for (int ib = 0; ib < NUM_BANDS; ib++) {
                    two_stream_calc(ib, 0, veg_type_id, cosz, vai, wet_canopy_frac, tv, ground_albedo_direct, ground_albedo_diffuse,
                                    rho, tau, veg_cover, ist,
                                    LeafAngleParam_arr(i,j,0), d_single_scatter[ib], d_soil_beta_dir, d_soil_beta_diff,
                                    d_radiation_mode, d_stom_res_veg[veg_cat_idx], top_height_arr(i,j,0), d_canopy_base_hgt[veg_cat_idx], d_veg_density[veg_cat_idx],
                                    canopy_absorb_direct, albedo_direct, trans_dir_dir, trans_dir_dif, leaf_proj_direct, veg_refl_direct, ground_refl_direct, between_gap_frac, within_gap_frac,
                                    leaf_orient_diag, leaf_angle_diag, dist_coef_a_diag, dist_coef_b_diag);

                    two_stream_calc(ib, 1, veg_type_id, cosz, vai, wet_canopy_frac, tv, ground_albedo_direct, ground_albedo_diffuse,
                                    rho, tau, veg_cover, ist,
                                    LeafAngleParam_arr(i,j,0), d_single_scatter[ib], d_soil_beta_dir, d_soil_beta_diff,
                                    d_radiation_mode, d_stom_res_veg[veg_cat_idx], top_height_arr(i,j,0), d_canopy_base_hgt[veg_cat_idx], d_veg_density[veg_cat_idx],
                                    canopy_absorb_diffuse, albedo_diffuse, trans_dif_dir, trans_dif_dif, leaf_proj_direct, veg_refl_diffuse, ground_refl_diffuse, between_gap_frac, within_gap_frac,
                                    leaf_orient_diag, leaf_angle_diag, dist_coef_a_diag, dist_coef_b_diag);
                }

                ext = leaf_proj_direct/cosz * std::sqrt(one-rho[0]-tau[0]);
                sunlit_frac = (one-std::exp(-ext*vai)) / std::max(ext*vai,MPE);
                ext = sunlit_frac;

                if (ext < 0.01) {
                    wl = zero;
                } else {
                    wl = ext;
                }
                sunlit_frac = wl;
            } else {
                for (int ib = 0; ib < NUM_BANDS; ib++) {
                    albedo_direct[ib] = ground_albedo_direct[ib];
                    albedo_diffuse[ib] = ground_albedo_diffuse[ib];
                    trans_dir_dir[ib] = one;
                    trans_dif_dif[ib] = one;
                    ground_refl_direct[ib] = ground_albedo_direct[ib];
                    ground_refl_diffuse[ib] = ground_albedo_diffuse[ib];
                }
            }

        }


        shaded_frac = 1.0-sunlit_frac;
        sunlit_leaf_area = eff_leaf_area*sunlit_frac;
        shaded_leaf_area = eff_leaf_area*shaded_frac;
        vai = eff_leaf_area+ eff_stem_area;

        surface_rad_calc(MPE, sunlit_frac, shaded_frac, eff_leaf_area, vai, sunlit_leaf_area, shaded_leaf_area, solar_direct, solar_diffuse,
                     canopy_absorb_direct, canopy_absorb_diffuse, trans_dir_dir, trans_dir_dif, trans_dif_dif, ground_albedo_direct, ground_albedo_diffuse, albedo_direct, albedo_diffuse,
                     veg_refl_direct, veg_refl_diffuse, ground_refl_direct, ground_refl_diffuse,
                     par_sunlit, par_shaded, sav, sag, fsa, fsr, veg_refl_sw, ground_refl_sw);


        amrex::Real thermal_ir_down = lw_ref_arr(i, j, 0);

        amrex::Real emv = 1.0 - std::exp(-(eff_leaf_area + eff_stem_area));

        amrex::Real emg;
        if (ist == 1) {
            emg = d_soil_emissivity * (1.0 - snow_cover_frac) + d_snow_emissivity * snow_cover_frac;
        } else {
            emg = d_lake_emissivity * (1.0 - snow_cover_frac) + d_snow_emissivity * snow_cover_frac;
        }

        amrex::Real lw_air_canopy_coef = -emv * (1.0 + (1.0 - emv) * (1.0 - emg)) * thermal_ir_down
                          - emv * emg * SB * amrex::Math::powi<4>(tg);
        amrex::Real lw_temp_canopy_coef = (two - emv * (one - emg)) * emv * SB;
        amrex::Real irc = lw_air_canopy_coef + lw_temp_canopy_coef * amrex::Math::powi<4>(tv);

        amrex::Real lw_air_ground_coef = -emg * (1.0 - emv) * thermal_ir_down - emg * emv * SB * amrex::Math::powi<4>(tv);
        amrex::Real lw_temp_ground_coef = emg * SB;
        amrex::Real irg = lw_temp_ground_coef * amrex::Math::powi<4>(tg) + lw_air_ground_coef;

        amrex::Real canopy_lw_emit = emv * SB * amrex::Math::powi<4>(tv);
        amrex::Real ground_lw_emit = emg * SB * amrex::Math::powi<4>(tg);
        amrex::Real lw_down1 = thermal_ir_down;
        amrex::Real lw_down2 = (1.0 - emv) * thermal_ir_down + canopy_lw_emit;
        amrex::Real lw_up2 = ground_lw_emit + (1.0 - emg) * lw_down2;
        amrex::Real lw_up1 = thermal_ir_down + irc + irg;


        rad_budget_arr(i, j, 0, SLAND_NetRad::net_sw_canopy) = sav;
        rad_budget_arr(i, j, 0, SLAND_NetRad::net_sw_ground) = sag;

        rad_budget_arr(i, j, 0, SLAND_NetRad::canopy_lw_emit) = canopy_lw_emit;
        rad_budget_arr(i, j, 0, SLAND_NetRad::ground_lw_emit) = ground_lw_emit;
        rad_budget_arr(i, j, 0, SLAND_NetRad::net_lwup_canopy) = lw_up1;
        rad_budget_arr(i, j, 0, SLAND_NetRad::net_lwup_ground) = lw_up2;
        rad_budget_arr(i, j, 0, SLAND_NetRad::net_lwdn_canopy) = lw_down1;
        rad_budget_arr(i, j, 0, SLAND_NetRad::net_lwdn_ground) = lw_down2;
        rad_budget_arr(i, j, 0, SLAND_NetRad::net_lw_canopy) = -irc;
        rad_budget_arr(i, j, 0, SLAND_NetRad::net_lw_ground) = -irg;

        rad_budget_arr(i, j, 0, SLAND_NetRad::net_rad_canopy) = sav - irc;
        rad_budget_arr(i, j, 0, SLAND_NetRad::net_rad_ground) = sag - irg;

        const amrex::Real sw_in_total = solar_direct[0] + solar_direct[1] + solar_diffuse[0] + solar_diffuse[1];
        rad_budget_arr(i, j, 0, SLAND_NetRad::net_swdn_canopy) = sw_in_total;

        rad_budget_arr(i, j, 0, SLAND_NetRad::net_swup_canopy) = fsr;

        amrex::Real sw_down_floor = zero;
        for (int ib = 0; ib < NUM_BANDS; ib++) {
            sw_down_floor += solar_direct[ib] * (trans_dir_dir[ib] + trans_dir_dif[ib])
                            + solar_diffuse[ib] * trans_dif_dif[ib];
        }
        rad_budget_arr(i, j, 0, SLAND_NetRad::net_swdn_ground) = sw_down_floor;
        rad_budget_arr(i, j, 0, SLAND_NetRad::net_swup_ground) = sw_down_floor - sag;

        vis_direct_refl_arr(i, j, 0) = albedo_direct[0];
        nir_direct_refl_arr(i, j, 0) = albedo_direct[1];
        vis_diffuse_albedo_arr(i, j, 0) = albedo_diffuse[0];
        nir_diffuse_albedo_arr(i, j, 0) = albedo_diffuse[1];

        vis_direct_refl_arr(i, j, d_top_layer) = albedo_direct[0];
        nir_direct_refl_arr(i, j, d_top_layer) = albedo_direct[1];
        vis_diffuse_albedo_arr(i, j, d_top_layer) = albedo_diffuse[0];
        nir_diffuse_albedo_arr(i, j, d_top_layer) = albedo_diffuse[1];

        amrex::Real emissivity_surf = emv + emg * (1.0 - emv)
                              + emv * (1.0 - emv) * (1.0 - emg);
        LW_emissivity_surf_arr(i, j, 0) = emissivity_surf;
        LW_emissivity_surf_arr(i, j, d_top_layer) = LW_emissivity_surf_arr(i, j, 0);

        skin_t_arr(i, j, 0) = std::pow(
            std::max(MPE, (lw_up1 - (one - emissivity_surf) * thermal_ir_down) /
                     (emissivity_surf * SB)), fourth);

    });
}
