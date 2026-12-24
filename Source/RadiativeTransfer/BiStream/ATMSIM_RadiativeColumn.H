#ifndef ATMSIM_COLUMN_RAD_H_
#define ATMSIM_COLUMN_RAD_H_

#include <algorithm>
#include <cmath>
#include <type_traits>

#include <AMReX_Array4.H>
#include <AMReX_Box.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuControl.H>
#include <AMReX_Math.H>
#include <AMReX_REAL.H>

#include <AtmSim_Constants.H>
#include <ATMSIM_STATE_LAW.H>
#include <AtmSim_IndexMap.H>
#include <AtmSim_RadStruct.H>
#include <ATMSIM_ShortwaveSolver.H>
#include <ATMSIM_LongwaveSolver.H>
#include <AtmSim_PrognosticCloudFraction.H>
#include <AtmSim_AerosolOpticalDepth.H>
#include <AtmSim_OrbCosZenith.H>
#include <ATMSIM_SkinTemperature.H>
#include <ATMSIM_TerrainGeometry.H>


struct ColumnRadParams
{
    bool shortwave_enabled = true;
    bool longwave_enabled = true;
    amrex::Real optical_depth_per_layer = 0.05;
    amrex::Real longwave_depth_per_layer = 1.0;

    OpticalDepthProfileType optical_depth_profile_type = OpticalDepthProfileType::Constant;
    amrex::Real cloud_floor_height_m = 500.0;
    amrex::Real cloud_ceiling_height_m = 1000.0;
    amrex::Real cloud_optical_depth_per_layer = 0.5;

    amrex::Real scatter_ratio = 0.0;
    amrex::Real phase_asymmetry = 0.0;
    amrex::Real cloud_scatter_ratio = 0.0;
    amrex::Real cloud_phase_asymmetry = 0.0;

    amrex::Real surface_albedo_shortwave = 0.3;
    amrex::Real surface_albedo_shortwave_diffuse = -1.0;
    amrex::Real shortwave_visible_share = 0.5;
    amrex::Real surface_emissivity_longwave = 0.99;
    amrex::Real default_surface_temp = 300.0;
    amrex::Real rdOverCp = dry_r_over_spheat;

    bool shortwave_depth_dynamic_enable = false;
    bool longwave_depth_dynamic_enable = false;
    amrex::Real shortwave_depth_vapor_coef = 0.0;
    amrex::Real shortwave_depth_cloud_water_coef = 0.0;
    amrex::Real longwave_depth_vapor_coef = 0.0;
    amrex::Real longwave_depth_cloud_water_coef = 0.0;

    bool cloud_coverage_prognostic_enable = false;
    amrex::Real cloud_coverage_humidity_min = 0.0;
    amrex::Real cloud_coverage_humidity_max = 1.0;
    amrex::Real cloud_coverage_water_scale = 1.0e-3;

    bool aerosol_active = false;
    AerosolShapeType aerosol_shape_type = AerosolShapeType::Constant;
    amrex::Real aerosol_optical_depth_per_layer = 0.0;
    amrex::Real aerosol_decay_length_m = 2000.0;
    amrex::Real aerosol_optical_depth_surface = 0.0;

    OpticalDepthModel optical_depth_model = OpticalDepthModel::LayerWise;
    amrex::Real shortwave_dry_absorb = 4.0e-6;
    amrex::Real shortwave_dry_scatter = 3.0e-6;
    amrex::Real shortwave_vapor_absorb = 4.0e-3;
    amrex::Real shortwave_cloud_extinct = 150.0;
    amrex::Real shortwave_cloud_scatter_ratio = 0.9999;
    amrex::Real shortwave_cloud_asymmetry = 0.85;

    bool longwave_mass_absorb_enable = false;
    amrex::Real longwave_dry_absorb = 1.0e-4;
    amrex::Real longwave_vapor_absorb = 0.1;
    amrex::Real longwave_cloud_absorb = 158.0;

    bool time_varying_sun = false;
    amrex::Real fixed_solar_cosine = 0.5;
    amrex::Real S0 = 1360.9;
    amrex::Real frac_day = 1.0;
    amrex::Real solar_declination_angle = 0.0;
    amrex::Real constant_latitude_rad = 0.0;
    amrex::Real constant_longitude_rad = 0.0;
};
static_assert(std::is_trivially_copyable<ColumnRadParams>::value,
              "ColumnRadParams must stay trivially copyable so it can be captured by device lambdas");

inline ColumnRadParams make_column_rad_params (const RadiationChoice& rc,
                                                const amrex::Real rdOverCp)
{
    ColumnRadParams p;
    p.shortwave_enabled = rc.shortwave_enabled;
    p.longwave_enabled = rc.longwave_enabled;
    p.optical_depth_per_layer = rc.optical_depth_per_layer;
    p.longwave_depth_per_layer = rc.longwave_depth_per_layer;
    p.optical_depth_profile_type = rc.optical_depth_profile_type;
    p.cloud_floor_height_m = rc.cloud_floor_height_m;
    p.cloud_ceiling_height_m = rc.cloud_ceiling_height_m;
    p.cloud_optical_depth_per_layer = rc.cloud_optical_depth_per_layer;
    p.scatter_ratio = rc.scatter_ratio;
    p.phase_asymmetry = rc.phase_asymmetry;
    p.cloud_scatter_ratio = rc.cloud_scatter_ratio;
    p.cloud_phase_asymmetry = rc.cloud_phase_asymmetry;
    p.surface_albedo_shortwave = rc.surface_albedo_shortwave;
    p.surface_albedo_shortwave_diffuse = rc.surface_albedo_shortwave_diffuse;
    p.shortwave_visible_share = rc.shortwave_visible_share;
    p.surface_emissivity_longwave = rc.surface_emissivity_longwave;
    p.default_surface_temp = rc.water_skin_temp;
    p.rdOverCp = rdOverCp;
    p.shortwave_depth_dynamic_enable = rc.shortwave_depth_dynamic_enable;
    p.longwave_depth_dynamic_enable = rc.longwave_depth_dynamic_enable;
    p.shortwave_depth_vapor_coef = rc.shortwave_depth_vapor_coef;
    p.shortwave_depth_cloud_water_coef = rc.shortwave_depth_cloud_water_coef;
    p.longwave_depth_vapor_coef = rc.longwave_depth_vapor_coef;
    p.longwave_depth_cloud_water_coef = rc.longwave_depth_cloud_water_coef;
    p.cloud_coverage_prognostic_enable = rc.cloud_coverage_prognostic_enable;
    p.cloud_coverage_humidity_min = rc.cloud_coverage_humidity_min;
    p.cloud_coverage_humidity_max = rc.cloud_coverage_humidity_max;
    p.cloud_coverage_water_scale = rc.cloud_coverage_water_scale;
    p.aerosol_active = rc.aerosol_active;
    p.aerosol_shape_type = rc.aerosol_shape_type;
    p.aerosol_optical_depth_per_layer = rc.aerosol_optical_depth_per_layer;
    p.aerosol_decay_length_m = rc.aerosol_decay_length_m;
    p.aerosol_optical_depth_surface = rc.aerosol_optical_depth_surface;
    p.optical_depth_model = rc.optical_depth_model;
    p.shortwave_dry_absorb = rc.shortwave_dry_absorb;
    p.shortwave_dry_scatter = rc.shortwave_dry_scatter;
    p.shortwave_vapor_absorb = rc.shortwave_vapor_absorb;
    p.shortwave_cloud_extinct = rc.shortwave_cloud_extinct;
    p.shortwave_cloud_scatter_ratio = rc.shortwave_cloud_scatter_ratio;
    p.shortwave_cloud_asymmetry = rc.shortwave_cloud_asymmetry;
    p.longwave_mass_absorb_enable = rc.longwave_mass_absorb_enable;
    p.longwave_dry_absorb = rc.longwave_dry_absorb;
    p.longwave_vapor_absorb = rc.longwave_vapor_absorb;
    p.longwave_cloud_absorb = rc.longwave_cloud_absorb;
    p.time_varying_sun = !(rc.fixed_zenith_cosine > 0.0);
    p.fixed_solar_cosine = rc.fixed_zenith_cosine;
    p.S0 = (rc.fixed_solar_constant >= 0.0) ? rc.fixed_solar_constant : 1360.9;
    p.constant_latitude_rad = rc.radiation_ref_latitude * PI / 180.0;
    p.constant_longitude_rad = rc.radiation_ref_longitude * PI / 180.0;
    return p;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real temp_from_density_theta (amrex::Real dens_potential,
                                           amrex::Real rho,
                                           amrex::Real qv = 0.0)
{
    if (!(rho > 0.0) || !amrex::Math::isfinite(rho) ||
        !(dens_potential > 0.0) || !amrex::Math::isfinite(dens_potential)) {
        return 288.15;
    }
    if (!(qv >= 0.0) || !amrex::Math::isfinite(qv)) {
        qv = 0.0;
    }

    amrex::Real T = getTempFromRhoRhoTheta(rho, dens_potential, qv);
    if (!amrex::Math::isfinite(T) || T <= 0.0) {
        return 288.15;
    }

    T = std::max(T, amrex::Real(100.0));
    T = std::min(T, amrex::Real(400.0));
    return T;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool is_valid_surface_temp (amrex::Real value)
{
    return amrex::Math::isfinite(value) && value > 0.0 && value < landsurf_missing;
}

enum class SurfaceMap { Uniform, PerColumn };

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real pick_shortwave_albedo (
    int i, int j,
    const amrex::Array4<const amrex::Real>* hetero_albedo_shortwave,
    const ColumnRadParams& radiation_options,
    SurfaceMap albedo_map)
{
    amrex::Real alb = radiation_options.surface_albedo_shortwave;

    if (albedo_map == SurfaceMap::PerColumn && hetero_albedo_shortwave != nullptr && hetero_albedo_shortwave->contains(i, j, 0)) {
        amrex::Real hetero_value = (*hetero_albedo_shortwave)(i, j, 0, 0);
        if (amrex::Math::isfinite(hetero_value) && hetero_value >= 0.0 && hetero_value <= 1.0) {
            alb = hetero_value;
        }
    }

    return alb;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool is_valid_albedo (int i, int j, const amrex::Array4<const amrex::Real>* a) noexcept
{
    return a != nullptr && a->contains(i, j, 0) &&
           amrex::Math::isfinite((*a)(i, j, 0, 0)) &&
           (*a)(i, j, 0, 0) >= 0.0 && (*a)(i, j, 0, 0) <= 1.0;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real pick_diffuse_albedo (amrex::Real direct_albedo, amrex::Real surface_albedo_shortwave_diffuse) noexcept
{
    return (surface_albedo_shortwave_diffuse >= 0.0) ? surface_albedo_shortwave_diffuse : direct_albedo;
}

struct ColumnRadSurfaceAlbedos
{
    amrex::Real direct;
    amrex::Real face_diffuse_flux;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
ColumnRadSurfaceAlbedos pick_column_rad_albedos (
    int i, int j,
    const amrex::Array4<const amrex::Real>* hetero_albedo_shortwave,
    const ColumnRadParams& radiation_options,
    bool has_hetero_albedo,
    const amrex::Array4<const amrex::Real>* sland_albedo_direct_vis = nullptr,
    const amrex::Array4<const amrex::Real>* sland_albedo_direct_nir = nullptr,
    const amrex::Array4<const amrex::Real>* sland_albedo_diffuse_vis = nullptr,
    const amrex::Array4<const amrex::Real>* sland_albedo_diffuse_nir = nullptr) noexcept
{
    ColumnRadSurfaceAlbedos result;
    result.direct = pick_shortwave_albedo(i, j, hetero_albedo_shortwave, radiation_options,
                                          has_hetero_albedo ? SurfaceMap::PerColumn : SurfaceMap::Uniform);
    if (is_valid_albedo(i, j, sland_albedo_direct_vis) &&
        is_valid_albedo(i, j, sland_albedo_direct_nir)) {
        result.direct = radiation_options.shortwave_visible_share * (*sland_albedo_direct_vis)(i, j, 0, 0) +
                        (1.0 - radiation_options.shortwave_visible_share) * (*sland_albedo_direct_nir)(i, j, 0, 0);
    }

    result.face_diffuse_flux = pick_diffuse_albedo(
        result.direct, radiation_options.surface_albedo_shortwave_diffuse);
    if (is_valid_albedo(i, j, sland_albedo_diffuse_vis) &&
        is_valid_albedo(i, j, sland_albedo_diffuse_nir)) {
        result.face_diffuse_flux = radiation_options.shortwave_visible_share * (*sland_albedo_diffuse_vis)(i, j, 0, 0) +
                         (1.0 - radiation_options.shortwave_visible_share) * (*sland_albedo_diffuse_nir)(i, j, 0, 0);
    }
    return result;
}

struct ColumnRadRoof
{
    int roof_base_index = 0;
    amrex::Real shortwave_refl = 0.0;
    amrex::Real emit_factor = 1.0;
    amrex::Real temperature = 0.0;
    amrex::Real lit = 1.0;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool column_rad_starts_on_roof (int roof_base_index, int bottom_k) noexcept
{
    return roof_base_index > bottom_k;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real gray_surface_up_flux (amrex::Real emit_factor, amrex::Real temperature, amrex::Real lw_fixed,
                                amrex::Real sigma) noexcept
{
    return emit_factor * blackbody_emission(temperature, sigma) + (amrex::Real(1.0) - emit_factor) * lw_fixed;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real pick_longwave_emissivity (
    int i, int j,
    const amrex::Array4<const amrex::Real>* hetero_emissivity_longwave,
    const ColumnRadParams& radiation_options,
    SurfaceMap emissivity_map)
{
    amrex::Real chosen_emissivity = radiation_options.surface_emissivity_longwave;

    if (emissivity_map == SurfaceMap::PerColumn && hetero_emissivity_longwave != nullptr && hetero_emissivity_longwave->contains(i, j, 0)) {
        amrex::Real hetero_value = (*hetero_emissivity_longwave)(i, j, 0, 0);
        if (amrex::Math::isfinite(hetero_value) && hetero_value >= 0.0 && hetero_value <= 1.0) {
            chosen_emissivity = hetero_value;
        }
    }

    return chosen_emissivity;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real pick_surface_temp_k (
    int i, int j,
    const amrex::Array4<const amrex::Real>* land_t_sfc,
    bool has_land_t_sfc,
    const amrex::Array4<const amrex::Real>* ebal_t_sfc,
    bool has_ebal_t_sfc,
    const amrex::Array4<const amrex::Real>* sfc_layer_theta,
    bool has_sfc_layer_model,
    const ColumnRadParams& radiation_options,
    bool& from_surface_theta)
{
    amrex::Real temp_surf = radiation_options.default_surface_temp;
    from_surface_theta = false;

    if (has_land_t_sfc && land_t_sfc != nullptr && land_t_sfc->contains(i, j, 0)) {
        const amrex::Real land_value = (*land_t_sfc)(i, j, 0, 0);
        if (is_valid_surface_temp(land_value)) {
            return land_value;
        }
    }

    if (has_ebal_t_sfc && ebal_t_sfc != nullptr && ebal_t_sfc->contains(i, j, 0)) {
        const amrex::Real ebal_skin_value = (*ebal_t_sfc)(i, j, 0, 0);
        if (is_valid_surface_temp(ebal_skin_value)) {
            return ebal_skin_value;
        }
    }

    if (has_sfc_layer_model && sfc_layer_theta != nullptr &&
        sfc_layer_theta->contains(i, j, 0)) {
        const amrex::Real pottemp = (*sfc_layer_theta)(i, j, 0, 0);
        if (is_valid_surface_temp(pottemp)) {
            from_surface_theta = true;
            return pottemp;
        }
    }

    return temp_surf;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool at_cloud_height (amrex::Real center_height, const ColumnRadParams& radiation_options)
{
    return (center_height >= radiation_options.cloud_floor_height_m &&
            center_height <= radiation_options.cloud_ceiling_height_m);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real vapor_from_state (int i, int j, int k,
                               const amrex::Array4<const amrex::Real>& state_cell_view)
{
    if (state_cell_view.nComp() <= RhoMoist1_comp) return 0.0;
    amrex::Real rho    = state_cell_view(i, j, k, ConsDensity_comp);
    amrex::Real dens_vapor = state_cell_view(i, j, k, RhoMoist1_comp);
    if (!(rho > 0.0) || !amrex::Math::isfinite(rho) || !amrex::Math::isfinite(dens_vapor)) return 0.0;
    amrex::Real qv = dens_vapor / rho;
    return (amrex::Math::isfinite(qv) && qv > 0.0) ? qv : 0.0;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real inverse_exner_value (int i, int j, int k,
                               const amrex::Array4<const amrex::Real>& state_cell_view)
{
    amrex::Real dens_potential = state_cell_view(i, j, k, RhoPotTemp_comp);
    if (!(dens_potential > 0.0) || !amrex::Math::isfinite(dens_potential)) return 1.0;
    const amrex::Real qv = vapor_from_state(i, j, k, state_cell_view);
    const amrex::Real pi = getExnerFromRhoTheta(dens_potential, dry_r_over_spheat, qv);
    return (amrex::Math::isfinite(pi) && pi > 0.0) ? 1.0 / pi : 1.0;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real cloud_water_from_state (int i, int j, int k,
                               const amrex::Array4<const amrex::Real>& state_cell_view)
{
    if (state_cell_view.nComp() <= RhoMoist2_comp) return 0.0;
    amrex::Real rho    = state_cell_view(i, j, k, ConsDensity_comp);
    amrex::Real cloud_water_density = state_cell_view(i, j, k, RhoMoist2_comp);
    if (!(rho > 0.0) || !amrex::Math::isfinite(rho) || !amrex::Math::isfinite(cloud_water_density)) return 0.0;
    amrex::Real qc = cloud_water_density / rho;
    return (amrex::Math::isfinite(qc) && qc > 0.0) ? qc : 0.0;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real diagnose_dynamic_opt_depth (amrex::Real opt_depth_base, amrex::Real qv, amrex::Real qc,
                                  amrex::Real qv_scale, amrex::Real condensate_tau_weight)
{
    if (!(qv > 0.0) || !amrex::Math::isfinite(qv)) qv = 0.0;
    if (!(qc > 0.0) || !amrex::Math::isfinite(qc)) qc = 0.0;
    amrex::Real tau = opt_depth_base + qv_scale * qv + condensate_tau_weight * qc;
    if (!amrex::Math::isfinite(tau)) return opt_depth_base;
    if (tau < 0.0) tau = 0.0;
    if (tau > 100.0) tau = 100.0;
    return tau;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real opt_depth_layer_value (
    amrex::Real center_height, amrex::Real opt_depth_base,
    const ColumnRadParams& radiation_options, bool with_cloud)
{
    if (!with_cloud || radiation_options.optical_depth_profile_type != OpticalDepthProfileType::CloudSlab) {
        return opt_depth_base;
    }
    if (at_cloud_height(center_height, radiation_options)) {
        return opt_depth_base + radiation_options.cloud_optical_depth_per_layer;
    }
    return opt_depth_base;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void choose_scatter_props (
    amrex::Real center_height, const ColumnRadParams& radiation_options, bool with_cloud,
    amrex::Real& omega, amrex::Real& g)
{
    bool cloud_optics_on = with_cloud &&
        radiation_options.optical_depth_profile_type == OpticalDepthProfileType::CloudSlab &&
        at_cloud_height(center_height, radiation_options);

    if (cloud_optics_on) {
        omega = radiation_options.cloud_scatter_ratio;
        g = radiation_options.cloud_phase_asymmetry;
    } else {
        omega = radiation_options.scatter_ratio;
        g = radiation_options.phase_asymmetry;
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real diagnose_prog_cloud_frac (
    int i, int j, int k,
    const amrex::Array4<const amrex::Real>& state_cell_view,
    const ColumnRadParams& radiation_options)
{
    if (!radiation_options.cloud_coverage_prognostic_enable) {
        return 0.0;
    }

    const amrex::Real qv = vapor_from_state(i, j, k, state_cell_view);
    const amrex::Real qc = cloud_water_from_state(i, j, k, state_cell_view);

    amrex::Real rho       = state_cell_view(i, j, k, ConsDensity_comp);
    amrex::Real dens_potential = state_cell_view(i, j, k, RhoPotTemp_comp);
    if (rho <= 0.0 || !amrex::Math::isfinite(rho)) rho = 1.0;
    if (dens_potential <= 0.0 || !amrex::Math::isfinite(dens_potential)) dens_potential = 288.15;

    amrex::Real T = temp_from_density_theta(dens_potential, rho, qv);
    amrex::Real P = getPressureFromRhoTheta(dens_potential, qv);
    if (P <= 0.0 || !amrex::Math::isfinite(P)) P = p_0;

    const amrex::Real rh = constant_relative_humidity(qv, T, P);

    return diagnose_cloud_fraction_from_humidity_water(
        rh, qc,
        radiation_options.cloud_coverage_humidity_min,
        radiation_options.cloud_coverage_humidity_max,
        radiation_options.cloud_coverage_water_scale);
}

namespace ColumnRadScratch {
    constexpr int DZ     = 0;
    constexpr int Z      = 1;
    constexpr int SHORTWAVE_OPT_DEPTH = 2;
    constexpr int BEAM_FLUX  = 3;
    constexpr int A      = 4;
    constexpr int S      = 5;
    constexpr int LONGWAVE_UP  = 6;
    constexpr int LONGWAVE_DOWN  = 7;
    constexpr int LONGWAVE_OPT_DEPTH = 8;
    constexpr int COMPONENT_COUNT  = 9;
}

inline amrex::Box column_rad_scratch_box (const amrex::Box& bx)
{
    amrex::Box sbx(bx);
    sbx.growHi(2, 1);
    return sbx;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real diagnose_layer_opt_depth (
    int i, int j, int k,
    amrex::Real layer_thickness, amrex::Real center_height,
    const amrex::Array4<const amrex::Real>& state_cell_view,
    amrex::Real opt_depth_base, bool is_shortwave, bool condensate_present,
    const ColumnRadParams& radiation_options)
{
    amrex::Real base = opt_depth_base;
    if (!is_shortwave && (radiation_options.longwave_mass_absorb_enable || radiation_options.optical_depth_model == OpticalDepthModel::Mass)) {
        amrex::Real rho = state_cell_view(i, j, k, ConsDensity_comp);
        if (!(rho > 0.0) || !amrex::Math::isfinite(rho)) rho = 0.0;
        const amrex::Real qv = vapor_from_state(i, j, k, state_cell_view);
        const amrex::Real qc = cloud_water_from_state(i, j, k, state_cell_view);
        base = rho * layer_thickness * (radiation_options.longwave_dry_absorb
                                 + radiation_options.longwave_vapor_absorb * qv
                                 + radiation_options.longwave_cloud_absorb * qc);
        if (!amrex::Math::isfinite(base) || base < 0.0) base = 0.0;
    }

    amrex::Real tau = opt_depth_layer_value(center_height, base, radiation_options, condensate_present);

    const bool dynamic_scaling_on = is_shortwave ? radiation_options.shortwave_depth_dynamic_enable
                                       : radiation_options.longwave_depth_dynamic_enable;
    if (dynamic_scaling_on) {
        const amrex::Real qv = vapor_from_state(i, j, k, state_cell_view);
        const amrex::Real qc = cloud_water_from_state(i, j, k, state_cell_view);
        tau = is_shortwave ? diagnose_dynamic_opt_depth(tau, qv, qc, radiation_options.shortwave_depth_vapor_coef, radiation_options.shortwave_depth_cloud_water_coef)
                    : diagnose_dynamic_opt_depth(tau, qv, qc, radiation_options.longwave_depth_vapor_coef, radiation_options.longwave_depth_cloud_water_coef);
    }

    if (radiation_options.cloud_coverage_prognostic_enable && condensate_present &&
        radiation_options.optical_depth_profile_type == OpticalDepthProfileType::CloudSlab &&
        at_cloud_height(center_height, radiation_options)) {
        amrex::Real prog_cloud_frac = diagnose_prog_cloud_frac(i, j, k, state_cell_view, radiation_options);
        tau += (prog_cloud_frac - 1.0) * radiation_options.cloud_optical_depth_per_layer;
    }

    if (radiation_options.aerosol_active) {
        amrex::Real aerosol_thickness = 0.0;
        if (radiation_options.aerosol_shape_type == AerosolShapeType::Constant) {
            aerosol_thickness = diagnose_aerosol_thickness_constant(radiation_options.aerosol_optical_depth_per_layer);
        } else if (radiation_options.aerosol_shape_type == AerosolShapeType::Exponential) {
            aerosol_thickness = diagnose_aerosol_thickness_exponential(center_height, layer_thickness,
                                                           radiation_options.aerosol_optical_depth_surface,
                                                           radiation_options.aerosol_decay_length_m);
        } else if (radiation_options.aerosol_shape_type == AerosolShapeType::Table) {
            aerosol_thickness = diagnose_aerosol_thickness_table(k);
        }
        tau += aerosol_thickness;
    }

    return tau;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void diagnose_layer_scatter (
    int i, int j, int k,
    amrex::Real layer_thickness, amrex::Real center_height,
    const amrex::Array4<const amrex::Real>& state_cell_view,
    amrex::Real opt_depth_base, bool is_shortwave, bool condensate_present,
    const ColumnRadParams& radiation_options,
    amrex::Real& tau, amrex::Real& omega, amrex::Real& g)
{
    omega = 0.0;
    g = 0.0;
    if (!is_shortwave || radiation_options.optical_depth_model != OpticalDepthModel::Mass) {
        tau = diagnose_layer_opt_depth(i, j, k, layer_thickness, center_height, state_cell_view, opt_depth_base, is_shortwave, condensate_present, radiation_options);
        if (is_shortwave) {
            choose_scatter_props(center_height, radiation_options, condensate_present, omega, g);
        }
        return;
    }

    amrex::Real rho = state_cell_view(i, j, k, ConsDensity_comp);
    if (!(rho > 0.0) || !amrex::Math::isfinite(rho)) rho = 0.0;
    const amrex::Real qv = vapor_from_state(i, j, k, state_cell_view);
    const amrex::Real qc = cloud_water_from_state(i, j, k, state_cell_view);
    const amrex::Real path = rho * layer_thickness;

    const amrex::Real opt_depth_dry_absorb = path * radiation_options.shortwave_dry_absorb;
    const amrex::Real opt_depth_rayleigh = path * radiation_options.shortwave_dry_scatter;
    const amrex::Real opt_depth_vapor = path * radiation_options.shortwave_vapor_absorb * qv;
    const amrex::Real cloud_timescale = path * radiation_options.shortwave_cloud_extinct * qc;

    amrex::Real ext = opt_depth_dry_absorb + opt_depth_rayleigh + opt_depth_vapor + cloud_timescale;
    amrex::Real sca = opt_depth_rayleigh + radiation_options.shortwave_cloud_scatter_ratio * cloud_timescale;
    amrex::Real asym_scatter_depth = radiation_options.shortwave_cloud_asymmetry * radiation_options.shortwave_cloud_scatter_ratio * cloud_timescale;

    amrex::Real band = opt_depth_layer_value(center_height, 0.0, radiation_options, condensate_present);
    if (radiation_options.cloud_coverage_prognostic_enable && condensate_present &&
        radiation_options.optical_depth_profile_type == OpticalDepthProfileType::CloudSlab &&
        at_cloud_height(center_height, radiation_options)) {
        band = diagnose_prog_cloud_frac(i, j, k, state_cell_view, radiation_options) * radiation_options.cloud_optical_depth_per_layer;
    }
    if (band > 0.0) {
        ext += band;
        sca += radiation_options.cloud_scatter_ratio * band;
        asym_scatter_depth += radiation_options.cloud_phase_asymmetry * radiation_options.cloud_scatter_ratio * band;
    }

    const amrex::Real additions = diagnose_layer_opt_depth(i, j, k, layer_thickness, center_height, state_cell_view,
                                                     0.0,  true, condensate_present, radiation_options) - band;
    if (additions > 0.0) ext += additions;

    if (!amrex::Math::isfinite(ext) || ext <= 0.0) {
        tau = 0.0;
        return;
    }
    tau = ext;
    omega = sca / ext;
    if (omega > 1.0) omega = 1.0;
    if (omega < 0.0) omega = 0.0;
    g = (sca > 0.0) ? asym_scatter_depth / sca : 0.0;
    if (g > 1.0) g = 1.0;
    if (g < -1.0) g = -1.0;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real column_rad_cos_zenith (int i, int j,
                                   const ColumnRadParams& radiation_options,
                                   bool has_coordinates,
                                   const amrex::Array4<const amrex::Real>* latitude_arr,
                                   const amrex::Array4<const amrex::Real>* longitude_arr)
{
    if (radiation_options.time_varying_sun) {
        const amrex::Real lat_radians = (has_coordinates && latitude_arr != nullptr && latitude_arr->contains(i, j, 0))
                                        ? (*latitude_arr)(i, j, 0) * PI / 180.0 : radiation_options.constant_latitude_rad;
        const amrex::Real cell_longitude_rad = (has_coordinates && longitude_arr != nullptr && longitude_arr->contains(i, j, 0))
                                        ? (*longitude_arr)(i, j, 0) * PI / 180.0 : radiation_options.constant_longitude_rad;
        return static_cast<amrex::Real>(
            cos_zenith_instant(radiation_options.frac_day, lat_radians, cell_longitude_rad, radiation_options.solar_declination_angle));
    }
    return radiation_options.fixed_solar_cosine;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void column_rad_land_forcing (int i, int j, int kmin,
                              const amrex::Array4<const amrex::Real>& radiation_arr,
                              amrex::Real sun_incidence_cos,
                              amrex::Real& shortwave_down,
                              amrex::Real& land_longwave_down,
                              amrex::Real& land_cos_zenith)
{
    shortwave_down  = radiation_arr(i, j, kmin, 1);
    land_longwave_down  = radiation_arr(i, j, kmin, 3);
    land_cos_zenith = (sun_incidence_cos > amrex::Real(0.0)) ? sun_incidence_cos : amrex::Real(0.0);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void column_rad_vertical_sweep (
    int i, int j,
    const amrex::Box& bx,
    amrex::Real z_cell_spacing,
    const amrex::Array4<const amrex::Real>& state_cell_view,
    const ColumnRadParams& radiation_options,
    bool condensate_present,
    const amrex::Array4<amrex::Real>& heating_rate_arr,
    amrex::Real& top_heating_rate,
    amrex::Real& shortwave_surface_flux,
    amrex::Real& shortwave_reflected_top,
    amrex::Real& longwave_net_surface,
    amrex::Real& longwave_emitted_top,
    amrex::Real& shortwave_down_toa,
    const amrex::Array4<const amrex::Real>& z_phys_nd,
    const amrex::Array4<amrex::Real>& scratch,
    bool has_hetero_albedo_shortwave = false,
    const amrex::Array4<const amrex::Real>* hetero_albedo_shortwave = nullptr,
    bool has_hetero_emissivity_longwave = false,
    const amrex::Array4<const amrex::Real>* hetero_emissivity_longwave = nullptr,
    bool has_land_t_sfc = false,
    const amrex::Array4<const amrex::Real>* land_t_sfc = nullptr,
    bool has_ebal_t_sfc = false,
    const amrex::Array4<const amrex::Real>* ebal_t_sfc = nullptr,
    bool has_sfc_layer_model = false,
    const amrex::Array4<const amrex::Real>* sfc_layer_theta = nullptr,
    bool has_coordinates = false,
    const amrex::Array4<const amrex::Real>* latitude_arr = nullptr,
    const amrex::Array4<const amrex::Real>* longitude_arr = nullptr,
    const amrex::Array4<amrex::Real>* flux_profile_arr = nullptr,
    amrex::Real* cos_zenith_result = nullptr,
    amrex::Real* shortwave_beam_absorbed_out = nullptr,
    const ColumnRadRoof* roof = nullptr,
    const amrex::Array4<const amrex::Real>* sland_albedo_direct_vis = nullptr,
    const amrex::Array4<const amrex::Real>* sland_albedo_direct_nir = nullptr,
    const amrex::Array4<const amrex::Real>* sland_albedo_diffuse_vis = nullptr,
    const amrex::Array4<const amrex::Real>* sland_albedo_diffuse_nir = nullptr)
{
    const int bottom_k = bx.smallEnd(2);
    const bool roof_column = (roof != nullptr && column_rad_starts_on_roof(roof->roof_base_index, bottom_k));
    const int kmin = roof_column ? roof->roof_base_index : bottom_k;
    const int kmax = bx.bigEnd(2);
    const int nlev = kmax - kmin + 1;

    AMREX_ASSERT(scratch.contains(i, j, bottom_k) && scratch.contains(i, j, kmax + 1));
    AMREX_ASSERT(flux_profile_arr == nullptr ||
                 (flux_profile_arr->contains(i, j, bottom_k) && flux_profile_arr->contains(i, j, kmax + 1)));

    auto level_thickness        = [&] (int m) -> amrex::Real& { return scratch(i, j, kmin + m, ColumnRadScratch::DZ); };
    auto level_height         = [&] (int m) -> amrex::Real& { return scratch(i, j, kmin + m, ColumnRadScratch::Z); };
    auto shortwave_opt_depth_level    = [&] (int m) -> amrex::Real& { return scratch(i, j, kmin + m, ColumnRadScratch::SHORTWAVE_OPT_DEPTH); };
    auto beam_flux           = [&] (int m) -> amrex::Real& { return scratch(i, j, kmin + m, ColumnRadScratch::BEAM_FLUX); };
    auto A               = [&] (int m) -> amrex::Real& { return scratch(i, j, kmin + m, ColumnRadScratch::A); };
    auto S               = [&] (int m) -> amrex::Real& { return scratch(i, j, kmin + m, ColumnRadScratch::S); };
    auto longwave_up_flux   = [&] (int m) -> amrex::Real& { return scratch(i, j, kmin + m, ColumnRadScratch::LONGWAVE_UP); };
    auto longwave_down_flux = [&] (int m) -> amrex::Real& { return scratch(i, j, kmin + m, ColumnRadScratch::LONGWAVE_DOWN); };
    auto longwave_opt_depth_level    = [&] (int m) -> amrex::Real& { return scratch(i, j, kmin + m, ColumnRadScratch::LONGWAVE_OPT_DEPTH); };

    const amrex::Real sigma  = blackbody_sigma;
    const amrex::Real spec_heat_air = dry_spheat;

    if (z_phys_nd) {
        auto z_face = [&] (int k) -> amrex::Real {
            return 0.25 * (z_phys_nd(i, j, k) + z_phys_nd(i + 1, j, k) +
                           z_phys_nd(i, j + 1, k) + z_phys_nd(i + 1, j + 1, k));
        };
        const amrex::Real z_surface_val = z_face(bottom_k);
        for (int m = 0; m < nlev; ++m) {
            const amrex::Real lower_height = z_face(kmin + m);
            const amrex::Real upper_height = z_face(kmin + m + 1);
            const amrex::Real computed_thickness = upper_height - lower_height;
            level_thickness(m) = (computed_thickness > 0.0 && amrex::Math::isfinite(computed_thickness)) ? computed_thickness : z_cell_spacing;
            level_height(m)  = 0.5 * (lower_height + upper_height) - z_surface_val;
        }
    } else {
        for (int m = 0; m < nlev; ++m) {
            level_thickness(m) = z_cell_spacing;
            level_height(m)  = (static_cast<amrex::Real>(kmin - bottom_k + m) + 0.5) * z_cell_spacing;
        }
    }

    const amrex::Real sun_incidence_cos = column_rad_cos_zenith(i, j, radiation_options, has_coordinates, latitude_arr, longitude_arr);
    if (cos_zenith_result != nullptr) { *cos_zenith_result = sun_incidence_cos; }

    const amrex::Real S0 = radiation_options.S0;
    const amrex::Real shortwave_opt_depth_base = radiation_options.optical_depth_per_layer;
    const amrex::Real longwave_opt_depth_base = radiation_options.longwave_depth_per_layer;

    amrex::Real running_peak_heating = 0.0;

    for (int k = bottom_k; k <= kmax; ++k) {
        heating_rate_arr(i, j, k, 0) = 0.0;
        heating_rate_arr(i, j, k, 1) = 0.0;
    }
    if (flux_profile_arr != nullptr) {
        for (int k = bottom_k; k <= kmax + 1; ++k) {
            for (int comp = 0; comp < 4; ++comp) { (*flux_profile_arr)(i, j, k, comp) = 0.0; }
        }
    }
    shortwave_down_toa = (radiation_options.shortwave_enabled && sun_incidence_cos > 0.0) ? S0 * sun_incidence_cos : 0.0;

    const int dark_level_index = (nlev <= 0) ? kmax + 1 : kmin - 1;
    for (int k = bottom_k; k <= dark_level_index; ++k) {
        scratch(i, j, k, ColumnRadScratch::BEAM_FLUX) = 0.0;
    }
    if (nlev <= 0) {
        top_heating_rate = 0.0;
        shortwave_surface_flux = 0.0;
        shortwave_reflected_top = 0.0;
        longwave_net_surface = 0.0;
        longwave_emitted_top = 0.0;
        if (shortwave_beam_absorbed_out != nullptr) { *shortwave_beam_absorbed_out = 0.0; }
        return;
    }

    amrex::Real shortwave_opt_depth_cum = 0.0;
    amrex::Real shortwave_surface_absorbed = 0.0;
    amrex::Real shortwave_up_at_toa = 0.0;
    const ColumnRadSurfaceAlbedos surface_albedo_pair = pick_column_rad_albedos(
        i, j, hetero_albedo_shortwave, radiation_options, has_hetero_albedo_shortwave,
        sland_albedo_direct_vis, sland_albedo_direct_nir, sland_albedo_diffuse_vis, sland_albedo_diffuse_nir);
    const amrex::Real direct_albedo = roof_column ? roof->shortwave_refl : surface_albedo_pair.direct;
    const amrex::Real diffuse_albedo = roof_column ? roof->shortwave_refl : surface_albedo_pair.face_diffuse_flux;

    if (radiation_options.shortwave_enabled && sun_incidence_cos > 0.0) {

        beam_flux(nlev) = S0 * sun_incidence_cos;
        for (int k = kmax; k >= kmin; --k) {
            const int m = k - kmin;
            amrex::Real layer_single_scatter = 0.0, g_m = 0.0;
            diagnose_layer_scatter(i, j, k, level_thickness(m), level_height(m), state_cell_view, shortwave_opt_depth_base,
                                   true, condensate_present, radiation_options, shortwave_opt_depth_level(m), layer_single_scatter, g_m);
            shortwave_opt_depth_cum += shortwave_opt_depth_level(m);
            beam_flux(m) = beam_flux_from_depth(shortwave_opt_depth_cum, S0, sun_incidence_cos);
        }

        auto layer_coeffs = [&](int m) {
            amrex::Real layer_opt_depth = 0.0, omega = 0.0, g = 0.0;
            diagnose_layer_scatter(i, j, kmin + m, level_thickness(m), level_height(m), state_cell_view, shortwave_opt_depth_base,
                                   true, condensate_present, radiation_options, layer_opt_depth, omega, g);
            return shortwave_layer_coeffs(shortwave_opt_depth_level(m), omega, g, sun_incidence_cos);
        };

        const amrex::Real surface_beam_flux = roof_column ? roof->lit * beam_flux(0) : beam_flux(0);

        A(0) = diffuse_albedo;
        S(0) = direct_albedo * surface_beam_flux;
        for (int m = 0; m < nlev; ++m) {
            const ShortwaveLayerOptics L = layer_coeffs(m);
            amrex::Real denom = 1.0 - L.diffuse_reflectance * A(m);
            if (denom < 1.0e-12) denom = 1.0e-12;
            A(m + 1) = L.diffuse_reflectance + L.diffuse_transmittance * L.diffuse_transmittance * A(m) / denom;
            S(m + 1) = L.direct_reflectance * beam_flux(m + 1)
                     + L.diffuse_transmittance * (S(m) + A(m) * L.direct_transmittance * beam_flux(m + 1)) / denom;
        }

        amrex::Real diffuse_down_above = 0.0;
        amrex::Real upward_flux_above = S(nlev);
        shortwave_up_at_toa = upward_flux_above;
        amrex::Real net_flux_above = beam_flux(nlev) + diffuse_down_above - upward_flux_above;
        if (flux_profile_arr != nullptr) {
            (*flux_profile_arr)(i, j, kmax + 1, 0) = upward_flux_above;
            (*flux_profile_arr)(i, j, kmax + 1, 1) = beam_flux(nlev);
        }
        for (int k = kmax; k >= kmin; --k) {
            const int m = k - kmin;
            const ShortwaveLayerOptics L = layer_coeffs(m);
            amrex::Real denom = 1.0 - L.diffuse_reflectance * A(m);
            if (denom < 1.0e-12) denom = 1.0e-12;

            const amrex::Real d_m = (L.diffuse_transmittance * diffuse_down_above + L.direct_transmittance * beam_flux(m + 1) + L.diffuse_reflectance * S(m)) / denom;
            const amrex::Real u_m = A(m) * d_m + S(m);
            const amrex::Real net_flux_layer = beam_flux(m) + d_m - u_m;
            if (flux_profile_arr != nullptr) {
                (*flux_profile_arr)(i, j, k, 0) = u_m;
                (*flux_profile_arr)(i, j, k, 1) = beam_flux(m) + d_m;
            }

            amrex::Real rho = state_cell_view(i, j, k, ConsDensity_comp);
            if (rho <= 0.0 || !amrex::Math::isfinite(rho)) rho = 1.0;

            const amrex::Real shortwave_heating = shortwave_heating_rate(net_flux_above, net_flux_layer,
                                                             level_thickness(m), rho, spec_heat_air)
                                     * inverse_exner_value(i, j, k, state_cell_view);
            heating_rate_arr(i, j, k, 0) = shortwave_heating;
            running_peak_heating = std::max(running_peak_heating, std::abs(shortwave_heating));

            diffuse_down_above = d_m;
            net_flux_above = net_flux_layer;
            if (m == 0) {
                shortwave_surface_absorbed = (1.0 - direct_albedo) * surface_beam_flux + (1.0 - diffuse_albedo) * d_m;
            }
        }
    }


    if (radiation_options.longwave_enabled) {
        longwave_down_flux(nlev) = 0.0;
        for (int k = kmax; k >= kmin; --k) {
            const int m = k - kmin;

            amrex::Real rho       = state_cell_view(i, j, k, ConsDensity_comp);
            amrex::Real dens_potential = state_cell_view(i, j, k, RhoPotTemp_comp);
            if (rho <= 0.0 || !amrex::Math::isfinite(rho)) rho = 1.0;
            if (dens_potential <= 0.0 || !amrex::Math::isfinite(dens_potential)) dens_potential = 288.15;
            amrex::Real qv = vapor_from_state(i, j, k, state_cell_view);
            amrex::Real layer_temperature = temp_from_density_theta(dens_potential, rho, qv);

            longwave_opt_depth_level(m) = diagnose_layer_opt_depth(i, j, k, level_thickness(m), level_height(m),
                                                 state_cell_view, longwave_opt_depth_base,  false, condensate_present,
                                                 radiation_options);

            longwave_down_flux(m) = layer_longwave_down(longwave_down_flux(m + 1), layer_temperature, sigma, longwave_opt_depth_level(m));
        }

        if (roof_column) {
            longwave_up_flux(0) = gray_surface_up_flux(roof->emit_factor, roof->temperature, longwave_down_flux(0), sigma);
        } else {
            bool surface_temp_from_theta = false;
            amrex::Real t_surface_val = pick_surface_temp_k(
                i, j, land_t_sfc, has_land_t_sfc, ebal_t_sfc, has_ebal_t_sfc,
                sfc_layer_theta, has_sfc_layer_model, radiation_options,
                surface_temp_from_theta);
            if (surface_temp_from_theta) {
                const amrex::Real rho = state_cell_view(i, j, kmin, ConsDensity_comp);
                const amrex::Real dens_potential = state_cell_view(i, j, kmin, RhoPotTemp_comp);
                const amrex::Real qv = vapor_from_state(i, j, kmin, state_cell_view);
                const amrex::Real delta_z = level_height(0);
                const amrex::Real pressure = atmsim_surface_temperature::estimate_surface_pressure(
                    rho, dens_potential, qv, delta_z);
                if (!atmsim_surface_temperature::potential_to_temperature(
                        t_surface_val, pressure, radiation_options.rdOverCp, t_surface_val)) {
                    t_surface_val = radiation_options.default_surface_temp;
                }
            }
            amrex::Real longwave_emissivity  = pick_longwave_emissivity(
                i, j, hetero_emissivity_longwave, radiation_options,
                has_hetero_emissivity_longwave ? SurfaceMap::PerColumn : SurfaceMap::Uniform);
            longwave_up_flux(0) = gray_surface_up_flux(longwave_emissivity, t_surface_val, longwave_down_flux(0), sigma);
        }
        for (int k = kmin; k <= kmax; ++k) {
            const int m = k - kmin;

            amrex::Real rho       = state_cell_view(i, j, k, ConsDensity_comp);
            amrex::Real dens_potential = state_cell_view(i, j, k, RhoPotTemp_comp);
            if (rho <= 0.0 || !amrex::Math::isfinite(rho)) rho = 1.0;
            if (dens_potential <= 0.0 || !amrex::Math::isfinite(dens_potential)) dens_potential = 288.15;
            amrex::Real qv = vapor_from_state(i, j, k, state_cell_view);
            amrex::Real layer_temperature = temp_from_density_theta(dens_potential, rho, qv);

            longwave_up_flux(m + 1) = layer_longwave_up(longwave_up_flux(m), layer_temperature, sigma, longwave_opt_depth_level(m));
        }

        for (int k = kmin; k <= kmax; ++k) {
            const int m = k - kmin;
            amrex::Real rho = state_cell_view(i, j, k, ConsDensity_comp);
            if (rho <= 0.0 || !amrex::Math::isfinite(rho)) rho = 1.0;
            if (flux_profile_arr != nullptr) {
                (*flux_profile_arr)(i, j, k, 2) = longwave_up_flux(m);
                (*flux_profile_arr)(i, j, k, 3) = longwave_down_flux(m);
                if (k == kmax) {
                    (*flux_profile_arr)(i, j, kmax + 1, 2) = longwave_up_flux(nlev);
                    (*flux_profile_arr)(i, j, kmax + 1, 3) = longwave_down_flux(nlev);
                }
            }

            amrex::Real net_flux_top = longwave_up_flux(m + 1) - longwave_down_flux(m + 1);
            amrex::Real net_flux_bottom = longwave_up_flux(m)     - longwave_down_flux(m);

            amrex::Real longwave_heat_rate = longwave_heating_rate(net_flux_top, net_flux_bottom, level_thickness(m), rho, spec_heat_air)
                               * inverse_exner_value(i, j, k, state_cell_view);
            heating_rate_arr(i, j, k, 1) = longwave_heat_rate;

            amrex::Real stored_shortwave_heating = heating_rate_arr(i, j, k, 0);
            running_peak_heating = std::max(running_peak_heating, std::abs(stored_shortwave_heating) + std::abs(longwave_heat_rate));
        }
    }

    if (shortwave_beam_absorbed_out != nullptr) {
        const bool lit = radiation_options.shortwave_enabled && sun_incidence_cos > 0.0;
        const amrex::Real lowest_beam_flux = lit ? beam_flux(0) : amrex::Real(0.0);
        const amrex::Real lit_beam_flux = roof_column ? roof->lit * lowest_beam_flux : lowest_beam_flux;
        *shortwave_beam_absorbed_out = (amrex::Real(1.0) - direct_albedo) * lit_beam_flux;
    }
    if (radiation_options.shortwave_enabled) {
        shortwave_surface_flux = shortwave_surface_absorbed;
        shortwave_reflected_top = shortwave_up_at_toa;
    } else {
        shortwave_surface_flux = 0.0;
        shortwave_reflected_top = 0.0;
    }

    if (radiation_options.longwave_enabled) {
        amrex::Real surface_longwave_up   = longwave_up_flux(0);
        amrex::Real surface_longwave_down = longwave_down_flux(0);
        longwave_emitted_top = longwave_up_flux(nlev);
        longwave_net_surface = surface_longwave_up - surface_longwave_down;
    } else {
        longwave_net_surface = 0.0;
        longwave_emitted_top = 0.0;
    }

    top_heating_rate = running_peak_heating;
}

#endif
