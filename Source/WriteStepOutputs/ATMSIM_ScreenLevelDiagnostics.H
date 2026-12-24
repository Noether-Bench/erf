#ifndef ATMSIM_SCREEN_LEVEL_DIAGNOSTICS_H_
#define ATMSIM_SCREEN_LEVEL_DIAGNOSTICS_H_

#include <AMReX_GpuQualifiers.H>
#include <AMReX_Math.H>
#include <AMReX_MultiFab.H>
#include <AMReX_iMultiFab.H>
#include <cmath>

#include "AtmSim_Constants.H"
#include "AtmSim_MOSTStress.H"
#include "ATMSIM_SurfaceOrigin.H"

namespace screen_level_diagnostics
{

struct LsmTileSamples
{
    amrex::Real temp_2m_vegetated;
    amrex::Real temp_2m_bare;
    amrex::Real vapor_ratio_vegetated;
    amrex::Real vapor_ratio_bare;
    amrex::Real canopy_cover;
};

struct LsmBlendedValues
{
    amrex::Real temperature;
    amrex::Real vapor_ratio;
};

struct SimilarityState
{
    amrex::Real theta_ground;
    amrex::Real theta_scale;
    amrex::Real vapor_ratio_ground;
    amrex::Real vapor_ratio_scale;
    amrex::Real sfc_z0_height;
    amrex::Real stability_length;
};

struct SimilarityProfile
{
    amrex::Real pot_temp;
    amrex::Real vapor_ratio;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool is_finite_value (amrex::Real value) noexcept
{
    return amrex::Math::isfinite(value);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool lsm_value_defined (amrex::Real value) noexcept
{
    return is_finite_value(value) && value > amrex::Real(-9990.0) &&
           value < amrex::Real(0.5) * landsurf_missing;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool lsm_bundle_temp_is_valid (const LsmTileSamples& bundle) noexcept;

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool lsm_bundle_vapor_is_valid (const LsmTileSamples& bundle) noexcept;

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool lsm_bundle_canopy_is_valid (const LsmTileSamples& bundle) noexcept;

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool lsm_bundle_is_valid (const LsmTileSamples& bundle) noexcept
{
    return lsm_bundle_temp_is_valid(bundle) &&
           lsm_bundle_vapor_is_valid(bundle) &&
           lsm_bundle_canopy_is_valid(bundle);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool lsm_vegetated_tile_active (amrex::Real canopy_cover) noexcept
{
    return canopy_cover > amrex::Real(0.0);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool lsm_bare_tile_active (amrex::Real canopy_cover) noexcept
{
    return canopy_cover < amrex::Real(1.0);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool lsm_bundle_temp_is_valid (const LsmTileSamples& bundle) noexcept
{
    if (!lsm_bundle_canopy_is_valid(bundle)) { return false; }
    const amrex::Real f = bundle.canopy_cover;
    const bool vegetated_tile_valid = !lsm_vegetated_tile_active(f) ||
        (lsm_value_defined(bundle.temp_2m_vegetated) &&
         bundle.temp_2m_vegetated > amrex::Real(0.0));
    const bool bare_tile_valid = !lsm_bare_tile_active(f) ||
        (lsm_value_defined(bundle.temp_2m_bare) &&
         bundle.temp_2m_bare > amrex::Real(0.0));
    return vegetated_tile_valid && bare_tile_valid;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool lsm_bundle_vapor_is_valid (const LsmTileSamples& bundle) noexcept
{
    if (!lsm_bundle_canopy_is_valid(bundle)) { return false; }
    const amrex::Real f = bundle.canopy_cover;
    const bool vegetated_tile_valid = !lsm_vegetated_tile_active(f) ||
        (lsm_value_defined(bundle.vapor_ratio_vegetated) &&
         bundle.vapor_ratio_vegetated >= amrex::Real(0.0));
    const bool bare_tile_valid = !lsm_bare_tile_active(f) ||
        (lsm_value_defined(bundle.vapor_ratio_bare) &&
         bundle.vapor_ratio_bare >= amrex::Real(0.0));
    return vegetated_tile_valid && bare_tile_valid;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool lsm_bundle_canopy_is_valid (const LsmTileSamples& bundle) noexcept
{
    return lsm_value_defined(bundle.canopy_cover) &&
           bundle.canopy_cover >= amrex::Real(0.0) &&
           bundle.canopy_cover <= amrex::Real(1.0);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
LsmBlendedValues blend_lsm_tiles (const LsmTileSamples& bundle) noexcept
{
    const amrex::Real f = bundle.canopy_cover;
    if (!lsm_vegetated_tile_active(f)) {
        return {bundle.temp_2m_bare, bundle.vapor_ratio_bare};
    }
    if (!lsm_bare_tile_active(f)) {
        return {bundle.temp_2m_vegetated, bundle.vapor_ratio_vegetated};
    }
    return {
        f * bundle.temp_2m_vegetated + (amrex::Real(1.0)-f) * bundle.temp_2m_bare,
        f * bundle.vapor_ratio_vegetated + (amrex::Real(1.0)-f) * bundle.vapor_ratio_bare
    };
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real similarity_profile_zeta_max (const stability_funcs& stab_fns) noexcept
{
    const amrex::Real zeta_limit = surface_sim_zeta_lim;
    return stab_fns.uses_quasi_normal() ? zeta_limit : amrex::Real(1.0);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool evaluate_similarity_factor (const SimilarityState& state,
                           amrex::Real height,
                           amrex::Real& factor,
                           const stability_funcs& stab_fns) noexcept
{
    if (!is_finite_value(state.sfc_z0_height) ||
        !is_finite_value(state.stability_length) ||
        state.sfc_z0_height <= amrex::Real(0.0) ||
        height <= state.sfc_z0_height ||
        state.stability_length == amrex::Real(0.0)) {
        return false;
    }
    const amrex::Real zeta = amrex::min(height / state.stability_length,
                                        similarity_profile_zeta_max(stab_fns));
    factor = std::log(height / state.sfc_z0_height) - stab_fns.calc_heat_psi(zeta);
    return is_finite_value(factor);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool evaluate_similarity_momentum_factor (amrex::Real sfc_z0_height,
                                    amrex::Real stability_length,
                                    amrex::Real height,
                                    amrex::Real& factor,
                                    const stability_funcs& stab_fns) noexcept
{
    if (!is_finite_value(sfc_z0_height) || !is_finite_value(stability_length) ||
        sfc_z0_height <= amrex::Real(0.0) ||
        height <= sfc_z0_height ||
        stability_length == amrex::Real(0.0)) {
        return false;
    }
    const amrex::Real zeta = amrex::min(height / stability_length,
                                        similarity_profile_zeta_max(stab_fns));
    factor = std::log(height / sfc_z0_height) - stab_fns.calc_mom_psi(zeta);
    return is_finite_value(factor);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool evaluate_similarity_profile (const SimilarityState& state,
                            amrex::Real height,
                            SimilarityProfile& profile,
                            const stability_funcs& stab_fns) noexcept
{
    if (!is_finite_value(state.theta_ground) || !is_finite_value(state.theta_scale) ||
        !is_finite_value(state.vapor_ratio_ground) || !is_finite_value(state.vapor_ratio_scale)) {
        return false;
    }

    amrex::Real profile_correction = amrex::Real(0.0);
    if (!evaluate_similarity_factor(state, height, profile_correction, stab_fns)) {
        return false;
    }

    profile.pot_temp = state.theta_ground +
        state.theta_scale / VON_KARMAN * profile_correction;
    profile.vapor_ratio = state.vapor_ratio_ground +
        state.vapor_ratio_scale / VON_KARMAN * profile_correction;
    return is_finite_value(profile.pot_temp) &&
           is_finite_value(profile.vapor_ratio) &&
           profile.pot_temp > amrex::Real(0.0) &&
           profile.vapor_ratio >= amrex::Real(0.0);
}

struct Sources
{
    const amrex::MultiFab* lsm_temp_2m_vegetated = nullptr;
    const amrex::MultiFab* lsm_temp_2m_bare = nullptr;
    const amrex::MultiFab* lsm_vapor_ratio_vegetated = nullptr;
    const amrex::MultiFab* lsm_vapor_ratio_bare = nullptr;
    const amrex::MultiFab* lsm_canopy_cover = nullptr;

    const amrex::MultiFab* theta_ground = nullptr;
    const amrex::MultiFab* theta_scale = nullptr;
    const amrex::MultiFab* vapor_ratio_ground = nullptr;
    const amrex::MultiFab* vapor_ratio_scale = nullptr;
    const amrex::MultiFab* sfc_z0_height = nullptr;
    const amrex::MultiFab* stability_length = nullptr;
    const amrex::MultiFab* origin_mask = nullptr;
    const amrex::iMultiFab* land_flag_map = nullptr;
    const amrex::MultiFab* cons = nullptr;
    const amrex::MultiFab* z_phys_nd = nullptr;
    const amrex::MultiFab* z_surface_node = nullptr;
    stability_funcs stab_fns;

    amrex::Real dz = amrex::Real(0.0);
    int klo = 0;
    bool moisture_flag = false;
    bool has_land_surface = false;
};

void fill (amrex::MultiFab& dst,
           int temp_comp,
           int vapor_ratio_comp,
           int origin_comp,
           const Sources& sources,
           amrex::Real no_data_value = amrex::Real(-999.0));

struct Wind10mInputs
{
    const amrex::MultiFab* u_scale = nullptr;
    const amrex::MultiFab* sfc_z0_height = nullptr;
    const amrex::MultiFab* stability_length = nullptr;
    const amrex::MultiFab* xvel = nullptr;
    const amrex::MultiFab* yvel = nullptr;
    const amrex::MultiFab* surface_current_xcomp = nullptr;
    const amrex::MultiFab* surface_current_ycomp = nullptr;
    const amrex::MultiFab* grid_angle_cos = nullptr;
    const amrex::MultiFab* rot_sin_mf = nullptr;
    stability_funcs stab_fns;
    int klo = 0;
};

constexpr amrex::Real wind_ref_height = amrex::Real(10.0);

void fill_wind_ref_height (amrex::MultiFab& dst,
                    int x_wind_comp,
                    int y_wind_comp,
                    int east_wind_comp,
                    int north_wind_comp,
                    const Wind10mInputs& sources,
                    amrex::Real no_data_value = amrex::Real(-999.0));

}

#endif
