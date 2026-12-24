#include "WriteStepOutputs/ATMSIM_ScreenLevelDiagnostics.H"

#include <AMReX_Gpu.H>

#include "AtmSim_Constants.H"
#include "ATMSIM_STATE_LAW.H"
#include "AtmSim_MOSTStress.H"
#include "ATMSIM_TerrainGeometry.H"
#include "AtmSim_IndexMap.H"
#include "AtmSim_EarthRelativeWind.H"

using namespace amrex;

namespace screen_level_diagnostics
{

namespace
{

Array4<const Real> view_or_empty (const MultiFab* mf, const MFIter& mfi)
{
    return mf ? mf->const_array(mfi) : Array4<const Real>{};
}

Array4<const int> int_view_or_empty (const iMultiFab* mf, const MFIter& mfi)
{
    return mf ? mf->const_array(mfi) : Array4<const int>{};
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool origin_value_is_valid (Real value) noexcept
{
    if (!is_finite_value(value) || value < Real(1.0) || value > Real(6.0)) {
        return false;
    }
    const int code = static_cast<int>(value);
    return value == static_cast<Real>(code);
}

}

void fill (MultiFab& dst,
           int temp_comp,
           int vapor_ratio_comp,
           int origin_comp,
           const Sources& sources,
           Real no_data_value)
{
    AMREX_ALWAYS_ASSERT(sources.z_phys_nd == nullptr || sources.z_surface_node != nullptr);

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(dst, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        const auto target_arr = dst.array(mfi);

        const auto tv = view_or_empty(sources.lsm_temp_2m_vegetated, mfi);
        const auto tb = view_or_empty(sources.lsm_temp_2m_bare, mfi);
        const auto qv = view_or_empty(sources.lsm_vapor_ratio_vegetated, mfi);
        const auto qb = view_or_empty(sources.lsm_vapor_ratio_bare, mfi);
        const auto fv = view_or_empty(sources.lsm_canopy_cover, mfi);
        const auto ts = view_or_empty(sources.theta_ground, mfi);
        const auto temp_star = view_or_empty(sources.theta_scale, mfi);
        const auto qs = view_or_empty(sources.vapor_ratio_ground, mfi);
        const auto moist_star = view_or_empty(sources.vapor_ratio_scale, mfi);
        const auto z0 = view_or_empty(sources.sfc_z0_height, mfi);
        const auto mo_len = view_or_empty(sources.stability_length, mfi);
        const auto origin_mask = view_or_empty(sources.origin_mask, mfi);
        const auto land_flag = int_view_or_empty(sources.land_flag_map, mfi);
        const auto cons = view_or_empty(sources.cons, mfi);
        const auto znd = view_or_empty(sources.z_phys_nd, mfi);
        const auto ground_height_nd = view_or_empty(sources.z_surface_node, mfi);

        const bool want_temp = temp_comp >= 0;
        const bool want_vapor_ratio = vapor_ratio_comp >= 0;
        const bool want_origin = origin_comp >= 0;
        const bool origin_only = want_origin && !want_temp &&
                                 !want_vapor_ratio;
        const bool need_temp = want_temp || origin_only;
        const bool need_vapor_ratio = want_vapor_ratio;
        const bool have_lsm_temperature = sources.lsm_temp_2m_vegetated &&
                                              sources.lsm_temp_2m_bare &&
                                              sources.lsm_canopy_cover;
        const bool have_lsm_vapor_ratio = sources.lsm_vapor_ratio_vegetated &&
                                               sources.lsm_vapor_ratio_bare &&
                                               sources.lsm_canopy_cover;
        const bool have_similarity_temperature = sources.theta_ground && sources.theta_scale &&
                                           sources.sfc_z0_height && sources.stability_length;
        const bool have_similarity_vapor_ratio = sources.vapor_ratio_ground &&
                                            sources.vapor_ratio_scale &&
                                            sources.sfc_z0_height && sources.stability_length;
        const bool atmosphere_available = sources.cons != nullptr;
        const bool origin_mask_present = sources.origin_mask != nullptr;
        const bool land_mask_present = sources.land_flag_map != nullptr;
        const int klo = sources.klo;
        const Real dz = sources.dz;
        const bool moisture_flag = sources.moisture_flag;
        const bool has_land_surface = sources.has_land_surface;
        const stability_funcs stab_fns = sources.stab_fns;

        ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            Real temperature = no_data_value;
            Real vapor_ratio = no_data_value;
            Real origin_value = surface_origin::origin_to_real(
                surface_origin::SurfaceOrigin::Missing);

            const LsmTileSamples lsm_bundle{
                have_lsm_temperature ? tv(i,j,0) : no_data_value,
                have_lsm_temperature ? tb(i,j,0) : no_data_value,
                have_lsm_vapor_ratio ? qv(i,j,0) : no_data_value,
                have_lsm_vapor_ratio ? qb(i,j,0) : no_data_value,
                (have_lsm_temperature || have_lsm_vapor_ratio) ? fv(i,j,0) : no_data_value
            };
            const bool lsm_temp_valid = have_lsm_temperature &&
                lsm_bundle_temp_is_valid(lsm_bundle);
            const bool lsm_vapor_ratio_valid = moisture_flag && have_lsm_vapor_ratio &&
                lsm_bundle_vapor_is_valid(lsm_bundle);
            const bool lsm_selected = (!need_temp || lsm_temp_valid) &&
                                         (!need_vapor_ratio || lsm_vapor_ratio_valid);

            bool selected = false;
            if (lsm_selected && (need_temp || need_vapor_ratio)) {
                const LsmBlendedValues aggregate = blend_lsm_tiles(lsm_bundle);
                if (need_temp) {
                    temperature = aggregate.temperature;
                }
                if (need_vapor_ratio) {
                    vapor_ratio = aggregate.vapor_ratio;
                }
                origin_value = surface_origin::origin_to_real(
                    surface_origin::SurfaceOrigin::LandModelFlux);
                selected = true;
            }

            if (!selected && (need_temp || need_vapor_ratio)) {
                const SimilarityState state{
                    have_similarity_temperature ? ts(i,j,0) : no_data_value,
                    have_similarity_temperature ? temp_star(i,j,0) : no_data_value,
                    have_similarity_vapor_ratio ? qs(i,j,0) : no_data_value,
                    have_similarity_vapor_ratio ? moist_star(i,j,0) : no_data_value,
                    (have_similarity_temperature || have_similarity_vapor_ratio) ? z0(i,j,0) : no_data_value,
                    (have_similarity_temperature || have_similarity_vapor_ratio) ? mo_len(i,j,0) : no_data_value
                };
                Real factor = zero;
                const bool common_similarity_valid = evaluate_similarity_factor(state, Real(2.0), factor, stab_fns);
                bool similarity_temp_valid = false;
                bool similarity_vapor_ratio_valid = false;
                Real theta_at_2m = no_data_value;
                Real vapor_at_2m = no_data_value;
                if (common_similarity_valid && need_temp && have_similarity_temperature) {
                    theta_at_2m = state.theta_ground + state.theta_scale / VON_KARMAN * factor;
                    if (is_finite_value(theta_at_2m) && theta_at_2m > zero && atmosphere_available) {
                        const Real rho = cons(i,j,klo,ConsDensity_comp);
                        const Real masstheta = cons(i,j,klo,RhoPotTemp_comp);
                        const Real vapor_at_center = moisture_flag ? cons(i,j,klo,RhoMoist1_comp) / rho : zero;
                        if (is_finite_value(rho) && rho > zero && is_finite_value(masstheta) &&
                            is_finite_value(vapor_at_center) && vapor_at_center >= zero) {
                            const Real pressure_at_center = getPressureFromRhoTheta(masstheta, vapor_at_center);
                            const Real height_agl_center = znd ? Compute_AGL_AtCellCenter(i,j,klo,ground_height_nd,znd)
                                                       : Real(0.5) * dz;
                            const Real pressure_at_2m = pressure_at_center + rho * GRAVITY_ACCEL *
                                              (height_agl_center - Real(2.0));
                            const Real temp_at_2m = (is_finite_value(pressure_at_2m) && pressure_at_2m > zero)
                                ? getTempFromPressureTheta(pressure_at_2m, theta_at_2m, R_d/dry_spheat)
                                : no_data_value;
                            similarity_temp_valid = is_finite_value(temp_at_2m) && temp_at_2m > zero;
                            if (similarity_temp_valid) { temperature = temp_at_2m; }
                        }
                    }
                }
                if (common_similarity_valid && need_vapor_ratio && moisture_flag &&
                    have_similarity_vapor_ratio && is_finite_value(state.vapor_ratio_ground) &&
                    is_finite_value(state.vapor_ratio_scale)) {
                    vapor_at_2m = state.vapor_ratio_ground + state.vapor_ratio_scale / VON_KARMAN * factor;
                    similarity_vapor_ratio_valid = is_finite_value(vapor_at_2m) && vapor_at_2m >= zero;
                    if (similarity_vapor_ratio_valid) {
                        vapor_ratio = vapor_at_2m;
                    }
                }
                const bool similarity_selected = (!need_temp || similarity_temp_valid) &&
                                           (!need_vapor_ratio || similarity_vapor_ratio_valid);
                if (!similarity_selected) {
                    temperature = no_data_value;
                    vapor_ratio = no_data_value;
                }
                if (similarity_selected) {
                    if (origin_mask_present && origin_value_is_valid(origin_mask(i,j,0))) {
                        origin_value = origin_mask(i,j,0);
                        if (static_cast<int>(origin_value) ==
                            surface_origin::to_int(surface_origin::SurfaceOrigin::LandModelFlux)) {
                            origin_value = surface_origin::origin_to_real(
                                surface_origin::SurfaceOrigin::LandFluxFallback);
                        }
                    } else if (land_mask_present && land_flag(i,j,0) == 0) {
                        origin_value = surface_origin::origin_to_real(
                            surface_origin::SurfaceOrigin::SeaPoint);
                    } else {
                        origin_value = surface_origin::origin_to_real(
                            has_land_surface ? surface_origin::SurfaceOrigin::LandFluxFallback
                                    : surface_origin::SurfaceOrigin::LandNoFlux);
                    }
                    selected = true;
                }
            }

            if (temp_comp >= 0) {
                target_arr(i,j,k,temp_comp) = temperature;
            }
            if (vapor_ratio_comp >= 0) {
                target_arr(i,j,k,vapor_ratio_comp) = (selected && moisture_flag)
                    ? vapor_ratio : no_data_value;
            }
            if (origin_comp >= 0) {
                target_arr(i,j,k,origin_comp) = origin_value;
            }
        });
    }
}

void fill_wind_ref_height (MultiFab& dst,
                    int x_wind_comp,
                    int y_wind_comp,
                    int east_wind_comp,
                    int north_wind_comp,
                    const Wind10mInputs& sources,
                    Real no_data_value)
{
    if (x_wind_comp < 0 && y_wind_comp < 0 && east_wind_comp < 0 && north_wind_comp < 0) { return; }

    const bool sfc_layer_present = sources.u_scale && sources.sfc_z0_height &&
                                    sources.stability_length && sources.xvel && sources.yvel;
    const bool has_grid_rotation = sources.grid_angle_cos && sources.rot_sin_mf;
    const bool has_current_fields = sources.surface_current_xcomp && sources.surface_current_ycomp;
    const int klo = sources.klo;

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(dst, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        const auto target_arr = dst.array(mfi);

        const auto ustar = view_or_empty(sources.u_scale, mfi);
        const auto z0 = view_or_empty(sources.sfc_z0_height, mfi);
        const auto mo_len = view_or_empty(sources.stability_length, mfi);
        const auto u = view_or_empty(sources.xvel, mfi);
        const auto v = view_or_empty(sources.yvel, mfi);
        const auto cu = view_or_empty(sources.surface_current_xcomp, mfi);
        const auto cv = view_or_empty(sources.surface_current_ycomp, mfi);
        const auto cos_rot = view_or_empty(sources.grid_angle_cos, mfi);
        const auto sin_rot = view_or_empty(sources.rot_sin_mf, mfi);
        const stability_funcs stab_fns = sources.stab_fns;

        ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            Real u10 = no_data_value;
            Real v10 = no_data_value;
            Real factor = zero;
            if (sfc_layer_present &&
                is_finite_value(ustar(i,j,0)) && ustar(i,j,0) >= zero &&
                evaluate_similarity_momentum_factor(z0(i,j,0), mo_len(i,j,0), wind_ref_height, factor, stab_fns)) {
                const Real speed = ustar(i,j,0) / VON_KARMAN * factor;
                Real x_vel_cc, y_vel_cc, flow_u = zero, flow_v = zero;
                if (has_current_fields) {
                    x_vel_cc = half_value * ((u(i,j,klo) - cu(i,j,klo)) + (u(i+1,j,klo) - cu(i+1,j,klo)));
                    y_vel_cc = half_value * ((v(i,j,klo) - cv(i,j,klo)) + (v(i,j+1,klo) - cv(i,j+1,klo)));
                    flow_u = half_value * (cu(i,j,klo) + cu(i+1,j,klo));
                    flow_v = half_value * (cv(i,j,klo) + cv(i,j+1,klo));
                } else {
                    x_vel_cc = half_value * (u(i,j,klo) + u(i+1,j,klo));
                    y_vel_cc = half_value * (v(i,j,klo) + v(i,j+1,klo));
                }
                const Real speed_at_center = std::sqrt(x_vel_cc*x_vel_cc + y_vel_cc*y_vel_cc);
                if (is_finite_value(speed) && speed >= zero && is_finite_value(speed_at_center)) {
                    u10 = flow_u + ((speed_at_center > zero) ? speed * x_vel_cc / speed_at_center : zero);
                    v10 = flow_v + ((speed_at_center > zero) ? speed * y_vel_cc / speed_at_center : zero);
                }
            }

            if (x_wind_comp >= 0) { target_arr(i,j,k,x_wind_comp) = u10; }
            if (y_wind_comp >= 0) { target_arr(i,j,k,y_wind_comp) = v10; }
            if (east_wind_comp >= 0 || north_wind_comp >= 0) {
                Real east_wind = u10;
                Real north_wind = v10;
                if (u10 != no_data_value && has_grid_rotation) {
                    atmsim_earth_wind::rotate_to_earth(u10, v10, cos_rot(i,j,0), sin_rot(i,j,0), east_wind, north_wind);
                }
                if (east_wind_comp  >= 0) { target_arr(i,j,k,east_wind_comp)  = east_wind; }
                if (north_wind_comp >= 0) { target_arr(i,j,k,north_wind_comp) = north_wind; }
            }
        });
    }
}

}
