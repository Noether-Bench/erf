#ifndef ATMSIM_SimilarityStress_H
#define ATMSIM_SimilarityStress_H

#include "AtmSim_Constants.H"
#include "AtmSim_IndexMap.H"
#include "AtmSim_MOSTUtils.H"
#include "ATMSIM_ConvectiveScale.H"

inline constexpr amrex::Real similarity_min_speed = amrex::Real(0.1);

struct adiabatic
{
    adiabatic (amrex::Real temp_flux,
               amrex::Real vapor_flux)
    {
        surf_params.boundary_temp_flux  = temp_flux;
        surf_params.boundary_moist_flux = vapor_flux;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    void
    solve_flux_iteratively (const int& i,
                  const int& j,
                  const int& k,
                  const int&  ,
                  const amrex::Array4<const amrex::Real>& ref_dist_arr,
                  const amrex::Array4<const amrex::Real>& rough_arr,
                  const amrex::Array4<const amrex::Real>& speed_mean_arr,
                  const amrex::Array4<const amrex::Real>&  ,
                  const amrex::Array4<const amrex::Real>&  ,
                  const amrex::Array4<const amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>& sfc_ustar_view,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>& temp_star_arr,
                  const amrex::Array4<amrex::Real>& moist_star_arr,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>& obukhov_mo_len_arr,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>&  ) const
    {
        obukhov_mo_len_arr(i,j,k)   = sentinel_large_value;
        amrex::Real umm   = std::max(speed_mean_arr(i,j,k), MIN_SPEED);
        sfc_ustar_view(i,j,k) = surf_params.kappa * umm / similarity_bracket(std::log(ref_dist_arr(i,j,k) / rough_arr(i,j,k)), zero);
        temp_star_arr(i,j,k) = zero;
        moist_star_arr(i,j,k) = zero;
    }

    void set_stab_fns (const stability_funcs& sf) { stab_fns = sf; }

private:
    surface_sim_data surf_params;
    stability_funcs stab_fns;
    const amrex::Real MIN_SPEED = similarity_min_speed;
};


struct adiabatic_ustar_scaled
{
    adiabatic_ustar_scaled (amrex::Real temp_flux,
                        amrex::Real vapor_flux,
                        amrex::Real ustar_scale_coeff,
                        bool use_viscous_term)
    {
        surf_params.boundary_temp_flux  = temp_flux;
        surf_params.boundary_moist_flux = vapor_flux;
        surf_params.charnock_coef_a = ustar_scale_coeff;
        surf_params.viscous_correction  = use_viscous_term;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    void
    solve_flux_iteratively (const int& i,
                  const int& j,
                  const int& k,
                  const int& max_iters,
                  const amrex::Array4<const amrex::Real>& ref_dist_arr,
                  const amrex::Array4<amrex::Real>& rough_arr,
                  const amrex::Array4<const amrex::Real>& speed_mean_arr,
                  const amrex::Array4<const amrex::Real>& temp_mean_arr,
                  const amrex::Array4<const amrex::Real>&  ,
                  const amrex::Array4<const amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>& sfc_ustar_view,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>& temp_star_arr,
                  const amrex::Array4<amrex::Real>& moist_star_arr,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>& obukhov_mo_len_arr,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>&  ) const
    {
        amrex::Real ustar  = zero;
        amrex::Real ref_height   = ref_dist_arr(i,j,k);
        amrex::Real z0     = rough_arr(i,j,k);
        amrex::Real rough_prev = z0;
        amrex::Real mom_psi  = zero;
        amrex::Real umm    = std::max(speed_mean_arr(i,j,k), MIN_SPEED);
        amrex::Real C      = std::log(ref_height / z0);

        int rough_iter = 0;
        do {
            rough_prev = z0;

            C = std::log(ref_height / rough_prev);
            ustar = surf_params.kappa * umm / similarity_bracket(C, mom_psi);
            if (surf_params.charnock_coef_a > 0) {
                z0 = ustar_scaled_roughness(ustar, surf_params.charnock_coef_a,
                                        air_nu_from_temp(temp_mean_arr(i,j,k)), surf_params.viscous_correction);
            } else {
                z0 = wind_dependent_sea_roughness(ref_height, umm, ustar,
                                      air_nu_from_temp(temp_mean_arr(i,j,k)), surf_params.viscous_correction);
            }

            ++rough_iter;
        } while ( (std::abs(z0 - rough_prev) > rough_tol) && (rough_iter <= max_iters) );
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::abs(z0 - rough_prev) <= rough_tol,
                                         "Maximum number of SIMILARITY rough_len iterations reached.");
        C = std::log(ref_height / z0);

        rough_arr(i,j,k)     = z0;
        obukhov_mo_len_arr(i,j,k)   = sentinel_large_value;
        sfc_ustar_view(i,j,k) = surf_params.kappa * umm / similarity_bracket(C, mom_psi);
        temp_star_arr(i,j,k) = zero;
        moist_star_arr(i,j,k) = zero;
    }

    void set_stab_fns (const stability_funcs& sf) { stab_fns = sf; }

private:
    surface_sim_data surf_params;
    stability_funcs stab_fns;
#ifdef AMREX_USE_FLOAT
    const amrex::Real rough_tol = amrex::Real(1.0e-6);
#else
    const amrex::Real rough_tol = amrex::Real(1.0e-10);
#endif
    const amrex::Real MIN_SPEED = similarity_min_speed;
};


struct adiabatic_depth_scaled
{
    adiabatic_depth_scaled (amrex::Real temp_flux,
                            amrex::Real vapor_flux,
                            amrex::Real depth,
                            bool use_viscous_term)
    {
        surf_params.boundary_temp_flux  = temp_flux;
        surf_params.boundary_moist_flux = vapor_flux;
        surf_params.charnock_depth = depth;
        surf_params.charnock_coef_b = surf_params.charnock_coef_b1 * std::log(surf_params.charnock_coef_b2 / surf_params.charnock_depth);
        surf_params.viscous_correction  = use_viscous_term;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    void
    solve_flux_iteratively (const int& i,
                  const int& j,
                  const int& k,
                  const int& max_iters,
                  const amrex::Array4<const amrex::Real>& ref_dist_arr,
                  const amrex::Array4<amrex::Real>& rough_arr,
                  const amrex::Array4<const amrex::Real>& speed_mean_arr,
                  const amrex::Array4<const amrex::Real>&  ,
                  const amrex::Array4<const amrex::Real>&  ,
                  const amrex::Array4<const amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>& sfc_ustar_view,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>& temp_star_arr,
                  const amrex::Array4<amrex::Real>& moist_star_arr,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>& obukhov_mo_len_arr,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>&  ) const
    {
        amrex::Real ustar  = zero;
        amrex::Real ref_height   = ref_dist_arr(i,j,k);
        amrex::Real z0     = rough_arr(i,j,k);
        amrex::Real rough_prev = z0;
        amrex::Real mom_psi  = zero;
        amrex::Real umm    = std::max(speed_mean_arr(i,j,k), MIN_SPEED);
        amrex::Real C      = std::log(ref_height / z0);

        int rough_iter = 0;
        do {
            rough_prev = z0;

            C = std::log(ref_height / rough_prev);
            ustar = surf_params.kappa * umm / similarity_bracket(C, mom_psi);
            z0    = depth_scaled_roughness(ustar, surf_params.charnock_coef_b);
            ++rough_iter;
        } while ( (std::abs(z0 - rough_prev) > rough_tol) && (rough_iter <= max_iters) );
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::abs(z0 - rough_prev) <= rough_tol,
                                         "Maximum number of SIMILARITY rough_len iterations reached.");
        C = std::log(ref_height / z0);

        rough_arr(i,j,k)     = z0;
        obukhov_mo_len_arr(i,j,k)   = sentinel_large_value;
        sfc_ustar_view(i,j,k) = surf_params.kappa * umm / similarity_bracket(C, mom_psi);
        temp_star_arr(i,j,k) = zero;
        moist_star_arr(i,j,k) = zero;
    }

    void set_stab_fns (const stability_funcs& sf) { stab_fns = sf; }

private:
    surface_sim_data surf_params;
    stability_funcs stab_fns;
#ifdef AMREX_USE_FLOAT
    const amrex::Real rough_tol = amrex::Real(1.0e-6);
#else
    const amrex::Real rough_tol = amrex::Real(1.0e-10);
#endif
    const amrex::Real MIN_SPEED = similarity_min_speed;
};


struct adiabatic_viscous_ustar
{
    adiabatic_viscous_ustar (amrex::Real temp_flux,
                       amrex::Real vapor_flux,
                       bool use_viscous_term)
    {
        surf_params.boundary_temp_flux  = temp_flux;
        surf_params.boundary_moist_flux = vapor_flux;
        surf_params.viscous_correction  = use_viscous_term;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    void
    solve_flux_iteratively (const int& i,
                  const int& j,
                  const int& k,
                  const int& max_iters,
                  const amrex::Array4<const amrex::Real>& ref_dist_arr,
                  const amrex::Array4<amrex::Real>& rough_arr,
                  const amrex::Array4<const amrex::Real>& speed_mean_arr,
                  const amrex::Array4<const amrex::Real>& temp_mean_arr,
                  const amrex::Array4<const amrex::Real>&  ,
                  const amrex::Array4<const amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>& sfc_ustar_view,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>& temp_star_arr,
                  const amrex::Array4<amrex::Real>& moist_star_arr,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>& obukhov_mo_len_arr,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>&  ) const
    {
        amrex::Real ustar  = zero;
        amrex::Real ref_height   = ref_dist_arr(i,j,k);
        amrex::Real z0     = rough_arr(i,j,k);
        amrex::Real rough_prev = z0;
        amrex::Real mom_psi  = zero;
        amrex::Real umm    = std::max(speed_mean_arr(i,j,k), MIN_SPEED);
        amrex::Real C      = std::log(ref_height / z0);

        int rough_iter = 0;
        do {
            rough_prev = z0;

            C = std::log(ref_height / rough_prev);
            ustar = surf_params.kappa * umm / similarity_bracket(C, mom_psi);
            z0    = viscous_ustar_roughness(ustar, air_nu_from_temp(temp_mean_arr(i,j,k)), surf_params.viscous_correction);
            ++rough_iter;
        } while ( (std::abs(z0 - rough_prev) > rough_tol) && (rough_iter <= max_iters) );
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::abs(z0 - rough_prev) <= rough_tol,
                                         "Maximum number of SIMILARITY rough_len iterations reached.");
        C = std::log(ref_height / z0);

        rough_arr(i,j,k)     = z0;
        obukhov_mo_len_arr(i,j,k)   = sentinel_large_value;
        sfc_ustar_view(i,j,k) = surf_params.kappa * umm / similarity_bracket(C, mom_psi);
        temp_star_arr(i,j,k) = zero;
        moist_star_arr(i,j,k) = zero;
    }

    void set_stab_fns (const stability_funcs& sf) { stab_fns = sf; }

private:
    surface_sim_data surf_params;
    stability_funcs stab_fns;
#ifdef AMREX_USE_FLOAT
    const amrex::Real rough_tol = amrex::Real(1.0e-6);
#else
    const amrex::Real rough_tol = amrex::Real(1.0e-10);
#endif
    const amrex::Real MIN_SPEED = similarity_min_speed;
};


struct adiabatic_wave_field
{
    adiabatic_wave_field (amrex::Real temp_flux,
                            amrex::Real vapor_flux,
                            bool use_viscous_term)
    {
        surf_params.boundary_temp_flux  = temp_flux;
        surf_params.boundary_moist_flux = vapor_flux;
        surf_params.viscous_correction  = use_viscous_term;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    void
    solve_flux_iteratively (const int& i,
                  const int& j,
                  const int& k,
                  const int& max_iters,
                  const amrex::Array4<const amrex::Real>& ref_dist_arr,
                  const amrex::Array4<amrex::Real>& rough_arr,
                  const amrex::Array4<const amrex::Real>& speed_mean_arr,
                  const amrex::Array4<const amrex::Real>& temp_mean_arr,
                  const amrex::Array4<const amrex::Real>&  ,
                  const amrex::Array4<const amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>& sfc_ustar_view,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>& temp_star_arr,
                  const amrex::Array4<amrex::Real>& moist_star_arr,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>& obukhov_mo_len_arr,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>& wave_height_arr,
                  const amrex::Array4<amrex::Real>& wave_length_arr,
                  const amrex::Array4<amrex::Real>&  ) const
    {
        amrex::Real ustar  = zero;
        amrex::Real ref_height   = ref_dist_arr(i,j,k);
        amrex::Real z0     = rough_arr(i,j,k);
        amrex::Real rough_prev = z0;
        amrex::Real mom_psi  = zero;
        amrex::Real umm    = std::max(speed_mean_arr(i,j,k), MIN_SPEED);
        amrex::Real C      = std::log(ref_height / z0);

        int rough_iter = 0;
        do {
            rough_prev = z0;

            C = std::log(ref_height / rough_prev);
            ustar = surf_params.kappa * umm / similarity_bracket(C, mom_psi);
            z0    = wave_field_roughness(wave_height_arr(i,j,k), wave_length_arr(i,j,k), eps, ustar,
                                          air_nu_from_temp(temp_mean_arr(i,j,k)), surf_params.viscous_correction);
            ++rough_iter;
        } while ( (std::abs(z0 - rough_prev) > rough_tol) && (rough_iter <= max_iters) );
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::abs(z0 - rough_prev) <= rough_tol,
                                         "Maximum number of SIMILARITY rough_len iterations reached.");
        C = std::log(ref_height / z0);

        rough_arr(i,j,k)     = z0;
        obukhov_mo_len_arr(i,j,k)   = sentinel_large_value;
        sfc_ustar_view(i,j,k) = surf_params.kappa * umm / similarity_bracket(C, mom_psi);
        temp_star_arr(i,j,k) = zero;
        moist_star_arr(i,j,k) = zero;
    }

    void set_stab_fns (const stability_funcs& sf) { stab_fns = sf; }

private:
    surface_sim_data surf_params;
    stability_funcs stab_fns;
#ifdef AMREX_USE_FLOAT
    const amrex::Real rough_tol = amrex::Real(1.0e-6);
#else
    const amrex::Real rough_tol = amrex::Real(1.0e-10);
#endif
#ifdef AMREX_USE_FLOAT
    const amrex::Real eps = amrex::Real(1e-8);
#else
    const amrex::Real eps = amrex::Real(1e-15);
#endif
    const amrex::Real MIN_SPEED  = similarity_min_speed;
};


struct fixed_rough_flux
{
    fixed_rough_flux (amrex::Real temp_flux,
                  amrex::Real vapor_flux,
                  bool cons_vapor_flux)
    {
        surf_params.boundary_temp_flux  = temp_flux;
        surf_params.boundary_moist_flux = vapor_flux;
        vapor_flux_fixed = cons_vapor_flux;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    void
    solve_flux_iteratively (const int& i,
                  const int& j,
                  const int& k,
                  const int& max_iters,
                  const amrex::Array4<const amrex::Real>& ref_dist_arr,
                  const amrex::Array4<const amrex::Real>& rough_arr,
                  const amrex::Array4<const amrex::Real>& speed_mean_arr,
                  const amrex::Array4<const amrex::Real>& temp_mean_arr,
                  const amrex::Array4<const amrex::Real>& virt_temp_arr,
                  const amrex::Array4<const amrex::Real>& vapor_mean_arr,
                  const amrex::Array4<amrex::Real>& sfc_ustar_view,
                  const amrex::Array4<amrex::Real>& conv_vel_arr,
                  const amrex::Array4<amrex::Real>& temp_star_arr,
                  const amrex::Array4<amrex::Real>& moist_star_arr,
                  const amrex::Array4<amrex::Real>& temp_surf_arr,
                  const amrex::Array4<amrex::Real>& vapor_surf_arr,
                  const amrex::Array4<amrex::Real>& obukhov_mo_len_arr,
                  const amrex::Array4<amrex::Real>& pbl_height_arr,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>&  ) const
    {
        int iter = 0;
        amrex::Real ustar = zero;
        amrex::Real conv_vel = zero;
        amrex::Real temp_flux_sum = zero;
        amrex::Real vapor_flux_mo = zero;
        amrex::Real zeta  = zero;
        amrex::Real mom_psi = zero;
        amrex::Real heat_psi = zero;
        amrex::Real MoLen  = zero;
        amrex::Real ref_height  = ref_dist_arr(i,j,k);
        amrex::Real C     = std::log(ref_height / rough_arr(i,j,k));
        amrex::Real zeta_turning = stab_fns.calc_zeta_turning(C);
        bool at_turning = false;
        amrex::Real umm   = std::max(speed_mean_arr(i,j,k), MIN_SPEED);
        if (sfc_ustar_view(i,j,k) == sentinel_large_value) {
            sfc_ustar_view(i,j,k) = surf_params.kappa * umm / similarity_bracket(C, zero);
        } else {
            MoLen  = obukhov_mo_len_arr(i,j,k);
            zeta  = similarity_clamp_zeta(ref_height / MoLen, zeta_turning, at_turning);
            mom_psi = stab_fns.calc_mom_psi(zeta);
            heat_psi = stab_fns.calc_heat_psi(zeta);
        }
        surface_sim_aitken accel;
        do {
            ustar = sfc_ustar_view(i,j,k);
            vapor_flux_mo = (vapor_flux_fixed) ? surf_params.boundary_moist_flux :
                                 -(vapor_mean_arr(i,j,k) - vapor_surf_arr(i,j,k)) * ustar * surf_params.kappa /
                                  similarity_bracket(C, heat_psi);
            temp_flux_sum = surf_params.boundary_temp_flux*(one + virtual_temp_coef*vapor_mean_arr(i,j,k)) + vapor_flux_mo*virtual_temp_coef*temp_mean_arr(i,j,k);
            if (conv_vel_arr) {
                conv_vel_arr(i,j,k) = calc_conv_vel(temp_flux_sum, pbl_height_arr(i,j,k), virt_temp_arr(i,j,k));
                conv_vel = surf_params.convective_gust_coef * conv_vel_arr(i,j,k);
                amrex::Real speed_new = std::sqrt(speed_mean_arr(i,j,k)*speed_mean_arr(i,j,k) + conv_vel*conv_vel);
                umm = (one - alpha) * umm + alpha * speed_new;
                umm = std::max(umm, MIN_SPEED);
            }
            amrex::Real friction_vel_floor = amrex::max(ustar, MIN_FRICTION_VEL);
            MoLen  = -friction_vel_floor * friction_vel_floor * friction_vel_floor * virt_temp_arr(i,j,k) /
                    (surf_params.kappa * surf_params.gravity * temp_flux_sum);
            zeta  = similarity_clamp_zeta(ref_height / MoLen, zeta_turning, at_turning);
            mom_psi = stab_fns.calc_mom_psi(zeta);
            heat_psi = stab_fns.calc_heat_psi(zeta);
            {
                amrex::Real friction_vel_new = surf_params.kappa * umm / similarity_bracket(C, mom_psi);
                sfc_ustar_view(i,j,k) = (one - alpha) * ustar + alpha * friction_vel_new;
            }
            ++iter;
            sfc_ustar_view(i,j,k) = accel.update(sfc_ustar_view(i,j,k), iter);
        } while ((accel.extrapolated || std::abs(sfc_ustar_view(i,j,k) - ustar) > tol) &&
                 iter <= max_iters);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!accel.extrapolated &&
                                         std::abs(sfc_ustar_view(i,j,k) - ustar) <= tol,
                                         "Maximum number of SIMILARITY iterations reached.");

        similarity_flux_outputs(surf_params, vapor_flux_fixed, at_turning, zeta_turning, C, heat_psi, sfc_ustar_view(i,j,k), ref_height,
                          temp_mean_arr(i,j,k), virt_temp_arr(i,j,k), vapor_mean_arr(i,j,k), vapor_flux_mo, MoLen,
                          temp_surf_arr(i,j,k), temp_star_arr(i,j,k), vapor_surf_arr(i,j,k), moist_star_arr(i,j,k));
        obukhov_mo_len_arr(i,j,k)   = MoLen;
    }

    void set_stab_fns (const stability_funcs& sf) { stab_fns = sf; }

private:
    surface_sim_data surf_params;
    bool vapor_flux_fixed;
    stability_funcs stab_fns;
    const amrex::Real tol = amrex::Real(1.0e-5);
    const amrex::Real MIN_SPEED = similarity_min_speed;
    const amrex::Real MIN_FRICTION_VEL = surface_sim_min_ustar;
    const amrex::Real alpha = amrex::Real(0.5);
};


struct ustar_scaled_rough_flux
{
    ustar_scaled_rough_flux (amrex::Real temp_flux,
                           amrex::Real vapor_flux,
                           amrex::Real ustar_scale_coeff,
                           bool use_viscous_term,
                           bool cons_vapor_flux)
    {
        surf_params.boundary_temp_flux  = temp_flux;
        surf_params.boundary_moist_flux = vapor_flux;
        surf_params.charnock_coef_a = ustar_scale_coeff;
        surf_params.viscous_correction  = use_viscous_term;
        vapor_flux_fixed  = cons_vapor_flux;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    void
    solve_flux_iteratively (const int& i,
                  const int& j,
                  const int& k,
                  const int& max_iters,
                  const amrex::Array4<const amrex::Real>& ref_dist_arr,
                  const amrex::Array4<amrex::Real>& rough_arr,
                  const amrex::Array4<const amrex::Real>& speed_mean_arr,
                  const amrex::Array4<const amrex::Real>& temp_mean_arr,
                  const amrex::Array4<const amrex::Real>& virt_temp_arr,
                  const amrex::Array4<const amrex::Real>& vapor_mean_arr,
                  const amrex::Array4<amrex::Real>& sfc_ustar_view,
                  const amrex::Array4<amrex::Real>& conv_vel_arr,
                  const amrex::Array4<amrex::Real>& temp_star_arr,
                  const amrex::Array4<amrex::Real>& moist_star_arr,
                  const amrex::Array4<amrex::Real>& temp_surf_arr,
                  const amrex::Array4<amrex::Real>& vapor_surf_arr,
                  const amrex::Array4<amrex::Real>& obukhov_mo_len_arr,
                  const amrex::Array4<amrex::Real>& pbl_height_arr,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>&  ) const
    {
        int iter = 0;
        amrex::Real ustar = zero;
        amrex::Real conv_vel = zero;
        amrex::Real temp_flux_sum = zero;
        amrex::Real vapor_flux_mo = zero;
        amrex::Real z0    = zero;
        amrex::Real zeta  = zero;
        amrex::Real mom_psi = zero;
        amrex::Real heat_psi = zero;
        amrex::Real MoLen  = zero;
        amrex::Real ref_height  = ref_dist_arr(i,j,k);
        amrex::Real C     = std::log(ref_height / rough_arr(i,j,k));
        amrex::Real zeta_turning = stab_fns.calc_zeta_turning(C);
        bool at_turning = false;
        amrex::Real umm   = std::max(speed_mean_arr(i,j,k), MIN_SPEED);
        if (sfc_ustar_view(i,j,k) == sentinel_large_value) {
            sfc_ustar_view(i,j,k) = surf_params.kappa * umm / similarity_bracket(C, zero);
        } else {
            MoLen  = obukhov_mo_len_arr(i,j,k);
            zeta  = similarity_clamp_zeta(ref_height / MoLen, zeta_turning, at_turning);
            mom_psi = stab_fns.calc_mom_psi(zeta);
            heat_psi = stab_fns.calc_heat_psi(zeta);
        }
        surface_sim_aitken accel;
        do {
            ustar = sfc_ustar_view(i,j,k);
            if (surf_params.charnock_coef_a > 0) {
                z0 = ustar_scaled_roughness(ustar, surf_params.charnock_coef_a,
                                        air_nu_from_temp(temp_mean_arr(i,j,k)), surf_params.viscous_correction);
            } else {
                z0 = wind_dependent_sea_roughness(ref_height, umm, ustar,
                                      air_nu_from_temp(temp_mean_arr(i,j,k)), surf_params.viscous_correction);
            }
            C         = std::log(ref_height / z0);
            zeta_turning = stab_fns.calc_zeta_turning(C);
            vapor_flux_mo = (vapor_flux_fixed) ? surf_params.boundary_moist_flux :
                                 -(vapor_mean_arr(i,j,k) - vapor_surf_arr(i,j,k)) * ustar * surf_params.kappa /
                                  similarity_bracket(C, heat_psi);
            temp_flux_sum = surf_params.boundary_temp_flux*(one + virtual_temp_coef*vapor_mean_arr(i,j,k)) + vapor_flux_mo*virtual_temp_coef*temp_mean_arr(i,j,k);
            if (conv_vel_arr) {
                conv_vel_arr(i,j,k) = calc_conv_vel(temp_flux_sum, pbl_height_arr(i,j,k), virt_temp_arr(i,j,k));
                conv_vel = surf_params.convective_gust_coef * conv_vel_arr(i,j,k);
                umm = std::sqrt(speed_mean_arr(i,j,k)*speed_mean_arr(i,j,k) + conv_vel*conv_vel);
                umm = std::max(umm, MIN_SPEED);
            }
            MoLen  = -ustar * ustar * ustar * virt_temp_arr(i,j,k) / (surf_params.kappa * surf_params.gravity * temp_flux_sum);
            zeta  = similarity_clamp_zeta(ref_height / MoLen, zeta_turning, at_turning);
            mom_psi = stab_fns.calc_mom_psi(zeta);
            heat_psi = stab_fns.calc_heat_psi(zeta);
            {
                amrex::Real friction_vel_new = surf_params.kappa * umm / similarity_bracket(C, mom_psi);
                sfc_ustar_view(i,j,k) = (one - alpha) * ustar + alpha * friction_vel_new;
            }
            ++iter;
            sfc_ustar_view(i,j,k) = accel.update(sfc_ustar_view(i,j,k), iter);
        } while ((accel.extrapolated || std::abs(sfc_ustar_view(i,j,k) - ustar) > tol) &&
                 iter <= max_iters);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!accel.extrapolated &&
                                         std::abs(sfc_ustar_view(i,j,k) - ustar) <= tol,
                                         "Maximum number of SIMILARITY iterations reached.");

        rough_arr(i,j,k)     = z0;
        similarity_flux_outputs(surf_params, vapor_flux_fixed, at_turning, zeta_turning, C, heat_psi, sfc_ustar_view(i,j,k), ref_height,
                          temp_mean_arr(i,j,k), virt_temp_arr(i,j,k), vapor_mean_arr(i,j,k), vapor_flux_mo, MoLen,
                          temp_surf_arr(i,j,k), temp_star_arr(i,j,k), vapor_surf_arr(i,j,k), moist_star_arr(i,j,k));
        obukhov_mo_len_arr(i,j,k)   = MoLen;
    }

    void set_stab_fns (const stability_funcs& sf) { stab_fns = sf; }

private:
    surface_sim_data surf_params;
    bool vapor_flux_fixed;
    stability_funcs stab_fns;
    const amrex::Real tol = amrex::Real(1.0e-5);
    const amrex::Real alpha = amrex::Real(0.5);
    const amrex::Real MIN_SPEED = similarity_min_speed;
};


struct depth_scaled_rough_flux
{
    depth_scaled_rough_flux (amrex::Real temp_flux,
                               amrex::Real vapor_flux,
                               amrex::Real depth,
                               bool use_viscous_term,
                               bool cons_vapor_flux)
    {
        surf_params.boundary_temp_flux  = temp_flux;
        surf_params.boundary_moist_flux = vapor_flux;
        surf_params.charnock_depth = depth;
        surf_params.viscous_correction  = use_viscous_term;
        surf_params.charnock_coef_b = surf_params.charnock_coef_b1 * std::log(surf_params.charnock_coef_b2 / surf_params.charnock_depth);
        vapor_flux_fixed  = cons_vapor_flux;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    void
    solve_flux_iteratively (const int& i,
                  const int& j,
                  const int& k,
                  const int& max_iters,
                  const amrex::Array4<const amrex::Real>& ref_dist_arr,
                  const amrex::Array4<amrex::Real>& rough_arr,
                  const amrex::Array4<const amrex::Real>& speed_mean_arr,
                  const amrex::Array4<const amrex::Real>& temp_mean_arr,
                  const amrex::Array4<const amrex::Real>& virt_temp_arr,
                  const amrex::Array4<const amrex::Real>& vapor_mean_arr,
                  const amrex::Array4<amrex::Real>& sfc_ustar_view,
                  const amrex::Array4<amrex::Real>& conv_vel_arr,
                  const amrex::Array4<amrex::Real>& temp_star_arr,
                  const amrex::Array4<amrex::Real>& moist_star_arr,
                  const amrex::Array4<amrex::Real>& temp_surf_arr,
                  const amrex::Array4<amrex::Real>& vapor_surf_arr,
                  const amrex::Array4<amrex::Real>& obukhov_mo_len_arr,
                  const amrex::Array4<amrex::Real>& pbl_height_arr,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>&  ) const
    {
        int iter = 0;
        amrex::Real ustar = zero;
        amrex::Real conv_vel = zero;
        amrex::Real temp_flux_sum = zero;
        amrex::Real vapor_flux_mo = zero;
        amrex::Real z0    = zero;
        amrex::Real zeta  = zero;
        amrex::Real mom_psi = zero;
        amrex::Real heat_psi = zero;
        amrex::Real MoLen  = zero;
        amrex::Real ref_height  = ref_dist_arr(i,j,k);
        amrex::Real C     = std::log(ref_height / rough_arr(i,j,k));
        amrex::Real zeta_turning = stab_fns.calc_zeta_turning(C);
        bool at_turning = false;
        amrex::Real umm   = std::max(speed_mean_arr(i,j,k), MIN_SPEED);
        if (sfc_ustar_view(i,j,k) == sentinel_large_value) {
            sfc_ustar_view(i,j,k) = surf_params.kappa * umm / similarity_bracket(C, zero);
        } else {
            MoLen  = obukhov_mo_len_arr(i,j,k);
            zeta  = similarity_clamp_zeta(ref_height / MoLen, zeta_turning, at_turning);
            mom_psi = stab_fns.calc_mom_psi(zeta);
            heat_psi = stab_fns.calc_heat_psi(zeta);
        }
        surface_sim_aitken accel;
        do {
            ustar = sfc_ustar_view(i,j,k);
            z0    = depth_scaled_roughness(ustar, surf_params.charnock_coef_b);
            C         = std::log(ref_height / z0);
            zeta_turning = stab_fns.calc_zeta_turning(C);
            vapor_flux_mo = (vapor_flux_fixed) ? surf_params.boundary_moist_flux :
                                 -(vapor_mean_arr(i,j,k) - vapor_surf_arr(i,j,k)) * ustar * surf_params.kappa /
                                  similarity_bracket(C, heat_psi);
            temp_flux_sum = surf_params.boundary_temp_flux*(one + virtual_temp_coef*vapor_mean_arr(i,j,k)) + vapor_flux_mo*virtual_temp_coef*temp_mean_arr(i,j,k);
            if (conv_vel_arr) {
                conv_vel_arr(i,j,k) = calc_conv_vel(temp_flux_sum, pbl_height_arr(i,j,k), virt_temp_arr(i,j,k));
                conv_vel = surf_params.convective_gust_coef * conv_vel_arr(i,j,k);
                umm = std::sqrt(speed_mean_arr(i,j,k)*speed_mean_arr(i,j,k) + conv_vel*conv_vel);
                umm = std::max(umm, MIN_SPEED);
            }
            MoLen  = -ustar * ustar * ustar * virt_temp_arr(i,j,k) / (surf_params.kappa * surf_params.gravity * temp_flux_sum);
            zeta  = similarity_clamp_zeta(ref_height / MoLen, zeta_turning, at_turning);
            mom_psi = stab_fns.calc_mom_psi(zeta);
            heat_psi = stab_fns.calc_heat_psi(zeta);
            {
                amrex::Real friction_vel_new = surf_params.kappa * umm / similarity_bracket(C, mom_psi);
                sfc_ustar_view(i,j,k) = (one - alpha) * ustar + alpha * friction_vel_new;
            }
            ++iter;
            sfc_ustar_view(i,j,k) = accel.update(sfc_ustar_view(i,j,k), iter);
        } while ((accel.extrapolated || std::abs(sfc_ustar_view(i,j,k) - ustar) > tol) &&
                 iter <= max_iters);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!accel.extrapolated &&
                                         std::abs(sfc_ustar_view(i,j,k) - ustar) <= tol,
                                         "Maximum number of SIMILARITY iterations reached.");

        rough_arr(i,j,k)     = z0;
        similarity_flux_outputs(surf_params, vapor_flux_fixed, at_turning, zeta_turning, C, heat_psi, sfc_ustar_view(i,j,k), ref_height,
                          temp_mean_arr(i,j,k), virt_temp_arr(i,j,k), vapor_mean_arr(i,j,k), vapor_flux_mo, MoLen,
                          temp_surf_arr(i,j,k), temp_star_arr(i,j,k), vapor_surf_arr(i,j,k), moist_star_arr(i,j,k));
        obukhov_mo_len_arr(i,j,k)   = MoLen;
    }

    void set_stab_fns (const stability_funcs& sf) { stab_fns = sf; }

private:
    surface_sim_data surf_params;
    bool vapor_flux_fixed;
    stability_funcs stab_fns;
    const amrex::Real tol = amrex::Real(1.0e-5);
    const amrex::Real alpha = amrex::Real(0.5);
    const amrex::Real MIN_SPEED = similarity_min_speed;
};


struct viscous_ustar_rough_flux
{
    viscous_ustar_rough_flux (amrex::Real temp_flux,
                          amrex::Real vapor_flux,
                          bool use_viscous_term,
                          bool cons_vapor_flux)
    {
        surf_params.boundary_temp_flux  = temp_flux;
        surf_params.boundary_moist_flux = vapor_flux;
        surf_params.viscous_correction = use_viscous_term;
        vapor_flux_fixed = cons_vapor_flux;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    void
    solve_flux_iteratively (const int& i,
                  const int& j,
                  const int& k,
                  const int& max_iters,
                  const amrex::Array4<const amrex::Real>& ref_dist_arr,
                  const amrex::Array4<amrex::Real>& rough_arr,
                  const amrex::Array4<const amrex::Real>& speed_mean_arr,
                  const amrex::Array4<const amrex::Real>& temp_mean_arr,
                  const amrex::Array4<const amrex::Real>& virt_temp_arr,
                  const amrex::Array4<const amrex::Real>& vapor_mean_arr,
                  const amrex::Array4<amrex::Real>& sfc_ustar_view,
                  const amrex::Array4<amrex::Real>& conv_vel_arr,
                  const amrex::Array4<amrex::Real>& temp_star_arr,
                  const amrex::Array4<amrex::Real>& moist_star_arr,
                  const amrex::Array4<amrex::Real>& temp_surf_arr,
                  const amrex::Array4<amrex::Real>& vapor_surf_arr,
                  const amrex::Array4<amrex::Real>& obukhov_mo_len_arr,
                  const amrex::Array4<amrex::Real>& pbl_height_arr,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>&  ) const
    {
        int iter = 0;
        amrex::Real ustar = zero;
        amrex::Real conv_vel = zero;
        amrex::Real temp_flux_sum = zero;
        amrex::Real vapor_flux_mo = zero;
        amrex::Real z0    = zero;
        amrex::Real zeta  = zero;
        amrex::Real mom_psi = zero;
        amrex::Real heat_psi = zero;
        amrex::Real MoLen  = zero;
        amrex::Real ref_height  = ref_dist_arr(i,j,k);
        amrex::Real C     = std::log(ref_height / rough_arr(i,j,k));
        amrex::Real zeta_turning = stab_fns.calc_zeta_turning(C);
        bool at_turning = false;
        amrex::Real umm   = std::max(speed_mean_arr(i,j,k), MIN_SPEED);
        if (sfc_ustar_view(i,j,k) == sentinel_large_value) {
            sfc_ustar_view(i,j,k) = surf_params.kappa * umm / similarity_bracket(C, zero);
        } else {
            MoLen  = obukhov_mo_len_arr(i,j,k);
            zeta  = similarity_clamp_zeta(ref_height / MoLen, zeta_turning, at_turning);
            mom_psi = stab_fns.calc_mom_psi(zeta);
            heat_psi = stab_fns.calc_heat_psi(zeta);
        }
        surface_sim_aitken accel;
        do {
            ustar = sfc_ustar_view(i,j,k);
            z0    = viscous_ustar_roughness(ustar, air_nu_from_temp(temp_mean_arr(i,j,k)), surf_params.viscous_correction);
            C         = std::log(ref_height / z0);
            zeta_turning = stab_fns.calc_zeta_turning(C);
            vapor_flux_mo = (vapor_flux_fixed) ? surf_params.boundary_moist_flux :
                                 -(vapor_mean_arr(i,j,k) - vapor_surf_arr(i,j,k)) * ustar * surf_params.kappa /
                                  similarity_bracket(C, heat_psi);
            temp_flux_sum = surf_params.boundary_temp_flux*(one + virtual_temp_coef*vapor_mean_arr(i,j,k)) + vapor_flux_mo*virtual_temp_coef*temp_mean_arr(i,j,k);
            if (conv_vel_arr) {
                conv_vel_arr(i,j,k) = calc_conv_vel(temp_flux_sum, pbl_height_arr(i,j,k), virt_temp_arr(i,j,k));
                conv_vel = surf_params.convective_gust_coef * conv_vel_arr(i,j,k);
                umm = std::sqrt(speed_mean_arr(i,j,k)*speed_mean_arr(i,j,k) + conv_vel*conv_vel);
                umm = std::max(umm, MIN_SPEED);
            }
            MoLen  = -ustar * ustar * ustar * virt_temp_arr(i,j,k) / (surf_params.kappa * surf_params.gravity * temp_flux_sum);
            zeta  = similarity_clamp_zeta(ref_height / MoLen, zeta_turning, at_turning);
            mom_psi = stab_fns.calc_mom_psi(zeta);
            heat_psi = stab_fns.calc_heat_psi(zeta);
            {
                amrex::Real friction_vel_new = surf_params.kappa * umm / similarity_bracket(C, mom_psi);
                sfc_ustar_view(i,j,k) = (one - alpha) * ustar + alpha * friction_vel_new;
            }
            ++iter;
            sfc_ustar_view(i,j,k) = accel.update(sfc_ustar_view(i,j,k), iter);
        } while ((accel.extrapolated || std::abs(sfc_ustar_view(i,j,k) - ustar) > tol) &&
                 iter <= max_iters);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!accel.extrapolated &&
                                         std::abs(sfc_ustar_view(i,j,k) - ustar) <= tol,
                                         "Maximum number of SIMILARITY iterations reached.");

        rough_arr(i,j,k)     = z0;
        similarity_flux_outputs(surf_params, vapor_flux_fixed, at_turning, zeta_turning, C, heat_psi, sfc_ustar_view(i,j,k), ref_height,
                          temp_mean_arr(i,j,k), virt_temp_arr(i,j,k), vapor_mean_arr(i,j,k), vapor_flux_mo, MoLen,
                          temp_surf_arr(i,j,k), temp_star_arr(i,j,k), vapor_surf_arr(i,j,k), moist_star_arr(i,j,k));
        obukhov_mo_len_arr(i,j,k)   = MoLen;
    }

    void set_stab_fns (const stability_funcs& sf) { stab_fns = sf; }

private:
    surface_sim_data surf_params;
    bool vapor_flux_fixed;
    stability_funcs stab_fns;
    const amrex::Real tol = amrex::Real(1.0e-5);
    const amrex::Real alpha = amrex::Real(0.5);
    const amrex::Real MIN_SPEED = similarity_min_speed;
};


struct wave_field_rough_flux
{
    wave_field_rough_flux (amrex::Real temp_flux,
                               amrex::Real vapor_flux,
                               bool use_viscous_term,
                               bool cons_vapor_flux)
    {
        surf_params.boundary_temp_flux  = temp_flux;
        surf_params.boundary_moist_flux = vapor_flux;
        surf_params.viscous_correction = use_viscous_term;
        vapor_flux_fixed = cons_vapor_flux;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    void
    solve_flux_iteratively (const int& i,
                  const int& j,
                  const int& k,
                  const int& max_iters,
                  const amrex::Array4<const amrex::Real>& ref_dist_arr,
                  const amrex::Array4<amrex::Real>& rough_arr,
                  const amrex::Array4<const amrex::Real>& speed_mean_arr,
                  const amrex::Array4<const amrex::Real>& temp_mean_arr,
                  const amrex::Array4<const amrex::Real>& virt_temp_arr,
                  const amrex::Array4<const amrex::Real>& vapor_mean_arr,
                  const amrex::Array4<amrex::Real>& sfc_ustar_view,
                  const amrex::Array4<amrex::Real>& conv_vel_arr,
                  const amrex::Array4<amrex::Real>& temp_star_arr,
                  const amrex::Array4<amrex::Real>& moist_star_arr,
                  const amrex::Array4<amrex::Real>& temp_surf_arr,
                  const amrex::Array4<amrex::Real>& vapor_surf_arr,
                  const amrex::Array4<amrex::Real>& obukhov_mo_len_arr,
                  const amrex::Array4<amrex::Real>& pbl_height_arr,
                  const amrex::Array4<amrex::Real>& wave_height_arr,
                  const amrex::Array4<amrex::Real>& wave_length_arr,
                  const amrex::Array4<amrex::Real>&  ) const
    {
        int iter = 0;
        amrex::Real ustar = zero;
        amrex::Real conv_vel = zero;
        amrex::Real temp_flux_sum = zero;
        amrex::Real vapor_flux_mo = zero;
        amrex::Real z0    = zero;
        amrex::Real zeta  = zero;
        amrex::Real mom_psi = zero;
        amrex::Real heat_psi = zero;
        amrex::Real MoLen  = zero;
        amrex::Real ref_height  = ref_dist_arr(i,j,k);
        amrex::Real C     = std::log(ref_height / rough_arr(i,j,k));
        amrex::Real zeta_turning = stab_fns.calc_zeta_turning(C);
        bool at_turning = false;
        amrex::Real umm   = std::max(speed_mean_arr(i,j,k), MIN_SPEED);
        if (sfc_ustar_view(i,j,k) == sentinel_large_value) {
            sfc_ustar_view(i,j,k) = surf_params.kappa * umm / similarity_bracket(C, zero);
        } else {
            MoLen  = obukhov_mo_len_arr(i,j,k);
            zeta  = similarity_clamp_zeta(ref_height / MoLen, zeta_turning, at_turning);
            mom_psi = stab_fns.calc_mom_psi(zeta);
            heat_psi = stab_fns.calc_heat_psi(zeta);
        }
        surface_sim_aitken accel;
        do {
            ustar = sfc_ustar_view(i,j,k);
            z0    = wave_field_roughness(wave_height_arr(i,j,k), wave_length_arr(i,j,k), eps, ustar,
                                          air_nu_from_temp(temp_mean_arr(i,j,k)), surf_params.viscous_correction);
            C         = std::log(ref_height / z0);
            zeta_turning = stab_fns.calc_zeta_turning(C);
            vapor_flux_mo = (vapor_flux_fixed) ? surf_params.boundary_moist_flux :
                                 -(vapor_mean_arr(i,j,k) - vapor_surf_arr(i,j,k)) * ustar * surf_params.kappa /
                                  similarity_bracket(C, heat_psi);
            temp_flux_sum = surf_params.boundary_temp_flux*(one + virtual_temp_coef*vapor_mean_arr(i,j,k)) + vapor_flux_mo*virtual_temp_coef*temp_mean_arr(i,j,k);
            if (conv_vel_arr) {
                conv_vel_arr(i,j,k) = calc_conv_vel(temp_flux_sum, pbl_height_arr(i,j,k), virt_temp_arr(i,j,k));
                conv_vel = surf_params.convective_gust_coef * conv_vel_arr(i,j,k);
                umm = std::sqrt(speed_mean_arr(i,j,k)*speed_mean_arr(i,j,k) + conv_vel*conv_vel);
                umm = std::max(umm, MIN_SPEED);
            }
            MoLen  = -ustar * ustar * ustar * virt_temp_arr(i,j,k) / (surf_params.kappa * surf_params.gravity * temp_flux_sum);
            zeta  = similarity_clamp_zeta(ref_height / MoLen, zeta_turning, at_turning);
            mom_psi = stab_fns.calc_mom_psi(zeta);
            heat_psi = stab_fns.calc_heat_psi(zeta);
            {
                amrex::Real friction_vel_new = surf_params.kappa * umm / similarity_bracket(C, mom_psi);
                sfc_ustar_view(i,j,k) = (one - alpha) * ustar + alpha * friction_vel_new;
            }
            ++iter;
            sfc_ustar_view(i,j,k) = accel.update(sfc_ustar_view(i,j,k), iter);
        } while ((accel.extrapolated || std::abs(sfc_ustar_view(i,j,k) - ustar) > tol) &&
                 iter <= max_iters);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!accel.extrapolated &&
                                         std::abs(sfc_ustar_view(i,j,k) - ustar) <= tol,
                                         "Maximum number of SIMILARITY iterations reached.");

        rough_arr(i,j,k)     = z0;
        similarity_flux_outputs(surf_params, vapor_flux_fixed, at_turning, zeta_turning, C, heat_psi, sfc_ustar_view(i,j,k), ref_height,
                          temp_mean_arr(i,j,k), virt_temp_arr(i,j,k), vapor_mean_arr(i,j,k), vapor_flux_mo, MoLen,
                          temp_surf_arr(i,j,k), temp_star_arr(i,j,k), vapor_surf_arr(i,j,k), moist_star_arr(i,j,k));
        obukhov_mo_len_arr(i,j,k)   = MoLen;
    }

    void set_stab_fns (const stability_funcs& sf) { stab_fns = sf; }

private:
    surface_sim_data surf_params;
    bool vapor_flux_fixed;
    stability_funcs stab_fns;
    const amrex::Real tol = amrex::Real(1.0e-5);
    const amrex::Real alpha = amrex::Real(0.5);
#ifdef AMREX_USE_FLOAT
    const amrex::Real eps = amrex::Real(1e-8);
#else
    const amrex::Real eps = amrex::Real(1e-15);
#endif
    const amrex::Real MIN_SPEED  = similarity_min_speed;
};


struct fixed_rough_temp
{
    fixed_rough_temp (amrex::Real temp_flux,
                  amrex::Real vapor_flux,
                  bool cons_vapor_flux,
                  int face_dir,
                  bool at_lower_boundary)
    {
        surf_params.boundary_temp_flux  = temp_flux;
        surf_params.boundary_moist_flux = vapor_flux;
        vapor_flux_fixed = cons_vapor_flux;
        dir = face_dir;
        at_low_face = at_lower_boundary;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    void
    solve_flux_iteratively (const int& i,
                  const int& j,
                  const int& k,
                  const int& max_iters,
                  const amrex::Array4<const amrex::Real>& ref_dist_arr,
                  const amrex::Array4<const amrex::Real>& rough_arr,
                  const amrex::Array4<const amrex::Real>& speed_mean_arr,
                  const amrex::Array4<const amrex::Real>& temp_mean_arr,
                  const amrex::Array4<const amrex::Real>& virt_temp_arr,
                  const amrex::Array4<const amrex::Real>& vapor_mean_arr,
                  const amrex::Array4<amrex::Real>& sfc_ustar_view,
                  const amrex::Array4<amrex::Real>& conv_vel_arr,
                  const amrex::Array4<amrex::Real>& temp_star_arr,
                  const amrex::Array4<amrex::Real>& moist_star_arr,
                  const amrex::Array4<amrex::Real>& temp_surf_arr,
                  const amrex::Array4<amrex::Real>& vapor_surf_arr,
                  const amrex::Array4<amrex::Real>& obukhov_mo_len_arr,
                  const amrex::Array4<amrex::Real>& pbl_height_arr,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>&  ) const
    {
        amrex::Real Rib      = zero;
        amrex::Real zeta     = zero;
        amrex::Real zeta_prev = zero;
        amrex::Real mom_psi    = zero;
        amrex::Real heat_psi    = zero;
        amrex::Real mom_bracket   = zero;
        amrex::Real heat_bracket   = zero;
        amrex::Real ref_height     = ref_dist_arr(i,j,k);
        amrex::Real z0       = rough_arr(i,j,k);
        amrex::Real umm      = std::max(speed_mean_arr(i,j,k), MIN_SPEED);
        amrex::Real C        = std::log(ref_height / z0);

        if (sfc_ustar_view(i,j,k) == sentinel_large_value) { obukhov_mo_len_arr(i,j,k) = amrex::Real(1.0e3); }
        zeta  = ref_height / obukhov_mo_len_arr(i,j,k);

        amrex::Real temp_surf   = temp_surf_arr(i,j,k);
        amrex::Real t_bar_val   = temp_mean_arr(i,j,k);

        const amrex::Real vapor_air_raw = vapor_mean_arr(i,j,k);
        const amrex::Real vapor_sfc_raw = vapor_surf_arr(i,j,k);
        amrex::Real vapor_sfc, vapor_air;
        if (vapor_sfc_raw > zero) {
            vapor_sfc = vapor_sfc_raw;
        } else {
            vapor_sfc = vapor_air_raw;
        }
        vapor_air = vapor_air_raw;

        amrex::Real virt_pot_sfc = temp_surf_arr(i,j,k) * (one + virtual_temp_coef*vapor_sfc);
        amrex::Real virt_pot_air =     temp_mean_arr(i,j,k) * (one + virtual_temp_coef*vapor_air);

        if (dir == 2 && !at_low_face) {
            virt_pot_air = virt_pot_sfc;
            virt_pot_sfc = temp_mean_arr(i,j,k) * (one + virtual_temp_coef*vapor_air);
            t_bar_val = temp_surf;
            temp_surf = temp_mean_arr(i,j,k);
            vapor_air = vapor_sfc;
            vapor_sfc = vapor_air_raw;
        }

        if (conv_vel_arr) {
            mom_psi = stab_fns.calc_mom_psi_alt(zeta);
            heat_psi = stab_fns.calc_heat_psi_alt(zeta);
            amrex::Real ustar = surf_params.kappa * umm / similarity_bracket(C, mom_psi);
            amrex::Real temp_star = surf_params.kappa * (temp_mean_arr(i,j,k) - temp_surf_arr(i,j,k)) / similarity_bracket(C, heat_psi);
            amrex::Real vapor_flux_mo = (vapor_flux_fixed) ? surf_params.boundary_moist_flux :
                                 -ustar * surf_params.kappa * (vapor_air - vapor_sfc) / similarity_bracket(C, heat_psi);
            amrex::Real temp_flux_sum = -ustar*temp_star*(one + virtual_temp_coef*vapor_mean_arr(i,j,k)) + virtual_temp_coef*temp_mean_arr(i,j,k)*vapor_flux_mo;
            conv_vel_arr(i,j,k) = calc_conv_vel(temp_flux_sum, pbl_height_arr(i,j,k), virt_temp_arr(i,j,k));
            amrex::Real conv_vel = surf_params.convective_gust_coef * conv_vel_arr(i,j,k);
            umm = std::sqrt(speed_mean_arr(i,j,k)*speed_mean_arr(i,j,k) + conv_vel*conv_vel);
            umm = std::max(umm, MIN_SPEED);
        }

        Rib = ( (surf_params.gravity * ref_height) / t_bar_val ) *
              ( (virt_pot_air - virt_pot_sfc) / (umm * umm) );
        Rib = std::min(std::max(Rib,-amrex::Real(4.0)),amrex::Real(4.0));

        const amrex::Real zeta_seed = zeta;
        int iter = 0;
        do {
            zeta_prev = zeta;

            mom_psi = stab_fns.calc_mom_psi_alt(zeta_prev);
            heat_psi = stab_fns.calc_heat_psi_alt(zeta_prev);

            mom_bracket = similarity_bracket(C, mom_psi);
            heat_bracket = similarity_bracket(C, heat_psi);

            zeta = (one - alpha) * zeta_prev + alpha * Rib * mom_bracket * mom_bracket / heat_bracket;

            ++iter;
        } while ( (std::abs(zeta - zeta_prev) > tol) && (iter <= max_iters) );
        if (iter > max_iters ||
            !similarity_rib_zeta_is_root(stab_fns, C, Rib, zeta, amrex::Real(10.0) * tol)) {
            zeta   = similarity_rib_zeta_bracketed(stab_fns, C, Rib, zeta_seed, tol);
            mom_bracket = similarity_bracket(C, stab_fns.calc_mom_psi_alt(zeta));
            heat_bracket = similarity_bracket(C, stab_fns.calc_heat_psi_alt(zeta));
        }

        obukhov_mo_len_arr(i,j,k)   = ref_height / zeta;
        sfc_ustar_view(i,j,k) = surf_params.kappa * umm / mom_bracket;
        temp_star_arr(i,j,k) = surf_params.kappa * (t_bar_val - temp_surf) / heat_bracket;
        if (vapor_flux_fixed) {
            vapor_surf_arr(i,j,k) = surf_params.boundary_moist_flux * heat_bracket /
                                (sfc_ustar_view(i,j,k) * surf_params.kappa) + vapor_air_raw;
            moist_star_arr(i,j,k) = -surf_params.boundary_moist_flux / sfc_ustar_view(i,j,k);
        } else {
            const amrex::Real vapor_delta = (dir == 2 && !at_low_face)
                ? (vapor_sfc_raw - vapor_air_raw)
                : (vapor_air_raw - vapor_sfc_raw);
            moist_star_arr(i,j,k) = surf_params.kappa * vapor_delta / heat_bracket;
        }
    }

    void set_stab_fns (const stability_funcs& sf) { stab_fns = sf; }

private:
    surface_sim_data surf_params;
    bool vapor_flux_fixed{false};
    stability_funcs stab_fns;
    int dir;
    bool at_low_face = true;

    const amrex::Real tol   = amrex::Real(1.0e-3);
    const amrex::Real alpha = half_value;
    const amrex::Real MIN_SPEED = similarity_min_speed;
};


struct ustar_scaled_rough_temp
{
    ustar_scaled_rough_temp (amrex::Real temp_flux,
                           amrex::Real vapor_flux,
                           amrex::Real ustar_scale_coeff,
                           bool use_viscous_term,
                           bool cons_vapor_flux)
    {
        surf_params.boundary_temp_flux  = temp_flux;
        surf_params.boundary_moist_flux = vapor_flux;
        surf_params.charnock_coef_a = ustar_scale_coeff;
        surf_params.viscous_correction  = use_viscous_term;
        vapor_flux_fixed  = cons_vapor_flux;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    void
    solve_flux_iteratively (const int& i,
                  const int& j,
                  const int& k,
                  const int& max_iters,
                  const amrex::Array4<const amrex::Real>& ref_dist_arr,
                  const amrex::Array4<amrex::Real>& rough_arr,
                  const amrex::Array4<const amrex::Real>& speed_mean_arr,
                  const amrex::Array4<const amrex::Real>& temp_mean_arr,
                  const amrex::Array4<const amrex::Real>& virt_temp_arr,
                  const amrex::Array4<const amrex::Real>& vapor_mean_arr,
                  const amrex::Array4<amrex::Real>& sfc_ustar_view,
                  const amrex::Array4<amrex::Real>& conv_vel_arr,
                  const amrex::Array4<amrex::Real>& temp_star_arr,
                  const amrex::Array4<amrex::Real>& moist_star_arr,
                  const amrex::Array4<amrex::Real>& temp_surf_arr,
                  const amrex::Array4<amrex::Real>& vapor_surf_arr,
                  const amrex::Array4<amrex::Real>& obukhov_mo_len_arr,
                  const amrex::Array4<amrex::Real>& pbl_height_arr,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>&  ) const
    {
        amrex::Real Rib      = zero;
        amrex::Real zeta     = zero;
        amrex::Real zeta_prev = zero;
        amrex::Real mom_psi    = zero;
        amrex::Real heat_psi    = zero;
        amrex::Real mom_bracket   = zero;
        amrex::Real heat_bracket   = zero;
        amrex::Real z0       = rough_arr(i,j,k);
        amrex::Real rough_prev   = z0;
        amrex::Real ustar    = zero;
        amrex::Real ref_height     = ref_dist_arr(i,j,k);
        amrex::Real umm      = std::max(speed_mean_arr(i,j,k), MIN_SPEED);
        amrex::Real C        = std::log(ref_height / z0);

        if (sfc_ustar_view(i,j,k) == sentinel_large_value) {
            obukhov_mo_len_arr(i,j,k) = amrex::Real(1.0e3);
        }
        zeta  = ref_height / obukhov_mo_len_arr(i,j,k);

        amrex::Real vapor_sfc, vapor_air;
        if (vapor_surf_arr(i,j,k) > zero) {
            vapor_sfc = vapor_surf_arr(i,j,k);
        } else {
            vapor_sfc = vapor_mean_arr(i,j,k);
        }
        vapor_air = vapor_mean_arr(i,j,k);

        if (conv_vel_arr) {
            mom_psi = stab_fns.calc_mom_psi_alt(zeta);
            heat_psi = stab_fns.calc_heat_psi_alt(zeta);
                        ustar = surf_params.kappa * umm / similarity_bracket(C, mom_psi);
            amrex::Real temp_star = surf_params.kappa * (temp_mean_arr(i,j,k) - temp_surf_arr(i,j,k)) / similarity_bracket(C, heat_psi);
            amrex::Real vapor_flux_mo = (vapor_flux_fixed) ? surf_params.boundary_moist_flux :
                                 -ustar * surf_params.kappa * (vapor_air - vapor_sfc) / similarity_bracket(C, heat_psi);
            amrex::Real temp_flux_sum = -ustar*temp_star*(one + virtual_temp_coef*vapor_mean_arr(i,j,k)) + virtual_temp_coef*temp_mean_arr(i,j,k)*vapor_flux_mo;
            conv_vel_arr(i,j,k) = calc_conv_vel(temp_flux_sum, pbl_height_arr(i,j,k), virt_temp_arr(i,j,k));
            amrex::Real conv_vel = surf_params.convective_gust_coef * conv_vel_arr(i,j,k);
            umm = std::sqrt(speed_mean_arr(i,j,k)*speed_mean_arr(i,j,k) + conv_vel*conv_vel);
            umm = std::max(umm, MIN_SPEED);
        }

        amrex::Real virt_pot_sfc = temp_surf_arr(i,j,k) * (one + virtual_temp_coef*vapor_sfc);
        amrex::Real virt_pot_air =     temp_mean_arr(i,j,k) * (one + virtual_temp_coef*vapor_air);
        Rib = ( (surf_params.gravity * ref_height) / temp_mean_arr(i,j,k) ) *
              ( (virt_pot_air - virt_pot_sfc) / (umm * umm) );
        Rib = std::min(std::max(Rib,-amrex::Real(4.0)),amrex::Real(4.0));

        int iter = 0;
        do {
            zeta_prev = zeta;

            mom_psi = stab_fns.calc_mom_psi_alt(zeta_prev);
            heat_psi = stab_fns.calc_heat_psi_alt(zeta_prev);

            int rough_iter = 0;
            do {
                rough_prev = z0;

                C      = std::log(ref_height / rough_prev);
                mom_bracket = similarity_bracket(C, mom_psi);
                ustar  = surf_params.kappa * umm / mom_bracket;
                if (surf_params.charnock_coef_a > 0) {
                    z0 = ustar_scaled_roughness(ustar, surf_params.charnock_coef_a,
                                            air_nu_from_temp(temp_mean_arr(i,j,k)), surf_params.viscous_correction);
                } else {
                    z0 = wind_dependent_sea_roughness(ref_height, umm, ustar,
                                          air_nu_from_temp(temp_mean_arr(i,j,k)), surf_params.viscous_correction);
                }

                ++rough_iter;
            } while ( (std::abs(z0 - rough_prev) > rough_tol) && (rough_iter <= max_iters) );
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::abs(z0 - rough_prev) <= rough_tol,
                                             "Maximum number of SIMILARITY rough_len iterations reached.");
            C = std::log(ref_height / z0);

            mom_bracket = similarity_bracket(C, mom_psi);
            heat_bracket = similarity_bracket(C, heat_psi);

            zeta = (amrex::Real(1.0) - alpha) * zeta_prev + alpha * Rib * mom_bracket * mom_bracket / heat_bracket;

            ++iter;
        } while ( (std::abs(zeta - zeta_prev) > tol) && (iter <= max_iters) );
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::abs(zeta - zeta_prev) <= tol,
                                         "Maximum number of SIMILARITY iterations reached.");

        rough_arr(i,j,k)     = z0;
        obukhov_mo_len_arr(i,j,k)   = ref_height / zeta;
        sfc_ustar_view(i,j,k) = surf_params.kappa * umm / mom_bracket;
        temp_star_arr(i,j,k) = surf_params.kappa * (temp_mean_arr(i,j,k) - temp_surf_arr(i,j,k)) / heat_bracket;
        if (vapor_flux_fixed) {
            vapor_surf_arr(i,j,k) = surf_params.boundary_moist_flux * heat_bracket /
                                (sfc_ustar_view(i,j,k) * surf_params.kappa) + vapor_mean_arr(i,j,k);
            moist_star_arr(i,j,k) = -surf_params.boundary_moist_flux / sfc_ustar_view(i,j,k);
        } else {
            moist_star_arr(i,j,k) = surf_params.kappa * (vapor_mean_arr(i,j,k) - vapor_surf_arr(i,j,k)) / heat_bracket;
        }
    }

    void set_stab_fns (const stability_funcs& sf) { stab_fns = sf; }

private:
    surface_sim_data surf_params;
    bool vapor_flux_fixed;
    stability_funcs stab_fns;
    const amrex::Real tol   = amrex::Real(1.0e-3);
#ifdef AMREX_USE_FLOAT
    const amrex::Real rough_tol = amrex::Real(1.0e-6);
#else
    const amrex::Real rough_tol = amrex::Real(1.0e-10);
#endif
    const amrex::Real alpha = half_value;
    const amrex::Real MIN_SPEED = similarity_min_speed;
};


struct depth_scaled_rough_temp
{
    depth_scaled_rough_temp (amrex::Real temp_flux,
                               amrex::Real vapor_flux,
                               amrex::Real depth,
                               bool use_viscous_term,
                               bool cons_vapor_flux)
    {
        surf_params.boundary_temp_flux  = temp_flux;
        surf_params.boundary_moist_flux = vapor_flux;
        surf_params.charnock_depth = depth;
        surf_params.viscous_correction  = use_viscous_term;
        surf_params.charnock_coef_b = surf_params.charnock_coef_b1 * std::log(surf_params.charnock_coef_b2 / surf_params.charnock_depth);
        vapor_flux_fixed  = cons_vapor_flux;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    void
    solve_flux_iteratively (const int& i,
                  const int& j,
                  const int& k,
                  const int& max_iters,
                  const amrex::Array4<const amrex::Real>& ref_dist_arr,
                  const amrex::Array4<amrex::Real>& rough_arr,
                  const amrex::Array4<const amrex::Real>& speed_mean_arr,
                  const amrex::Array4<const amrex::Real>& temp_mean_arr,
                  const amrex::Array4<const amrex::Real>& virt_temp_arr,
                  const amrex::Array4<const amrex::Real>& vapor_mean_arr,
                  const amrex::Array4<amrex::Real>& sfc_ustar_view,
                  const amrex::Array4<amrex::Real>& conv_vel_arr,
                  const amrex::Array4<amrex::Real>& temp_star_arr,
                  const amrex::Array4<amrex::Real>& moist_star_arr,
                  const amrex::Array4<amrex::Real>& temp_surf_arr,
                  const amrex::Array4<amrex::Real>& vapor_surf_arr,
                  const amrex::Array4<amrex::Real>& obukhov_mo_len_arr,
                  const amrex::Array4<amrex::Real>& pbl_height_arr,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>&  ) const
    {
        amrex::Real Rib      = zero;
        amrex::Real zeta     = zero;
        amrex::Real zeta_prev = zero;
        amrex::Real mom_psi    = zero;
        amrex::Real heat_psi    = zero;
        amrex::Real mom_bracket   = zero;
        amrex::Real heat_bracket   = zero;
        amrex::Real z0       = rough_arr(i,j,k);
        amrex::Real rough_prev   = z0;
        amrex::Real ustar    = zero;
        amrex::Real ref_height     = ref_dist_arr(i,j,k);
        amrex::Real umm      = std::max(speed_mean_arr(i,j,k), MIN_SPEED);
        amrex::Real C        = std::log(ref_height / z0);

        if (sfc_ustar_view(i,j,k) == sentinel_large_value) {
            obukhov_mo_len_arr(i,j,k) = amrex::Real(1000);
        }
        zeta  = ref_height / obukhov_mo_len_arr(i,j,k);

        amrex::Real vapor_sfc, vapor_air;
        if (vapor_surf_arr(i,j,k) > zero) {
            vapor_sfc = vapor_surf_arr(i,j,k);
        } else {
            vapor_sfc = vapor_mean_arr(i,j,k);
        }
        vapor_air = vapor_mean_arr(i,j,k);

        if (conv_vel_arr) {
            mom_psi = stab_fns.calc_mom_psi_alt(zeta);
            heat_psi = stab_fns.calc_heat_psi_alt(zeta);
                        ustar = surf_params.kappa * umm / similarity_bracket(C, mom_psi);
            amrex::Real temp_star = surf_params.kappa * (temp_mean_arr(i,j,k) - temp_surf_arr(i,j,k)) / similarity_bracket(C, heat_psi);
            amrex::Real vapor_flux_mo = (vapor_flux_fixed) ? surf_params.boundary_moist_flux :
                                 -ustar * surf_params.kappa * (vapor_air - vapor_sfc) / similarity_bracket(C, heat_psi);
            amrex::Real temp_flux_sum = -ustar*temp_star*(one + virtual_temp_coef*vapor_mean_arr(i,j,k)) + virtual_temp_coef*temp_mean_arr(i,j,k)*vapor_flux_mo;
            conv_vel_arr(i,j,k) = calc_conv_vel(temp_flux_sum, pbl_height_arr(i,j,k), virt_temp_arr(i,j,k));
            amrex::Real conv_vel = surf_params.convective_gust_coef * conv_vel_arr(i,j,k);
            umm = std::sqrt(speed_mean_arr(i,j,k)*speed_mean_arr(i,j,k) + conv_vel*conv_vel);
            umm = std::max(umm, MIN_SPEED);
        }

        amrex::Real virt_pot_sfc = temp_surf_arr(i,j,k) * (one + virtual_temp_coef*vapor_sfc);
        amrex::Real virt_pot_air =     temp_mean_arr(i,j,k) * (one + virtual_temp_coef*vapor_air);
        Rib = ( (surf_params.gravity * ref_height) / temp_mean_arr(i,j,k) ) *
              ( (virt_pot_air - virt_pot_sfc) / (umm * umm) );
        Rib = std::min(std::max(Rib,-amrex::Real(4.0)),amrex::Real(4.0));

        int iter = 0;
        do {
            zeta_prev = zeta;

            mom_psi = stab_fns.calc_mom_psi_alt(zeta_prev);
            heat_psi = stab_fns.calc_heat_psi_alt(zeta_prev);

            int rough_iter = 0;
            do {
                rough_prev = z0;

                C      = std::log(ref_height / rough_prev);
                mom_bracket = similarity_bracket(C, mom_psi);
                ustar  = surf_params.kappa * umm / mom_bracket;
                z0     = depth_scaled_roughness(ustar, surf_params.charnock_coef_b);

                ++rough_iter;
            } while ( (std::abs(z0 - rough_prev) > rough_tol) && (rough_iter <= max_iters) );
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::abs(z0 - rough_prev) <= rough_tol,
                                             "Maximum number of SIMILARITY rough_len iterations reached.");
            C = std::log(ref_height / z0);

            mom_bracket = similarity_bracket(C, mom_psi);
            heat_bracket = similarity_bracket(C, heat_psi);

            zeta = (amrex::Real(1.0) - alpha) * zeta_prev + alpha * Rib * mom_bracket * mom_bracket / heat_bracket;

            ++iter;
        } while ( (std::abs(zeta - zeta_prev) > tol) && (iter <= max_iters) );
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::abs(zeta - zeta_prev) <= tol,
                                         "Maximum number of SIMILARITY iterations reached.");

        rough_arr(i,j,k)     = z0;
        obukhov_mo_len_arr(i,j,k)   = ref_height / zeta;
        sfc_ustar_view(i,j,k) = surf_params.kappa * umm / mom_bracket;
        temp_star_arr(i,j,k) = surf_params.kappa * (temp_mean_arr(i,j,k) - temp_surf_arr(i,j,k)) / heat_bracket;
        if (vapor_flux_fixed) {
            vapor_surf_arr(i,j,k) = surf_params.boundary_moist_flux * heat_bracket /
                                (sfc_ustar_view(i,j,k) * surf_params.kappa) + vapor_mean_arr(i,j,k);
            moist_star_arr(i,j,k) = -surf_params.boundary_moist_flux / sfc_ustar_view(i,j,k);
        } else {
            moist_star_arr(i,j,k) = surf_params.kappa * (vapor_mean_arr(i,j,k) - vapor_surf_arr(i,j,k)) / heat_bracket;
        }
    }

    void set_stab_fns (const stability_funcs& sf) { stab_fns = sf; }

private:
    surface_sim_data surf_params;
    bool vapor_flux_fixed;
    stability_funcs stab_fns;
    const amrex::Real tol   = amrex::Real(1.0e-3);
#ifdef AMREX_USE_FLOAT
    const amrex::Real rough_tol = amrex::Real(1.0e-6);
#else
    const amrex::Real rough_tol = amrex::Real(1.0e-10);
#endif
    const amrex::Real alpha = half_value;
    const amrex::Real MIN_SPEED = similarity_min_speed;
};


struct viscous_ustar_rough_temp
{
    viscous_ustar_rough_temp (amrex::Real temp_flux,
                          amrex::Real vapor_flux,
                          bool use_viscous_term,
                          bool cons_vapor_flux)
    {
        surf_params.boundary_temp_flux  = temp_flux;
        surf_params.boundary_moist_flux = vapor_flux;
        surf_params.viscous_correction = use_viscous_term;
        vapor_flux_fixed = cons_vapor_flux;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    void
    solve_flux_iteratively (const int& i,
                  const int& j,
                  const int& k,
                  const int& max_iters,
                  const amrex::Array4<const amrex::Real>& ref_dist_arr,
                  const amrex::Array4<amrex::Real>& rough_arr,
                  const amrex::Array4<const amrex::Real>& speed_mean_arr,
                  const amrex::Array4<const amrex::Real>& temp_mean_arr,
                  const amrex::Array4<const amrex::Real>& virt_temp_arr,
                  const amrex::Array4<const amrex::Real>& vapor_mean_arr,
                  const amrex::Array4<amrex::Real>& sfc_ustar_view,
                  const amrex::Array4<amrex::Real>& conv_vel_arr,
                  const amrex::Array4<amrex::Real>& temp_star_arr,
                  const amrex::Array4<amrex::Real>& moist_star_arr,
                  const amrex::Array4<amrex::Real>& temp_surf_arr,
                  const amrex::Array4<amrex::Real>& vapor_surf_arr,
                  const amrex::Array4<amrex::Real>& obukhov_mo_len_arr,
                  const amrex::Array4<amrex::Real>& pbl_height_arr,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>&  ,
                  const amrex::Array4<amrex::Real>&  ) const
    {
        amrex::Real Rib      = zero;
        amrex::Real zeta     = zero;
        amrex::Real zeta_prev = zero;
        amrex::Real mom_psi    = zero;
        amrex::Real heat_psi    = zero;
        amrex::Real mom_bracket   = zero;
        amrex::Real heat_bracket   = zero;
        amrex::Real z0       = rough_arr(i,j,k);
        amrex::Real rough_prev   = z0;
        amrex::Real ustar    = zero;
        amrex::Real ref_height     = ref_dist_arr(i,j,k);
        amrex::Real umm      = std::max(speed_mean_arr(i,j,k), MIN_SPEED);
        amrex::Real C        = std::log(ref_height / z0);

        if (sfc_ustar_view(i,j,k) == sentinel_large_value) {
            obukhov_mo_len_arr(i,j,k) = amrex::Real(1.0e3);
        }
        zeta  = ref_height / obukhov_mo_len_arr(i,j,k);

        amrex::Real vapor_sfc, vapor_air;
        if (vapor_surf_arr(i,j,k) > zero) {
            vapor_sfc = vapor_surf_arr(i,j,k);
        } else {
            vapor_sfc = vapor_mean_arr(i,j,k);
        }
        vapor_air = vapor_mean_arr(i,j,k);

        if (conv_vel_arr) {
            mom_psi = stab_fns.calc_mom_psi_alt(zeta);
            heat_psi = stab_fns.calc_heat_psi_alt(zeta);
                        ustar = surf_params.kappa * umm / similarity_bracket(C, mom_psi);
            amrex::Real temp_star = surf_params.kappa * (temp_mean_arr(i,j,k) - temp_surf_arr(i,j,k)) / similarity_bracket(C, heat_psi);
            amrex::Real vapor_flux_mo = (vapor_flux_fixed) ? surf_params.boundary_moist_flux :
                                 -ustar * surf_params.kappa * (vapor_air - vapor_sfc) / similarity_bracket(C, heat_psi);
            amrex::Real temp_flux_sum = -ustar*temp_star*(one + virtual_temp_coef*vapor_mean_arr(i,j,k)) + virtual_temp_coef*temp_mean_arr(i,j,k)*vapor_flux_mo;
            conv_vel_arr(i,j,k) = calc_conv_vel(temp_flux_sum, pbl_height_arr(i,j,k), virt_temp_arr(i,j,k));
            amrex::Real conv_vel = surf_params.convective_gust_coef * conv_vel_arr(i,j,k);
            umm = std::sqrt(speed_mean_arr(i,j,k)*speed_mean_arr(i,j,k) + conv_vel*conv_vel);
            umm = std::max(umm, MIN_SPEED);
        }

        amrex::Real virt_pot_sfc = temp_surf_arr(i,j,k) * (one + virtual_temp_coef*vapor_sfc);
        amrex::Real virt_pot_air =     temp_mean_arr(i,j,k) * (one + virtual_temp_coef*vapor_air);
        Rib = ( (surf_params.gravity * ref_height) / temp_mean_arr(i,j,k) ) *
              ( (virt_pot_air - virt_pot_sfc) / (umm * umm) );
        Rib = std::min(std::max(Rib,-amrex::Real(4.0)),amrex::Real(4.0));

        int iter = 0;
        do {
            zeta_prev = zeta;

            mom_psi = stab_fns.calc_mom_psi_alt(zeta_prev);
            heat_psi = stab_fns.calc_heat_psi_alt(zeta_prev);

            int rough_iter = 0;
            do {
                rough_prev = z0;

                C      = std::log(ref_height / rough_prev);
                mom_bracket = similarity_bracket(C, mom_psi);
                ustar  = surf_params.kappa * umm / mom_bracket;
                z0     = viscous_ustar_roughness(ustar, air_nu_from_temp(temp_mean_arr(i,j,k)), surf_params.viscous_correction);

                ++rough_iter;
            } while ( (std::abs(z0 - rough_prev) > rough_tol) && (rough_iter <= max_iters) );
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::abs(z0 - rough_prev) <= rough_tol,
                                             "Maximum number of SIMILARITY rough_len iterations reached.");
            C = std::log(ref_height / z0);

            mom_bracket = similarity_bracket(C, mom_psi);
            heat_bracket = similarity_bracket(C, heat_psi);

            zeta = (amrex::Real(1.0) - alpha) * zeta_prev + alpha * Rib * mom_bracket * mom_bracket / heat_bracket;

            ++iter;
        } while ( (std::abs(zeta - zeta_prev) > tol) && (iter <= max_iters) );
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::abs(zeta - zeta_prev) <= tol,
                                         "Maximum number of SIMILARITY iterations reached.");

        rough_arr(i,j,k)     = z0;
        obukhov_mo_len_arr(i,j,k)   = ref_height / zeta;
        sfc_ustar_view(i,j,k) = surf_params.kappa * umm / mom_bracket;
        temp_star_arr(i,j,k) = surf_params.kappa * (temp_mean_arr(i,j,k) - temp_surf_arr(i,j,k)) / heat_bracket;
        if (vapor_flux_fixed) {
            vapor_surf_arr(i,j,k) = surf_params.boundary_moist_flux * heat_bracket /
                                (sfc_ustar_view(i,j,k) * surf_params.kappa) + vapor_mean_arr(i,j,k);
            moist_star_arr(i,j,k) = -surf_params.boundary_moist_flux / sfc_ustar_view(i,j,k);
        } else {
            moist_star_arr(i,j,k) = surf_params.kappa * (vapor_mean_arr(i,j,k) - vapor_surf_arr(i,j,k)) / heat_bracket;
        }
    }

    void set_stab_fns (const stability_funcs& sf) { stab_fns = sf; }

private:
    surface_sim_data surf_params;
    bool vapor_flux_fixed;
    stability_funcs stab_fns;
    const amrex::Real tol   = amrex::Real(1.0e-3);
#ifdef AMREX_USE_FLOAT
    const amrex::Real rough_tol = amrex::Real(1.0e-6);
#else
    const amrex::Real rough_tol = amrex::Real(1.0e-10);
#endif
    const amrex::Real alpha = half_value;
    const amrex::Real MIN_SPEED = similarity_min_speed;
};


struct wave_field_rough_temp
{
    wave_field_rough_temp (amrex::Real temp_flux,
                               amrex::Real vapor_flux,
                               bool use_viscous_term,
                               bool cons_vapor_flux)
    {
        surf_params.boundary_temp_flux  = temp_flux;
        surf_params.boundary_moist_flux = vapor_flux;
        surf_params.viscous_correction = use_viscous_term;
        vapor_flux_fixed = cons_vapor_flux;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    void
    solve_flux_iteratively (const int& i,
                  const int& j,
                  const int& k,
                  const int& max_iters,
                  const amrex::Array4<const amrex::Real>& ref_dist_arr,
                  const amrex::Array4<amrex::Real>& rough_arr,
                  const amrex::Array4<const amrex::Real>& speed_mean_arr,
                  const amrex::Array4<const amrex::Real>& temp_mean_arr,
                  const amrex::Array4<const amrex::Real>& virt_temp_arr,
                  const amrex::Array4<const amrex::Real>& vapor_mean_arr,
                  const amrex::Array4<amrex::Real>& sfc_ustar_view,
                  const amrex::Array4<amrex::Real>& conv_vel_arr,
                  const amrex::Array4<amrex::Real>& temp_star_arr,
                  const amrex::Array4<amrex::Real>& moist_star_arr,
                  const amrex::Array4<amrex::Real>& temp_surf_arr,
                  const amrex::Array4<amrex::Real>& vapor_surf_arr,
                  const amrex::Array4<amrex::Real>& obukhov_mo_len_arr,
                  const amrex::Array4<amrex::Real>& pbl_height_arr,
                  const amrex::Array4<amrex::Real>& wave_height_arr,
                  const amrex::Array4<amrex::Real>& wave_length_arr,
                  const amrex::Array4<amrex::Real>&  ) const
    {
        amrex::Real Rib      = zero;
        amrex::Real zeta     = zero;
        amrex::Real zeta_prev = zero;
        amrex::Real mom_psi    = zero;
        amrex::Real heat_psi    = zero;
        amrex::Real mom_bracket   = zero;
        amrex::Real heat_bracket   = zero;
        amrex::Real z0       = rough_arr(i,j,k);
        amrex::Real rough_prev   = z0;
        amrex::Real ustar    = zero;
        amrex::Real ref_height     = ref_dist_arr(i,j,k);
        amrex::Real umm      = std::max(speed_mean_arr(i,j,k), MIN_SPEED);
        amrex::Real C        = std::log(ref_height / z0);

        if (sfc_ustar_view(i,j,k) == sentinel_large_value) {
            obukhov_mo_len_arr(i,j,k) = amrex::Real(1.0e3);
        }
        zeta  = ref_height / obukhov_mo_len_arr(i,j,k);

        amrex::Real vapor_sfc, vapor_air;
        if (vapor_surf_arr(i,j,k) > zero) {
            vapor_sfc = vapor_surf_arr(i,j,k);
        } else {
            vapor_sfc = vapor_mean_arr(i,j,k);
        }
        vapor_air = vapor_mean_arr(i,j,k);

        if (conv_vel_arr) {
            mom_psi = stab_fns.calc_mom_psi_alt(zeta);
            heat_psi = stab_fns.calc_heat_psi_alt(zeta);
            ustar = surf_params.kappa * umm / similarity_bracket(C, mom_psi);
            amrex::Real temp_star = surf_params.kappa * (temp_mean_arr(i,j,k) - temp_surf_arr(i,j,k)) / similarity_bracket(C, heat_psi);
            amrex::Real vapor_flux_mo = (vapor_flux_fixed) ? surf_params.boundary_moist_flux :
                                 -ustar * surf_params.kappa * (vapor_air - vapor_sfc) / similarity_bracket(C, heat_psi);
            amrex::Real temp_flux_sum = -ustar*temp_star*(one + virtual_temp_coef*vapor_mean_arr(i,j,k)) + virtual_temp_coef*temp_mean_arr(i,j,k)*vapor_flux_mo;
            conv_vel_arr(i,j,k) = calc_conv_vel(temp_flux_sum, pbl_height_arr(i,j,k), virt_temp_arr(i,j,k));
            amrex::Real conv_vel = surf_params.convective_gust_coef * conv_vel_arr(i,j,k);
            umm = std::sqrt(speed_mean_arr(i,j,k)*speed_mean_arr(i,j,k) + conv_vel*conv_vel);
            umm = std::max(umm, MIN_SPEED);
        }

        amrex::Real virt_pot_sfc = temp_surf_arr(i,j,k) * (one + virtual_temp_coef*vapor_sfc);
        amrex::Real virt_pot_air =     temp_mean_arr(i,j,k) * (one + virtual_temp_coef*vapor_air);
        Rib = ( (surf_params.gravity * ref_height) / temp_mean_arr(i,j,k) ) *
              ( (virt_pot_air - virt_pot_sfc) / (umm * umm) );
        Rib = std::min(std::max(Rib,-amrex::Real(4.0)),amrex::Real(4.0));

        int iter = 0;
        do {
            zeta_prev = zeta;

            mom_psi = stab_fns.calc_mom_psi_alt(zeta_prev);
            heat_psi = stab_fns.calc_heat_psi_alt(zeta_prev);

            int rough_iter = 0;
            do {
                rough_prev = z0;

                C      = std::log(ref_height / rough_prev);
                mom_bracket = similarity_bracket(C, mom_psi);
                ustar  = surf_params.kappa * umm / mom_bracket;
                z0     = wave_field_roughness(wave_height_arr(i,j,k), wave_length_arr(i,j,k), eps, ustar,
                                               air_nu_from_temp(temp_mean_arr(i,j,k)), surf_params.viscous_correction);

                ++rough_iter;
            } while ( (std::abs(z0 - rough_prev) > rough_tol) && (rough_iter <= max_iters) );
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::abs(z0 - rough_prev) <= rough_tol,
                                             "Maximum number of SIMILARITY rough_len iterations reached.");
            C = std::log(ref_height / z0);

            mom_bracket = similarity_bracket(C, mom_psi);
            heat_bracket = similarity_bracket(C, heat_psi);

            zeta = (amrex::Real(1.0) - alpha) * zeta_prev + alpha * Rib * mom_bracket * mom_bracket / heat_bracket;

            ++iter;
        } while ( (std::abs(zeta - zeta_prev) > tol) && (iter <= max_iters) );
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::abs(zeta - zeta_prev) <= tol,
                                         "Maximum number of SIMILARITY iterations reached.");

        rough_arr(i,j,k)     = z0;
        obukhov_mo_len_arr(i,j,k)   = ref_height / zeta;
        sfc_ustar_view(i,j,k) = surf_params.kappa * umm / mom_bracket;
        temp_star_arr(i,j,k) = surf_params.kappa * (temp_mean_arr(i,j,k) - temp_surf_arr(i,j,k)) / heat_bracket;
        if (vapor_flux_fixed) {
            vapor_surf_arr(i,j,k) = surf_params.boundary_moist_flux * heat_bracket /
                                (sfc_ustar_view(i,j,k) * surf_params.kappa) + vapor_mean_arr(i,j,k);
            moist_star_arr(i,j,k) = -surf_params.boundary_moist_flux / sfc_ustar_view(i,j,k);
        } else {
            moist_star_arr(i,j,k) = surf_params.kappa * (vapor_mean_arr(i,j,k) - vapor_surf_arr(i,j,k)) / heat_bracket;
        }
    }

    void set_stab_fns (const stability_funcs& sf) { stab_fns = sf; }

private:
    surface_sim_data surf_params;
    bool vapor_flux_fixed;
    stability_funcs stab_fns;
    const amrex::Real tol   = amrex::Real(1.0e-3);
#ifdef AMREX_USE_FLOAT
    const amrex::Real rough_tol = amrex::Real(1.0e-6);
    const amrex::Real eps   = amrex::Real(1e-8);
#else
    const amrex::Real rough_tol = amrex::Real(1.0e-10);
    const amrex::Real eps   = amrex::Real(1e-15);
#endif
    const amrex::Real alpha = half_value;
    const amrex::Real MIN_SPEED = similarity_min_speed;
};


struct min_wind_flux
{
    min_wind_flux (const amrex::Real min_speed = 0.1,
                const bool at_lower_boundary = true,
                const int zlo = 0,
                const int zhi = 0) {
        MIN_SPEED = min_speed;
        at_low_face = at_lower_boundary;
        lower_z = zlo;
        upper_z = zhi;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    compute_vapor_flux (const int& i,
                    const int& j,
                    const int& k,
                    const int& dir,
                    const amrex::Array4<const amrex::Real>& cell_state_arr,
                    const amrex::Array4<const amrex::Real>& wind_x_arr,
                    const amrex::Array4<const amrex::Real>& wind_y_arr,
                    const amrex::Array4<const amrex::Real>& wind_z_arr,
                    const amrex::Array4<const amrex::Real>& speed_mean_arr,
                    const amrex::Array4<const amrex::Real>& vapor_mean_arr,
                    const amrex::Array4<const amrex::Real>& sfc_ustar_view,
                    const amrex::Array4<const amrex::Real>& moist_star_arr,
                    const amrex::Array4<const amrex::Real>& vapor_surf_arr) const
    {
        amrex::Real rho   = cell_state_arr(i,j,k,ConsDensity_comp);
        amrex::Real qv    = cell_state_arr(i,j,k,RhoMoist1_comp) / rho;

        amrex::Real velx, vely;
        if (dir == 0) {
            velx  = half_value * ( wind_y_arr(i,j,k) + wind_y_arr(i  ,j+1,k) );
            vely  = half_value * ( wind_z_arr(i,j,k) + wind_z_arr(i  ,j  ,k+1) );
        } else if (dir == 1) {
            velx  = half_value * ( wind_x_arr(i,j,k) + wind_x_arr(i+1,j  ,k) );
            vely  = half_value * ( wind_z_arr(i,j,k) + wind_z_arr(i  ,j  ,k+1) );
        } else {
            velx = half_value * ( wind_x_arr(i,j,k) + wind_x_arr(i+1,j  ,k) );
            vely = half_value * ( wind_y_arr(i,j,k) + wind_y_arr(i  ,j+1,k) );
        }

        amrex::Real vap_mean_val  = vapor_mean_arr(i,j,k);
        amrex::Real ustar    = sfc_ustar_view(i,j,k);
        amrex::Real moist_star    = moist_star_arr(i,j,k);
        amrex::Real vapor_surface  = vapor_surf_arr(i,j,k);
        amrex::Real mean_speed = speed_mean_arr(i,j,k);
        mean_speed = std::max(mean_speed, MIN_SPEED);
        if (dir == 2 && !at_low_face) {
            vap_mean_val = vapor_surface;
            vapor_surface = vapor_mean_arr(i, j, k);
        }

        amrex::Real wsp     = std::sqrt(velx*velx+vely*vely);
        amrex::Real mean_diff_term    = wsp * (vap_mean_val-vapor_surface);
        amrex::Real dev_term    = mean_speed * (qv-vapor_mean_arr(i,j,k));

        amrex::Real computed_flux  = (std::abs(moist_star) > eps) ?
                              -rho*moist_star*ustar*(mean_diff_term+dev_term)/((vap_mean_val-vapor_surface)*mean_speed) : zero;

        return computed_flux;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    compute_temp_flux (const int& i,
                    const int& j,
                    const int& k,
                    const int& dir,
                    const amrex::Array4<const amrex::Real>& cell_state_arr,
                    const amrex::Array4<const amrex::Real>& wind_x_arr,
                    const amrex::Array4<const amrex::Real>& wind_y_arr,
                    const amrex::Array4<const amrex::Real>& wind_z_arr,
                    const amrex::Array4<const amrex::Real>& speed_mean_arr,
                    const amrex::Array4<const amrex::Real>& temp_mean_arr,
                    const amrex::Array4<const amrex::Real>& sfc_ustar_view,
                    const amrex::Array4<const amrex::Real>& temp_star_arr,
                    const amrex::Array4<const amrex::Real>& temp_surf_arr) const
    {
        amrex::Real rho   = cell_state_arr(i,j,k,ConsDensity_comp);
        amrex::Real pottemp = cell_state_arr(i,j,k,RhoPotTemp_comp) / rho;

        amrex::Real velx, vely;
        if (dir == 0) {
            velx  = half_value * ( wind_y_arr(i,j,k) + wind_y_arr(i  ,j+1,k) );
            vely  = half_value * ( wind_z_arr(i,j,k) + wind_z_arr(i  ,j  ,k+1) );
        } else if (dir == 1) {
            velx  = half_value * ( wind_x_arr(i,j,k) + wind_x_arr(i+1,j  ,k) );
            vely  = half_value * ( wind_z_arr(i,j,k) + wind_z_arr(i  ,j  ,k+1) );
        } else {
            velx = half_value * ( wind_x_arr(i,j,k) + wind_x_arr(i+1,j  ,k) );
            vely = half_value * ( wind_y_arr(i,j,k) + wind_y_arr(i  ,j+1,k) );
        }

        amrex::Real pot_temp_mean  = temp_mean_arr(i,j,k);
        amrex::Real ustar       = sfc_ustar_view(i,j,k);
        amrex::Real temp_star       = temp_star_arr(i,j,k);
        amrex::Real pot_temp_surf  = temp_surf_arr(i,j,k);
        amrex::Real mean_speed    = speed_mean_arr(i,j,k);

        if (dir == 2 && !at_low_face) {
            pot_temp_mean = pot_temp_surf;
            pot_temp_surf = temp_mean_arr(i, j, k);
        }

        mean_speed = std::max(mean_speed, MIN_SPEED);

        amrex::Real wsp     = std::sqrt(velx*velx+vely*vely);
        amrex::Real mean_diff_term    = wsp * (pot_temp_mean-pot_temp_surf);
        amrex::Real dev_term    = mean_speed * (pottemp-temp_mean_arr(i,j,k));

        amrex::Real computed_flux  = (std::abs(temp_star) > eps) ?
                              -rho*temp_star*ustar*(mean_diff_term+dev_term)/((pot_temp_mean-pot_temp_surf)*mean_speed) : zero;

        return computed_flux;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    compute_x_stress (const int& i,
                    const int& j,
                    const int& k,
                    const int& dir,
                    const amrex::Array4<const amrex::Real>& cell_state_arr,
                    const amrex::Array4<const amrex::Real>& wind_x_arr,
                    const amrex::Array4<const amrex::Real>& wind_y_arr,
                    const amrex::Array4<const amrex::Real>& wind_z_arr,
                    const amrex::Array4<const amrex::Real>& speed_mean_arr,
                    const amrex::Array4<const amrex::Real>& u_mean_arr,
                    const amrex::Array4<const amrex::Real>& v_mean_arr,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>& sfc_ustar_view) const
    {
        const int ic = (!at_low_face && dir == 0) ? i - 1 : i;
        const int jc = (!at_low_face && dir == 1) ? j - 1 : j;
        const int kc = (!at_low_face && dir != 0 && dir != 1) ? k - 1 : k;

        amrex::Real velx, vely, rho, u_mean_wind, ustar, mean_speed;
        if (dir == 0) {
            velx = wind_y_arr(ic,j,kc);
            vely = fourth * ( wind_z_arr(ic,j-1,kc  ) + wind_z_arr(ic,j,kc  )
                            + wind_z_arr(ic,j-1,kc+1) + wind_z_arr(ic,j,kc+1) );
            rho = half_value * (cell_state_arr(ic,j-1,kc,ConsDensity_comp) + cell_state_arr(ic,j,kc,ConsDensity_comp));
            u_mean_wind = v_mean_arr(ic,j,kc);
            ustar = half_value * (sfc_ustar_view(ic,j-1,kc) + sfc_ustar_view(ic,j,kc));
            mean_speed = half_value * (speed_mean_arr(ic,j-1,kc) + speed_mean_arr(ic,j,kc));
        } else if (dir == 1) {
            velx = wind_x_arr(i,jc,kc);
            vely = fourth * ( wind_z_arr(i-1,jc,kc  ) + wind_z_arr(i,jc,kc  )
                            + wind_z_arr(i-1,jc,kc+1) + wind_z_arr(i,jc,kc+1) );
            rho = half_value * (cell_state_arr(i-1,jc,kc,ConsDensity_comp) + cell_state_arr(i,jc,kc,ConsDensity_comp));
            u_mean_wind = u_mean_arr(i,jc,kc);
            ustar = half_value * (sfc_ustar_view(i-1,jc,kc) + sfc_ustar_view(i,jc,kc));
            mean_speed = half_value * (speed_mean_arr(i-1,jc,kc) + speed_mean_arr(i,jc,kc));
        } else {
            velx = wind_x_arr(i,j,kc);
            vely = fourth * ( wind_y_arr(i-1,j  ,kc) + wind_y_arr(i,j  ,kc)
                            + wind_y_arr(i-1,j+1,kc) + wind_y_arr(i,j+1,kc) );
            rho = half_value * (cell_state_arr(i-1,j,kc,ConsDensity_comp) + cell_state_arr(i,j,kc,ConsDensity_comp));
            u_mean_wind = u_mean_arr(i,j,kc);
            ustar = half_value * (sfc_ustar_view(i-1,j,kc) + sfc_ustar_view(i,j,kc));
            mean_speed = half_value * (speed_mean_arr(i-1,j,kc) + speed_mean_arr(i,j,kc));
        }
        mean_speed = std::max(mean_speed, MIN_SPEED);

        amrex::Real wsp     = std::sqrt(velx*velx+vely*vely);
        amrex::Real mean_diff_term    = wsp * u_mean_wind;
        amrex::Real dev_term    = mean_speed * (velx-u_mean_wind);

        amrex::Real stress_comp_x = -rho*ustar*ustar * (mean_diff_term+dev_term)/(mean_speed*mean_speed);
        stress_comp_x = (at_low_face) ? stress_comp_x : -stress_comp_x;

        return stress_comp_x;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    compute_y_stress (const int& i,
                    const int& j,
                    const int& k,
                    const int& dir,
                    const amrex::Array4<const amrex::Real>& cell_state_arr,
                    const amrex::Array4<const amrex::Real>& wind_x_arr,
                    const amrex::Array4<const amrex::Real>& wind_y_arr,
                    const amrex::Array4<const amrex::Real>& wind_z_arr,
                    const amrex::Array4<const amrex::Real>& speed_mean_arr,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>& v_mean_arr,
                    const amrex::Array4<const amrex::Real>& w_mean_arr,
                    const amrex::Array4<const amrex::Real>& sfc_ustar_view) const
    {
        const int ic = (!at_low_face && dir == 0) ? i - 1 : i;
        const int jc = (!at_low_face && dir == 1) ? j - 1 : j;
        const int kc = (!at_low_face && dir != 0 && dir != 1) ? k - 1 : k;

        amrex::Real velx, vely, rho, v_mean_wind, ustar, mean_speed;
        if (dir == 0) {
            const int klo = amrex::max(k - 1, lower_z);
            const int khi = amrex::min(k,     upper_z);
            velx = fourth * ( wind_y_arr(ic,j  ,klo) + wind_y_arr(ic,j+1,klo)
                            + wind_y_arr(ic,j  ,khi) + wind_y_arr(ic,j+1,khi) );
            vely = wind_z_arr(ic,j,k);
            rho = half_value * (cell_state_arr(ic,j,klo,ConsDensity_comp) + cell_state_arr(ic,j,khi,ConsDensity_comp));
            v_mean_wind = w_mean_arr(ic,j,k);
            ustar = half_value * (sfc_ustar_view(ic,j,klo) + sfc_ustar_view(ic,j,khi));
            mean_speed = half_value * (speed_mean_arr(ic,j,klo) + speed_mean_arr(ic,j,khi));
        } else if (dir == 1) {
            const int klo = amrex::max(k - 1, lower_z);
            const int khi = amrex::min(k,     upper_z);
            velx = fourth * ( wind_x_arr(i  ,jc,klo) + wind_x_arr(i+1,jc,klo)
                            + wind_x_arr(i  ,jc,khi) + wind_x_arr(i+1,jc,khi) );
            vely = wind_z_arr(i,jc,k);
            rho = half_value * (cell_state_arr(i,jc,klo,ConsDensity_comp) + cell_state_arr(i,jc,khi,ConsDensity_comp));
            v_mean_wind = w_mean_arr(i,jc,k);
            ustar = half_value * (sfc_ustar_view(i,jc,klo) + sfc_ustar_view(i,jc,khi));
            mean_speed = half_value * (speed_mean_arr(i,jc,klo) + speed_mean_arr(i,jc,khi));
        } else {
            velx = fourth * ( wind_x_arr(i  ,j-1,kc) + wind_x_arr(i+1,j-1,kc)
                            + wind_x_arr(i  ,j  ,kc) + wind_x_arr(i+1,j  ,kc) );
            vely = wind_y_arr(i,j,kc);
            rho = half_value * (cell_state_arr(i,j-1,kc,ConsDensity_comp) + cell_state_arr(i,j,kc,ConsDensity_comp));
            v_mean_wind = v_mean_arr(i,j,kc);
            ustar = half_value * (sfc_ustar_view(i,j-1,kc) + sfc_ustar_view(i,j,kc));
            mean_speed = half_value * (speed_mean_arr(i,j-1,kc) + speed_mean_arr(i,j,kc));
        }
        mean_speed = std::max(mean_speed, MIN_SPEED);

        amrex::Real wsp     = std::sqrt(velx*velx+vely*vely);
        amrex::Real mean_diff_term    = wsp * v_mean_wind;
        amrex::Real dev_term    = mean_speed * (vely-v_mean_wind);

        amrex::Real stress_comp_y = -rho*ustar*ustar * (mean_diff_term+dev_term)/(mean_speed*mean_speed);
        stress_comp_y = (at_low_face) ? stress_comp_y : -stress_comp_y;

        return stress_comp_y;
    }

private:
#ifdef AMREX_USE_FLOAT
    const amrex::Real eps = amrex::Real(1e-8);
#else
    const amrex::Real eps = amrex::Real(1e-15);
#endif
    bool at_low_face = true;
    amrex::Real   MIN_SPEED = similarity_min_speed;
    int lower_z = 0;
    int upper_z = 0;
};


struct user_defined_flux
{
    user_defined_flux (bool surf_rho_given)
    : fluxes_pre_scaled(surf_rho_given)
    {}

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    compute_vapor_flux (const int& i,
                    const int& j,
                    const int& k,
                    const int&  ,
                    const amrex::Array4<const amrex::Real>& cell_state_arr,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>& moist_star_arr,
                    const amrex::Array4<const amrex::Real>&  ) const
    {
        amrex::Real rho   = (fluxes_pre_scaled) ? one : cell_state_arr(i,j,k,ConsDensity_comp);
        amrex::Real moist_star = moist_star_arr(i,j,0);

        amrex::Real computed_flux  = (std::abs(moist_star) > eps) ? rho * moist_star : zero;

        return computed_flux;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    compute_temp_flux (const int& i,
                    const int& j,
                    const int& k,
                    const int&  ,
                    const amrex::Array4<const amrex::Real>& cell_state_arr,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>& temp_star_arr,
                    const amrex::Array4<const amrex::Real>&  ) const
    {
        amrex::Real rho   = (fluxes_pre_scaled) ? one : cell_state_arr(i,j,k,ConsDensity_comp);
        amrex::Real temp_star = temp_star_arr(i,j,0);

        amrex::Real computed_flux  = (std::abs(temp_star) > eps) ? rho * temp_star : zero;

        return computed_flux;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    compute_x_stress (const int& i,
                    const int& j,
                    const int& k,
                    const int&  ,
                    const amrex::Array4<const amrex::Real>& cell_state_arr,
                    const amrex::Array4<const amrex::Real>& wind_x_arr,
                    const amrex::Array4<const amrex::Real>& wind_y_arr,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>& sfc_ustar_view) const
    {
        amrex::Real velx  = wind_x_arr(i,j,k);
        amrex::Real vely  = fourth * ( wind_y_arr(i  ,j,k) + wind_y_arr(i  ,j+1,k)
                                     + wind_y_arr(i-1,j,k) + wind_y_arr(i-1,j+1,k) );
        amrex::Real rho   = (fluxes_pre_scaled) ? one : half_value * ( cell_state_arr(i-1,j,k,ConsDensity_comp) + cell_state_arr(i,j,k,ConsDensity_comp) );

        amrex::Real ustar   = half_value * ( sfc_ustar_view(i-1,j,0) + sfc_ustar_view(i,j,0) );
        amrex::Real wsp     = std::sqrt(velx*velx+vely*vely);

        amrex::Real stress_comp_x = (wsp > zero) ? -rho * ustar * ustar * velx / wsp : zero;

        return stress_comp_x;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    compute_y_stress (const int& i,
                    const int& j,
                    const int& k,
                    const int&  ,
                    const amrex::Array4<const amrex::Real>& cell_state_arr,
                    const amrex::Array4<const amrex::Real>& wind_x_arr,
                    const amrex::Array4<const amrex::Real>& wind_y_arr,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>& sfc_ustar_view) const
    {
        amrex::Real velx  = fourth * ( wind_x_arr(i,j  ,k) + wind_x_arr(i+1,j  ,k)
                                     + wind_x_arr(i,j-1,k) + wind_x_arr(i+1,j-1,k) );
        amrex::Real vely  = wind_y_arr(i,j,k);
        amrex::Real rho   = (fluxes_pre_scaled) ? one : half_value * ( cell_state_arr(i,j-1,k,ConsDensity_comp) + cell_state_arr(i,j,k,ConsDensity_comp) );

        amrex::Real ustar   = half_value * ( sfc_ustar_view(i,j-1,0) + sfc_ustar_view(i,j,0) );
        amrex::Real wsp     = std::sqrt(velx*velx+vely*vely);

        amrex::Real stress_comp_y = (wsp > zero) ? -rho * ustar * ustar * vely / wsp : zero;

        return stress_comp_y;
    }

private:
#ifdef AMREX_USE_FLOAT
    const amrex::Real eps = amrex::Real(1e-8);
#else
    const amrex::Real eps = amrex::Real(1e-15);
#endif
    const bool fluxes_pre_scaled{false};
};


struct exchange_coeff_flux
{
    exchange_coeff_flux (amrex::Real m_drag_coeff,
                     amrex::Real m_heat_coeff,
                     amrex::Real m_vapor_transfer_coef,
                     bool use_fixed_temp_flux = false,
                     amrex::Real fixed_temp_flux = amrex::Real(0.0))
    {
        surf_params.Cd = m_drag_coeff;
        surf_params.Ch = m_heat_coeff;
        surf_params.Cq = m_vapor_transfer_coef;
        m_use_fixed_temp_flux = use_fixed_temp_flux;
        m_fixed_temp_flux = fixed_temp_flux;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    compute_vapor_flux (const int& i,
                    const int& j,
                    const int& k,
                    const int&  ,
                    const amrex::Array4<const amrex::Real>& cell_state_arr,
                    const amrex::Array4<const amrex::Real>& wind_x_arr,
                    const amrex::Array4<const amrex::Real>& wind_y_arr,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>& vapor_surf_arr) const
    {
        amrex::Real rho    = cell_state_arr(i,j,k,ConsDensity_comp);
        amrex::Real qv     = cell_state_arr(i,j,k,RhoMoist1_comp)/cell_state_arr(i,j,k,ConsDensity_comp);
        amrex::Real surf_vapor_pt = vapor_surf_arr(i,j,0);
        amrex::Real velx   = half_value * ( wind_x_arr(i,j,k) + wind_x_arr(i+1,j  ,k) );
        amrex::Real vely   = half_value * ( wind_y_arr(i,j,k) + wind_y_arr(i  ,j+1,k) );
        amrex::Real wsp    = std::sqrt(velx*velx+vely*vely);

        amrex::Real computed_flux  = rho * surf_params.Cq * wsp * (surf_vapor_pt - qv);

        return computed_flux;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    compute_temp_flux (const int& i,
                    const int& j,
                    const int& k,
                    const int&  ,
                    const amrex::Array4<const amrex::Real>& cell_state_arr,
                    const amrex::Array4<const amrex::Real>& wind_x_arr,
                    const amrex::Array4<const amrex::Real>& wind_y_arr,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>& temp_surf_arr) const
    {
        amrex::Real rho    = cell_state_arr(i,j,k,ConsDensity_comp);
        amrex::Real th     = cell_state_arr(i,j,k,RhoPotTemp_comp)/cell_state_arr(i,j,k,ConsDensity_comp);
        amrex::Real surf_temp_pt = temp_surf_arr(i,j,0);
        amrex::Real velx   = half_value * ( wind_x_arr(i,j,k) + wind_x_arr(i+1,j  ,k) );
        amrex::Real vely   = half_value * ( wind_y_arr(i,j,k) + wind_y_arr(i  ,j+1,k) );
        amrex::Real wsp    = std::sqrt(velx*velx+vely*vely);

        amrex::Real computed_flux  = (m_use_fixed_temp_flux) ? rho * m_fixed_temp_flux
                                                  : rho * surf_params.Ch * wsp * (surf_temp_pt - th);

        return computed_flux;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    compute_x_stress (const int& i,
                    const int& j,
                    const int& k,
                    const int&  ,
                    const amrex::Array4<const amrex::Real>& cell_state_arr,
                    const amrex::Array4<const amrex::Real>& wind_x_arr,
                    const amrex::Array4<const amrex::Real>& wind_y_arr,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ) const
    {
        amrex::Real rho   = half_value * ( cell_state_arr(i-1,j,k,ConsDensity_comp) + cell_state_arr(i,j,k,ConsDensity_comp) );
        amrex::Real velx  = wind_x_arr(i,j,k);
        amrex::Real vely  = fourth * ( wind_y_arr(i  ,j,k) + wind_y_arr(i  ,j+1,k)
                                     + wind_y_arr(i-1,j,k) + wind_y_arr(i-1,j+1,k) );
        amrex::Real wsp   = std::sqrt(velx*velx+vely*vely);

        amrex::Real stress_comp_x = -rho * surf_params.Cd * wsp * velx;

        return stress_comp_x;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    compute_y_stress (const int& i,
                    const int& j,
                    const int& k,
                    const int&  ,
                    const amrex::Array4<const amrex::Real>& cell_state_arr,
                    const amrex::Array4<const amrex::Real>& wind_x_arr,
                    const amrex::Array4<const amrex::Real>& wind_y_arr,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ) const
    {
        amrex::Real rho   = half_value * ( cell_state_arr(i,j-1,k,ConsDensity_comp) + cell_state_arr(i,j,k,ConsDensity_comp) );
        amrex::Real velx  = fourth * ( wind_x_arr(i,j  ,k) + wind_x_arr(i+1,j  ,k)
                                     + wind_x_arr(i,j-1,k) + wind_x_arr(i+1,j-1,k) );
        amrex::Real vely  = wind_y_arr(i,j,k);
        amrex::Real wsp   = std::sqrt(velx*velx+vely*vely);

        amrex::Real stress_comp_y = -rho * surf_params.Cd * wsp * vely;

        return stress_comp_y;
    }

private:
    surface_sim_data surf_params;
    bool m_use_fixed_temp_flux{false};
    amrex::Real m_fixed_temp_flux{0};
};


struct prescribed_flux
{
    prescribed_flux (amrex::Real local_pot_temp_z0, amrex::Real local_sat_vapor_z0)
      : pot_temp_z0{local_pot_temp_z0}, sat_vapor_z0{local_sat_vapor_z0} {}


    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    compute_vapor_flux (const int& i,
                    const int& j,
                    const int& k,
                    const int&  ,
                    const amrex::Array4<const amrex::Real>& cell_state_arr,
                    const amrex::Array4<const amrex::Real>& wind_x_arr,
                    const amrex::Array4<const amrex::Real>& wind_y_arr,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>& moist_star_arr,
                    const amrex::Array4<const amrex::Real>&  ) const
    {
        amrex::Real rho   = cell_state_arr(i,j,k,ConsDensity_comp);
        amrex::Real moist_star = moist_star_arr(i,j,0);
        amrex::Real q     = cell_state_arr(i, j, k, RhoMoist1_comp) / rho;

        amrex::Real velx = half_value * (wind_x_arr(i,j,k) + wind_x_arr(i+1,j,k));
        amrex::Real vely = half_value * (wind_y_arr(i,j,k) + wind_y_arr(i,j+1,k));
        amrex::Real wsp = std::sqrt(velx*velx + vely*vely);

        amrex::Real computed_flux  = (std::abs(moist_star) > eps) ? - rho * moist_star * wsp * (q - sat_vapor_z0) : zero;

        return computed_flux;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    compute_temp_flux (const int& i,
                    const int& j,
                    const int& k,
                    const int&  ,
                    const amrex::Array4<const amrex::Real>& cell_state_arr,
                    const amrex::Array4<const amrex::Real>& wind_x_arr,
                    const amrex::Array4<const amrex::Real>& wind_y_arr,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>& temp_star_arr,
                    const amrex::Array4<const amrex::Real>&  ) const
    {
        amrex::Real rho   = cell_state_arr(i,j,k,ConsDensity_comp);
        amrex::Real temp_star = temp_star_arr(i, j, 0);
        amrex::Real pottemp = cell_state_arr(i, j, k, RhoPotTemp_comp) / rho;

        amrex::Real velx = half_value * (wind_x_arr(i,j,k) + wind_x_arr(i+1,j,k));
        amrex::Real vely = half_value * (wind_y_arr(i,j,k) + wind_y_arr(i,j+1,k));
        amrex::Real wsp = std::sqrt(velx*velx + vely*vely);

        amrex::Real computed_flux  = (std::abs(temp_star) > eps) ? - rho * temp_star * wsp * (pottemp - pot_temp_z0) : zero;

        return computed_flux;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    compute_x_stress (const int& i,
                    const int& j,
                    const int& k,
                    const int&  ,
                    const amrex::Array4<const amrex::Real>& cell_state_arr,
                    const amrex::Array4<const amrex::Real>& wind_x_arr,
                    const amrex::Array4<const amrex::Real>& wind_y_arr,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>& sfc_ustar_view) const
    {
        amrex::Real velx = wind_x_arr(i,j,k);
        amrex::Real vely = fourth * ( wind_y_arr(i  ,j,k) + wind_y_arr(i  ,j+1,k)
                                    + wind_y_arr(i-1,j,k) + wind_y_arr(i-1,j+1,k) );
        amrex::Real rho  = half_value * ( cell_state_arr(i-1,j,k,ConsDensity_comp) + cell_state_arr(i,j,k,ConsDensity_comp) );

        amrex::Real ustar = half_value * ( sfc_ustar_view(i-1,j,0) + sfc_ustar_view(i,j,0) );
        amrex::Real wsp   = std::sqrt(velx*velx+vely*vely);

        amrex::Real stress_comp_x = -rho * ustar * wsp * velx;

        return stress_comp_x;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    compute_y_stress (const int& i,
                    const int& j,
                    const int& k,
                    const int&  ,
                    const amrex::Array4<const amrex::Real>& cell_state_arr,
                    const amrex::Array4<const amrex::Real>& wind_x_arr,
                    const amrex::Array4<const amrex::Real>& wind_y_arr,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>& sfc_ustar_view) const
    {
        amrex::Real velx  = fourth * ( wind_x_arr(i,j  ,k) + wind_x_arr(i+1,j  ,k)
                                     + wind_x_arr(i,j-1,k) + wind_x_arr(i+1,j-1,k) );
        amrex::Real vely  = wind_y_arr(i,j,k);
        amrex::Real rho   = half_value * ( cell_state_arr(i,j-1,k,ConsDensity_comp) + cell_state_arr(i,j,k,ConsDensity_comp) );

        amrex::Real ustar   = half_value * ( sfc_ustar_view(i,j-1,0) + sfc_ustar_view(i,j,0) );
        amrex::Real wsp     = std::sqrt(velx*velx+vely*vely);

        amrex::Real stress_comp_y = -rho * ustar * wsp * vely;

        return stress_comp_y;
    }

private:
#ifdef AMREX_USE_FLOAT
    const amrex::Real eps = amrex::Real(1e-8);
#else
    const amrex::Real eps = amrex::Real(1e-15);
#endif
    amrex::Real pot_temp_z0 = amrex::Real(298.0);
    amrex::Real sat_vapor_z0 = amrex::Real(0.0010);
};


struct rotated_frame_flux
{
    rotated_frame_flux () {}

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    compute_vapor_flux (const int& i,
                    const int& j,
                    const int& k,
                    const int&  ,
                    const amrex::Array4<const amrex::Real>& cell_state_arr,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>& vapor_mean_arr,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>& moist_star_arr,
                    const amrex::Array4<const amrex::Real>& vapor_surf_arr) const
    {
        amrex::Real vap_mean_val = vapor_mean_arr(i,j,0);
        amrex::Real vapor_surface = vapor_surf_arr(i,j,0);
        amrex::Real rho     = cell_state_arr(i,j,k,ConsDensity_comp);
        amrex::Real moist_star   = moist_star_arr(i,j,0);
        amrex::Real computed_flux  = (std::abs(moist_star) > eps) ? -rho * moist_star * (vap_mean_val-vapor_surface): zero;

        return computed_flux;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    compute_temp_flux (const int& i,
                    const int& j,
                    const int& k,
                    const int&  ,
                    const amrex::Array4<const amrex::Real>& cell_state_arr,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>& temp_mean_arr,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>& temp_star_arr,
                    const amrex::Array4<const amrex::Real>& temp_surf_arr) const
    {
        amrex::Real pot_temp_mean = temp_mean_arr(i,j,0);
        amrex::Real pot_temp_surf = temp_surf_arr(i,j,0);
        amrex::Real rho        = cell_state_arr(i,j,k,ConsDensity_comp);
        amrex::Real temp_star      = temp_star_arr(i,j,0);
        amrex::Real computed_flux = (std::abs(temp_star) > eps) ? -rho * temp_star * (pot_temp_mean-pot_temp_surf) : zero;

        return computed_flux;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    compute_x_stress (const int& i,
                    const int& j,
                    const int& k,
                    const int&  ,
                    const amrex::Array4<const amrex::Real>& cell_state_arr,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>& sfc_ustar_view) const
    {
        amrex::Real rho     = half_value *( cell_state_arr(i-1,j,k,ConsDensity_comp) + cell_state_arr(i  ,j,k,ConsDensity_comp) );
        amrex::Real ustar   = half_value * ( sfc_ustar_view(i-1,j,0) + sfc_ustar_view(i,j,0) );
        amrex::Real stress_comp_x = -rho * ustar * ustar;

        return stress_comp_x;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    compute_y_stress (const int&  ,
                    const int&  ,
                    const int&  ,
                    const int&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ,
                    const amrex::Array4<const amrex::Real>&  ) const
    {
        amrex::Real stress_comp_y = zero;

        return stress_comp_y;
    }

private:
#ifdef AMREX_USE_FLOAT
    const amrex::Real eps = amrex::Real(1e-8);
#else
    const amrex::Real eps = amrex::Real(1e-15);
#endif
};
#endif
