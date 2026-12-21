#ifndef ATMSIM_EBMOSTStress_H
#define ATMSIM_EBMOSTStress_H

#include <AtmSim_Constants.H>
#include <AtmSim_IndexMap.H>


struct adiabatic_flux_model
{
    adiabatic_flux_model (amrex::Real temp_flux,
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
        sfc_ustar_view(i,j,k) = surf_params.kappa * speed_mean_arr(i,j,0) /
                            similarity_bracket(std::log(ref_dist_arr(i,j,0) / rough_arr(i,j,k)), zero);
        temp_star_arr(i,j,k) = zero;
        moist_star_arr(i,j,k) = zero;
    }

    void set_stab_fns (const stability_funcs& sf) { stab_fns = sf; }

private:
    surface_sim_data surf_params;
    stability_funcs stab_fns;
};


struct temp_driven_flux_model
{
    temp_driven_flux_model (amrex::Real temp_flux,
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
        amrex::Real Rib      = zero;
        amrex::Real zeta     = zero;
        amrex::Real zeta_prev = zero;
        amrex::Real mom_psi    = zero;
        amrex::Real heat_psi    = zero;
        amrex::Real mom_bracket   = zero;
        amrex::Real heat_bracket   = zero;
        amrex::Real ref_height     = ref_dist_arr(i,j,0);
        amrex::Real z0       = rough_arr(i,j,k);
        amrex::Real umm      = std::max(speed_mean_arr(i,j,0), MIN_SPEED);
        amrex::Real C        = std::log(ref_height / z0);

        if (sfc_ustar_view(i,j,k) == sentinel_large_value) {
            obukhov_mo_len_arr(i,j,k) = amrex::Real(1000);
        }
        zeta  = ref_height / obukhov_mo_len_arr(i,j,k);

        amrex::Real vapor_sfc, vapor_air;
        if (vapor_surf_arr(i,j,k) > zero) {
            vapor_sfc = vapor_surf_arr(i,j,k);
        } else {
            vapor_sfc = vapor_mean_arr(i,j,0);
        }
        vapor_air = vapor_mean_arr(i,j,0);

        if (conv_vel_arr) {
            mom_psi = stab_fns.calc_mom_psi_alt(zeta);
            heat_psi = stab_fns.calc_heat_psi_alt(zeta);
            amrex::Real ustar = surf_params.kappa * umm / similarity_bracket(C, mom_psi);
            amrex::Real temp_star = surf_params.kappa * (temp_mean_arr(i,j,0) - temp_surf_arr(i,j,k)) / similarity_bracket(C, heat_psi);
            amrex::Real vapor_flux_mo = (vapor_flux_fixed) ? surf_params.boundary_moist_flux :
                                 -ustar * surf_params.kappa * (vapor_air - vapor_sfc) / similarity_bracket(C, heat_psi);
            amrex::Real temp_flux_sum = -ustar*temp_star*(one + virtual_temp_coef*vapor_mean_arr(i,j,0)) + virtual_temp_coef*temp_mean_arr(i,j,0)*vapor_flux_mo;
            conv_vel_arr(i,j,k) = calc_conv_vel(temp_flux_sum, pbl_height_arr(i,j,k), virt_temp_arr(i,j,0));
            amrex::Real conv_vel = surf_params.convective_gust_coef * conv_vel_arr(i,j,k);
            umm = std::sqrt(speed_mean_arr(i,j,0)*speed_mean_arr(i,j,0) + conv_vel*conv_vel);
            umm = std::max(umm, MIN_SPEED);
        }

        amrex::Real virt_pot_sfc = temp_surf_arr(i,j,k) * (one + virtual_temp_coef*vapor_sfc);
        amrex::Real virt_pot_air =     temp_mean_arr(i,j,0) * (one + virtual_temp_coef*vapor_air);
        Rib = ( (surf_params.gravity * ref_height) / temp_mean_arr(i,j,0) ) *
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
        temp_star_arr(i,j,k) = surf_params.kappa * (temp_mean_arr(i,j,0) - temp_surf_arr(i,j,k)) / heat_bracket;
        if (vapor_flux_fixed) {
            vapor_surf_arr(i,j,k) = surf_params.boundary_moist_flux * heat_bracket /
                                (sfc_ustar_view(i,j,k) * surf_params.kappa) + vapor_mean_arr(i,j,0);
            moist_star_arr(i,j,k) = -surf_params.boundary_moist_flux / sfc_ustar_view(i,j,k);
        } else {
            moist_star_arr(i,j,k) = surf_params.kappa * (vapor_mean_arr(i,j,0) - vapor_surf_arr(i,j,k)) / heat_bracket;
        }
    }

    void set_stab_fns (const stability_funcs& sf) { stab_fns = sf; }

private:
    surface_sim_data surf_params;
    bool vapor_flux_fixed;
    stability_funcs stab_fns;
    const amrex::Real tol   = amrex::Real(1.0e-3);
    const amrex::Real alpha = half_value;
    const amrex::Real MIN_SPEED = amrex::Real(0.1);
};

struct prescribed_flux_model
{
    prescribed_flux_model (amrex::Real temp_flux,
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
        amrex::Real ref_height  = ref_dist_arr(i,j,0);
        amrex::Real C     = std::log(ref_height / rough_arr(i,j,k));
        amrex::Real zeta_turning = stab_fns.calc_zeta_turning(C);
        bool at_turning = false;
        amrex::Real umm   = std::max(speed_mean_arr(i,j,0), MIN_SPEED);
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
                                 -(vapor_mean_arr(i,j,0) - vapor_surf_arr(i,j,k)) * ustar * surf_params.kappa /
                                  similarity_bracket(C, heat_psi);
            temp_flux_sum = surf_params.boundary_temp_flux*(one + virtual_temp_coef*vapor_mean_arr(i,j,0)) + vapor_flux_mo*virtual_temp_coef*temp_mean_arr(i,j,0);
            if (conv_vel_arr) {
                conv_vel_arr(i,j,k) = calc_conv_vel(temp_flux_sum, pbl_height_arr(i,j,k), virt_temp_arr(i,j,0));
                conv_vel = surf_params.convective_gust_coef * conv_vel_arr(i,j,k);
                umm = std::sqrt(speed_mean_arr(i,j,0)*speed_mean_arr(i,j,0) + conv_vel*conv_vel);
                umm = std::max(umm, MIN_SPEED);
            }
            MoLen  = -ustar * ustar * ustar * virt_temp_arr(i,j,0) / (surf_params.kappa * surf_params.gravity * temp_flux_sum);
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
                          temp_mean_arr(i,j,0), virt_temp_arr(i,j,0), vapor_mean_arr(i,j,0), vapor_flux_mo, MoLen,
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
    const amrex::Real MIN_SPEED = amrex::Real(0.1);
};

struct stability_flux_model
{
    stability_flux_model () {}

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    compute_vapor_flux (const int& i,
                    const int& j,
                    const int& k,
                    const amrex::Array4<const amrex::Real>& cell_state_arr,
                    const amrex::Array4<const amrex::Real>& wind_x_arr,
                    const amrex::Array4<const amrex::Real>& wind_y_arr,
                    const amrex::Array4<const amrex::Real>& speed_mean_arr,
                    const amrex::Array4<const amrex::Real>& vapor_mean_arr,
                    const amrex::Array4<const amrex::Real>& sfc_ustar_view,
                    const amrex::Array4<const amrex::Real>& moist_star_arr,
                    const amrex::Array4<const amrex::Real>& vapor_surf_arr,
                    const amrex::Array4<const amrex::Real>& u_fluid_frac_arr,
                    const amrex::Array4<const amrex::Real>& v_fluid_frac_arr) const
    {
        amrex::Real rho   = cell_state_arr(i,j,k,ConsDensity_comp);
        amrex::Real qv    = cell_state_arr(i,j,k,RhoMoist1_comp) / rho;

        amrex::Real x_face_vfrac_total = u_fluid_frac_arr(i,j,k) + u_fluid_frac_arr(i+1,j,k);
        amrex::Real velx = (x_face_vfrac_total > eps) ?
            (wind_x_arr(i,j,k) * u_fluid_frac_arr(i,j,k) + wind_x_arr(i+1,j,k) * u_fluid_frac_arr(i+1,j,k))
            / x_face_vfrac_total : zero;

        amrex::Real y_face_vfrac_total = v_fluid_frac_arr(i,j,k) + v_fluid_frac_arr(i,j+1,k);
        amrex::Real vely = (y_face_vfrac_total > eps) ?
            (wind_y_arr(i,j,k) * v_fluid_frac_arr(i,j,k) + wind_y_arr(i,j+1,k) * v_fluid_frac_arr(i,j+1,k))
            / y_face_vfrac_total : zero;

        amrex::Real vap_mean_val  = vapor_mean_arr(i,j,0);
        amrex::Real ustar    = sfc_ustar_view(i,j,k);
        amrex::Real moist_star    = moist_star_arr(i,j,k);
        amrex::Real vapor_surface  = vapor_surf_arr(i,j,k);
        amrex::Real mean_speed = speed_mean_arr(i,j,0);
        mean_speed = std::max(mean_speed, MIN_SPEED);

        amrex::Real wsp     = std::sqrt(velx*velx+vely*vely);
        amrex::Real mean_diff_term    = wsp * (vap_mean_val-vapor_surface);
        amrex::Real dev_term    = mean_speed * (qv-vap_mean_val);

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
                    const amrex::Array4<const amrex::Real>& cell_state_arr,
                    const amrex::Array4<const amrex::Real>& wind_x_arr,
                    const amrex::Array4<const amrex::Real>& wind_y_arr,
                    const amrex::Array4<const amrex::Real>& wind_z_arr,
                    const amrex::Array4<const amrex::Real>& speed_mean_arr,
                    const amrex::Array4<const amrex::Real>& temp_mean_arr,
                    const amrex::Array4<const amrex::Real>& sfc_ustar_view,
                    const amrex::Array4<const amrex::Real>& temp_star_arr,
                    const amrex::Array4<const amrex::Real>& temp_surf_arr,
                    const amrex::Array4<const amrex::Real>& u_fluid_frac_arr,
                    const amrex::Array4<const amrex::Real>& v_fluid_frac_arr,
                    const amrex::Array4<const amrex::Real>& w_fluid_frac_arr,
                    const amrex::Array4<const amrex::Real>& face_normal_arr) const
    {
        amrex::Real rho   = cell_state_arr(i,j,k,ConsDensity_comp);
        amrex::Real pottemp = cell_state_arr(i,j,k,RhoPotTemp_comp) / rho;

        amrex::Real x_face_vfrac_total = u_fluid_frac_arr(i,j,k) + u_fluid_frac_arr(i+1,j,k);
        amrex::Real velx = (x_face_vfrac_total > eps) ?
            (wind_x_arr(i,j,k) * u_fluid_frac_arr(i,j,k) + wind_x_arr(i+1,j,k) * u_fluid_frac_arr(i+1,j,k))
            / x_face_vfrac_total : zero;

        amrex::Real y_face_vfrac_total = v_fluid_frac_arr(i,j,k) + v_fluid_frac_arr(i,j+1,k);
        amrex::Real vely = (y_face_vfrac_total > eps) ?
            (wind_y_arr(i,j,k) * v_fluid_frac_arr(i,j,k) + wind_y_arr(i,j+1,k) * v_fluid_frac_arr(i,j+1,k))
            / y_face_vfrac_total : zero;

        amrex::Real z_face_vfrac_total = w_fluid_frac_arr(i,j,k) + w_fluid_frac_arr(i,j,k+1);
        amrex::Real velz = (z_face_vfrac_total > eps) ?
            (wind_z_arr(i,j,k) * w_fluid_frac_arr(i,j,k) + wind_z_arr(i,j,k+1) * w_fluid_frac_arr(i,j,k+1))
            / z_face_vfrac_total : zero;

        amrex::Real nx = face_normal_arr(i,j,k,0);
        amrex::Real ny = face_normal_arr(i,j,k,1);
        amrex::Real nz = face_normal_arr(i,j,k,2);

        amrex::Real vel_normal_dot = velx*nx + vely*ny + velz*nz;
        amrex::Real wall_parallel_velx = velx - vel_normal_dot * nx;
        amrex::Real wall_parallel_vely = vely - vel_normal_dot * ny;

        amrex::Real pot_temp_mean  = temp_mean_arr(i,j,0);
        amrex::Real ustar       = sfc_ustar_view(i,j,k);
        amrex::Real temp_star       = temp_star_arr(i,j,k);
        amrex::Real pot_temp_surf  = temp_surf_arr(i,j,k);
        amrex::Real mean_speed    = speed_mean_arr(i,j,0);
        mean_speed = std::max(mean_speed, MIN_SPEED);

        amrex::Real wsp     = std::sqrt(wall_parallel_velx*wall_parallel_velx+wall_parallel_vely*wall_parallel_vely);
        amrex::Real mean_diff_term    = wsp * (pot_temp_mean-pot_temp_surf);
        amrex::Real dev_term    = mean_speed * (pottemp-pot_temp_mean);

        amrex::Real computed_flux  = (std::abs(temp_star) > eps) ?
                              -rho*temp_star*ustar*(mean_diff_term+dev_term)/((pot_temp_mean-pot_temp_surf)*mean_speed) : zero;

        return computed_flux;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    compute_x_stress (int i,
                    int j,
                    int k,
                    const amrex::Array4<const amrex::Real>& cell_state_arr,
                    const amrex::Array4<const amrex::Real>& wind_x_arr,
                    const amrex::Array4<const amrex::Real>& wind_y_arr,
                    const amrex::Array4<const amrex::Real>& wind_z_arr,
                    const amrex::Array4<const amrex::Real>& speed_mean_arr,
                    const amrex::Array4<const amrex::Real>& u_mean_arr,
                    const amrex::Array4<const amrex::Real>& sfc_ustar_view,
                    const amrex::Array4<const amrex::Real>& u_fluid_frac_arr,
                    const amrex::Array4<const amrex::Real>& v_fluid_frac_arr,
                    const amrex::Array4<const amrex::Real>& w_fluid_frac_arr,
                    const amrex::Array4<const amrex::Real>& cell_fluid_frac_arr,
                    const amrex::Array4<const amrex::EBCellFlag>& cell_flag_arr,
                    const amrex::Array4<const amrex::Real>& face_normal_arr,
                    int idir = 0) const
    {
        amrex::Real velx, vely, rho, ustar, mean_speed;
        amrex::Real wall_parallel_velx, wall_parallel_vely;

        if (idir == 0) {
            velx = wind_x_arr(i,j,k);

            amrex::Real y_face_vfrac_total = v_fluid_frac_arr(i,j,k) + v_fluid_frac_arr(i,j+1,k) +
                                      v_fluid_frac_arr(i-1,j,k) + v_fluid_frac_arr(i-1,j+1,k);
            vely = (y_face_vfrac_total > eps) ?
                (wind_y_arr(i,j,k)   * v_fluid_frac_arr(i,j,k)   + wind_y_arr(i,j+1,k) * v_fluid_frac_arr(i,j+1,k) +
                 wind_y_arr(i-1,j,k) * v_fluid_frac_arr(i-1,j,k) + wind_y_arr(i-1,j+1,k) * v_fluid_frac_arr(i-1,j+1,k))
                 / y_face_vfrac_total : zero;

            amrex::Real z_face_vfrac_total = w_fluid_frac_arr(i,j,k) + w_fluid_frac_arr(i,j,k+1) +
                                      w_fluid_frac_arr(i-1,j,k) + w_fluid_frac_arr(i-1,j,k+1);
            amrex::Real velz = (z_face_vfrac_total > eps) ?
                (wind_z_arr(i,j,k)   * w_fluid_frac_arr(i,j,k)   + wind_z_arr(i,j,k+1)   * w_fluid_frac_arr(i,j,k+1) +
                 wind_z_arr(i-1,j,k) * w_fluid_frac_arr(i-1,j,k) + wind_z_arr(i-1,j,k+1) * w_fluid_frac_arr(i-1,j,k+1))
                 / z_face_vfrac_total : zero;

            amrex::Real nx = face_normal_arr(i,j,k,0);
            amrex::Real ny = face_normal_arr(i,j,k,1);
            amrex::Real nz = face_normal_arr(i,j,k,2);

            amrex::Real vel_normal_dot = velx*nx + vely*ny + velz*nz;
            wall_parallel_velx = velx - vel_normal_dot * nx;
            wall_parallel_vely = vely - vel_normal_dot * ny;

            amrex::Real cell_vfrac_total = cell_fluid_frac_arr(i-1,j,k) + cell_fluid_frac_arr(i,j,k);
            rho = (cell_vfrac_total > eps) ?
                (cell_state_arr(i-1,j,k,ConsDensity_comp) * cell_fluid_frac_arr(i-1,j,k) + cell_state_arr(i,j,k,ConsDensity_comp) * cell_fluid_frac_arr(i,j,k))
                / cell_vfrac_total : zero;

            bool lower_cell_regular  = cell_flag_arr(i-1,j,k).isSingleValued();
            bool upper_cell_regular = cell_flag_arr(i,j,k).isSingleValued();

            if (lower_cell_regular && upper_cell_regular) {
                ustar    = half_value * (sfc_ustar_view(i-1,j,k) + sfc_ustar_view(i,j,k));
                mean_speed = half_value * (speed_mean_arr(i-1,j,0) + speed_mean_arr(i,j,0));
            } else if (lower_cell_regular) {
                ustar    = sfc_ustar_view(i-1,j,k);
                mean_speed = speed_mean_arr(i-1,j,0);
            } else if (upper_cell_regular) {
                ustar    = sfc_ustar_view(i,j,k);
                mean_speed = speed_mean_arr(i,j,0);
            } else {
                ustar    = zero;
                mean_speed = MIN_SPEED;
            }

        } else if (idir == 1) {
            vely = wind_y_arr(i,j,k);

            amrex::Real x_face_vfrac_total = u_fluid_frac_arr(i,j,k) + u_fluid_frac_arr(i+1,j,k) +
                                      u_fluid_frac_arr(i,j-1,k) + u_fluid_frac_arr(i+1,j-1,k);
            velx = (x_face_vfrac_total > eps) ?
                (wind_x_arr(i,j,k)   * u_fluid_frac_arr(i,j,k)   + wind_x_arr(i+1,j,k)   * u_fluid_frac_arr(i+1,j,k) +
                 wind_x_arr(i,j-1,k) * u_fluid_frac_arr(i,j-1,k) + wind_x_arr(i+1,j-1,k) * u_fluid_frac_arr(i+1,j-1,k))
                 / x_face_vfrac_total : zero;

            amrex::Real z_face_vfrac_total = w_fluid_frac_arr(i,j,k) + w_fluid_frac_arr(i,j,k+1) +
                                      w_fluid_frac_arr(i,j-1,k) + w_fluid_frac_arr(i,j-1,k+1);
            amrex::Real velz = (z_face_vfrac_total > eps) ?
                (wind_z_arr(i,j,k)   * w_fluid_frac_arr(i,j,k)   + wind_z_arr(i,j,k+1)   * w_fluid_frac_arr(i,j,k+1) +
                 wind_z_arr(i,j-1,k) * w_fluid_frac_arr(i,j-1,k) + wind_z_arr(i,j-1,k+1) * w_fluid_frac_arr(i,j-1,k+1))
                 / z_face_vfrac_total : zero;

            amrex::Real nx = face_normal_arr(i,j,k,0);
            amrex::Real ny = face_normal_arr(i,j,k,1);
            amrex::Real nz = face_normal_arr(i,j,k,2);

            amrex::Real vel_normal_dot = velx*nx + vely*ny + velz*nz;
            wall_parallel_velx = velx - vel_normal_dot * nx;
            wall_parallel_vely = vely - vel_normal_dot * ny;

            amrex::Real cell_vfrac_total = cell_fluid_frac_arr(i,j-1,k) + cell_fluid_frac_arr(i,j,k);
            rho = (cell_vfrac_total > eps) ?
                (cell_state_arr(i,j-1,k,ConsDensity_comp) * cell_fluid_frac_arr(i,j-1,k) + cell_state_arr(i,j,k,ConsDensity_comp) * cell_fluid_frac_arr(i,j,k))
                / cell_vfrac_total : zero;

            bool lower_cell_regular  = cell_flag_arr(i,j-1,k).isSingleValued();
            bool upper_cell_regular = cell_flag_arr(i,j,k).isSingleValued();

            if (lower_cell_regular && upper_cell_regular) {
                ustar    = half_value * (sfc_ustar_view(i,j-1,k) + sfc_ustar_view(i,j,k));
                mean_speed = half_value * (speed_mean_arr(i,j-1,0) + speed_mean_arr(i,j,0));
            } else if (lower_cell_regular) {
                ustar    = sfc_ustar_view(i,j-1,k);
                mean_speed = speed_mean_arr(i,j-1,0);
            } else if (upper_cell_regular) {
                ustar    = sfc_ustar_view(i,j,k);
                mean_speed = speed_mean_arr(i,j,0);
            } else {
                ustar    = zero;
                mean_speed = MIN_SPEED;
            }

        } else {
            amrex::Real x_face_vfrac_total = u_fluid_frac_arr(i,j,k-1) + u_fluid_frac_arr(i+1,j,k-1) +
                                      u_fluid_frac_arr(i,j,k) + u_fluid_frac_arr(i+1,j,k);
            velx = (x_face_vfrac_total > eps) ?
                (wind_x_arr(i,j,k-1)   * u_fluid_frac_arr(i,j,k-1)   + wind_x_arr(i+1,j,k-1)   * u_fluid_frac_arr(i+1,j,k-1) +
                 wind_x_arr(i,j,k) * u_fluid_frac_arr(i,j,k) + wind_x_arr(i+1,j,k) * u_fluid_frac_arr(i+1,j,k))
                 / x_face_vfrac_total : zero;

            amrex::Real y_face_vfrac_total = v_fluid_frac_arr(i,j,k-1) + v_fluid_frac_arr(i,j+1,k-1) +
                                      v_fluid_frac_arr(i,j,k) + v_fluid_frac_arr(i,j+1,k);
            vely = (y_face_vfrac_total > eps) ?
                (wind_y_arr(i,j,k-1)   * v_fluid_frac_arr(i,j,k-1)   + wind_y_arr(i,j+1,k-1)   * v_fluid_frac_arr(i,j+1,k-1) +
                 wind_y_arr(i,j,k) * v_fluid_frac_arr(i,j,k) + wind_y_arr(i,j+1,k) * v_fluid_frac_arr(i,j+1,k))
                 / y_face_vfrac_total : zero;

            amrex::Real velz = wind_z_arr(i,j,k);

            amrex::Real nx = face_normal_arr(i,j,k,0);
            amrex::Real ny = face_normal_arr(i,j,k,1);
            amrex::Real nz = face_normal_arr(i,j,k,2);

            amrex::Real vel_normal_dot = velx*nx + vely*ny + velz*nz;
            wall_parallel_velx = velx - vel_normal_dot * nx;
            wall_parallel_vely = vely - vel_normal_dot * ny;

            amrex::Real cell_vfrac_total = cell_fluid_frac_arr(i,j,k-1) + cell_fluid_frac_arr(i,j,k);
            rho = (cell_vfrac_total > eps) ?
                (cell_state_arr(i,j,k-1,ConsDensity_comp) * cell_fluid_frac_arr(i,j,k-1) + cell_state_arr(i,j,k,ConsDensity_comp) * cell_fluid_frac_arr(i,j,k))
                / cell_vfrac_total : zero;

            bool lower_cell_regular  = cell_flag_arr(i,j,k-1).isSingleValued();
            bool upper_cell_regular = cell_flag_arr(i,j,k).isSingleValued();

            if (lower_cell_regular && upper_cell_regular) {
                ustar    = half_value * (sfc_ustar_view(i,j,k-1) + sfc_ustar_view(i,j,k));
                mean_speed = half_value * (speed_mean_arr(i,j,0) + speed_mean_arr(i,j,0));
            } else if (lower_cell_regular) {
                ustar    = sfc_ustar_view(i,j,k-1);
                mean_speed = speed_mean_arr(i,j,0);
            } else if (upper_cell_regular) {
                ustar    = sfc_ustar_view(i,j,k);
                mean_speed = speed_mean_arr(i,j,0);
            } else {
                ustar    = zero;
                mean_speed = MIN_SPEED;
            }
        }

        mean_speed = std::max(mean_speed, MIN_SPEED);
        amrex::Real u_mean_wind = u_mean_arr(i,j,0);

        amrex::Real wsp     = std::sqrt(wall_parallel_velx*wall_parallel_velx+wall_parallel_vely*wall_parallel_vely);
        amrex::Real mean_diff_term    = wsp * u_mean_wind;
        amrex::Real dev_term    = mean_speed * (wall_parallel_velx-u_mean_wind);

        amrex::Real stress_comp_x = -rho*ustar*ustar * (mean_diff_term+dev_term)/(mean_speed*mean_speed);

        return stress_comp_x;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    compute_y_stress (int i,
                    int j,
                    int k,
                    const amrex::Array4<const amrex::Real>& cell_state_arr,
                    const amrex::Array4<const amrex::Real>& wind_x_arr,
                    const amrex::Array4<const amrex::Real>& wind_y_arr,
                    const amrex::Array4<const amrex::Real>& wind_z_arr,
                    const amrex::Array4<const amrex::Real>& speed_mean_arr,
                    const amrex::Array4<const amrex::Real>& v_mean_arr,
                    const amrex::Array4<const amrex::Real>& sfc_ustar_view,
                    const amrex::Array4<const amrex::Real>& u_fluid_frac_arr,
                    const amrex::Array4<const amrex::Real>& v_fluid_frac_arr,
                    const amrex::Array4<const amrex::Real>& w_fluid_frac_arr,
                    const amrex::Array4<const amrex::Real>& cell_fluid_frac_arr,
                    const amrex::Array4<const amrex::EBCellFlag>& cell_flag_arr,
                    const amrex::Array4<const amrex::Real>& face_normal_arr,
                    int idir = 0) const
    {
        amrex::Real velx, vely, rho, ustar, mean_speed;
        amrex::Real wall_parallel_velx, wall_parallel_vely;

        if (idir == 0) {
            amrex::Real y_face_vfrac_total = v_fluid_frac_arr(i,j,k) + v_fluid_frac_arr(i,j+1,k) +
                                      v_fluid_frac_arr(i-1,j,k) + v_fluid_frac_arr(i-1,j+1,k);
            vely = (y_face_vfrac_total > eps) ?
                (wind_y_arr(i,j,k)   * v_fluid_frac_arr(i,j,k)   + wind_y_arr(i,j+1,k)   * v_fluid_frac_arr(i,j+1,k) +
                 wind_y_arr(i-1,j,k) * v_fluid_frac_arr(i-1,j,k) + wind_y_arr(i-1,j+1,k) * v_fluid_frac_arr(i-1,j+1,k))
                 / y_face_vfrac_total : zero;

            velx = wind_x_arr(i,j,k);

            amrex::Real z_face_vfrac_total = w_fluid_frac_arr(i,j,k) + w_fluid_frac_arr(i,j,k+1) +
                                      w_fluid_frac_arr(i-1,j,k) + w_fluid_frac_arr(i-1,j,k+1);
            amrex::Real velz = (z_face_vfrac_total > eps) ?
                (wind_z_arr(i,j,k)   * w_fluid_frac_arr(i,j,k)   + wind_z_arr(i,j,k+1)   * w_fluid_frac_arr(i,j,k+1) +
                 wind_z_arr(i-1,j,k) * w_fluid_frac_arr(i-1,j,k) + wind_z_arr(i-1,j,k+1) * w_fluid_frac_arr(i-1,j,k+1))
                 / z_face_vfrac_total : zero;

            amrex::Real nx = face_normal_arr(i,j,k,0);
            amrex::Real ny = face_normal_arr(i,j,k,1);
            amrex::Real nz = face_normal_arr(i,j,k,2);

            amrex::Real vel_normal_dot = velx*nx + vely*ny + velz*nz;
            wall_parallel_velx = velx - vel_normal_dot * nx;
            wall_parallel_vely = vely - vel_normal_dot * ny;

            amrex::Real cell_vfrac_total = cell_fluid_frac_arr(i-1,j,k) + cell_fluid_frac_arr(i,j,k);
            rho = (cell_vfrac_total > eps) ?
                (cell_state_arr(i-1,j,k,ConsDensity_comp) * cell_fluid_frac_arr(i-1,j,k) + cell_state_arr(i,j,k,ConsDensity_comp) * cell_fluid_frac_arr(i,j,k))
                / cell_vfrac_total : zero;

            bool lower_cell_regular  = cell_flag_arr(i-1,j,k).isSingleValued();
            bool upper_cell_regular = cell_flag_arr(i,j,k).isSingleValued();

            if (lower_cell_regular && upper_cell_regular) {
                ustar    = half_value * (sfc_ustar_view(i-1,j,k) + sfc_ustar_view(i,j,k));
                mean_speed = half_value * (speed_mean_arr(i-1,j,0) + speed_mean_arr(i,j,0));
            } else if (lower_cell_regular) {
                ustar    = sfc_ustar_view(i-1,j,k);
                mean_speed = speed_mean_arr(i-1,j,0);
            } else if (upper_cell_regular) {
                ustar    = sfc_ustar_view(i,j,k);
                mean_speed = speed_mean_arr(i,j,0);
            } else {
                ustar    = zero;
                mean_speed = MIN_SPEED;
            }

        } else if (idir == 1) {
            amrex::Real x_face_vfrac_total = u_fluid_frac_arr(i,j,k) + u_fluid_frac_arr(i+1,j,k) +
                                      u_fluid_frac_arr(i,j-1,k) + u_fluid_frac_arr(i+1,j-1,k);
            velx = (x_face_vfrac_total > eps) ?
                (wind_x_arr(i,j,k)   * u_fluid_frac_arr(i,j,k)   + wind_x_arr(i+1,j,k)   * u_fluid_frac_arr(i+1,j,k) +
                 wind_x_arr(i,j-1,k) * u_fluid_frac_arr(i,j-1,k) + wind_x_arr(i+1,j-1,k) * u_fluid_frac_arr(i+1,j-1,k))
                 / x_face_vfrac_total : zero;

            vely = wind_y_arr(i,j,k);

            amrex::Real z_face_vfrac_total = w_fluid_frac_arr(i,j,k) + w_fluid_frac_arr(i,j,k+1) +
                                      w_fluid_frac_arr(i,j-1,k) + w_fluid_frac_arr(i,j-1,k+1);
            amrex::Real velz = (z_face_vfrac_total > eps) ?
                (wind_z_arr(i,j,k)   * w_fluid_frac_arr(i,j,k)   + wind_z_arr(i,j,k+1)   * w_fluid_frac_arr(i,j,k+1) +
                 wind_z_arr(i,j-1,k) * w_fluid_frac_arr(i,j-1,k) + wind_z_arr(i,j-1,k+1) * w_fluid_frac_arr(i,j-1,k+1))
                 / z_face_vfrac_total : zero;

            amrex::Real nx = face_normal_arr(i,j,k,0);
            amrex::Real ny = face_normal_arr(i,j,k,1);
            amrex::Real nz = face_normal_arr(i,j,k,2);

            amrex::Real vel_normal_dot = velx*nx + vely*ny + velz*nz;
            wall_parallel_velx = velx - vel_normal_dot * nx;
            wall_parallel_vely = vely - vel_normal_dot * ny;

            amrex::Real cell_vfrac_total = cell_fluid_frac_arr(i,j-1,k) + cell_fluid_frac_arr(i,j,k);
            rho = (cell_vfrac_total > eps) ?
                (cell_state_arr(i,j-1,k,ConsDensity_comp) * cell_fluid_frac_arr(i,j-1,k) + cell_state_arr(i,j,k,ConsDensity_comp) * cell_fluid_frac_arr(i,j,k))
                / cell_vfrac_total : zero;

            bool lower_cell_regular  = cell_flag_arr(i,j-1,k).isSingleValued();
            bool upper_cell_regular = cell_flag_arr(i,j,k).isSingleValued();

            if (lower_cell_regular && upper_cell_regular) {
                ustar    = half_value * (sfc_ustar_view(i,j-1,k) + sfc_ustar_view(i,j,k));
                mean_speed = half_value * (speed_mean_arr(i,j-1,0) + speed_mean_arr(i,j,0));
            } else if (lower_cell_regular) {
                ustar    = sfc_ustar_view(i,j-1,k);
                mean_speed = speed_mean_arr(i,j-1,0);
            } else if (upper_cell_regular) {
                ustar    = sfc_ustar_view(i,j,k);
                mean_speed = speed_mean_arr(i,j,0);
            } else {
                ustar    = zero;
                mean_speed = MIN_SPEED;
            }

        } else {
            amrex::Real x_face_vfrac_total = u_fluid_frac_arr(i,j,k-1) + u_fluid_frac_arr(i+1,j,k-1) +
                                      u_fluid_frac_arr(i,j,k) + u_fluid_frac_arr(i+1,j,k);
            velx = (x_face_vfrac_total > eps) ?
                (wind_x_arr(i,j,k-1)   * u_fluid_frac_arr(i,j,k-1)   + wind_x_arr(i+1,j,k-1)   * u_fluid_frac_arr(i+1,j,k-1) +
                 wind_x_arr(i,j,k)     * u_fluid_frac_arr(i,j,k)     + wind_x_arr(i+1,j,k)     * u_fluid_frac_arr(i+1,j,k))
                 / x_face_vfrac_total : zero;

            amrex::Real y_face_vfrac_total = v_fluid_frac_arr(i,j,k-1) + v_fluid_frac_arr(i,j+1,k-1) +
                                      v_fluid_frac_arr(i,j,k) + v_fluid_frac_arr(i,j+1,k);
            vely = (y_face_vfrac_total > eps) ?
                (wind_y_arr(i,j,k-1)   * v_fluid_frac_arr(i,j,k-1)   + wind_y_arr(i,j+1,k-1)   * v_fluid_frac_arr(i,j+1,k-1) +
                 wind_y_arr(i,j,k)     * v_fluid_frac_arr(i,j,k)     + wind_y_arr(i,j+1,k)     * v_fluid_frac_arr(i,j+1,k))
                 / y_face_vfrac_total : zero;

            amrex::Real velz = wind_z_arr(i,j,k);

            amrex::Real nx = face_normal_arr(i,j,k,0);
            amrex::Real ny = face_normal_arr(i,j,k,1);
            amrex::Real nz = face_normal_arr(i,j,k,2);

            amrex::Real vel_normal_dot = velx*nx + vely*ny + velz*nz;
            wall_parallel_velx = velx - vel_normal_dot * nx;
            wall_parallel_vely = vely - vel_normal_dot * ny;

            amrex::Real cell_vfrac_total = cell_fluid_frac_arr(i,j,k-1) + cell_fluid_frac_arr(i,j,k);
            rho = (cell_vfrac_total > eps) ?
                (cell_state_arr(i,j,k-1,ConsDensity_comp) * cell_fluid_frac_arr(i,j,k-1) + cell_state_arr(i,j,k,ConsDensity_comp) * cell_fluid_frac_arr(i,j,k))
                / cell_vfrac_total : zero;

            bool lower_cell_regular  = cell_flag_arr(i,j,k-1).isSingleValued();
            bool upper_cell_regular = cell_flag_arr(i,j,k).isSingleValued();

            if (lower_cell_regular && upper_cell_regular) {
                ustar    = half_value * (sfc_ustar_view(i,j,k-1) + sfc_ustar_view(i,j,k));
                mean_speed = half_value * (speed_mean_arr(i,j,0) + speed_mean_arr(i,j,0));
            } else if (lower_cell_regular) {
                ustar    = sfc_ustar_view(i,j,k-1);
                mean_speed = speed_mean_arr(i,j,0);
            } else if (upper_cell_regular) {
                ustar    = sfc_ustar_view(i,j,k);
                mean_speed = speed_mean_arr(i,j,0);
            } else {
                ustar    = zero;
                mean_speed = MIN_SPEED;
            }
        }

        mean_speed = std::max(mean_speed, MIN_SPEED);
        amrex::Real v_mean_wind = v_mean_arr(i,j,0);

        amrex::Real wsp     = std::sqrt(wall_parallel_velx*wall_parallel_velx+wall_parallel_vely*wall_parallel_vely);
        amrex::Real mean_diff_term    = wsp * v_mean_wind;
        amrex::Real dev_term    = mean_speed * (wall_parallel_vely-v_mean_wind);

        amrex::Real stress_comp_y = -rho*ustar*ustar * (mean_diff_term+dev_term)/(mean_speed*mean_speed);

        return stress_comp_y;
    }

private:
#ifdef AMREX_USE_FLOAT
    const amrex::Real     eps = amrex::Real(1e-6);
#else
    const amrex::Real     eps = amrex::Real(1e-12);
#endif
    const amrex::Real   MIN_SPEED = amrex::Real(0.1);
};
#endif
